"""Chunked activation collection over the wrapped documents of one line width.

One forward pass per batch of documents produces, for that width:

    sums        per layer, the sum and number of block outputs for each count c = 0 ... 150 and each
                split (fit, eval). Means by (count, width) follow from the sums of all widths
                without storing token-level activations (specification, M2)
    head_sums   per layer, the sum of the concatenated head outputs (input of o_proj) for each
                split, used for head mean-ablation at the same width (specification, I4)
    sweep       for every layer, the block outputs at `sweep_per_doc` random tokens per document,
                for the held-out probes of the layer sweep
    store       for the selected layers, the block outputs at `store_per_doc` random tokens per
                document, for probes, PCA, and nulls
    behavior    per token, P("\\n"), the probability mass of all tokens that contain a newline,
                whether "\\n" is the top-1 prediction, and the negative log-likelihood of the
                actual next token

Every count statistic (sums, head_sums, sweep, store) excludes the first token of each document
(position 0) and special tokens (count -1). In Qwen3-1.7B-Base the first token is an attention
sink: at layers 2 to 25 its block output has a norm of about 14,700, against medians of 30 to 2,700
for other tokens, so that a mean that includes it is dominated by it. With a prepended BOS token, the BOS token is position 0.
The behaviour arrays cover all tokens.

Token-level tensors are stored in float16. Sums are accumulated in float64.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from . import data as D

SPLITS = ("fit", "eval")


def count_mask(counts: np.ndarray) -> np.ndarray:
    """Tokens of a document that enter the count statistics: count >= 0 and position >= 1.

    Position 0 is excluded because the first token of a document is an attention sink (module
    docstring). Special tokens have count -1. The replication keeps the first token in its count
    means (`mean_hidden_by_chars_since_nl` in `counting_manifolds/main.py`) and omits counts below
    20 from its PCA (`pca_n_omit`), which removes most first tokens from the PCA only.
    """
    ok = np.asarray(counts) >= 0
    ok[:1] = False
    return ok


def sample_positions(counts: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of up to k random tokens of a document with a count >= 1 at position >= 1.

    Newline tokens (count 0) are excluded so that the subsample describes the count manifold.
    The first token is excluded as in `count_mask`.
    """
    valid = np.flatnonzero(count_mask(counts) & (np.asarray(counts) >= 1))
    if len(valid) <= k:
        return valid
    return np.sort(rng.choice(valid, size=k, replace=False))


def pad_batch(seqs: list[np.ndarray], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad token sequences. Returns (input_ids, attention_mask)."""
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for b, s in enumerate(seqs):
        ids[b, :len(s)] = torch.as_tensor(s)
        mask[b, :len(s)] = 1
    return ids, mask


@torch.no_grad()
def collect_width(model, tokenizer, table: dict, split_of_doc: dict[int, tuple[int, str]],
                  out_dir: Path, store_layers: list[int], batch_size: int = 8,
                  sweep_per_doc: int = 1, store_per_doc: int = 8, max_count: int = 150,
                  seed: int = 0) -> None:
    """Run the model over the documents of one width table and write the outputs to `out_dir`.

    `table` is the flat table of `data.flatten`. `split_of_doc` maps document ids to
    (set_id, split). Documents absent from it (for example the behaviour set) contribute only to
    the behaviour arrays.
    """
    from .model import Hooks, decoder_layers, newline_token_ids

    out_dir.mkdir(parents=True, exist_ok=True)
    dev = next(model.parameters()).device
    nl_id, nl_ids = newline_token_ids(tokenizer)
    nl_ids_t = torch.as_tensor(nl_ids, device=dev)
    n_layers = len(decoder_layers(model))
    hooks = Hooks(model, capture_blocks=range(n_layers), capture_heads=range(n_layers))
    rng = np.random.default_rng(seed)
    d = model.config.hidden_size

    sums = torch.zeros((n_layers, len(SPLITS), max_count + 1, d), dtype=torch.float64, device=dev)
    nums = torch.zeros((len(SPLITS), max_count + 1), dtype=torch.float64, device=dev)
    head_sums = None
    head_nums = torch.zeros(len(SPLITS), dtype=torch.float64, device=dev)
    sweep = {l: [] for l in range(n_layers)}
    store = {l: [] for l in store_layers}
    sweep_idx, store_idx = [], []
    n_tok = len(table["input_ids"])
    beh = {k: np.full(n_tok, np.nan, dtype=np.float32) for k in ("p_nl", "p_nl_mass", "nll")}
    beh["top1_nl"] = np.zeros(n_tok, dtype=bool)

    n_docs = len(table["doc_ids"])
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else nl_id
    for start in range(0, n_docs, batch_size):
        js = list(range(start, min(start + batch_size, n_docs)))
        seqs, labs = zip(*[D.unflatten(table, j) for j in js])
        ids, mask = pad_batch(list(seqs), pad)
        logits = model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).logits.float()
        logp = torch.log_softmax(logits, dim=-1)
        for b, j in enumerate(js):
            T = len(seqs[b])
            off = int(table["doc_offsets"][j])
            lp = logp[b, :T]
            beh["p_nl"][off:off + T] = lp[:, nl_id].exp().cpu().numpy()
            beh["p_nl_mass"][off:off + T] = lp[:, nl_ids_t].exp().sum(-1).cpu().numpy()
            beh["top1_nl"][off:off + T] = (lp.argmax(-1) == nl_id).cpu().numpy()
            nxt = torch.as_tensor(seqs[b][1:], device=dev)
            beh["nll"][off:off + T - 1] = (-lp[:-1].gather(1, nxt[:, None])[:, 0]).cpu().numpy()

            doc_id = int(table["doc_ids"][j])
            if doc_id not in split_of_doc:
                continue
            s = SPLITS.index(split_of_doc[doc_id][1])
            cnt = torch.as_tensor(labs[b]["count"], device=dev).clamp(min=0, max=max_count)
            ok = torch.as_tensor(count_mask(labs[b]["count"]), device=dev)
            nums[s].index_add_(0, cnt[ok], torch.ones(int(ok.sum()), dtype=torch.float64, device=dev))
            for l in range(n_layers):
                h = hooks.blocks[l][b, :T].double()
                sums[l, s].index_add_(0, cnt[ok], h[ok])
            z = torch.stack([hooks.heads[l][b, :T][ok].double().sum(0) for l in range(n_layers)])
            head_sums = torch.zeros((n_layers, len(SPLITS), z.shape[-1]), dtype=torch.float64,
                                    device=dev) if head_sums is None else head_sums
            head_sums[:, s] += z
            head_nums[s] += float(ok.sum())

            p_sw = sample_positions(labs[b]["count"], sweep_per_doc, rng)
            p_st = sample_positions(labs[b]["count"], store_per_doc, rng)
            for l in range(n_layers):
                sweep[l].append(hooks.blocks[l][b, p_sw].half().cpu().numpy())
            for l in store_layers:
                store[l].append(hooks.blocks[l][b, p_st].half().cpu().numpy())
            sweep_idx.append(off + p_sw)
            store_idx.append(off + p_st)
    hooks.remove()

    np.savez(out_dir / "behavior.npz", **beh)
    if head_sums is None:                      # no document of the fit or eval split (behaviour set)
        return
    np.savez(out_dir / "sums.npz", sums=sums.cpu().numpy(), nums=nums.cpu().numpy(),
             head_sums=head_sums.cpu().numpy(), head_nums=head_nums.cpu().numpy())
    np.save(out_dir / "sweep_index.npy", np.concatenate(sweep_idx))
    np.save(out_dir / "store_index.npy", np.concatenate(store_idx))
    for l in range(n_layers):
        np.save(out_dir / f"sweep_L{l}.npy", np.concatenate(sweep[l]))
    for l in store_layers:
        np.save(out_dir / f"store_L{l}.npy", np.concatenate(store[l]))


def load_means(run_dir: Path, widths: list[int], split: str = "fit") -> tuple[np.ndarray, np.ndarray]:
    """Means by (layer, count, width) and token numbers by (count, width) from `collect_width` outputs.

    Returns (means [n_layers, max_count + 1, n_widths, d], nums [max_count + 1, n_widths]). Cells
    without tokens are NaN.
    """
    s = SPLITS.index(split)
    sums, nums = [], []
    for k in widths:
        z = np.load(run_dir / f"k{k}" / "sums.npz")
        sums.append(z["sums"][:, s])
        nums.append(z["nums"][s])
    S = np.stack(sums, axis=2)
    N = np.stack(nums, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        M = S / N[None, :, :, None]
    M[:, N == 0] = np.nan
    return M, N


def pooled_count_means(means: np.ndarray, nums: np.ndarray) -> np.ndarray:
    """Means by (layer, count) pooled over widths, weighted by token numbers."""
    w = nums / np.maximum(nums.sum(1, keepdims=True), 1)
    return np.einsum("lcwd,cw->lcd", np.nan_to_num(means), w)
