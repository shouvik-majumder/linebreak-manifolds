"""Stage heads: boundary-head search and head ablation (M5, I4, claim C3). GPU.

(a) For every head of every layer l >= 1, the cosine matrix between count directions (query
    side) and width directions (key side), both taken from the block outputs of layer l - 1 that
    feed the attention of block l. Count directions are the centred pooled count means. Width
    directions are the centred per-width means at newline tokens. The map applies the gain of
    the input normalisation, W_Q and W_K, and, for Qwen3, the gains of the per-head query and key
    normalisation (`lbm.heads`). The matrix is computed without rotary rotation and with the
    rotation at the median distance in tokens between a break point and its previous newline in
    the data. The twist criterion of C3 (`lbm.heads.passes_twist`) is evaluated on the matrix
    with rotation.
(b) The attention from each token to its previous newline token, binned by characters remaining
    k - i, on `--attn-docs` documents per width (eager attention).
(c) Mean-ablation of the candidate heads of a layer (output replaced by its fit-set mean at the
    same width, at every position except the first), and of `--n-null` draws of the same number
    of random heads of that layer. The outcome is the mean P("\\n") at break points and at other
    tokens, on `--ablate-docs` evaluation documents per width. At most `--max-layers` layers are
    ablated, those whose best candidate head has the largest value of the third criterion. For each document,
    the input of every ablated layer l is computed by one forward pass, and the head sets of
    layer l are evaluated `--batch-size` at a time by a forward pass over blocks l ...
    (`lbm.model.run_suffix`).

M6 (characters-remaining probes and the PCA of summed head outputs) and I5 (characters-remaining
patching) are defined in `chars_remaining` below as a stub, because the specification leaves the
set of heads and the probe construction open until (a) to (c) have been run.

Writes results/<model>/heads/.
"""
from __future__ import annotations

import argparse

import numpy as np

import _common as K
from lbm import config as C


def add_args(p: argparse.ArgumentParser) -> None:
    K.add_common(p)
    p.add_argument("--attn-docs", type=int, default=20)
    p.add_argument("--ablate-docs", type=int, default=4, help="evaluation documents per width for I4")
    p.add_argument("--max-layers", type=int, default=8, help="most candidate layers ablated in I4")
    p.add_argument("--batch-size", type=int, default=8, help="head sets per forward pass in I4")
    p.add_argument("--n-null", type=int, default=C.N_NULL)
    p.add_argument("--min-frac-positive", type=float, default=0.7)
    p.add_argument("--min-spearman", type=float, default=0.8)
    p.add_argument("--criterion", choices=["ratio", "gap"], default="ratio",
                   help="third twist criterion: c_qk >= 2 c_res (specification) or the gap fraction")
    p.add_argument("--min-ratio", type=float, default=2.0)
    p.add_argument("--min-gap-fraction", type=float, default=1 / 3)
    p.add_argument("--dtype", default="bfloat16")


def chars_remaining(*args, **kwargs):
    """Characters-remaining analysis of the candidate heads (M6, I5). Not implemented.

    Planned inputs: block outputs at tokens with k - i < 40, the candidate heads of (a) to (c),
    and their outputs (input of o_proj). Planned outputs: a ridge probe for k - i, the projection
    of each head's residual contribution (heads.head_output_projection) on the probe direction as
    a function of k - i (A20), the PCA of the summed head outputs (A21, reference 92% in the top
    2 PCs), and P("\\n") after patching the characters-remaining subspace at the last token of
    prompts that end at a break point (A22, I5).
    """
    raise NotImplementedError


def set_attention(model, impl: str):
    """Switch the attention implementation of a loaded model (transformers >= 4.48)."""
    model.set_attn_implementation(impl)


def main(args) -> None:
    import torch

    from lbm import data as D
    from lbm import heads as H
    from lbm import intervene as I
    from lbm import nulls as N
    from lbm.collect import load_means, pooled_count_means
    from lbm.model import Hooks, decoder_layers, load, newline_token_ids, run_suffix

    K.resolve(args)
    res = args.out_dir / "heads"
    means, nums = load_means(args.out_dir, args.widths, "fit")
    pooled = pooled_count_means(means, nums)
    model, tok = load(args.model, dtype=args.dtype, attn="eager")
    cfg = model.config
    nh, nkv = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // nh
    theta = getattr(cfg, "rope_theta", None) or cfg.rope_parameters["rope_theta"]
    layers = decoder_layers(model)
    nl_id, _ = newline_token_ids(tok)
    splits = K.load_splits(args.data_dir)
    dev = next(model.parameters()).device

    # median distance in tokens from a break point to its previous newline
    dists = []
    tabs = {k: K.load_table(args.data_dir, k) for k in args.widths}
    for k, tab in tabs.items():
        for j in range(min(len(tab["doc_ids"]), args.attn_docs)):
            _, lab = D.unflatten(tab, j)
            prev = H.previous_newline(lab["count"] == 0)
            br = np.flatnonzero((lab["next_kind"] == 1) & (prev >= 0))
            dists += list(br - prev[br])
    offset = float(np.median(dists))

    # (a) QK cosine matrices
    counts = np.flatnonzero(nums.sum(1) > 0)
    counts = counts[counts >= 1]
    widths = np.asarray(args.widths)
    thr = dict(frac_positive=args.min_frac_positive, spearman=args.min_spearman, criterion=args.criterion,
               min_ratio=args.min_ratio, gap_fraction=args.min_gap_fraction)
    qk, twists, resid_max = {}, {}, {}
    norm_gains = False
    for l in range(1, len(layers)):
        Cm = pooled[l - 1, counts]; Cm = Cm - Cm.mean(0)
        Wm = means[l - 1, 0]; Wm = Wm - Wm.mean(0)
        resid_max[l] = float((Cm / np.linalg.norm(Cm, axis=1, keepdims=True)
                              @ (Wm / np.linalg.norm(Wm, axis=1, keepdims=True)).T).max())
        att = layers[l].self_attn
        g = layers[l].input_layernorm.weight.detach().float().cpu().numpy()
        qg, kg = H.head_norm_gains(att)
        norm_gains = norm_gains or qg is not None
        Wq = att.q_proj.weight.detach().float().cpu().numpy()
        Wk = att.k_proj.weight.detach().float().cpu().numpy()
        for h in range(nh):
            for name, off in (("content", None), ("rope", offset)):
                Cmat = H.qk_cosine(Cm, Wm, Wq, Wk, g, h, nh, nkv, hd, off, theta, qg, kg)
                qk[f"L{l}_H{h}_{name}"] = Cmat
                t = H.twist(Cmat, counts, widths, resid_max[l])
                t["passes"] = H.passes_twist(t, **thr)
                twists[(l, h, name)] = t
    res.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(res / "qk_cosine.npz", **qk)
    keep = ("n_rows", "frac_positive", "spearman", "median_offset", "max", "ratio", "gap_fraction",
            "passes")
    K.save_json({f"L{l}_H{h}_{n}": {k: v for k, v in t.items() if k in keep}
                 for (l, h, n), t in twists.items()}
                | {"offset_tokens": offset, "resid_max": resid_max, "thresholds": thr,
                   "head_norm_gains": norm_gains},
                res / "qk_twist.json")

    # (b) attention to the previous newline, by characters remaining
    hooks = Hooks(model)
    attn_rows = {}
    with torch.no_grad():
        for k, tab in tabs.items():
            for j in range(min(len(tab["doc_ids"]), args.attn_docs)):
                ids, lab = D.unflatten(tab, j)
                out = model(input_ids=torch.as_tensor(ids, device=dev)[None], output_attentions=True)
                for l, A in enumerate(out.attentions):
                    r = H.attention_to_newline(A[0].float().cpu().numpy(), lab["count"] == 0,
                                               lab["remaining"])
                    for rem, v in r.items():
                        attn_rows.setdefault(l, {}).setdefault(rem, []).append(v)
    attn = {f"L{l}": {rem: np.mean(v, 0) for rem, v in d.items()} for l, d in attn_rows.items()}
    K.save_json(attn, res / "attention_to_newline.json")
    set_attention(model, "sdpa")

    # (c) mean-ablation of candidate heads against random heads of the same layer
    cands, best = {}, {}
    for (l, h, name), t in twists.items():
        if name == "rope" and t["passes"]:
            cands.setdefault(l, []).append(h)
            best[l] = max(best.get(l, -np.inf), t["ratio" if args.criterion == "ratio" else "gap_fraction"])
    ablate = sorted(sorted(cands, key=lambda l: -best[l])[:args.max_layers])
    sets = {l: [cands[l]] + N.random_heads(nh, len(cands[l]), args.n_null, exclude=cands[l],
                                            seed=args.seed + l) for l in ablate}
    hsums = {k: np.load(args.out_dir / f"k{k}" / "sums.npz") for k in args.widths}
    head_mean = {(k, l): z["head_sums"][l, 0] / max(z["head_nums"][0], 1)
                 for k, z in hsums.items() for l in ablate}
    docs = []
    for k, tab in tabs.items():
        js = [j for j, d in enumerate(tab["doc_ids"]) if splits.get(int(d), (0, ""))[1] == "eval"]
        docs += [(k,) + D.unflatten(tab, j) for j in js[:args.ablate_docs]]

    # sums of P("\n") at break points and other tokens: base, and per layer and head set
    base, n_tok = np.zeros(2), np.zeros(2)
    sums = {l: np.zeros((len(sets[l]), 2)) for l in ablate}
    hooks.remove()
    hooks = Hooks(model, capture_blocks=[l - 1 for l in ablate])
    with torch.no_grad():
        for n_doc, (k, ids, lab) in enumerate(docs):
            x = torch.as_tensor(ids, device=dev)
            p0 = torch.softmax(model(input_ids=x[None]).logits[0].float(), -1)[:, nl_id]
            br = torch.as_tensor(lab["next_kind"] == 1, device=dev)
            oth = torch.as_tensor(lab["next_kind"] == 0, device=dev)
            base += [float(p0[br].sum()), float(p0[oth].sum())]
            n_tok += [int(br.sum()), int(oth.sum())]
            inputs = {l: hooks.blocks[l - 1].clone() for l in ablate}
            for l in ablate:
                masks = np.zeros((len(sets[l]), nh), dtype=bool)
                for i, hs in enumerate(sets[l]):
                    masks[i, hs] = True
                for a in range(0, len(sets[l]), args.batch_size):
                    mk = masks[a:a + args.batch_size]
                    fn = {l: lambda z, mk=mk, m=head_mean[(k, l)]: I.ablate_head_sets(z, mk, hd, m)}
                    with hooks.edit_heads(fn):
                        hid = run_suffix(model, inputs[l].expand(len(mk), -1, -1), l, unembed=False)
                    for b in range(len(mk)):
                        p = torch.softmax(model.lm_head(hid[b]).float(), -1)[:, nl_id]
                        sums[l][a + b] += [float(p[br].sum()), float(p[oth].sum())]
            if n_doc % 10 == 0:
                print("I4 document", n_doc, "of", len(docs))
    hooks.remove()

    base_mean = base / n_tok
    abl = {"base": base_mean, "n_docs": len(docs), "n_tokens": n_tok,
           "edited_positions": "1 ... T - 1", "ablated_layers": ablate,
           "skipped_layers": sorted(set(cands) - set(ablate)), "candidates": {}}
    for l in ablate:
        m = sums[l] / n_tok
        drop = base_mean[0] - m[:, 0]                      # reduction of P("\n") at break points
        p95 = float(np.percentile(drop[1:], 95))
        abl["candidates"][f"L{l}"] = {
            "heads": cands[l], "ablated": m[0], "null": m[1:], "null_sets": sets[l][1:],
            "drop_break": float(drop[0]), "null_drop_p95": p95, "null_drop_median": float(np.median(drop[1:])),
            "delta_other": float(m[0, 1] - base_mean[1]), "passes": bool(drop[0] > p95)}
        print("I4", l, cands[l], abl["candidates"][f"L{l}"]["drop_break"], p95)
    K.save_json(abl, res / "head_ablation.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    add_args(ap)
    main(ap.parse_args())
