"""Stage heads: boundary-head search and head ablation (M5, I4, claim C3). GPU.

(a) For every head of every layer l >= 1, the cosine matrix between count directions (query
    side) and width directions (key side), both taken from the block outputs of layer l - 1 that
    feed the attention of block l. Count directions are the centred pooled count means. Width
    directions are the centred per-width means at newline tokens. The matrix is computed without
    rotary rotation and with the rotation at the median distance in tokens between a break point
    and its previous newline in the evaluation data.
(b) The attention from each token to its previous newline token, binned by characters remaining
    k - i, on `--attn-docs` documents per width (eager attention).
(c) Mean-ablation of the candidate heads of a layer (output replaced by its fit-set mean at the
    same width), and of `--n-null` draws of the same number of random heads of that layer. The
    outcome is the mean P("\\n") at break points and at other tokens.

M6 (characters-remaining probes and the PCA of summed head outputs) and I5 (characters-remaining
patching) are defined in `chars_remaining` below as a stub, because the specification leaves the
set of heads and the probe construction open until (a) to (c) have been run.

Writes results/<model>/heads/. This stage has not been run.
"""
from __future__ import annotations

import argparse

import numpy as np

import _common as K
from lbm import config as C


def add_args(p: argparse.ArgumentParser) -> None:
    K.add_common(p)
    p.add_argument("--attn-docs", type=int, default=20)
    p.add_argument("--ablate-docs", type=int, default=50)
    p.add_argument("--n-null", type=int, default=C.N_NULL)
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


def main(args) -> None:
    import torch

    from lbm import data as D
    from lbm import heads as H
    from lbm import intervene as I
    from lbm import nulls as N
    from lbm.collect import load_means, pooled_count_means
    from lbm.model import Hooks, decoder_layers, load, newline_token_ids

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
    counts = np.arange(1, C.MAX_COUNT + 1)
    widths = np.asarray(args.widths)
    qk, twists = {}, {}
    resid_max = {}
    for l in range(1, len(layers)):
        Cm = pooled[l - 1, counts]; Cm = Cm - Cm.mean(0)
        Wm = means[l - 1, 0]; Wm = Wm - Wm.mean(0)
        resid_max[l] = float((Cm / np.linalg.norm(Cm, axis=1, keepdims=True)
                              @ (Wm / np.linalg.norm(Wm, axis=1, keepdims=True)).T).max())
        att = layers[l].self_attn
        g = layers[l].input_layernorm.weight.detach().float().cpu().numpy()
        Wq = att.q_proj.weight.detach().float().cpu().numpy()
        Wk = att.k_proj.weight.detach().float().cpu().numpy()
        for h in range(nh):
            for name, off in (("content", None), ("rope", offset)):
                Cmat = H.qk_cosine(Cm, Wm, Wq, Wk, g, h, nh, nkv, hd, off, theta)
                qk[f"L{l}_H{h}_{name}"] = Cmat
                twists[(l, h, name)] = H.twist(Cmat, counts, widths)
    res.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(res / "qk_cosine.npz", **qk)
    K.save_json({f"L{l}_H{h}_{n}": {k: v for k, v in t.items() if k in ("frac_positive", "max")}
                 for (l, h, n), t in twists.items()} | {"offset_tokens": offset, "resid_max": resid_max},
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

    # (c) mean-ablation of candidate heads against random heads of the same layer
    cands = {}
    for (l, h, name), t in twists.items():
        if name == "rope" and t["frac_positive"] >= 0.7 and t["max"] >= 2 * resid_max[l]:
            cands.setdefault(l, []).append(h)
    head_mean = {k: np.load(args.out_dir / f"k{k}" / "sums.npz") for k in args.widths}

    @torch.no_grad()
    def p_nl(l, heads):
        pb, po = [], []
        for k, tab in tabs.items():
            z = head_mean[k]
            m = z["head_sums"][l, 0] / max(z["head_nums"][0], 1)
            js = [j for j, d in enumerate(tab["doc_ids"]) if splits.get(int(d), (0, ""))[1] == "eval"]
            for j in js[:args.ablate_docs]:
                ids, lab = D.unflatten(tab, j)
                fns = {l: lambda zz, m=m: I.ablate_heads(zz, heads, hd, m)} if heads else {}
                with hooks.edit_heads(fns):
                    lg = model(input_ids=torch.as_tensor(ids, device=dev)[None]).logits[0].float()
                p = torch.softmax(lg, -1)[:, nl_id].cpu().numpy()
                br = lab["next_kind"] == 1
                pb.append(p[br]); po.append(p[(lab["next_kind"] == 0)])
        return float(np.concatenate(pb).mean()), float(np.concatenate(po).mean())

    base = p_nl(0, [])
    abl = {"base": base, "candidates": {}}
    for l, hs in cands.items():
        null = [p_nl(l, r) for r in N.random_heads(nh, len(hs), args.n_null, exclude=hs, seed=args.seed)]
        abl["candidates"][f"L{l}"] = {"heads": hs, "ablated": p_nl(l, hs), "null": null}
        print("I4", l, hs, abl["candidates"][f"L{l}"]["ablated"])
    K.save_json(abl, res / "head_ablation.json")
    hooks.remove()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    add_args(ap)
    main(ap.parse_args())
