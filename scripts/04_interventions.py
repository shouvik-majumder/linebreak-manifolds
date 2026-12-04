"""Stage intervene: ablation and mean patching of the count subspace (I1, I2, I3, claim C2). GPU.

I1  At one layer, zero- or mean-ablate the projection on the top-k count PCs at all positions,
    k in {2, 4, 6, 10}, and record the change in negative log-likelihood of the actual next token
    at break points and at other tokens. Nulls: `--n-null` random k-dimensional subspaces, and PCs
    7 to 12 of the same means.
I2  On prompts that end at a break point (the next token of the wrapped document is "\\n"), patch
    a - mu_i + mu_(i + s) at the last two tokens and at three adjacent layers, for shifts
    s = -30, -28, ..., 30, in the rank-6 count subspace, in the full space, and with the control
    that projects the mean of a random count onto PCs 7 to 12. The outcome is P("\\n") at the
    final position. Every patch records its displacement norm.
I3  With `--rotation`, rotate the activation in the PC1-PC2 plane by s times the rotation per count
    step of the helix phase fit, and compare with I2.

Writes results/<model>/interventions/{ablation.json, patching.json}. This stage has not been run.
"""
from __future__ import annotations

import argparse

import numpy as np

import _common as K
from lbm import config as C


def add_args(p: argparse.ArgumentParser) -> None:
    K.add_common(p)
    p.add_argument("--layer", type=int, default=None, help="default: best layer of the sweep")
    p.add_argument("--ks", type=int, nargs="+", default=[2, 4, 6, 10])
    p.add_argument("--n-null", type=int, default=C.N_NULL)
    p.add_argument("--ablation", choices=["zero", "mean"], default="zero")
    p.add_argument("--eval-docs", type=int, default=100, help="evaluation documents per width for I1")
    p.add_argument("--n-prompts", type=int, default=200)
    p.add_argument("--shift-max", type=int, default=30)
    p.add_argument("--shift-step", type=int, default=2)
    p.add_argument("--rotation", action="store_true")
    p.add_argument("--dtype", default="bfloat16")


def eval_docs(args, splits):
    """(width, input ids, labels) of evaluation documents, `--eval-docs` per width."""
    from lbm import data as D
    out = []
    for k in args.widths:
        tab = K.load_table(args.data_dir, k)
        js = [j for j, d in enumerate(tab["doc_ids"]) if splits.get(int(d), (0, ""))[1] == "eval"]
        for j in js[:args.eval_docs]:
            ids, lab = D.unflatten(tab, j)
            out.append((k, ids, lab))
    return out


def main(args) -> None:
    import torch
    from scipy.stats import spearmanr

    from lbm import geometry as G
    from lbm import intervene as I
    from lbm import nulls as N
    from lbm.collect import load_means, pooled_count_means
    from lbm.model import Hooks, load, newline_token_ids

    K.resolve(args)
    res = args.out_dir / "interventions"
    sweep = __import__("json").loads((args.out_dir / "manifold" / "sweep.json").read_text())
    L = args.layer if args.layer is not None else int(np.argmax([s["ridge_r2"] for s in sweep]))
    means, nums = load_means(args.out_dir, args.widths, "fit")
    pooled = pooled_count_means(means, nums)               # [layers, counts, d]
    model, tok = load(args.model, dtype=args.dtype)
    dev = next(model.parameters()).device
    hooks = Hooks(model)
    nl_id, _ = newline_token_ids(tok)
    rng = np.random.default_rng(args.seed)
    splits = K.load_splits(args.data_dir)
    docs = eval_docs(args, splits)
    counts = np.arange(1, C.MAX_COUNT + 1)

    @torch.no_grad()
    def nll_all(fns):
        out_b, out_o = [], []
        with hooks.edit_blocks(fns):
            for _, ids, lab in docs:
                x = torch.as_tensor(ids, device=dev)[None]
                lp = torch.log_softmax(model(input_ids=x).logits[0].float(), -1)
                nll = -lp[:-1].gather(1, x[0, 1:, None])[:, 0].cpu().numpy()
                br = lab["next_kind"][:-1] == 1
                ok = lab["next_kind"][:-1] != 2
                out_b.append(nll[br]); out_o.append(nll[ok & ~br])
        return np.concatenate(out_b), np.concatenate(out_o)

    # ------------------------------------------------------------------ I1
    M = pooled[L, counts]
    gm = M.mean(0)
    base_b, base_o = nll_all({})
    abl = {"layer": L, "ablation": args.ablation, "base": [float(base_b.mean()), float(base_o.mean())]}
    for k in args.ks:
        def run(P):
            mean = gm if args.ablation == "mean" else None
            b, o = nll_all({L: I.position_edit(lambda h: I.ablate_subspace(h, P, mean))})
            return float(b.mean() - base_b.mean()), float(o.mean() - base_o.mean())
        P_count = G.pca(M, k)["basis"]
        row = {"count_pcs": run(P_count), "pcs_7_12": run(N.pc_band_subspace(M, 6, 6 + k)),
               "random": [run(N.random_subspace(M.shape[1], k, rng)) for _ in range(args.n_null)]}
        abl[f"k{k}"] = row
        print("I1", k, row["count_pcs"])
    K.save_json(abl, res / "ablation.json")

    # ------------------------------------------------------------------ I2 and I3
    layers = [l for l in (L - 1, L, L + 1) if 0 <= l < pooled.shape[0]]
    prompts = []
    for k, ids, lab in docs:
        for t in np.flatnonzero(lab["next_kind"] == 1):
            if t >= 1 and lab["count"][t - 1] >= 1:
                prompts.append((ids[:t + 1], lab["count"][t - 1:t + 1]))
    pick = rng.choice(len(prompts), size=min(args.n_prompts, len(prompts)), replace=False)
    shifts = np.arange(-args.shift_max, args.shift_max + 1, args.shift_step)
    bases = {l: G.pca(pooled[l, counts], 12)["basis"] for l in layers}
    helix = G.helix_phase_fit(M, counts) if args.rotation else None

    def mu(l, c):
        return pooled[l, int(np.clip(c, 1, C.MAX_COUNT))]

    @torch.no_grad()
    def p_newline(ids, fns):
        with hooks.edit_blocks(fns):
            x = torch.as_tensor(ids, device=dev)[None]
            return float(torch.softmax(model(input_ids=x).logits[0, -1].float(), -1)[nl_id])

    def patch_fns(ids, cnt, s, mode, disp):
        T = len(ids)
        fns = {}
        for l in layers:
            P6, P712 = bases[l][:, :6], bases[l][:, 6:12]
            def f(h, l=l, P6=P6, P712=P712):
                h = h.clone()
                for j, pos in enumerate((T - 2, T - 1)):
                    i = int(cnt[j])
                    a = h[:, pos]
                    if mode == "rank6":
                        new = I.mean_patch(a, mu(l, i), mu(l, i + s), P6)
                    elif mode == "full":
                        new = I.mean_patch(a, mu(l, i), mu(l, i + s))
                    elif mode == "control":
                        new = I.mean_patch(a, mu(l, i), mu(l, rng.integers(1, C.MAX_COUNT + 1)), P712)
                    else:  # rotation along the manifold in the PC1-PC2 plane
                        R = I.rotation_matrix(bases[l][:, 0], bases[l][:, 1],
                                              np.radians(helix["deg_per_step"] * s))
                        new = I.rotate_in_plane(a.float(), R, pooled[l, counts].mean(0)).to(a.dtype)
                    disp.append(I.displacement(a, new))
                    h[:, pos] = new
                return h
            fns[l] = f
        return fns

    modes = ["rank6", "full", "control"] + (["rotation"] if args.rotation else [])
    out = {"layers": layers, "shifts": shifts, "prompts": []}
    for n, pi in enumerate(pick):
        ids, cnt = prompts[pi]
        row = {"count": int(cnt[-1]), "base": p_newline(ids, {})}
        for mode in modes:
            disp, ps = [], []
            for s in shifts:
                ps.append(p_newline(ids, patch_fns(ids, cnt, int(s), mode, disp)))
            row[mode] = {"p": ps, "spearman": float(spearmanr(shifts, ps).statistic),
                         "displacement": float(np.mean(disp))}
        out["prompts"].append(row)
        if n % 20 == 0:
            print("I2", n, row["rank6"]["spearman"])
    K.save_json(out, res / "patching.json")
    hooks.remove()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    add_args(ap)
    main(ap.parse_args())
