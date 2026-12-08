"""Stage manifold: layer sweep, count manifold, and width manifold (M2, M3, M4, claim C1). CPU.

Reads the outputs of the collect stage and writes results/<model>/manifold/:
    sweep.json      per layer: held-out ridge R^2 and RMSE for count, in-sample OLS R^2
    manifold.json   at the selected layers: PCA spectrum, ringing index and its nulls, Fourier
                    against PCA, helix phase fit, principal angles between widths, count x width
                    variance split, 150-way probe RMSE, residual-stream count-width cosine maximum
    bases.npz       per selected layer: pooled count means, PCA basis, grand mean, width means

The ringing index and its nulls use the offsets whose diagonal holds at least `--ring-min-pairs`
pairs (default: a fifth of the counts, `geometry.ringing_max_offset`). The first token of each
document is excluded from all statistics (`lbm.collect.count_mask`).
"""
from __future__ import annotations

import argparse

import numpy as np

import _common as K
from lbm import config as C
from lbm import geometry as G
from lbm import nulls as N
from lbm import probes as P
from lbm.collect import load_means, pooled_count_means


def add_args(p: argparse.ArgumentParser) -> None:
    K.add_common(p)
    p.add_argument("--layers", type=int, nargs="*", default=None,
                   help="layers for M3 (default: the best sweep layer and the stored layers)")
    p.add_argument("--min-count", type=int, default=1,
                   help="lowest count of the manifold. The replication omits counts below 20")
    p.add_argument("--angle-widths", type=int, nargs="+", default=[40, 80, 120])
    p.add_argument("--n-null", type=int, default=200)
    p.add_argument("--ring-min-pairs", type=int, default=None,
                   help="smallest number of pairs per offset of the ringing profile")


def gather(out_dir, data_dir, widths, kind: str, layer: int):
    """Activations and labels of the sweep or store subsample of one layer, over all widths."""
    Xs, ys, ks, docs = [], [], [], []
    for k in widths:
        d = out_dir / f"k{k}"
        idx = np.load(d / f"{kind}_index.npy")
        tab = K.load_table(data_dir, k)
        keep = tab["pos"][idx] > 0                     # first token of a document (collect.count_mask)
        idx = idx[keep]
        Xs.append(np.load(d / f"{kind}_L{layer}.npy").astype(np.float32)[keep])
        ys.append(tab["count"][idx]); ks.append(tab["width"][idx]); docs.append(tab["doc"][idx])
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ks), np.concatenate(docs)


def main(args) -> None:
    K.resolve(args)
    res = args.out_dir / "manifold"
    means, nums = load_means(args.out_dir, args.widths, "fit")
    n_layers = means.shape[0]
    pooled = pooled_count_means(means, nums)

    sweep = []
    for l in range(n_layers):
        X, y, _, docs = gather(args.out_dir, args.data_dir, args.widths, "sweep", l)
        r = P.ridge_cv(X, y, docs, C.RIDGE_ALPHAS, C.N_FOLDS, args.seed)
        sweep.append({"layer": l, "ridge_r2": r["r2"], "ridge_rmse": r["rmse"], "alpha": r["alpha"],
                      "ols_in_sample_r2": P.ols_in_sample(X, y)["r2"]})
        print(sweep[-1])
    K.save_json(sweep, res / "sweep.json")
    best = int(np.argmax([s["ridge_r2"] for s in sweep]))
    stored = sorted(int(p.stem.split("_L")[1]) for p in (args.out_dir / f"k{args.widths[0]}").glob("store_L*.npy"))
    layers = args.layers if args.layers else sorted(set([best] + stored))

    counts = np.arange(args.min_count, C.MAX_COUNT + 1)
    out, bases = {"best_layer": best}, {}
    for l in layers:
        M = pooled[l, counts]
        keep = nums[counts].sum(1) > 0
        M, cs = M[keep], counts[keep]
        pc = G.pca(M, C.N_PCS)
        ring = G.ringing_index(G.cosine_matrix(M), min_pairs=args.ring_min_pairs)
        row = {"pc6_variance": float(pc["explained"][:6].sum()), "explained": pc["explained"][:20],
               "ring_min": ring["min"], "ring_argmin": ring["argmin"], "ring_rise": ring["rise"],
               "ring_max_offset": len(ring["profile"]) - 1,
               "rings": ring["rings"], "fourier_vs_pca": G.fourier_vs_pca(M, cs),
               "helix": G.helix_phase_fit(M, cs)}
        for kind in ("gaussian", "monotone"):
            nl = N.shape_null(M, kind, args.n_null, C.N_PCS, args.seed, args.ring_min_pairs)
            row[f"null_{kind}"] = nl["ranges"] | N.ringing_vs_null(ring, nl)
        # The Gaussian draws are unordered, so their offset profile is flat in expectation and the
        # rise after its minimum measures the sampling noise of the profile. The minimum is
        # compared with the Gaussian null and the rise with the smooth monotone null, which has
        # the curvature of an ordered curve and no oscillation.
        row["ring_beats_nulls"] = bool(ring["rings"] and row["null_gaussian"]["min_below"]
                                       and row["null_monotone"]["rise_above"])

        # principal angles between count subspaces fitted at single widths
        subs = {}
        for k in args.angle_widths:
            if k in args.widths:
                wi = args.widths.index(k)
                cm = np.arange(args.min_count, k + 1)
                Mk = means[l, cm, wi]
                Mk = Mk[~np.isnan(Mk).any(1)]
                subs[k] = G.pca(Mk, C.N_PCS)["basis"]
        row["angles"] = {f"{a}-{b}": G.subspace_angles(subs[a], subs[b])
                         for i, a in enumerate(subs) for b in list(subs)[i + 1:]}

        # count x width variance split on the cells with tokens
        cc, ww = np.nonzero(nums[counts] > 0)
        row["two_way"] = G.two_way_decomposition(means[l, counts[cc], ww], cc, ww)

        # width manifold at newline tokens (count 0) and its alignment with count means (A16, A17)
        W = means[l, 0]
        row["width_pca"] = G.pca(W)["explained"][:6]
        row["resid_count_width_max_cos"] = float(G.cosine_matrix(M, W).max())

        if l in stored:
            X, y, _, docs = gather(args.out_dir, args.data_dir, args.widths, "store", l)
            m = y >= args.min_count
            folds = P.group_folds(docs[m], 2, args.seed)
            pr = P.onevsrest(X[m][folds == 0], y[m][folds == 0], cs)
            row["onevsrest_rmse"] = P.probe_rmse(pr["predict"], X[m][folds == 1], y[m][folds == 1])
            row["probe_weight_pc6"] = float(G.pca(pr["weights"])["explained"][:6].sum())
            bases[f"probe_weights_L{l}"] = pr["weights"]
        out[f"L{l}"] = row
        bases[f"means_L{l}"] = M
        bases[f"counts_L{l}"] = cs
        bases[f"basis_L{l}"] = G.pca(M)["basis"][:, :12]
        bases[f"grand_mean_L{l}"] = M.mean(0)
        bases[f"width_means_L{l}"] = W
        print(l, row["pc6_variance"], row["rings"], row["ring_beats_nulls"])
    K.save_json(out, res / "manifold.json")
    np.savez(res / "bases.npz", **bases)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    add_args(ap)
    main(ap.parse_args())
