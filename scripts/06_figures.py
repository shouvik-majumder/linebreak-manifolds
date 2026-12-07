"""Stage figures: plots of the results that exist under results/<model>/. CPU.

    behavior.png        P("\\n") at break points by line index, one curve per width (M1)
    sweep.png           held-out ridge R^2 and in-sample OLS R^2 by layer (M2)
    manifold_L<l>.png   PCA spectrum, cosine matrix of the count means, and offset profile on the
                        offsets of the ringing index (M3)
    qk_L<l>_H<h>.png    QK cosine matrices of the six heads with the largest maximum cosine after
                        rotation, with and without rotation (M5). Existing qk_L*_H*.png files
                        are removed first

Each panel is drawn only if its input file exists.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import _common as K
from lbm import config as C


def add_args(p: argparse.ArgumentParser) -> None:
    K.add_common(p)
    p.add_argument("--behavior-widths", type=int, nargs="+", default=C.BEHAVIOR_WIDTHS)


def main(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from lbm import behavior as B
    from lbm import geometry as G

    K.resolve(args)
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows = {}
    for k in args.behavior_widths:
        f = args.out_dir / f"behavior_k{k}" / "behavior.npz"
        if f.exists():
            tab = K.load_table(args.data_dir, k, "behavior_k")
            beh = dict(np.load(f))
            rows[k] = B.break_metrics(tab, beh, np.minimum(tab["line"], 10))
    if rows:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for k, r in rows.items():
            ax.plot([x["group"] + 1 for x in r], [x["p_newline"] for x in r], label=f"k = {k}")
        ax.set_xlabel("line index"); ax.set_ylabel('P("\\n") at break points'); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(fig_dir / "behavior.png", dpi=150); plt.close(fig)
        K.save_json(rows, fig_dir / "behavior_table.json")

    f = args.out_dir / "manifold" / "sweep.json"
    if f.exists():
        sw = json.loads(f.read_text())
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.plot([s["layer"] for s in sw], [s["ridge_r2"] for s in sw], label="ridge, held out")
        ax.plot([s["layer"] for s in sw], [s["ols_in_sample_r2"] for s in sw], label="OLS, in sample")
        ax.set_xlabel("layer"); ax.set_ylabel("R² for count"); ax.legend()
        fig.tight_layout(); fig.savefig(fig_dir / "sweep.png", dpi=150); plt.close(fig)

    f = args.out_dir / "manifold" / "bases.npz"
    if f.exists():
        z = np.load(f)
        for key in [k for k in z.files if k.startswith("means_L")]:
            l = key.split("_L")[1]
            M = z[key]
            Cm = G.cosine_matrix(M)
            fig, axs = plt.subplots(1, 3, figsize=(12, 3.5))
            axs[0].bar(np.arange(1, 13), G.pca(M)["explained"][:12]); axs[0].set_xlabel("PC")
            axs[0].set_ylabel("explained variance ratio")
            im = axs[1].imshow(Cm, cmap="RdBu_r", vmin=-1, vmax=1); fig.colorbar(im, ax=axs[1])
            axs[1].set_title("cos(mu_i, mu_j)")
            axs[2].plot(G.ringing_index(Cm)["profile"]); axs[2].axhline(0, color="k", lw=0.5)
            axs[2].set_xlabel("offset i - j"); axs[2].set_ylabel("mean cosine")
            fig.tight_layout(); fig.savefig(fig_dir / f"manifold_L{l}.png", dpi=150); plt.close(fig)

    f = args.out_dir / "heads" / "qk_cosine.npz"
    t = args.out_dir / "heads" / "qk_twist.json"
    if f.exists() and t.exists():
        z, tw = np.load(f), json.loads(t.read_text())
        top = sorted([k for k in tw if k.endswith("_rope")], key=lambda k: -tw[k]["max"])[:6]
        # the selected heads change between runs, so figures of heads outside `top` are removed
        for old in fig_dir.glob("qk_L*_H*.png"):
            old.unlink()
        for key in top:
            stem = key[:-len("_rope")]
            fig, axs = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
            for ax, name in zip(axs, ("content", "rope")):
                im = ax.imshow(z[f"{stem}_{name}"], aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1,
                               extent=[args.widths[0], args.widths[-1], C.MAX_COUNT, 1])
                ax.set_xlabel("width k"); ax.set_ylabel("count i"); ax.set_title(f"{stem} {name}")
            fig.colorbar(im, ax=axs); fig.savefig(fig_dir / f"qk_{stem}.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    add_args(ap)
    main(ap.parse_args())
