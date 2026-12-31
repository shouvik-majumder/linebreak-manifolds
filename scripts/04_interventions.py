"""Stage intervene: ablation and mean patching of the count subspace (I1, I2, I3, claim C2). GPU.

I1  At one layer L, zero- or mean-ablate the projection on the top-k count PCs at every position
    except the first, k in {2, 4, 6, 10}, and record the change in negative log-likelihood of the
    actual next token at break points and at other tokens. Nulls: `--n-null` random k-dimensional
    subspaces, and PCs 7 to 6 + k of the same means. For each document, the block output of
    layer L is computed once, and the ablated copies are evaluated `--batch-size` at a time by a
    forward pass over blocks L + 1 ... (`lbm.model.run_suffix`).
I2  On prompts that end at a break point (the next token of the wrapped document is "\\n"), patch
    a - mu_i + mu_(i + s) at the last two tokens and at three adjacent layers, for shifts
    s = -30, -28, ..., 30, in the rank-6 count subspace and in the full space. Shifts whose target
    count i + s at either token lies outside 1 ... 150, or has no token in the fit set, are
    skipped and recorded as NaN. The control adds, at each layer and token, the projection of
    mu_r - mu_i on PCs 7 to 12 for a random count r, different from the counts of both tokens and
    drawn once per prompt and shift, rescaled to the norm of the rank-6 displacement at the same
    layer, token, and shift. The outcome is P("\\n") at the final position. Every patch records
    its displacement norm. The key-value cache of the prompt without its last two tokens is
    computed once per prompt, and all conditions are evaluated by forward passes over the last
    two tokens (`lbm.model.prefix_cache`).
I3  With `--rotation`, rotate the activation in the PC1-PC2 plane by s times the rotation per count
    step of the helix phase fit, and compare with I2.

A prompt is counted as lowered when its mean P("\\n") over the shifts s < 0 lies below its value
without patching, and as raised when its mean over the shifts s > 0 lies above that value.

Writes results/<model>/interventions/{ablation.json, patching.json}.
"""
from __future__ import annotations

import argparse
import copy

import numpy as np

import _common as K
from lbm import config as C


def add_args(p: argparse.ArgumentParser) -> None:
    K.add_common(p)
    p.add_argument("--layer", type=int, default=None, help="default: best layer of the sweep")
    p.add_argument("--ks", type=int, nargs="+", default=[2, 4, 6, 10])
    p.add_argument("--n-null", type=int, default=C.N_NULL)
    p.add_argument("--ablation", choices=["zero", "mean"], default="zero")
    p.add_argument("--eval-docs", type=int, default=6,
                   help="evaluation documents per width for I1 and for the prompts of I2")
    p.add_argument("--batch-size", type=int, default=8, help="ablated copies per forward pass in I1")
    p.add_argument("--n-prompts", type=int, default=200)
    p.add_argument("--shift-max", type=int, default=30)
    p.add_argument("--shift-step", type=int, default=2)
    p.add_argument("--patch-batch", type=int, default=32, help="conditions per forward pass in I2")
    p.add_argument("--rotation", action="store_true")
    p.add_argument("--skip-ablation", action="store_true", help="run I2 and I3 only")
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


def shift_valid(cnt, s: int, valid_count: np.ndarray) -> bool:
    """True if every target count c + s lies in 1 ... len(valid_count) - 1 and has fit tokens."""
    return all(1 <= c + s < len(valid_count) and valid_count[c + s] for c in cnt)


def patch_row(shifts: np.ndarray, ps: np.ndarray, base: float) -> dict:
    """Spearman rho over the valid shifts, and the lowered and raised indicators of one prompt."""
    from scipy.stats import spearmanr

    v = ~np.isnan(ps)
    rho = (float(spearmanr(shifts[v], ps[v]).statistic)
           if v.sum() >= 3 and np.ptp(ps[v]) > 0 else np.nan)
    neg, pos = v & (shifts < 0), v & (shifts > 0)
    return {"spearman": rho, "n_shifts": int(v.sum()),
            "lowered": float(np.mean(ps[neg]) < base) if neg.any() else np.nan,
            "raised": float(np.mean(ps[pos]) > base) if pos.any() else np.nan}


def patch_summary(rows: list[dict], mode: str) -> dict:
    """Mean and median Spearman rho over prompts, the fractions of prompts lowered, raised, and
    both, and the mean displacement."""
    rho = np.array([r[mode]["spearman"] for r in rows], dtype=float)
    low = np.array([r[mode]["lowered"] for r in rows], dtype=float)
    up = np.array([r[mode]["raised"] for r in rows], dtype=float)
    return {"mean_spearman": float(np.nanmean(rho)), "median_spearman": float(np.nanmedian(rho)),
            "n_prompts": int(np.sum(~np.isnan(rho))), "lowered": float(np.nanmean(low)),
            "raised": float(np.nanmean(up)), "lowered_and_raised": float(np.nanmean(low * up)),
            "displacement": float(np.nanmean([r[mode]["displacement"] for r in rows]))}


def main(args) -> None:
    import torch

    from lbm import geometry as G
    from lbm import intervene as I
    from lbm import nulls as N
    from lbm.collect import load_means, pooled_count_means
    from lbm.model import Hooks, load, newline_token_ids, prefix_cache, run_suffix, token_nll

    K.resolve(args)
    res = args.out_dir / "interventions"
    sweep = __import__("json").loads((args.out_dir / "manifold" / "sweep.json").read_text())
    L = args.layer if args.layer is not None else int(np.argmax([s["ridge_r2"] for s in sweep]))
    means, nums = load_means(args.out_dir, args.widths, "fit")
    pooled = pooled_count_means(means, nums)               # [layers, counts, d]
    valid_count = nums.sum(1) > 0                          # [max_count + 1]
    valid_count[0] = False
    model, tok = load(args.model, dtype=args.dtype)
    dev = next(model.parameters()).device
    nl_id, _ = newline_token_ids(tok)
    rng = np.random.default_rng(args.seed)
    splits = K.load_splits(args.data_dir)
    docs = eval_docs(args, splits)
    counts = np.flatnonzero(valid_count)
    M = pooled[L, counts]

    # ------------------------------------------------------------------ I1
    if not args.skip_ablation:
        hooks = Hooks(model, capture_blocks=[L])
        mean = M.mean(0) if args.ablation == "mean" else None
        conds = []                                         # (k, name, basis [d, k])
        for k in args.ks:
            conds.append((k, "count_pcs", G.pca(M, k)["basis"]))
            conds.append((k, "pcs_7_12", N.pc_band_subspace(M, 6, 6 + k)))
            conds += [(k, f"random{r}", N.random_subspace(M.shape[1], k, rng)) for r in range(args.n_null)]
        sums = np.zeros((len(conds), 2))                  # summed NLL at break points, other tokens
        base, n_tok = np.zeros(2), np.zeros(2)
        with torch.no_grad():
            for n_doc, (_, ids, lab) in enumerate(docs):
                x = torch.as_tensor(ids, device=dev)
                lg = model(input_ids=x[None]).logits[0, :-1].float()
                nll0 = torch.logsumexp(lg, -1) - lg.gather(1, x[1:, None])[:, 0]
                del lg
                br = torch.as_tensor(lab["next_kind"][:-1] == 1, device=dev)
                oth = torch.as_tensor(lab["next_kind"][:-1] == 0, device=dev)
                base += [float(nll0[br].sum()), float(nll0[oth].sum())]
                n_tok += [int(br.sum()), int(oth.sum())]
                h = hooks.blocks[L]
                for k in args.ks:
                    idx = [i for i, c in enumerate(conds) if c[0] == k]
                    for a in range(0, len(idx), args.batch_size):
                        chunk = idx[a:a + args.batch_size]
                        Ps = np.stack([conds[i][2] for i in chunk])
                        hb = I.ablate_subspaces(h.expand(len(chunk), -1, -1), Ps, mean)
                        hid = run_suffix(model, hb, L + 1, unembed=False)
                        for b, i in enumerate(chunk):
                            nll = token_nll(model, hid[b], x)
                            sums[i] += [float(nll[br].sum()), float(nll[oth].sum())]
                if n_doc % 10 == 0:
                    print("I1 document", n_doc, "of", len(docs))
        hooks.remove()
        base_mean = base / n_tok
        delta = sums / n_tok - base_mean
        abl = {"layer": L, "ablation": args.ablation, "base": base_mean, "n_docs": len(docs),
               "n_tokens": n_tok, "edited_positions": "1 ... T - 1"}
        for k in args.ks:
            row = {"random": []}
            for i, (kk, name, _) in enumerate(conds):
                if kk == k and name.startswith("random"):
                    row["random"].append(delta[i])
                elif kk == k:
                    row[name] = delta[i]
            r = np.array(row["random"])
            row["random_p95"] = np.percentile(r, 95, axis=0)
            row["random_range"] = np.percentile(r, [2.5, 97.5], axis=0)
            abl[f"k{k}"] = row
            print("I1", k, row["count_pcs"], row["random_p95"])
        K.save_json(abl, res / "ablation.json")

    # ------------------------------------------------------------------ I2 and I3
    layers = [l for l in (L - 1, L, L + 1) if 0 <= l < pooled.shape[0]]
    prompts = []
    for k, ids, lab in docs:
        for t in np.flatnonzero(lab["next_kind"] == 1):
            # positions t - 1 and t are patched, so t >= 2 keeps the first token unedited
            if t >= 2 and lab["count"][t - 1] >= 1 and lab["count"][t] >= 1:
                prompts.append((ids[:t + 1], lab["count"][t - 1:t + 1]))
    pick = rng.choice(len(prompts), size=min(args.n_prompts, len(prompts)), replace=False)
    shifts = np.arange(-args.shift_max, args.shift_max + 1, args.shift_step)
    bases = {l: G.pca(pooled[l, counts], 12)["basis"] for l in layers}
    centres = {l: pooled[l, counts].mean(0) for l in layers}
    helix = G.helix_phase_fit(M, counts) if args.rotation else None
    modes = ["rank6", "full", "control"] + (["rotation"] if args.rotation else [])
    hooks = Hooks(model)
    d = pooled.shape[-1]
    zero = {l: np.zeros((2, d)) for l in layers}
    out = {"layers": layers, "shifts": shifts,
           "control": "projection of mu_r - mu_i on PCs 7 to 12, norm matched to the rank-6 patch",
           "prompts": []}
    for n, pi in enumerate(pick):
        ids, cnt = prompts[pi]
        cnt = [int(c) for c in cnt]
        conds = [("base", -1, zero, 0.0)]                 # (mode, shift index, deltas, angle)
        for si, s in enumerate(shifts):
            if not shift_valid(cnt, int(s), valid_count):
                continue
            r = int(rng.choice(np.setdiff1d(counts, cnt)))
            dr6, dfull, dctl = {}, {}, {}
            for l in layers:
                P6, P712 = bases[l][:, :6], bases[l][:, 6:12]
                raw = np.stack([pooled[l, c + s] - pooled[l, c] for c in cnt])
                dfull[l] = raw
                dr6[l] = raw @ P6 @ P6.T
                ctl = np.stack([pooled[l, r] - pooled[l, c] for c in cnt]) @ P712 @ P712.T
                dctl[l] = I.match_norm(ctl, np.linalg.norm(dr6[l], axis=-1))
            conds += [("rank6", si, dr6, 0.0), ("full", si, dfull, 0.0), ("control", si, dctl, 0.0)]
            if args.rotation:
                conds.append(("rotation", si, zero, float(np.radians(helix["deg_per_step"] * s))))
        B = min(args.patch_batch, len(conds))
        x = torch.as_tensor(ids, device=dev)[None]
        cache = prefix_cache(model, x[:, :-2], B)
        p_out, disp_out = np.full(len(conds), np.nan), np.full(len(conds), np.nan)
        with torch.no_grad():
            for a in range(0, len(conds), B):
                chunk = conds[a:a + B]
                full_chunk = chunk + [conds[0]] * (B - len(chunk))
                rec, fns = [], {}
                for l in layers:
                    Dl = np.stack([c[2][l] for c in full_chunk])          # [B, 2, d]
                    th = np.array([c[3] for c in full_chunk])

                    def f(h, Dl=Dl, th=th, l=l):
                        new = h
                        if np.any(th):
                            new = I.rotate_batched(new, bases[l][:, 0], bases[l][:, 1], centres[l], th)
                        new = I.add_deltas(new, Dl)
                        rec.append((new.float() - h.float()).norm(dim=-1).mean(1).cpu().numpy())
                        return new
                    fns[l] = f
                with hooks.edit_blocks(fns):
                    lg = model(input_ids=x[:, -2:].expand(B, -1), past_key_values=copy.deepcopy(cache),
                               use_cache=True).logits[:, -1].float()
                p = torch.softmax(lg, -1)[:, nl_id].cpu().numpy()
                p_out[a:a + len(chunk)] = p[:len(chunk)]
                disp_out[a:a + len(chunk)] = np.mean(rec, axis=0)[:len(chunk)]
        del cache
        base_p = float(p_out[0])
        row = {"count": cnt[-1], "base": base_p}
        for mode in modes:
            ps, ds = np.full(len(shifts), np.nan), np.full(len(shifts), np.nan)
            for j, c in enumerate(conds):
                if c[0] == mode:
                    ps[c[1]], ds[c[1]] = p_out[j], disp_out[j]
            nz = ~np.isnan(ds) & (shifts != 0)
            row[mode] = {"p": ps, "displacement": float(np.mean(ds[nz])) if nz.any() else np.nan}
            row[mode] |= patch_row(shifts, ps, base_p)
        out["prompts"].append(row)
        if n % 20 == 0:
            print("I2", n, row["rank6"]["spearman"])
    hooks.remove()
    out["summary"] = {m: patch_summary(out["prompts"], m) for m in modes}
    K.save_json(out, res / "patching.json")
    print(out["summary"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    add_args(ap)
    main(ap.parse_args())
