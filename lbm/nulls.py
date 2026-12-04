"""Null distributions for shape statistics and causal effects.

    matched_gaussian    points drawn from a Gaussian with the covariance of the means, adapted
                        from `matched_gaussian_null` in `circular-features/cf/geometry.py`
    smooth_monotone     a smooth curve whose coordinates are monotone in count, so that it has
                        curvature and no oscillation (specification, Nulls and error bars)
    random_subspace     random orthonormal k-dimensional subspaces of the activation space
    pc_band_subspace    principal components i ... j of the same means, the `pc_plane` control
                        of `circular-features/cf/intervene.py` extended to k dimensions
    random_heads        random draws of heads from one layer
"""
from __future__ import annotations

import numpy as np

from .geometry import cosine_matrix, pca, ringing_index


def matched_gaussian(M: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One draw of len(M) points from a Gaussian with the mean and covariance of the rows of M."""
    mu = M.mean(0, keepdims=True)
    _, S, Vt = np.linalg.svd(M - mu, full_matrices=False)
    scale = S / np.sqrt(len(M))
    return mu + (rng.standard_normal((len(M), len(S))) * scale) @ Vt


def smooth_monotone(M: np.ndarray, rng: np.random.Generator, n_dims: int = 6,
                    smooth: float = 5.0) -> np.ndarray:
    """One smooth curve with monotone coordinates, embedded in the top PCs of M.

    Each of `n_dims` coordinates is a cumulative sum of positive random increments, smoothed with
    a Gaussian kernel of width `smooth` counts, centred, and rescaled so that its variance equals
    the variance of the corresponding PC of M. The coordinates are placed along the top PC
    directions of M. Because monotone coordinates are correlated, the PC spectrum of the curve
    matches the spectrum of M only approximately [construction of this implementation, the
    specification leaves it open].
    """
    n = len(M)
    p = pca(M, n_dims)
    var = p["singular_values"][:n_dims] ** 2 / n
    x = np.arange(n)
    kern = np.exp(-0.5 * ((x[:, None] - x[None, :]) / smooth) ** 2)
    kern /= kern.sum(1, keepdims=True)
    coords = []
    for j in range(n_dims):
        c = kern @ np.cumsum(rng.exponential(size=n))
        c = c - c.mean()
        coords.append(c * np.sqrt(var[j] / max(c.var(), 1e-12)))
    return p["mean"] + np.stack(coords, axis=1) @ p["basis"].T


def shape_null(M: np.ndarray, kind: str, n_draws: int = 200, n_pcs: int = 6, seed: int = 0) -> dict:
    """Distribution of the top-n PC variance and of the ringing statistics under a null.

    Returns arrays of the statistic over draws and their 2.5 and 97.5 percentiles.
    """
    rng = np.random.default_rng(seed)
    gen = {"gaussian": matched_gaussian, "monotone": smooth_monotone}[kind]
    pcv, mins, rises = [], [], []
    for _ in range(n_draws):
        G = gen(M, rng)
        pcv.append(float(pca(G)["explained"][:n_pcs].sum()))
        r = ringing_index(cosine_matrix(G))
        mins.append(r["min"]); rises.append(r["rise"])
    out = {"pc_variance": np.array(pcv), "ring_min": np.array(mins), "ring_rise": np.array(rises)}
    out["ranges"] = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
                     for k, v in out.items()}
    return out


def random_subspace(d: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """An orthonormal basis [d, k] of a random k-dimensional subspace."""
    Q, _ = np.linalg.qr(rng.standard_normal((d, k)))
    return Q


def pc_band_subspace(M: np.ndarray, i: int, j: int) -> np.ndarray:
    """Orthonormal basis [d, j - i] of PCs i ... j - 1 (zero-based) of the rows of M.

    PCs 7 to 12 of the count means (i = 6, j = 12) carry real variance of the same activations,
    so ablating or patching there displaces activations by a comparable amount without touching
    the top-6 count subspace.
    """
    return pca(M)["basis"][:, i:j]


def random_heads(n_heads: int, k: int, n_draws: int, exclude: list[int] | None = None,
                 seed: int = 0) -> list[list[int]]:
    """`n_draws` sets of k distinct heads of one layer, drawn from heads not in `exclude`."""
    rng = np.random.default_rng(seed)
    pool = [h for h in range(n_heads) if h not in set(exclude or [])]
    return [sorted(rng.choice(pool, size=k, replace=False).tolist()) for _ in range(n_draws)]
