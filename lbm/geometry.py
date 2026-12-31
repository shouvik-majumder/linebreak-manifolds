"""Geometry of the count manifold: PCA, cosine matrices, ringing, Fourier fit, helix phase, angles.

The input of most functions is a matrix of per-count mean vectors M [n_counts, d], row i being
the mean residual vector mu_i of the tokens with count `counts[i]`.

Ringing is the oscillation of the cosine similarity cos(mu_i, mu_j) as a function of the offset
i - j, so that the similarity falls below zero and rises again away from the diagonal (paper
section 2.5). The ringing index of this module is computed on means centred by their grand mean,
because uncentred residual means share a large common component and have cosine similarities
near 1 at every offset. The centring is a choice of this implementation. The text of the paper
does not state whether the means of its Fig. 10 are centred.
"""
from __future__ import annotations

import numpy as np


def pca(X: np.ndarray, k: int | None = None) -> dict:
    """PCA of the rows of X after centring.

    Returns the explained variance ratio of all components, the top-k basis [d, k], the scores
    [n, k], and the mean. Adapted from `pca_2d` in `circular-features/cf/geometry.py`.
    """
    mu = X.mean(0, keepdims=True)
    Xc = X - mu
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = S ** 2 / max(np.sum(S ** 2), 1e-12)
    k = len(S) if k is None else k
    return {"explained": var, "basis": Vt[:k].T, "scores": Xc @ Vt[:k].T, "mean": mu[0],
            "singular_values": S}


def cosine_matrix(A: np.ndarray, B: np.ndarray | None = None, centre: bool = True) -> np.ndarray:
    """Cosine similarity between the rows of A and the rows of B (B = A if omitted).

    With `centre`, each matrix is centred by its own row mean first.
    """
    B = A if B is None else B
    if centre:
        A = A - A.mean(0, keepdims=True)
        B = B - B.mean(0, keepdims=True)
    An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return An @ Bn.T


def offset_profile(C: np.ndarray, max_offset: int | None = None) -> np.ndarray:
    """Mean of a square similarity matrix along each diagonal offset d = 0 ... max_offset.

    `max_offset` defaults to n - 1.
    """
    n = len(C)
    m = n - 1 if max_offset is None else min(max_offset, n - 1)
    return np.array([np.mean(np.diagonal(C, offset=d)) for d in range(m + 1)])


def ringing_max_offset(n: int, min_pairs: int | None = None) -> int:
    """Largest offset d whose diagonal of an n x n matrix holds at least `min_pairs` pairs.

    The diagonal at offset d holds n - d pairs. `min_pairs` defaults to max(10, ceil(n / 5)), so
    that every value of the offset profile is a mean over at least a fifth of the counts. At
    n = 150 this gives offsets 0 ... 120.
    """
    if min_pairs is None:
        min_pairs = max(10, int(np.ceil(n / 5)))
    return max(n - min_pairs, 1)


def ringing_index(C: np.ndarray, min_rise: float = 0.1, min_pairs: int | None = None) -> dict:
    """Ringing statistics of a similarity matrix (ringing criterion of C1).

    The offset profile p(d) is the mean of C along diagonal d, for the offsets that hold at least
    `min_pairs` pairs (`ringing_max_offset`). The index reports the minimum of p, the offset at
    which it occurs, and the largest rise of p after that minimum. The matrix rings when the
    minimum is negative and the rise is at least `min_rise`. Matrices of the same size have the
    same offset range, so that the statistic of the data and of a null are computed on the same
    offsets.
    """
    p = offset_profile(C, ringing_max_offset(len(C), min_pairs))
    d_min = int(np.argmin(p))
    rise = float(np.max(p[d_min:]) - p[d_min]) if d_min < len(p) - 1 else 0.0
    return {"profile": p, "min": float(p[d_min]), "argmin": d_min, "rise": rise,
            "rings": bool(p[d_min] < 0 and rise >= min_rise)}


def cosine_basis(values: np.ndarray, n_modes: int) -> np.ndarray:
    """Cosine basis on an interval, without wraparound: cos(pi m (v - v0) / (v1 - v0)), m = 1 ... n_modes.

    Count is an interval variable, so the periodic basis of `circular-features/cf/periodic.py`
    (`design_matrix`) is replaced by the basis of the discrete cosine transform.
    """
    v = np.asarray(values, dtype=np.float64)
    t = (v - v.min()) / max(v.max() - v.min(), 1e-12)
    return np.stack([np.cos(np.pi * m * t) for m in range(1, n_modes + 1)], axis=1)


def fourier_vs_pca(M: np.ndarray, values: np.ndarray, n_max: int = 10) -> dict:
    """Variance of the means explained by the first n cosine modes and by the first n PCs.

    The paper reports that Fourier components explain at most 10% less variance than the same
    number of PCA components (App. G).
    """
    Mc = M - M.mean(0, keepdims=True)
    tot = np.sum(Mc ** 2)
    S = np.linalg.svd(Mc, compute_uv=False)
    pc = np.cumsum(S ** 2)[:n_max] / tot
    four = []
    for n in range(1, n_max + 1):
        Bm = cosine_basis(values, n)
        Bm = Bm - Bm.mean(0, keepdims=True)    # the means are centred, so the basis is centred too
        W, *_ = np.linalg.lstsq(Bm, Mc, rcond=None)
        four.append(float(np.sum((Bm @ W) ** 2) / tot))
    return {"pca": pc, "fourier": np.array(four), "gap": pc - np.array(four)}


def helix_phase_fit(M: np.ndarray, values: np.ndarray) -> dict:
    """Phase fit of the curve in the PC1-PC2 plane, after the description in the replication report.

    The angle of each mean around the origin of the PC1-PC2 plane is unwrapped and regressed on
    count. Returns the rotation per count step in degrees, the period 360 / |slope| in counts, and
    the R^2 of the linear fit. The fit is written from the report of the replication. It was not
    located in the released code of the replication, so the correspondence with the numbers of
    the report is unverified.
    """
    sc = pca(M, 2)["scores"]
    ang = np.unwrap(np.arctan2(sc[:, 1], sc[:, 0]))
    v = np.asarray(values, dtype=np.float64)
    A = np.c_[v, np.ones_like(v)]
    coef, *_ = np.linalg.lstsq(A, ang, rcond=None)
    pred = A @ coef
    r2 = 1 - np.sum((ang - pred) ** 2) / max(np.sum((ang - ang.mean()) ** 2), 1e-12)
    slope = float(np.degrees(coef[0]))
    return {"deg_per_step": slope, "period": 360.0 / abs(slope) if slope else np.inf,
            "r2": float(r2)}


def subspace_angles(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Principal angles in degrees between the column spans of U and V.

    Copied from `subspace_angles` in `circular-features/cf/periodic.py`.
    """
    Qu, _ = np.linalg.qr(U)
    Qv, _ = np.linalg.qr(V)
    s = np.linalg.svd(Qu.T @ Qv, compute_uv=False)
    return np.degrees(np.arccos(np.clip(s, -1, 1)))


def two_way_decomposition(X: np.ndarray, a_idx: np.ndarray, b_idx: np.ndarray) -> dict:
    """Fractions of variance of a two-factor item set in main effects and interaction.

    Used for count x width means. Copied from `two_way_decomposition` in
    `circular-features/cf/periodic.py`, without the residual matrix in the output.
    """
    Xc = X - X.mean(0, keepdims=True)
    A = np.zeros((len(X), a_idx.max() + 1)); A[np.arange(len(X)), a_idx] = 1
    B = np.zeros((len(X), b_idx.max() + 1)); B[np.arange(len(X)), b_idx] = 1
    fa = A @ np.linalg.lstsq(A, Xc, rcond=None)[0]
    fb = B @ np.linalg.lstsq(B, Xc, rcond=None)[0]
    D = np.concatenate([A, B], axis=1)
    additive = D @ np.linalg.lstsq(D, Xc, rcond=None)[0]
    total = (Xc ** 2).sum()
    return {"factor_a": float((fa ** 2).sum() / total), "factor_b": float((fb ** 2).sum() / total),
            "interaction": float(((Xc - additive) ** 2).sum() / total)}


def fit_circle(xy: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares circle through 2D points (algebraic fit). Returns (centre, radius).

    Copied from `fit_circle` in `circular-features/cf/geometry.py`.
    """
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    centre = sol[:2]
    return centre, float(np.sqrt(sol[2] + centre @ centre))
