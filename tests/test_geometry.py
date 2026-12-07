"""Probe, PCA, ringing, phase-fit, and null utilities on synthetic helix data."""
import numpy as np
import pytest

from lbm import geometry as G
from lbm import nulls as N
from lbm import probes as P

D_MODEL = 64
COUNTS = np.arange(1, 151)


def helix(turns: float, seed: int = 0, noise: float = 0.0):
    """A helix in 6 orthonormal directions of a 64-dimensional space, one point per count.

    Three circular planes at frequencies 1, 2, and 3 times `turns` per 150 counts, so that the
    curve is a smooth closed-form curve with a known rotation per step in the first plane.
    """
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((D_MODEL, 6)))
    t = 2 * np.pi * turns * (COUNTS - 1) / 150
    coords = np.stack([3 * np.cos(t), 3 * np.sin(t), 1.5 * np.cos(2 * t), 1.5 * np.sin(2 * t),
                       0.7 * np.cos(3 * t), 0.7 * np.sin(3 * t)], axis=1)
    return coords @ Q.T + noise * rng.standard_normal((len(COUNTS), D_MODEL)), Q


def tokens(M, n_per=20, noise=0.3, seed=0):
    """Token-level samples around the per-count means, with a document id per token."""
    rng = np.random.default_rng(seed)
    y = np.repeat(COUNTS, n_per)
    X = M[y - 1] + noise * rng.standard_normal((len(y), M.shape[1]))
    docs = rng.integers(0, 100, len(y))
    return X, y, docs


def test_pca_spectrum_of_helix():
    M, Q = helix(0.5)
    p = G.pca(M, 6)
    assert p["explained"][:6].sum() > 0.999
    assert np.allclose(G.subspace_angles(p["basis"], Q), 0, atol=1e-4)


def test_subspace_angles():
    Q, _ = np.linalg.qr(np.random.default_rng(1).standard_normal((20, 4)))
    assert np.allclose(G.subspace_angles(Q[:, :2], Q[:, :2]), 0, atol=1e-5)
    assert np.allclose(G.subspace_angles(Q[:, :2], Q[:, 2:]), 90, atol=1e-5)


def test_ridge_cv_and_ols():
    # a half-turn helix is injective in count, so a linear readout of count exists
    M, _ = helix(0.5)
    M = np.c_[M, np.linspace(-3, 3, len(COUNTS))[:, None] * np.ones((1, 4))]
    X, y, docs = tokens(M)
    r = P.ridge_cv(X, y, docs, [0.1, 1.0, 10.0], n_folds=5)
    assert r["r2"] > 0.9
    assert P.ols_in_sample(X, y)["r2"] >= r["r2"] - 1e-6


def test_group_folds_keep_groups():
    g = np.repeat(np.arange(30), 5)
    f = P.group_folds(g, 5)
    for u in range(30):
        assert len(set(f[g == u])) == 1


def test_onevsrest_probe():
    M, _ = helix(1.0, seed=2)
    X, y, docs = tokens(M, n_per=10, noise=0.1)
    pr = P.onevsrest(X, y, COUNTS, steps=300)
    assert pr["weights"].shape == (150, D_MODEL)
    assert P.probe_rmse(pr["predict"], X, y) < 10


def test_ringing_present_on_multi_turn_helix():
    # 1.5 turns: the first trough of the offset profile lies at offset 50 and the second at 150,
    # outside the offsets 0 ... 120 of the index, so that the global minimum is the first trough
    M, _ = helix(1.5)
    r = G.ringing_index(G.cosine_matrix(M))
    assert r["min"] < 0 and r["rise"] > 0.5 and r["rings"]


def test_no_ringing_on_a_line():
    v = np.random.default_rng(0).standard_normal(D_MODEL)
    M = COUNTS[:, None] * v[None, :]
    r = G.ringing_index(G.cosine_matrix(M))
    assert not r["rings"]
    assert np.all(np.diff(r["profile"]) <= 1e-9)    # monotone decrease to -1


def test_helix_phase_fit_recovers_rotation():
    # one full turn, so that the centre of the PC1-PC2 plane is the centre of the circle
    M, _ = helix(1.0)
    h = G.helix_phase_fit(M, COUNTS)
    assert abs(abs(h["deg_per_step"]) - 360 / 150) < 0.01
    assert h["r2"] > 0.999
    assert abs(h["period"] - 150) < 1


def test_fourier_vs_pca_on_cosine_curve():
    # coordinates that are exactly the first three interval cosine modes
    B = G.cosine_basis(COUNTS, 3)
    Q, _ = np.linalg.qr(np.random.default_rng(3).standard_normal((D_MODEL, 3)))
    f = G.fourier_vs_pca(B @ Q.T, COUNTS, n_max=3)
    assert f["fourier"][-1] == pytest.approx(1.0, abs=1e-6)
    assert np.all(f["gap"] >= -1e-9)               # PCA is optimal for every n


def test_two_way_decomposition_additive():
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((5, 8)), rng.standard_normal((4, 8))
    ai, bi = np.repeat(np.arange(5), 4), np.tile(np.arange(4), 5)
    r = G.two_way_decomposition(a[ai] + b[bi], ai, bi)
    assert r["interaction"] < 1e-10


def test_nulls_shapes_and_spectrum():
    M, _ = helix(1.0)
    rng = np.random.default_rng(0)
    g = N.matched_gaussian(M, rng)
    assert g.shape == M.shape
    s = N.smooth_monotone(M, rng)
    assert s.shape == M.shape
    # monotone coordinates in the top-PC frame of M
    coords = (s - s.mean(0)) @ G.pca(M, 6)["basis"]
    assert np.all(np.diff(coords, axis=0) >= -1e-8)
    out = N.shape_null(M, "gaussian", n_draws=10)
    assert len(out["pc_variance"]) == 10 and "ring_min" in out["ranges"]


def test_random_subspace_and_pc_band():
    rng = np.random.default_rng(0)
    R = N.random_subspace(D_MODEL, 6, rng)
    assert np.allclose(R.T @ R, np.eye(6), atol=1e-10)
    M = np.random.default_rng(1).standard_normal((150, D_MODEL))
    B = N.pc_band_subspace(M, 6, 12)
    top = G.pca(M, 6)["basis"]
    assert np.allclose(B.T @ top, 0, atol=1e-8)
    hs = N.random_heads(12, 3, 5, exclude=[0, 1])
    assert all(len(set(h)) == 3 and not {0, 1} & set(h) for h in hs)
