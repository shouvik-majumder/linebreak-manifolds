"""The first-token mask, the ringing index against its nulls, the twist criterion of C3, the norm
matching of the I2 control, the shift range of I2, and the batched intervention forms."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from lbm import collect as Co
from lbm import geometry as G
from lbm import heads as H
from lbm import intervene as I
from lbm import nulls as N

D_MODEL = 64
COUNTS = np.arange(1, 151)


def helix(turns, seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((D_MODEL, 6)))
    t = 2 * np.pi * turns * (COUNTS - 1) / 150
    coords = np.stack([3 * np.cos(t), 3 * np.sin(t), 1.5 * np.cos(2 * t), 1.5 * np.sin(2 * t),
                       0.7 * np.cos(3 * t), 0.7 * np.sin(3 * t)], axis=1)
    return coords @ Q.T + noise * rng.standard_normal((len(COUNTS), D_MODEL))


# --------------------------------------------------------------------------- first token

def test_count_mask_excludes_first_token_and_specials():
    counts = np.array([3, 7, 0, 2, -1, 5])
    assert Co.count_mask(counts).tolist() == [False, True, True, True, False, True]
    assert counts[0] == 3                               # the input is not modified
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = Co.sample_positions(counts, 2, rng)
        assert 0 not in p and 2 not in p and 4 not in p
    assert Co.sample_positions(counts, 10, rng).tolist() == [1, 3, 5]


# --------------------------------------------------------------------------- ringing

def test_ringing_offsets_hold_enough_pairs():
    assert G.ringing_max_offset(150) == 120
    assert G.ringing_max_offset(131) == 131 - 27
    assert G.ringing_max_offset(30) == 20               # at least 10 pairs
    r = G.ringing_index(G.cosine_matrix(helix(2.0)))
    assert len(r["profile"]) == 121


def test_gaussian_null_is_beatable_by_a_ringing_curve():
    M = helix(1.5, noise=0.2)
    ring = G.ringing_index(G.cosine_matrix(M))
    for kind in ("gaussian", "monotone"):
        nl = N.shape_null(M, kind, n_draws=100, seed=1)
        cmp = N.ringing_vs_null(ring, nl)
        assert cmp["rise_above"] and cmp["p_rise"] < 0.05


def test_monotone_curve_does_not_beat_the_nulls():
    rng = np.random.default_rng(0)
    M = N.smooth_monotone(helix(1.0), rng) + 0.01 * rng.standard_normal((150, D_MODEL))
    ring = G.ringing_index(G.cosine_matrix(M))
    nl = N.shape_null(M, "gaussian", n_draws=100, seed=1)
    assert not N.ringing_vs_null(ring, nl)["rise_above"]


def test_gaussian_null_rise_range_is_below_one():
    """With at least 30 pairs per offset, the null profile is a mean over many pairs, so that its
    rise stays well below the rise of a ringing curve."""
    M = helix(1.5, noise=0.2)
    nl = N.shape_null(M, "gaussian", n_draws=100, seed=2)
    assert nl["ranges"]["ring_rise"][1] < 1.0


# --------------------------------------------------------------------------- twist

def diag_matrix(counts, widths, shift):
    """Cosine matrix whose row argmax lies at the width nearest to count + shift."""
    return -np.abs((counts[:, None] + shift) - widths[None, :]) / 200.0


def test_twist_constant_argmax_fails():
    counts, widths = np.arange(1, 151), np.arange(20, 151, 10)
    C = np.zeros((150, len(widths)))
    C[:, widths.tolist().index(150)] = 0.9               # argmax at k = 150 for every count
    t = H.twist(C, counts, widths, resid_max=0.2)
    assert t["n_rows"] == 130                            # rows 20 <= i < 150
    assert t["frac_positive"] == 1.0                     # the row criterion alone passes
    assert not H.passes_twist(t)                         # the argmax does not follow the count


def test_twist_following_argmax_passes():
    counts, widths = np.arange(1, 151), np.arange(20, 151, 10)
    t = H.twist(diag_matrix(counts, widths, 8) + 0.7, counts, widths, resid_max=0.405)
    assert t["spearman"] > 0.95 and t["frac_positive"] > 0.7
    assert t["median_offset"] > 0
    assert t["gap_fraction"] >= 1 / 3 and t["ratio"] < 2   # fails 2x, passes the gap criterion
    assert H.passes_twist(t, criterion="gap") and not H.passes_twist(t)
    # an argmax that trails the count fails the row criterion
    t2 = H.twist(diag_matrix(counts, widths, -8) + 0.7, counts, widths, resid_max=0.2)
    assert t2["spearman"] > 0.95 and not H.passes_twist(t2)


def test_gap_fraction_equals_ratio_two_at_quarter():
    counts, widths = np.arange(1, 151), np.arange(20, 151, 10)
    C = diag_matrix(counts, widths, 5) + 0.5            # maximum 0.5
    t = H.twist(C, counts, widths, resid_max=0.25)
    assert t["ratio"] == pytest.approx(2.0) and t["gap_fraction"] == pytest.approx(1 / 3)


# --------------------------------------------------------------------------- I2

def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    import sys
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_shift_range_and_patch_row():
    mod = load_script("04_interventions")
    valid = np.ones(151, dtype=bool); valid[0] = False; valid[100:] = False
    assert mod.shift_valid([10, 14], -9, valid)
    assert not mod.shift_valid([10, 14], -10, valid)     # 10 - 10 = 0 is outside the range
    assert not mod.shift_valid([90, 98], 2, valid)       # 100 has no fit tokens
    shifts = np.arange(-4, 5, 2)
    ps = np.array([np.nan, 0.2, 0.5, 0.6, 0.9])
    r = mod.patch_row(shifts, ps, 0.5)
    assert r["n_shifts"] == 4 and r["spearman"] == pytest.approx(1.0)
    assert r["lowered"] == 1.0 and r["raised"] == 1.0


def test_match_norm():
    rng = np.random.default_rng(0)
    delta = rng.standard_normal((3, 2, 16))
    ref = rng.uniform(0.5, 60, (3, 2))
    out = I.match_norm(delta, ref)
    assert np.allclose(np.linalg.norm(out, axis=-1), ref)
    assert np.allclose(out / np.linalg.norm(out, axis=-1, keepdims=True),
                       delta / np.linalg.norm(delta, axis=-1, keepdims=True))
    z = I.match_norm(np.zeros((2, 16)), np.array([1.0, 2.0]))
    assert np.all(z == 0)


# --------------------------------------------------------------------------- batched forms

def basis(k, d=16, seed=0):
    Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, k)))
    return Q


def test_ablate_subspaces_matches_unbatched():
    h = torch.randn(1, 7, 16, dtype=torch.float64)
    Ps = np.stack([basis(3, seed=s) for s in range(4)])
    m = np.random.default_rng(0).standard_normal(16)
    for mean in (None, m):
        out = I.ablate_subspaces(h.expand(4, -1, -1), Ps, mean)
        for b in range(4):
            ref = I.ablate_subspace(h[0], Ps[b], mean)
            assert torch.allclose(out[b, 1:], ref[1:], atol=1e-6)
            assert torch.equal(out[b, 0], h[0, 0])      # the first token is not edited


def test_ablate_head_sets_matches_unbatched():
    nh, hd = 4, 3
    z = torch.randn(1, 5, nh * hd)
    mean = np.random.default_rng(0).standard_normal(nh * hd)
    sets = [[0], [1, 3], []]
    masks = np.zeros((3, nh), dtype=bool)
    for i, s in enumerate(sets):
        masks[i, s] = True
    out = I.ablate_head_sets(z.expand(3, -1, -1), masks, hd, mean)
    for b, s in enumerate(sets):
        ref = I.ablate_heads(z[0], s, hd, mean)
        assert torch.allclose(out[b, 1:], ref[1:])
        assert torch.equal(out[b, 0], z[0, 0])


def test_rotate_batched_matches_rotation_matrix():
    Q = basis(2)
    c = np.random.default_rng(1).standard_normal(16)
    h = torch.randn(1, 2, 16, dtype=torch.float64)
    thetas = np.array([0.0, 0.3, -1.2])
    out = I.rotate_batched(h.expand(3, -1, -1), Q[:, 0], Q[:, 1], c, thetas)
    for b, th in enumerate(thetas):
        ref = I.rotate_in_plane(h[0], I.rotation_matrix(Q[:, 0], Q[:, 1], th), c)
        assert torch.allclose(out[b], ref, atol=1e-6)
