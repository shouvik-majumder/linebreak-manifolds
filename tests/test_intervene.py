"""Intervention arithmetic on random tensors, hooks on a toy module, and the rotary QK algebra."""
import numpy as np
import torch

from lbm import heads as H
from lbm import intervene as I
from lbm.model import Hooks

D = 32
rng = np.random.default_rng(0)


def basis(k, d=D, seed=0):
    Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, k)))
    return Q


def test_zero_ablation_removes_component():
    P = basis(6)
    h = torch.randn(4, 10, D, dtype=torch.float64)
    out = I.ablate_subspace(h, P)
    assert torch.allclose(out @ torch.as_tensor(P), torch.zeros(4, 10, 6, dtype=torch.float64), atol=1e-12)
    # the orthogonal complement is unchanged
    Pc = torch.eye(D, dtype=torch.float64) - torch.as_tensor(P @ P.T)
    assert torch.allclose(out @ Pc, h @ Pc, atol=1e-12)


def test_mean_ablation_sets_component_to_mean():
    P = basis(4)
    m = rng.standard_normal(D)
    h = torch.randn(3, D, dtype=torch.float64)
    out = I.ablate_subspace(h, P, mean=m)
    target = torch.as_tensor(m @ P).expand(3, 4)
    assert torch.allclose(out @ torch.as_tensor(P), target, atol=1e-12)


def test_mean_patch_identity_and_subspace():
    P = basis(6)
    mu = rng.standard_normal((5, D))
    h = torch.randn(7, D, dtype=torch.float64)
    assert torch.equal(I.mean_patch(h, mu[2], mu[2]), h)            # c = i leaves h unchanged
    full = I.mean_patch(h, mu[1], mu[3])
    assert torch.allclose(full - h, torch.as_tensor(mu[3] - mu[1]).expand(7, D))
    sub = I.mean_patch(h, mu[1], mu[3], P)
    Pc = torch.eye(D, dtype=torch.float64) - torch.as_tensor(P @ P.T)
    assert torch.allclose((sub - h) @ Pc, torch.zeros(7, D, dtype=torch.float64), atol=1e-12)
    assert torch.allclose((sub - h) @ torch.as_tensor(P), torch.as_tensor((mu[3] - mu[1]) @ P).expand(7, 6))


def test_rotation_in_plane():
    Q = basis(2)
    u, v = Q[:, 0], Q[:, 1]
    R = I.rotation_matrix(u, v, np.pi / 3)
    assert np.allclose(R @ R.T, np.eye(D), atol=1e-12)
    w = basis(3, seed=5)[:, 2]
    w = w - Q @ (Q.T @ w)
    assert np.allclose(R @ w, w, atol=1e-12)                        # identity outside the plane
    assert np.isclose((R @ u) @ u, np.cos(np.pi / 3)) and np.isclose((R @ u) @ v, np.sin(np.pi / 3))
    c = rng.standard_normal(D)
    h = torch.as_tensor(c + u)[None]
    out = I.rotate_in_plane(h, R, c)
    assert torch.allclose(out[0], torch.as_tensor(c + R @ u))


def test_ablate_heads_only_touches_selected_slices():
    hd, nh = 4, 5
    z = torch.randn(2, 3, nh * hd)
    m = torch.randn(nh * hd)
    out = I.ablate_heads(z, [1, 3], hd, m)
    for h in range(nh):
        sl = slice(h * hd, (h + 1) * hd)
        if h in (1, 3):
            assert torch.equal(out[..., sl], m[sl].expand(2, 3, hd))
        else:
            assert torch.equal(out[..., sl], z[..., sl])


def test_position_edit_and_displacement():
    h = torch.randn(1, 6, D)
    rec = []
    e = I.position_edit(lambda x: x + 1.0, positions=[4, 5], record=rec)
    out = e(h)
    assert torch.equal(out[:, :4], h[:, :4])
    assert torch.allclose(out[:, 4:], h[:, 4:] + 1.0)
    assert np.isclose(rec[0], np.sqrt(D), atol=1e-5)


def test_delta_nll_split():
    base = np.zeros(6)
    edit = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    r = I.delta_nll(base, edit, np.array([1, 1, 0, 0, 0, 0], dtype=bool))
    assert r == {"break": 1.0, "other": 0.0}


# --------------------------------------------------------------------------- hooks on a toy module

class _Attn(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.o_proj = torch.nn.Linear(d, d)

    def forward(self, x):
        return self.o_proj(torch.tanh(x))


class _Block(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.self_attn = _Attn(d)

    def forward(self, x):
        return (x + self.self_attn(x),)


class _Toy(torch.nn.Module):
    """Same attribute layout as a Hugging Face decoder: model.layers[i].self_attn.o_proj."""

    def __init__(self, d=8, n=3):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([_Block(d) for _ in range(n)])

    def forward(self, x):
        for blk in self.model.layers:
            x = blk(x)[0]
        return x


def test_hooks_capture_and_edit():
    torch.manual_seed(0)
    toy = _Toy()
    x = torch.randn(2, 5, 8)
    ref = toy(x)
    hk = Hooks(toy, capture_blocks=[0, 2], capture_heads=[1])
    assert torch.equal(toy(x), ref)                                  # capture alone changes nothing
    assert torch.equal(hk.blocks[2], ref)
    assert hk.heads[1].shape == (2, 5, 8)
    with hk.edit_blocks({0: lambda h: h}), hk.edit_heads({1: lambda z: z}):
        assert torch.allclose(toy(x), ref)                           # identity edits
    with hk.edit_heads({1: lambda z: torch.zeros_like(z)}):
        assert not torch.allclose(toy(x), ref)
    assert torch.equal(toy(x), ref)                                  # edits removed on exit
    hk.remove()
    assert not toy.model.layers[0]._forward_hooks


# --------------------------------------------------------------------------- rotary QK algebra

def test_rope_relative_position():
    hd, theta = 16, 1e4
    q, k = rng.standard_normal(hd), rng.standard_normal(hd)
    m, n = 37, 12
    lhs = H.apply_rope(q, m, theta) @ H.apply_rope(k, n, theta)
    rhs = q @ H.apply_rope(k, n - m, theta)
    assert np.isclose(lhs, rhs)


def test_rope_matches_hf_layout():
    # Hugging Face: x * cos + rotate_half(x) * sin with rotate_half(x) = cat(-x2, x1)
    hd, theta, pos = 8, 1e4, 5
    x = torch.randn(hd, dtype=torch.float64)
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
    emb = torch.cat([pos * inv, pos * inv])
    ref = x * emb.cos() + torch.cat([-x[hd // 2:], x[:hd // 2]]) * emb.sin()
    assert np.allclose(H.apply_rope(x.numpy(), pos, theta), ref.numpy())


def test_qk_cosine_shapes_and_gqa():
    d, nh, nkv, hd = 16, 4, 2, 4
    W_q = rng.standard_normal((nh * hd, d))
    W_k = rng.standard_normal((nkv * hd, d))
    g = np.ones(d)
    C = rng.standard_normal((10, d))
    Wd = rng.standard_normal((3, d))
    M = H.qk_cosine(C, Wd, W_q, W_k, g, head=3, n_heads=nh, n_kv_heads=nkv, head_dim=hd)
    assert M.shape == (10, 3) and np.all(np.abs(M) <= 1 + 1e-12)
    # head 3 uses key head 1
    q = (C @ W_q[12:16].T); k = (Wd @ W_k[4:8].T)
    ref = (q / np.linalg.norm(q, axis=1, keepdims=True)) @ (k / np.linalg.norm(k, axis=1, keepdims=True)).T
    assert np.allclose(M, ref)
    t = H.twist(M, np.arange(10), np.array([5, 10, 15]))
    assert 0 <= t["frac_positive"] <= 1


def test_attention_to_newline():
    T = 6
    is_nl = np.array([0, 0, 1, 0, 0, 0], dtype=bool)
    attn = np.zeros((2, T, T))
    attn[:, 3:, 2] = 0.5
    r = H.attention_to_newline(attn, is_nl, remaining=np.array([9, 8, 10, 3, 2, 1]))
    assert set(r) == {1, 2, 3} and np.allclose(r[1], 0.5)
