"""Interventions on the count subspace and on attention heads, with displacement records.

All functions act on a tensor h [..., d] of block outputs (or [..., n_heads * head_dim] of head
outputs) and return a tensor of the same shape. P is an orthonormal basis [d, k] of a subspace.

    ablate_subspace     zero-ablation h - (h P) P^T, or mean-ablation h - ((h - m) P) P^T, which
                        sets the component in span(P) to that of the dataset mean m (I1)
    mean_patch          h - mu_orig + mu_c in the full space, or h + ((mu_c - mu_orig) P) P^T within
                        span(P) (paper section 2.3, specification I2)
    rotate_in_plane     rotation by an angle inside the plane of two orthonormal vectors around a
                        centre, identity elsewhere (I3)
    ablate_heads        replacement of the outputs of selected heads by their means (I4)
    displacement        mean L2 norm of the change, so that conditions can be matched by size

`position_edit` restricts any of these to selected token positions and returns a function for
`model.Hooks.edit_blocks` or `model.Hooks.edit_heads`. The rotation follows `rotation_matrix`
and `RotationHook` in `circular-features/cf/intervene.py`, rewritten for Hugging Face hooks.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import torch


def _t(x, like: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(x, device=like.device, dtype=like.dtype)


def ablate_subspace(h: torch.Tensor, P, mean=None) -> torch.Tensor:
    """Remove the component of h in span(P), or replace it by the component of `mean`."""
    P = _t(P, h)
    ref = h if mean is None else h - _t(mean, h)
    return h - (ref @ P) @ P.T


def mean_patch(h: torch.Tensor, mu_orig, mu_c, P=None) -> torch.Tensor:
    """Move h from the mean of its own count to the mean of count c, in full or within span(P)."""
    delta = _t(mu_c, h) - _t(mu_orig, h)
    if P is not None:
        P = _t(P, h)
        delta = (delta @ P) @ P.T
    return h + delta


def rotation_matrix(u: np.ndarray, v: np.ndarray, theta: float) -> np.ndarray:
    """Full-space matrix that rotates by theta inside span(u, v) and is the identity elsewhere.

    R = I + (cos theta - 1)(u u^T + v v^T) + sin theta (v u^T - u v^T). Copied from
    `rotation_matrix` in `circular-features/cf/intervene.py`.
    """
    d = len(u)
    uu, vv = np.outer(u, u), np.outer(v, v)
    return (np.eye(d) + (np.cos(theta) - 1.0) * (uu + vv)
            + np.sin(theta) * (np.outer(v, u) - np.outer(u, v)))


def rotate_in_plane(h: torch.Tensor, R, centre) -> torch.Tensor:
    """Apply (h - centre) R^T + centre."""
    c = _t(centre, h)
    return (h - c) @ _t(R, h).T + c


def ablate_heads(z: torch.Tensor, heads: Sequence[int], head_dim: int, head_mean) -> torch.Tensor:
    """Replace the outputs of `heads` in z [..., n_heads * head_dim] by the same slices of `head_mean`.

    `head_mean` [n_heads * head_dim] is the mean of z over the fit set at the same line width.
    """
    out = z.clone()
    m = _t(head_mean, z)
    for hd in heads:
        sl = slice(hd * head_dim, (hd + 1) * head_dim)
        out[..., sl] = m[sl]
    return out


def displacement(before: torch.Tensor, after: torch.Tensor) -> float:
    """Mean L2 norm of after - before over all leading dimensions."""
    return float((after - before).float().norm(dim=-1).mean())


def position_edit(fn: Callable[[torch.Tensor], torch.Tensor],
                  positions: Sequence[int] | None = None,
                  record: list | None = None) -> Callable[[torch.Tensor], torch.Tensor]:
    """Wrap an edit so that it applies only at `positions` of h [batch, seq, d] (all if None).

    If `record` is a list, the displacement of each call is appended to it.
    """
    def edit(h: torch.Tensor) -> torch.Tensor:
        idx = slice(None) if positions is None else list(positions)
        new = h.clone()
        new[:, idx] = fn(h[:, idx].float()).to(h.dtype)
        if record is not None:
            record.append(displacement(h[:, idx], new[:, idx]))
        return new
    return edit


def per_token_edit(fn_by_token: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
                   counts: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """Edit whose operation depends on the count label of each token, for example mean-ablation
    with the mean of the token's own count. `counts` has shape [batch, seq]."""
    def edit(h: torch.Tensor) -> torch.Tensor:
        return fn_by_token(h.float(), counts.to(h.device)).to(h.dtype)
    return edit


def delta_nll(nll_base: np.ndarray, nll_edit: np.ndarray, is_break: np.ndarray) -> dict:
    """Mean change in negative log-likelihood at break points and at all other tokens (I1)."""
    d = nll_edit - nll_base
    return {"break": float(np.nanmean(d[is_break])), "other": float(np.nanmean(d[~is_break]))}
