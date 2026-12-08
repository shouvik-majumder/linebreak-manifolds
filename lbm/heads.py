"""Search for boundary heads: QK alignment of count and width, attention to the previous newline.

A boundary head is an attention head whose query at the current token reads the count manifold
and whose key at a previous newline token reads the line-width manifold, so that its attention
score peaks when the count approaches the width (paper section 3.1). The QK twist is the offset
between the argmax of the probe cosine similarity before and after the map W_Q W_K^T of the head.

QK map of a probe direction. In a Qwen2 block the query and key are computed from the RMS-normed
residual, q = W_Q (g * x / rms(x)) + b_Q. Cosine similarity is invariant to the 1 / rms(x) factor,
so a residual-stream direction u maps to W_Q (g * u). Qwen3 has no biases and normalises each
query head and each key head with an RMSNorm over the head dimension, q = g_q * n / rms(n) with
n = W_Q (g * x / rms(x)), before the rotary rotation. The factor 1 / rms(n) is again a scalar, so
the direction maps to g_q * W_Q (g * u). `head_norm_gains` reads g_q and g_k from the `q_norm` and
`k_norm` modules when the model has them and returns None otherwise (Qwen2.5). The biases b_Q and
b_K of Qwen2.5 are omitted, which keeps only the content term of the bilinear form [choice of
this implementation, the biases add a term that does not depend on the probe direction].

Rotary position embeddings. Qwen2.5 applies a rotation R(p) to queries and keys at position p,
so that q_m . k_n = q . R(n - m) k depends on the relative position m - n. `qk_cosine` computes
the cosine matrix without rotation (content term only) and, with `offset`, after rotating the
keys by R(-offset), where `offset` is the distance from the query token to the newline token
(specification, M5). The rotation uses the half-split layout of `rotate_half` in Hugging Face
`apply_rotary_pos_emb`.

With grouped-query attention, query head h uses key head h // (n_heads // n_kv_heads).

Twist criterion of C3. A row of the cosine matrix is one count i, and its argmax is the width k of
maximum cosine. Rows with i below the smallest width satisfy k > i for every k, and rows with i
at or above the largest width satisfy it for no k, so the criterion is evaluated on the rows
with min(widths) <= i < max(widths). On these rows a head passes when (1) the argmax lies at
k > i on at least 70% of rows (specification), (2) the Spearman correlation between i and the
argmax width is at least 0.8, so that the argmax follows the count, and (3) the QK map raises
the maximum cosine to at least twice the residual-stream maximum c_res, c_qk >= 2 c_res
(specification, `criterion="ratio"`). The gap fraction (c_qk - c_res) / (1 - c_res) is reported
alongside and can replace (3) with `criterion="gap"` and a threshold of 1 / 3. The two thresholds
agree at the residual-stream value of the paper, c_res = 0.25. The ratio criterion cannot be met
when c_res exceeds 0.5.
"""
from __future__ import annotations

import numpy as np
import torch


def rope_inv_freq(head_dim: int, theta: float) -> np.ndarray:
    """Rotary frequencies theta^(-2i / head_dim), i = 0 ... head_dim / 2 - 1."""
    return theta ** (-np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)


def apply_rope(x: np.ndarray, pos: float, theta: float) -> np.ndarray:
    """Rotate vectors x [..., head_dim] to position `pos` (half-split layout of Hugging Face)."""
    hd = x.shape[-1]
    ang = pos * rope_inv_freq(hd, theta)
    cos = np.concatenate([np.cos(ang), np.cos(ang)])
    sin = np.concatenate([np.sin(ang), np.sin(ang)])
    rot = np.concatenate([-x[..., hd // 2:], x[..., :hd // 2]], axis=-1)
    return x * cos + rot * sin


def head_norm_gains(attn_module) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Gains of the per-head query and key RMSNorm (Qwen3 `q_norm`, `k_norm`), or (None, None)."""
    out = []
    for name in ("q_norm", "k_norm"):
        m = getattr(attn_module, name, None)
        w = getattr(m, "weight", None) if m is not None else None
        out.append(None if w is None else w.detach().float().cpu().numpy())
    return out[0], out[1]


def qk_map(directions: np.ndarray, W: np.ndarray, gain: np.ndarray, head: int,
           head_dim: int, head_gain: np.ndarray | None = None) -> np.ndarray:
    """Map residual directions [n, d] through the normalisation gain and one head's slice of W.

    W is the weight of q_proj or k_proj as stored by PyTorch, shape [n_heads * head_dim, d].
    `head_gain` [head_dim] is the gain of the per-head RMSNorm (Qwen3), applied after the
    projection. Returns [n, head_dim].
    """
    Wh = W[head * head_dim:(head + 1) * head_dim]
    out = (directions * gain) @ Wh.T
    return out if head_gain is None else out * head_gain


def qk_cosine(count_dirs: np.ndarray, width_dirs: np.ndarray, W_q: np.ndarray, W_k: np.ndarray,
              gain: np.ndarray, head: int, n_heads: int, n_kv_heads: int, head_dim: int,
              offset: float | None = None, theta: float = 1e6, q_gain: np.ndarray | None = None,
              k_gain: np.ndarray | None = None) -> np.ndarray:
    """Cosine matrix [n_counts, n_widths] between mapped count probes (query) and width probes (key).

    `offset` is the relative position m - n of query and key. None computes the content term
    without rotation. `q_gain` and `k_gain` are the gains of the per-head query and key RMSNorm,
    None for models without them.
    """
    q = qk_map(count_dirs, W_q, gain, head, head_dim, q_gain)
    kv = head // (n_heads // n_kv_heads)
    k = qk_map(width_dirs, W_k, gain, kv, head_dim, k_gain)
    if offset is not None:
        k = apply_rope(k, -offset, theta)
    qn = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    kn = k / np.maximum(np.linalg.norm(k, axis=1, keepdims=True), 1e-12)
    return qn @ kn.T


def twist(C: np.ndarray, counts: np.ndarray, widths: np.ndarray,
          resid_max: float | None = None) -> dict:
    """Row argmax of a count x width cosine matrix and the statistics of the twist criterion.

    Returns, on the rows with min(widths) <= i < max(widths) (module docstring): the fraction of
    rows whose argmax lies at k > i, the Spearman correlation between count and argmax width, and
    the median offset k - i. Also returns the argmax width and offset of every row, the maximum
    cosine, and, with `resid_max`, the ratio c_qk / c_res and the gap fraction
    (c_qk - c_res) / (1 - c_res).
    """
    from scipy.stats import spearmanr

    counts, widths = np.asarray(counts), np.asarray(widths)
    am = widths[np.argmax(C, axis=1)]
    off = am - counts
    rows = (counts >= widths.min()) & (counts < widths.max())
    rho = spearmanr(counts[rows], am[rows]).statistic if np.ptp(am[rows]) > 0 else 0.0
    out = {"argmax_width": am, "offset": off, "n_rows": int(rows.sum()),
           "frac_positive": float(np.mean(off[rows] > 0)), "spearman": float(rho),
           "median_offset": float(np.median(off[rows])), "max": float(C.max())}
    if resid_max is not None:
        out["ratio"] = out["max"] / max(resid_max, 1e-12)
        out["gap_fraction"] = (out["max"] - resid_max) / max(1.0 - resid_max, 1e-12)
    return out


def passes_twist(t: dict, frac_positive: float = 0.7, spearman: float = 0.8, criterion: str = "ratio",
                 min_ratio: float = 2.0, gap_fraction: float = 1 / 3) -> bool:
    """Criterion (a) of C3 on the output of `twist` computed with `resid_max` (module docstring)."""
    lift = t["ratio"] >= min_ratio if criterion == "ratio" else t["gap_fraction"] >= gap_fraction
    return bool(t["frac_positive"] >= frac_positive and t["spearman"] >= spearman and lift)


def previous_newline(is_newline: np.ndarray) -> np.ndarray:
    """Index of the most recent newline token strictly before each position, -1 if none."""
    out = np.full(len(is_newline), -1, dtype=np.int64)
    last = -1
    for t in range(len(is_newline)):
        out[t] = last
        if is_newline[t]:
            last = t
    return out


def attention_to_newline(attn: np.ndarray, is_newline: np.ndarray, remaining: np.ndarray,
                         max_remaining: int = 40) -> dict:
    """Mean attention from each token to its previous newline token, binned by k - i.

    attn [n_heads, T, T] is the attention pattern of one layer for one document (requires eager
    attention). Returns {remaining value: [n_heads] mean attention}.
    """
    prev = previous_newline(is_newline)
    out: dict[int, list] = {}
    for t in range(attn.shape[1]):
        r = int(remaining[t])
        if prev[t] < 0 or r < 0 or r > max_remaining:
            continue
        out.setdefault(r, []).append(attn[:, t, prev[t]])
    return {r: np.mean(v, axis=0) for r, v in sorted(out.items())}


def head_output_projection(z: np.ndarray, W_o: np.ndarray, head: int, head_dim: int) -> np.ndarray:
    """Contribution of one head to the residual stream: z_h W_O[:, h]^T.

    z [n, n_heads * head_dim] is the input of o_proj and W_o [d, n_heads * head_dim] its weight.
    """
    sl = slice(head * head_dim, (head + 1) * head_dim)
    return z[:, sl] @ W_o[:, sl].T


def candidate_heads(results: dict, **thresholds) -> list[tuple[int, int]]:
    """Heads that pass criterion (a) of C3 (`passes_twist`).

    `results` maps (layer, head) to the output of `twist` computed with `resid_max`. Criterion
    (b), the attention to the previous newline as a function of k - i, has no numerical threshold
    in the specification and is reported for inspection.
    """
    return [key for key, r in results.items() if passes_twist(r, **thresholds)]
