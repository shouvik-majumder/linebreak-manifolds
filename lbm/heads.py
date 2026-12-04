"""Search for boundary heads: QK alignment of count and width, attention to the previous newline.

A boundary head is an attention head whose query at the current token reads the count manifold
and whose key at a previous newline token reads the line-width manifold, so that its attention
score peaks when the count approaches the width (paper section 3.1). The QK twist is the offset
between the argmax of the probe cosine similarity before and after the map W_Q W_K^T of the head.

QK map of a probe direction. In a Qwen2 block the query and key are computed from the RMS-normed
residual, q = W_Q (g * x / rms(x)) + b_Q. Cosine similarity is invariant to the 1 / rms(x) factor,
so a residual-stream direction u maps to W_Q (g * u). The biases b_Q and b_K are omitted, which
keeps only the content term of the bilinear form [choice of this implementation, the biases add
a term that does not depend on the probe direction].

Rotary position embeddings. Qwen2.5 applies a rotation R(p) to queries and keys at position p,
so that q_m . k_n = q . R(n - m) k depends on the relative position m - n. `qk_cosine` computes
the cosine matrix without rotation (content term only) and, with `offset`, after rotating the
keys by R(-offset), where `offset` is the distance from the query token to the newline token
(specification, M5). The rotation uses the half-split layout of `rotate_half` in Hugging Face
`apply_rotary_pos_emb`.

With grouped-query attention, query head h uses key head h // (n_heads // n_kv_heads).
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


def qk_map(directions: np.ndarray, W: np.ndarray, gain: np.ndarray, head: int,
           head_dim: int) -> np.ndarray:
    """Map residual directions [n, d] through the normalisation gain and one head's slice of W.

    W is the weight of q_proj or k_proj as stored by PyTorch, shape [n_heads * head_dim, d].
    Returns [n, head_dim].
    """
    Wh = W[head * head_dim:(head + 1) * head_dim]
    return (directions * gain) @ Wh.T


def qk_cosine(count_dirs: np.ndarray, width_dirs: np.ndarray, W_q: np.ndarray, W_k: np.ndarray,
              gain: np.ndarray, head: int, n_heads: int, n_kv_heads: int, head_dim: int,
              offset: float | None = None, theta: float = 1e6) -> np.ndarray:
    """Cosine matrix [n_counts, n_widths] between mapped count probes (query) and width probes (key).

    `offset` is the relative position m - n of query and key. None computes the content term
    without rotation.
    """
    q = qk_map(count_dirs, W_q, gain, head, head_dim)
    kv = head // (n_heads // n_kv_heads)
    k = qk_map(width_dirs, W_k, gain, kv, head_dim)
    if offset is not None:
        k = apply_rope(k, -offset, theta)
    qn = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    kn = k / np.maximum(np.linalg.norm(k, axis=1, keepdims=True), 1e-12)
    return qn @ kn.T


def twist(C: np.ndarray, counts: np.ndarray, widths: np.ndarray) -> dict:
    """Row argmax of a count x width cosine matrix, as a width and as an offset k - i.

    Returns the argmax width per count, the offsets, the fraction of rows whose argmax lies at
    k > i (criterion of C3), and the maximum cosine.
    """
    am = np.asarray(widths)[np.argmax(C, axis=1)]
    off = am - np.asarray(counts)
    return {"argmax_width": am, "offset": off, "frac_positive": float(np.mean(off > 0)),
            "max": float(C.max())}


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


def candidate_heads(results: dict, frac_positive: float = 0.7, ratio: float = 2.0,
                    resid_max: float | None = None) -> list[tuple[int, int]]:
    """Heads that pass criterion (a) of C3: row argmax at k > i on at least 70% of rows and a
    maximum cosine at least twice the residual-stream maximum.

    `results` maps (layer, head) to the output of `twist`. Criterion (b), the attention to the
    previous newline as a function of k - i, has no numerical threshold in the specification and
    is applied by inspection [open].
    """
    out = []
    for key, r in results.items():
        if r["frac_positive"] >= frac_positive and (resid_max is None or r["max"] >= ratio * resid_max):
            out.append(key)
    return out
