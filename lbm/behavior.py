"""Newline prediction at break points, by line width and by line index (specification, M1).

A break point is a token whose next token is exactly "\\n" (next_kind == 1). Accuracy is the
fraction of break points at which "\\n" is the top-1 prediction. Break points whose next token
merges the newline with other characters (next_kind == 2) are excluded and counted.
"""
from __future__ import annotations

import numpy as np

from .stats import wilson


def break_metrics(labels: dict, beh: dict, group: np.ndarray | None = None) -> list[dict]:
    """Accuracy with its Wilson interval and mean P("\\n") at break points, per value of `group`.

    `labels` and `beh` are flat per-token arrays from `data.flatten` and `collect.collect_width`.
    `group` is a per-token array (for example the line index), or None for a single row.
    """
    is_break = labels["next_kind"] == 1
    g = np.zeros(len(is_break), dtype=int) if group is None else np.asarray(group)
    rows = []
    for v in np.unique(g[is_break]):
        m = is_break & (g == v)
        n, k = int(m.sum()), int(beh["top1_nl"][m].sum())
        lo, hi = wilson(k, n)
        rows.append({"group": int(v), "n": n, "accuracy": k / max(n, 1), "acc_lo": lo,
                     "acc_hi": hi, "p_newline": float(np.nanmean(beh["p_nl"][m])),
                     "p_newline_mass": float(np.nanmean(beh["p_nl_mass"][m])),
                     "n_merged_excluded": int(((labels["next_kind"] == 2) & (g == v)).sum())})
    return rows
