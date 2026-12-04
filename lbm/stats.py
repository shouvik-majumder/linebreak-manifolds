"""Interval estimates: Wilson intervals for rates and bootstrap over documents."""
from __future__ import annotations

from typing import Callable

import numpy as np


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k / n.

    Copied from `wilson` in `circular-features/cf/stats.py`.
    """
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return (max(0.0, float(centre - half)), min(1.0, float(centre + half)))


def bootstrap_docs(values: np.ndarray, docs: np.ndarray, stat: Callable[[np.ndarray], float] = np.mean,
                   n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Statistic and its 95% percentile interval from resampling documents with replacement.

    Tokens of one document are kept together, because tokens within a document are correlated.
    """
    rng = np.random.default_rng(seed)
    u, inv = np.unique(docs, return_inverse=True)
    by_doc = [values[inv == i] for i in range(len(u))]
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(u), len(u))
        draws.append(stat(np.concatenate([by_doc[i] for i in pick])))
    return float(stat(values)), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))
