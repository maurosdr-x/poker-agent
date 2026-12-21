"""Small statistics helpers: 95% confidence intervals."""

from __future__ import annotations

import math
from typing import Sequence

Z = 1.96


def rate_ci(successes: float, n: int) -> dict:
    """Wilson score interval for a proportion."""
    if n == 0:
        return {"value": None, "lo": None, "hi": None, "n": 0}
    p = successes / n
    denom = 1 + Z * Z / n
    centre = (p + Z * Z / (2 * n)) / denom
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / denom
    return {"value": p, "lo": max(0.0, centre - half), "hi": min(1.0, centre + half), "n": n}


def mean_ci(xs: Sequence[float]) -> dict:
    n = len(xs)
    if n == 0:
        return {"value": None, "lo": None, "hi": None, "n": 0}
    m = sum(xs) / n
    if n == 1:
        return {"value": m, "lo": m, "hi": m, "n": 1}
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    half = Z * math.sqrt(var / n)
    return {"value": m, "lo": m - half, "hi": m + half, "n": n}


def rate(scores: Sequence[dict], key: str) -> dict:
    vals = [s[key] for s in scores if s.get(key) is not None]
    return rate_ci(sum(1 for v in vals if v), len(vals))


def mean(scores: Sequence[dict], key: str) -> dict:
    return mean_ci([float(s[key]) for s in scores if s.get(key) is not None])
