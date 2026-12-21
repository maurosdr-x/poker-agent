"""Hand classes (169 starting hands) and range notation.

Supported notation (comma separated):
    AA, AKs, AKo, AK (suited + offsuit)
    77+        -> 77, 88, ..., AA
    A2s+       -> A2s, A3s, ..., AKs   (kicker goes up to one below the high card)
    KTo+, QT+  -> same idea for offsuit / both
"""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations
from typing import Iterable

from .cards import RANKS

Combo = tuple[int, int]


def _class_name(hi: int, lo: int, suited: bool | None) -> str:
    if hi == lo:
        return RANKS[hi] * 2
    return RANKS[hi] + RANKS[lo] + ("s" if suited else "o")


ALL_CLASSES: list[str] = []
for _hi in range(12, -1, -1):
    for _lo in range(_hi, -1, -1):
        if _hi == _lo:
            ALL_CLASSES.append(_class_name(_hi, _lo, None))
        else:
            ALL_CLASSES.append(_class_name(_hi, _lo, True))
            ALL_CLASSES.append(_class_name(_hi, _lo, False))


def hand_class(c1: int, c2: int) -> str:
    r1, r2 = c1 >> 2, c2 >> 2
    hi, lo = max(r1, r2), min(r1, r2)
    return _class_name(hi, lo, (c1 & 3) == (c2 & 3))


@lru_cache(maxsize=None)
def class_combos(cls: str) -> tuple[Combo, ...]:
    hi, lo = RANKS.index(cls[0]), RANKS.index(cls[1])
    if hi == lo:
        cs = [hi * 4 + s for s in range(4)]
        return tuple(combinations(cs, 2))
    suited = cls[2] == "s"
    out = []
    for s1 in range(4):
        for s2 in range(4):
            if (s1 == s2) == suited:
                out.append((hi * 4 + s1, lo * 4 + s2))
    return tuple(out)


def _expand_token(tok: str) -> list[str]:
    tok = tok.strip()
    if not tok:
        return []
    plus = tok.endswith("+")
    base = tok.rstrip("+")
    if len(base) < 2:
        raise ValueError(f"invalid range token: {tok!r}")
    a, b = RANKS.index(base[0].upper()), RANKS.index(base[1].upper())
    hi, lo = max(a, b), min(a, b)
    suffix = base[2:].lower()
    if suffix not in ("", "s", "o"):
        raise ValueError(f"invalid range token: {tok!r}")

    if hi == lo:
        if suffix:
            raise ValueError(f"pairs take no suffix: {tok!r}")
        ranks = range(hi, 13) if plus else [hi]
        return [RANKS[r] * 2 for r in ranks]

    kickers = range(lo, hi) if plus else [lo]
    out = []
    for k in kickers:
        if suffix in ("", "s"):
            out.append(_class_name(hi, k, True))
        if suffix in ("", "o"):
            out.append(_class_name(hi, k, False))
    return out


def parse_range(text: str) -> list[str]:
    """Return the list of hand classes (deduplicated, in ALL_CLASSES order)."""
    found: set[str] = set()
    for tok in text.split(","):
        found.update(_expand_token(tok))
    return [c for c in ALL_CLASSES if c in found]


def range_combos(classes: Iterable[str] | str, dead: Iterable[int] = ()) -> list[Combo]:
    """All combos of the given classes that do not use a dead card (card removal)."""
    if isinstance(classes, str):
        classes = parse_range(classes)
    dead_set = set(dead)
    return [
        combo
        for cls in classes
        for combo in class_combos(cls)
        if combo[0] not in dead_set and combo[1] not in dead_set
    ]


def format_range(classes: Iterable[str]) -> str:
    return ", ".join(classes)
