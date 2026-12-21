"""Fast pure-Python hand evaluator for 5 to 7 cards.

`evaluate(cards)` returns a tuple that compares correctly with < / > / ==:
    (category, *tiebreak_ranks)
with category 0=high card .. 8=straight flush and ranks 0='2' .. 12='A'.
"""

from __future__ import annotations

from typing import Sequence

HIGH_CARD, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS, STRAIGHT_FLUSH = range(9)

CATEGORY_NAMES = [
    "high card",
    "pair",
    "two pair",
    "three of a kind",
    "straight",
    "flush",
    "full house",
    "four of a kind",
    "straight flush",
]


def _straight_high(mask: int) -> int:
    """Highest straight rank in a 13-bit rank mask, or -1. Handles the wheel (A-5)."""
    m = (mask << 1) | ((mask >> 12) & 1)  # bit r+1 = rank r, bit 0 = ace-low
    for hi in range(13, 3, -1):
        if (m >> (hi - 4)) & 0b11111 == 0b11111:
            return hi - 1
    return -1


_STRAIGHT = [_straight_high(m) for m in range(1 << 13)]
_POPCOUNT = [bin(m).count("1") for m in range(1 << 13)]
_TOP_BITS = [[r for r in range(12, -1, -1) if (m >> r) & 1] for m in range(1 << 13)]


def evaluate(cards: Sequence[int]) -> tuple:
    counts = [0] * 13
    sm = [0, 0, 0, 0]
    for c in cards:
        r = c >> 2
        counts[r] += 1
        sm[c & 3] |= 1 << r

    # With <= 7 cards a flush excludes quads / full house, so it can be checked first.
    for m in sm:
        if _POPCOUNT[m] >= 5:
            sh = _STRAIGHT[m]
            if sh >= 0:
                return (STRAIGHT_FLUSH, sh)
            return (FLUSH, *_TOP_BITS[m][:5])

    quads = trips = None
    trips2 = -1
    pairs: list[int] = []
    for r in range(12, -1, -1):
        n = counts[r]
        if n == 4:
            quads = r
        elif n == 3:
            if trips is None:
                trips = r
            elif trips2 < 0:
                trips2 = r
        elif n == 2:
            pairs.append(r)

    mask = sm[0] | sm[1] | sm[2] | sm[3]
    desc = _TOP_BITS[mask]

    if quads is not None:
        return (QUADS, quads, next(r for r in desc if r != quads))
    if trips is not None and (trips2 >= 0 or pairs):
        return (FULL_HOUSE, trips, max(trips2, pairs[0] if pairs else -1))
    sh = _STRAIGHT[mask]
    if sh >= 0:
        return (STRAIGHT, sh)
    if trips is not None:
        k = [r for r in desc if r != trips]
        return (TRIPS, trips, k[0], k[1])
    if len(pairs) >= 2:
        p1, p2 = pairs[0], pairs[1]
        return (TWO_PAIR, p1, p2, next(r for r in desc if r != p1 and r != p2))
    if pairs:
        p = pairs[0]
        k = [r for r in desc if r != p]
        return (PAIR, p, k[0], k[1], k[2])
    return (HIGH_CARD, *desc[:5])


def category(cards: Sequence[int]) -> int:
    return evaluate(cards)[0]
