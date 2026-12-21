"""Equity calculations. Equity counts ties as half a win."""

from __future__ import annotations

import random
from itertools import combinations
from typing import Sequence

from .evaluator import evaluate
from .ranges import Combo


def equity_vs_hand(hero: Sequence[int], villain: Sequence[int], board: Sequence[int]) -> float:
    """Exact equity by enumerating every remaining board (use from the flop on)."""
    dead = set(hero) | set(villain) | set(board)
    deck = [c for c in range(52) if c not in dead]
    need = 5 - len(board)
    if need > 2:
        raise ValueError("exact enumeration only from the flop on; use Monte Carlo preflop")
    score = total = 0
    hero, villain, board = list(hero), list(villain), list(board)
    for extra in combinations(deck, need):
        b = board + list(extra)
        h, v = evaluate(hero + b), evaluate(villain + b)
        score += 2 if h > v else (1 if h == v else 0)
        total += 2
    return score / total


def river_winners(hero: Sequence[int], villain: Sequence[int], board: Sequence[int]) -> int:
    """+1 hero wins, 0 tie, -1 villain wins (board must have 5 cards)."""
    h, v = evaluate(list(hero) + list(board)), evaluate(list(villain) + list(board))
    return (h > v) - (h < v)


def equity_vs_range_river(hero: Sequence[int], combos: Sequence[Combo], board: Sequence[int]) -> float:
    """Exact equity on the river vs a list of combos (blocked combos are skipped)."""
    dead = set(hero) | set(board)
    h = evaluate(list(hero) + list(board))
    score = total = 0
    for c1, c2 in combos:
        if c1 in dead or c2 in dead:
            continue
        v = evaluate([c1, c2, *board])
        score += 2 if h > v else (1 if h == v else 0)
        total += 2
    if total == 0:
        raise ValueError("range is empty after card removal")
    return score / total


def equity_vs_range_mc(
    hero: Sequence[int],
    combos: Sequence[Combo],
    board: Sequence[int],
    samples: int,
    rng: random.Random,
) -> tuple[float, float]:
    """Monte Carlo equity vs a range. Returns (equity, standard_error)."""
    dead = set(hero) | set(board)
    live = [c for c in combos if c[0] not in dead and c[1] not in dead]
    if not live:
        raise ValueError("range is empty after card removal")
    hero, board = list(hero), list(board)
    need = 5 - len(board)
    deck = [c for c in range(52) if c not in dead]
    s = s2 = 0.0
    for _ in range(samples):
        v1, v2 = live[rng.randrange(len(live))]
        rest = [c for c in deck if c != v1 and c != v2]
        b = board + rng.sample(rest, need)
        h, v = evaluate(hero + b), evaluate([v1, v2, *b])
        x = 1.0 if h > v else (0.5 if h == v else 0.0)
        s += x
        s2 += x * x
    mean = s / samples
    var = max(s2 / samples - mean * mean, 0.0)
    return mean, (var / samples) ** 0.5
