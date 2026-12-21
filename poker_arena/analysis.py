"""Hindsight equity of a finished hand: pure functions, no I/O. Contract: PROTOCOL.md ("Decision log and equity").

All hole cards are known, so every seat's cards are out of the deck (a folded player's cards are dead).
At most 2 cards to come are enumerated; preflop uses SAMPLES Monte Carlo boards from the given rng.
"""

from __future__ import annotations

import random
from itertools import combinations
from typing import Hashable, Sequence

from poker_evals.cards import cards as parse
from poker_evals.evaluator import evaluate

SAMPLES = 5000
STREETS = ("preflop", "flop", "turn", "river")
BOARD_SIZE = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}
BLINDS = ("post_sb", "post_bb")


class _Runouts:
    """Every runout of one board, with each seat's best hand on each runout, evaluated once per seat."""

    def __init__(self, hole: list[list[int]], board: list[int], excluded: set[int], rng: random.Random,
                 samples: int):
        deck = [c for c in range(52) if c not in excluded]
        need = 5 - len(board)
        self.exact = need <= 2
        if self.exact:
            self.boards = [board + list(rest) for rest in combinations(deck, need)]
        else:
            self.boards = [board + rng.sample(deck, need) for _ in range(samples)]
        self.hole = hole
        self.ranks: dict[int, list[tuple]] = {}

    def _ranks(self, seat: int) -> list[tuple]:
        if seat not in self.ranks:
            hole = self.hole[seat]
            self.ranks[seat] = [evaluate(hole + b) for b in self.boards]
        return self.ranks[seat]

    def shares(self, seats: list[int]) -> list[float]:
        """Fraction of the pot each seat wins at showdown, ties split, in the order of `seats`."""
        totals = [0.0] * len(seats)
        for column in zip(*(self._ranks(s) for s in seats)):
            best = max(column)
            winners = [i for i, r in enumerate(column) if r == best]
            share = 1 / len(winners)
            for i in winners:
                totals[i] += share
        return [t / len(self.boards) for t in totals]


def _spread(values: list[float], seats: list[int], n: int) -> list[float | None]:
    out: list[float | None] = [None] * n
    for seat, value in zip(seats, values):
        out[seat] = value
    return out


def equity(hole: Sequence[Sequence[str]], board: Sequence[str], live: Sequence[bool], dead: Sequence[str] = (),
           rng: random.Random | None = None, samples: int = SAMPLES) -> tuple[list[float | None], bool]:
    """-> (equity by seat, exact). hole: cards by seat; live: by seat; dead: extra cards out of the deck
    (the folded players' cards). Folded seats get None, a lone live seat 1.0."""
    seats = [s for s, alive in enumerate(live) if alive]
    if len(seats) <= 1:
        return _spread([1.0] * len(seats), seats, len(live)), True
    holes = [parse(list(h)) for h in hole]
    cards = parse(list(board))
    excluded = set(cards) | set(parse(list(dead))) | {c for s in seats for c in holes[s]}
    runouts = _Runouts(holes, cards, excluded, rng or random.Random(0), samples)
    return _spread(runouts.shares(seats), seats, len(live)), runouts.exact


def pot_shares(history: list[dict], net: list[int]) -> tuple[int, list[float | None]]:
    """-> (awarded pot, share of it by seat; None for folded seats). Uncalled chips are not part of the pot."""
    put_in, _, live = _replay(history, len(net))
    called = sorted(put_in)[-2]
    paid = [min(chips, called) for chips in put_in]
    pot = sum(paid)
    return pot, [(net[s] + paid[s]) / pot if live[s] else None for s in range(len(net))]


def _replay(history: list[dict], n: int) -> tuple[list[int], list[int], list[bool]]:
    put_in, street_bets, live, street = [0] * n, [0] * n, [True] * n, "preflop"
    for entry in history:
        if entry["street"] != street:
            street, street_bets = entry["street"], [0] * n
        _apply(entry, put_in, street_bets, live)
    return put_in, street_bets, live


def _apply(entry: dict, put_in: list[int], street_bets: list[int], live: list[bool]) -> None:
    """Chips and folds of one history entry. `street_bets` must already be reset for entry's street."""
    seat, action, amount = entry["seat"], entry["action"], entry["amount"]
    if action == "fold":
        live[seat] = False
        return
    added = 0
    if action == "raise":
        added = amount - street_bets[seat]
    elif action in ("call", *BLINDS):
        added = amount
    put_in[seat] += added
    street_bets[seat] += added


def timeline(record: dict, seed: Hashable) -> list[dict]:
    """Equity points of a finished public hand record (PROTOCOL.md). Same seed, same values."""
    n = len(record["hole"])
    hole = [parse(list(h)) for h in record["hole"]]
    board_str = list(record["board"])
    board = parse(board_str)
    history = record["history"]
    every_card = {c for h in hole for c in h}
    runouts: dict[int, _Runouts] = {}
    cache: dict[tuple, tuple[list, bool]] = {}
    put_in, street_bets, live = [0] * n, [0] * n, [True] * n
    street, points = "preflop", []

    def hindsight() -> tuple[list[float | None], bool]:
        size = BOARD_SIZE[street]
        key = (size, tuple(live))
        if key not in cache:
            seats = [s for s in range(n) if live[s]]
            if len(seats) <= 1:
                cache[key] = (_spread([1.0] * len(seats), seats, n), True)
            else:
                if size not in runouts:
                    runouts[size] = _Runouts(hole, board[:size], every_card | set(board[:size]),
                                             random.Random(str(seed)), SAMPLES)
                r = runouts[size]
                cache[key] = (_spread(r.shares(seats), seats, n), r.exact)
        values, exact = cache[key]
        return list(values), exact

    def point(after: int | None, kind: str) -> None:
        values, exact = hindsight()
        points.append({"after": after, "kind": kind, "street": street, "board": board_str[:BOARD_SIZE[street]],
                       "pot": sum(put_in), "live": list(live), "equity": values, "exact": exact})

    def deal_until(target: str) -> None:
        nonlocal street, street_bets
        while STREETS.index(street) < STREETS.index(target):
            street, street_bets = STREETS[STREETS.index(street) + 1], [0] * n
            point(None, "deal")

    for i, entry in enumerate(history):
        deal_until(entry["street"])
        _apply(entry, put_in, street_bets, live)
        if entry["action"] not in BLINDS:
            point(i, "action")
        elif i + 1 == len(history) or history[i + 1]["action"] not in BLINDS:
            point(i, "start")
    final = next(s for s, size in BOARD_SIZE.items() if size == len(board))
    deal_until(final)

    pot, shares = pot_shares(history, record["net"])
    points.append({"after": len(history) - 1, "kind": "end", "street": street, "board": board_str,
                   "pot": pot, "live": list(live), "equity": shares, "exact": True})
    return points
