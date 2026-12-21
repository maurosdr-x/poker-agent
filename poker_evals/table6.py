"""Minimal 6-max betting engine, used to generate game states whose legal actions are always right.

It simulates random (not smart) opponents and records every decision point, so states come from
real betting sequences: limps, 3-bets, multiway pots, all-ins and players with different stacks.
"""

from __future__ import annotations

import random

from .cards import card_str

PREFLOP_ORDER = ["UTG", "HJ", "CO", "BTN", "SB", "BB"]
POSTFLOP_ORDER = ["SB", "BB", "UTG", "HJ", "CO", "BTN"]
STREETS = [("preflop", 0), ("flop", 3), ("turn", 4), ("river", 5)]
EPS = 1e-6


def rotate_from(order: list[str], pos: str) -> list[str]:
    """Everybody after `pos`, in acting order, wrapping around (without `pos`)."""
    i = order.index(pos)
    return order[i + 1:] + order[:i]


class Table:
    def __init__(self, stacks: dict[str, float], deck: list[int]):
        self.stack = dict(stacks)
        self.live = list(PREFLOP_ORDER)
        self.hole = {p: [deck.pop(), deck.pop()] for p in PREFLOP_ORDER}
        self.board5 = [deck.pop() for _ in range(5)]
        self.pot = 0.0
        self.contrib = {p: 0.0 for p in PREFLOP_ORDER}
        self.cur = self.last_raise = 1.0
        self.n_raises = 0
        self.street, self.n_board = "preflop", 0
        self.log: list[str] = []
        self._pay("SB", 0.5)
        self._pay("BB", 1.0)

    def _pay(self, p: str, x: float) -> None:
        self.stack[p] = round(self.stack[p] - x, 2)
        self.contrib[p] = round(self.contrib[p] + x, 2)
        self.pot = round(self.pot + x, 2)

    def legal(self, p: str) -> dict:
        to_call = round(self.cur - self.contrib[p], 2)
        stack = self.stack[p]
        max_to = round(self.contrib[p] + stack, 2)
        min_to = round(self.cur + self.last_raise, 2)
        # Raising only makes sense if somebody else still has chips to respond with.
        can_raise = stack > to_call + EPS and any(self.stack[q] > EPS for q in self.live if q != p)
        lg = {
            "fold": to_call > EPS,
            "check": to_call <= EPS,
            "call": round(min(to_call, stack), 2) if to_call > EPS else None,
            "bet": None,
            "raise": None,
            "allin": can_raise or (to_call > EPS and stack <= to_call + EPS),
        }
        if can_raise and min_to < max_to - EPS:
            lg["bet" if self.cur <= EPS else "raise"] = [min_to, max_to]
        return lg

    def snapshot(self, p: str) -> dict:
        others = [{"pos": q, "stack": self.stack[q]} for q in PREFLOP_ORDER if q in self.live and q != p]
        return {
            "game": "6max",
            "street": self.street,
            "hero_position": p,
            "hero_cards": [card_str(c) for c in self.hole[p]],
            "board": [card_str(c) for c in self.board5[: self.n_board]],
            "pot": self.pot,
            "to_call": round(self.cur - self.contrib[p], 2),
            "hero_stack": self.stack[p],
            "villain_stack": max(o["stack"] for o in others),
            "opponents": others,
            "hero_street_contrib": self.contrib[p],
            "history": " ".join(self.log) if self.log else "Preflop: you are first to act.",
            "legal": self.legal(p),
            "n_raises": self.n_raises,
        }

    def act(self, p: str, kind: str, to: float | None = None) -> str:
        """Apply an action and return its description."""
        if kind == "fold":
            self.live.remove(p)
            return f"{p} folds"
        if kind == "check":
            return f"{p} checks"
        if kind == "call":
            x = min(round(self.cur - self.contrib[p], 2), self.stack[p])
            self._pay(p, x)
            text = f"{p} calls {x:g}"
        else:
            text = f"{p} {'bets' if self.cur <= EPS else 'raises to'} {to:g}"
            self.last_raise = round(to - self.cur, 2)
            self._pay(p, round(to - self.contrib[p], 2))
            self.cur = to
            self.n_raises += 1
        return text + (" (all-in)" if self.stack[p] <= EPS else "")


def _random_move(t: Table, p: str, rng: random.Random) -> tuple[str, float | None]:
    lg = t.legal(p)
    sizes = lg["bet"] or lg["raise"]
    aggression = 0.30 if t.n_raises == 0 else 0.18 if t.n_raises == 1 else 0.08
    if sizes and rng.random() < aggression:
        if t.cur <= EPS:
            to = t.pot * rng.choice([0.33, 0.5, 0.75, 1.0])
        elif t.street == "preflop" and t.n_raises == 0:
            to = rng.choice([2.0, 2.5, 3.0])
        else:
            to = t.cur * rng.choice([2.5, 3.0, 3.5])
        to = min(max(round(to * 2) / 2, sizes[0]), sizes[1])
        return ("bet" if lg["bet"] else "raise"), round(to, 2)
    if lg["check"]:
        return "check", None
    fold_p = 0.55 if t.street == "preflop" else 0.35
    return ("fold", None) if rng.random() < fold_p else ("call", None)


def play_hand(rng: random.Random, stacks: dict[str, float]) -> list[dict]:
    """Play one random hand and return the state seen at every decision point."""
    deck = list(range(52))
    rng.shuffle(deck)
    t, out = Table(stacks, deck), []
    for street, n_board in STREETS:
        order = PREFLOP_ORDER if street == "preflop" else POSTFLOP_ORDER
        if street != "preflop":
            t.street, t.n_board = street, n_board
            t.contrib = {p: 0.0 for p in PREFLOP_ORDER}
            t.cur, t.last_raise, t.n_raises = 0.0, 1.0, 0
            if sum(t.stack[p] > EPS for p in t.live) < 2:
                return out  # everybody is all-in: no decisions left
        base, acts = list(t.log), []
        pending = [p for p in order if p in t.live and t.stack[p] > EPS]
        while pending:
            p = pending.pop(0)
            if t.cur - t.contrib[p] <= EPS and not any(t.stack[q] > EPS for q in t.live if q != p):
                break
            out.append(t.snapshot(p))
            kind, to = _random_move(t, p, rng)
            acts.append(t.act(p, kind, to))
            t.log = base + [f"{street.capitalize()}: {', '.join(acts)}."]
            if len(t.live) == 1:
                return out
            if kind in ("bet", "raise"):
                pending = [q for q in rotate_from(order, p) if q in t.live and t.stack[q] > EPS]
    return out
