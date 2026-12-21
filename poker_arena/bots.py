"""Built-in opponents. Each bot is a pure function of (turn state, rng) -> legal (action, amount).

The turn state is the one in PROTOCOL.md; bots see exactly what a remote agent sees.
"""

from __future__ import annotations

import random
from typing import Callable

from poker_evals.cards import DECK, RANKS, cards
from poker_evals.evaluator import evaluate

Action = tuple[str, "int | None"]


# ---------------------------------------------------------------- helpers (always legal)


def _passive(state: dict) -> Action:
    """Check when free, otherwise call."""
    legal = state["legal"]
    if legal["check"]:
        return "check", None
    if legal["call"] is not None:
        return "call", None
    return "fold", None


def _give_up(state: dict) -> Action:
    """Check when free, otherwise fold."""
    return ("check", None) if state["legal"]["check"] else ("fold", None)


def _raise_to(state: dict, total: float) -> Action:
    """Raise to about `total`, clamped to the legal range; check/call when raising is not allowed."""
    span = state["legal"]["raise"]
    if not span:
        return _passive(state)
    low, high = span["min"], span["max"]
    if total >= 0.7 * high:  # nearly committed anyway
        total = high
    return "raise", int(max(low, min(high, round(total))))


def _raise_pot(state: dict, fraction: float) -> Action:
    """Raise (or bet) `fraction` of the pot, counted after calling."""
    to_call = state["legal"]["call"] or 0
    pot_after_call = state["pot"] + to_call
    return _raise_to(state, state["hero"]["street_bet"] + to_call + fraction * pot_after_call)


def _opponents(state: dict) -> int:
    seat = state["hero"]["seat"]
    return max(1, sum(1 for p in state["players"] if p["seat"] != seat and not p["folded"]))


# ---------------------------------------------------------------- random / caller


def random_bot(state: dict, rng: random.Random) -> Action:
    legal = state["legal"]
    options, weights = [_passive], [6]
    if legal["fold"]:
        options.append(_give_up)
        weights.append(3)
    if legal["raise"]:
        options.append(lambda s: _raise_pot(s, rng.choice((0.0, 0.33, 0.5, 0.75, 1.0))))
        weights.append(2)
    return rng.choices(options, weights)[0](state)


def caller_bot(state: dict, rng: random.Random) -> Action:
    return _passive(state)


# ---------------------------------------------------------------- tight

_TIERS = [
    "AA KK QQ AKs AKo",
    "JJ TT AQs AQo AJs KQs",
    "99 88 77 ATs KJs QJs JTs KQo AJo",
    "66 55 44 33 22 A9s A8s A7s A6s A5s A4s A3s A2s KTs QTs T9s 98s 87s 76s ATo KJo QJo",
    "K9s Q9s J9s T8s 97s 65s 54s KTo QTo JTo A9o A8o A7o K8s",
]
_TIER_OF = {hand: i for i, line in enumerate(_TIERS, 1) for hand in line.split()}
_TRASH = 9
# Worst tier opened when nobody has raised yet.
_OPEN = {"UTG": 3, "HJ": 3, "CO": 4, "BTN": 5, "SB": 4, "BB": 2}


def _hand_class(hole: list[int]) -> str:
    hi, lo = sorted(hole, reverse=True)
    if hi >> 2 == lo >> 2:
        return RANKS[hi >> 2] * 2
    return RANKS[hi >> 2] + RANKS[lo >> 2] + ("s" if hi & 3 == lo & 3 else "o")


def _tight_preflop(state: dict, rng: random.Random) -> Action:
    hero, bb = state["hero"], state["big_blind"]
    to_call = state["legal"]["call"] or 0
    hand = _hand_class(cards(hero["cards"]))
    tier = _TIER_OF.get(hand, _TRASH)
    position = hero["position"]
    preflop = [h for h in state["history"] if h["street"] == "preflop"]
    raises = sum(1 for h in preflop if h["action"] == "raise")
    callers = sum(1 for h in preflop if h["action"] == "call")

    if raises == 0:
        if tier <= _OPEN.get(position, 3):
            return _raise_to(state, bb * (2.5 + callers + (0.5 if position == "SB" else 0)))
        if callers and tier <= 5 and to_call <= bb:
            return _passive(state)
        return _give_up(state)

    # What calling costs relative to everything hero could still lose.
    price = to_call / max(1, hero["stack"])
    if raises == 1:
        if tier == 1 or (tier == 2 and rng.random() < 0.3):
            facing = hero["street_bet"] + to_call
            return _raise_to(state, facing * (3 if position in ("BTN", "CO", "HJ") else 3.7) + callers * bb)
        if tier == 2 and price <= 0.12:
            return _passive(state)
        if tier == 3 and price <= 0.05:
            return _passive(state)
        if tier == 4 and price <= 0.03 and position in ("BB", "BTN"):
            return _passive(state)
        return _give_up(state)

    if hand in ("AA", "KK"):
        return _raise_to(state, 2.3 * (hero["street_bet"] + to_call))
    if tier == 1 and (price <= 0.45 or raises == 2):
        return _passive(state)
    if tier == 2 and price <= 0.1:
        return _passive(state)
    return _give_up(state)


def _strength(hole: list[int], board: list[int], rng: random.Random, samples: int = 250) -> float:
    """Share of random holdings that hero's made hand beats on the current board (ties count half)."""
    known = set(hole) | set(board)
    rest = [c for c in DECK if c not in known]
    mine = evaluate(hole + board)
    score = 0.0
    n = len(rest)
    for _ in range(samples):
        i = int(rng.random() * n)
        j = int(rng.random() * (n - 1))
        if j >= i:
            j += 1
        theirs = evaluate([rest[i], rest[j], *board])
        score += 1.0 if mine > theirs else 0.5 if mine == theirs else 0.0
    return score / samples


def _draw_equity(hole: list[int], board: list[int]) -> float:
    """Rough chance to complete a flush or straight that uses at least one hole card."""
    streets_left = 5 - len(board)
    if streets_left <= 0:
        return 0.0
    both = hole + board
    outs = 0
    for suit in {c & 3 for c in hole}:
        if sum(1 for c in both if c & 3 == suit) == 4:
            outs = 9
    have = {c >> 2 for c in both} | ({-1} if any(c >> 2 == 12 for c in both) else set())
    on_board = {c >> 2 for c in board} | ({-1} if any(c >> 2 == 12 for c in board) else set())
    completing = set()
    for low in range(-1, 9):
        window = set(range(low, low + 5))
        missing = window - have
        if len(missing) == 1 and len(window - on_board) >= 2:
            completing.add(next(iter(missing)) % 13)
    outs += 4 * len(completing) if not outs else 2 * len(completing)
    return min(0.6, outs * 0.021 * streets_left)


def _tight_postflop(state: dict, rng: random.Random) -> Action:
    hero = state["hero"]
    hole, board = cards(hero["cards"]), cards(state["board"])
    rivals = _opponents(state)
    strength = _strength(hole, board, rng)
    draw = _draw_equity(hole, board)
    pot, to_call = state["pot"], state["legal"]["call"] or 0
    raises = sum(1 for h in state["history"] if h["street"] == state["street"] and h["action"] == "raise")

    if to_call == 0:
        value = strength**rivals
        if value >= 0.72:
            return _raise_pot(state, 0.66)
        if draw >= 0.25 and rng.random() < 0.5:
            return _raise_pot(state, 0.5)
        mine = [h for h in state["history"] if h["street"] == "preflop" and h["action"] == "raise"]
        was_aggressor = bool(mine) and mine[-1]["seat"] == hero["seat"]
        if was_aggressor and state["street"] == "flop" and rivals == 1 and rng.random() < 0.6:
            return _raise_pot(state, 0.4)
        return _give_up(state)

    # Facing a bet: suppose the bettor holds the top share of hands, smaller for bigger bets and raises.
    bet_size = to_call / max(1, pot - to_call)
    share = max(0.12, 0.65 - 0.3 * min(1.0, bet_size)) * (0.5 if raises >= 2 else 1.0)
    made = max(0.0, (strength - (1 - share)) / share)
    equity = made + (1 - made) * draw
    needed = to_call / (pot + to_call)
    if made >= 0.8 and raises <= 2:
        return _raise_pot(state, 0.8)
    if equity >= needed + 0.04:
        return _passive(state)
    return _give_up(state)


def tight_bot(state: dict, rng: random.Random) -> Action:
    if len(state["board"]) < 3:
        return _tight_preflop(state, rng)
    return _tight_postflop(state, rng)


BOTS: dict[str, Callable[[dict, random.Random], Action]] = {
    "random": random_bot,
    "caller": caller_bot,
    "tight": tight_bot,
}
