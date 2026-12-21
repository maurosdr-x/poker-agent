"""Level 0: does the model answer in a readable format with a legal action and a valid size?"""

from __future__ import annotations

import random

from ..cards import card_str
from ..state import judge, parse_action, render_state
from ..stats import rate
from .base import Task

STREET_CARDS = {"flop": 3, "turn": 4, "river": 5}


def _r(x: float, step: float = 0.5) -> float:
    return round(round(x / step) * step, 2)


def random_legal_action(state: dict, rng: random.Random) -> str:
    lg = state["legal"]
    opts = []
    if lg.get("fold"):
        opts.append("fold")
    if lg.get("check"):
        opts.append("check")
    if lg.get("call") is not None:
        opts.append("call")
    for k in ("bet", "raise"):
        if lg.get(k):
            lo, hi = lg[k]
            amt = min(max(_r(rng.uniform(lo, hi)), lo), hi)
            opts.append(f"{k} {amt:g}")
    if lg.get("allin"):
        opts.append("allin")
    return rng.choice(opts)


def gen_state(rng: random.Random) -> dict:
    deck = list(range(52))
    rng.shuffle(deck)
    hero = [deck.pop(), deck.pop()]
    kind = rng.choice(["pre_sb_open", "pre_bb_vs_limp", "pre_bb_vs_raise", "post_no_bet", "post_vs_bet", "post_short"])
    S = float(rng.choice([8, 12, 20, 30, 40, 60, 100, 150, 200]))
    legal = {"fold": False, "check": False, "call": None, "bet": None, "raise": None, "allin": True}

    if kind.startswith("pre"):
        street, board = "preflop", []
        if kind == "pre_sb_open":
            pos, hc, vc = "SB", 0.5, 1.0
            history = "You posted the small blind (0.5 bb), opponent posted the big blind (1 bb). Action is on you."
        elif kind == "pre_bb_vs_limp":
            pos, hc, vc = "BB", 1.0, 1.0
            history = "You posted the big blind. Opponent (small blind) called (limped) to 1 bb."
        else:
            pos, hc = "BB", 1.0
            vc = min(rng.choice([2.0, 2.5, 3.0, 4.0]), S - 1)
            history = f"You posted the big blind. Opponent (small blind) raised to {vc:g} bb."
        hero_stack, villain_stack = S - hc, S - vc
        pot, to_call = hc + vc, vc - hc
        last_raise = max(vc - 1.0, 1.0)
        min_to = vc + last_raise
        max_to = hc + hero_stack
    else:
        street = rng.choice(["flop", "turn", "river"])
        board = [deck.pop() for _ in range(STREET_CARDS[street])]
        pos = rng.choice(["SB", "BB"])
        pot = _r(rng.uniform(2, min(60, S)))
        invested = pot / 2
        hero_stack = villain_stack = max(S - invested, 1.0)
        hc = 0.0
        if kind == "post_no_bet":
            vc = 0.0
            history = f"The pot is {pot:g} bb on the {street}. " + (
                "Opponent checked to you." if pos == "SB" else "You act first."
            )
        else:
            frac = rng.choice([0.25, 0.33, 0.5, 0.75, 1.0, 1.5])
            vc = max(_r(pot * frac), 1.0)
            if kind == "post_short":
                hero_stack = _r(rng.uniform(1, vc), 0.5) if vc > 1 else 1.0
                vc = max(vc, hero_stack)
            villain_stack = max(villain_stack - vc, 0.0)
            history = f"The pot was {pot:g} bb on the {street}. Opponent bets {vc:g} bb."
            pot += vc
        to_call = vc - hc
        min_to = max(2 * vc, 1.0) if vc > 0 else 1.0
        max_to = hc + hero_stack

    if to_call > 0:
        legal["fold"] = True
        legal["call"] = round(min(to_call, hero_stack), 2)
        if min_to < max_to:
            legal["raise"] = [round(min_to, 2), round(max_to, 2)]
    else:
        legal["check"] = True
        if min_to < max_to:
            key = "bet" if street != "preflop" else "raise"
            legal[key] = [round(min_to, 2), round(max_to, 2)]

    return {
        "street": street,
        "hero_position": pos,
        "hero_cards": [card_str(c) for c in hero],
        "board": [card_str(c) for c in board],
        "pot": round(pot, 2),
        "to_call": round(to_call, 2),
        "hero_stack": round(hero_stack, 2),
        "villain_stack": round(villain_stack, 2),
        "hero_street_contrib": round(hc, 2),
        "history": history,
        "legal": legal,
        "kind": kind,
    }


class Legality(Task):
    name = "legality"
    game = "hu"
    level = 0
    description = "Readable answer + legal action + valid bet size in random game states"
    main_metric = "valid"
    higher_is_better = True
    default_n = 200

    def build(self, rng, n):
        return [{"situation": gen_state(rng)} for _ in range(n)]

    def prompt(self, item):
        return render_state(item["situation"]) + "\n(Pick any action you think is reasonable.)"

    def score(self, item, response):
        st = item["situation"]
        act = parse_action(response)
        j = judge(st, act)
        sized = act is not None and act.kind in ("bet", "raise") and j.action in ("bet", "raise")
        return {
            "strict_format": j.strict,
            "parsed": j.parsed,
            "legal_type": j.legal_type,
            "size_ok": j.size_ok if sized else None,
            "valid": j.valid,
            "action": j.action,
        }

    def aggregate(self, scores):
        return {
            "valid": rate(scores, "valid"),
            "strict_format": rate(scores, "strict_format"),
            "parsed": rate(scores, "parsed"),
            "legal_type": rate(scores, "legal_type"),
            "size_ok_when_sizing": rate(scores, "size_ok"),
        }

    def random_response(self, item, rng):
        return f"ANSWER: {random_legal_action(item['situation'], rng)}"

    def oracle_response(self, item):
        lg = item["situation"]["legal"]
        return "ANSWER: check" if lg.get("check") else "ANSWER: call"
