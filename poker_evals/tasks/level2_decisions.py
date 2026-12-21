"""Level 2: decision quality, measured as EV lost versus the best action.

Both tasks give the opponent's strategy explicitly, so the best action is computable:
  - pushfold:   SB all-in or fold vs a known BB calling range (preflop)
  - river_call: call or fold vs a known river betting range
"""

from __future__ import annotations

import random
from collections import defaultdict
from itertools import combinations

from ..cards import card_str
from ..equity import equity_vs_range_mc, equity_vs_range_river
from ..evaluator import evaluate
from ..ranges import ALL_CLASSES, class_combos, format_range, hand_class, range_combos
from ..state import judge, parse_action, render_state
from ..stats import mean, rate
from .base import Task
from .level0_legality import random_legal_action

# Fixed BB calling ranges by effective stack (approximate, deliberately not Nash:
# the eval measures the best response to the range shown in the prompt).
CALL_RANGES = {
    3: "22+, A2+, K2+, Q2+, J2+, T2+, 92s+, 95o+, 82s+, 85o+, 72s+, 75o+, 62s+, 64o+, 52s+, 54o, 42s+, 32s",
    4: "22+, A2+, K2+, Q2+, J2s+, J5o+, T5s+, T7o+, 95s+, 97o+, 85s+, 87o, 74s+, 64s+, 54s",
    5: "22+, A2+, K2+, Q2s+, Q5o+, J5s+, J8o+, T7s+, T8o+, 97s+, 98o, 87s",
    6: "22+, A2+, K2s+, K4o+, Q5s+, Q8o+, J7s+, J9o+, T8s+, T9o, 98s",
    8: "22+, A2+, K2s+, K7o+, Q8s+, Q9o+, J8s+, JTo, T8s+",
    10: "22+, A2s+, A3o+, K5s+, K9o+, Q9s+, QTo+, J9s+, T9s",
    12: "22+, A2s+, A5o+, K7s+, KTo+, Q9s+, QJo, J9s+, T9s",
    15: "22+, A2s+, A7o+, K9s+, KJo+, QTs+, QJo, JTs",
}
STACKS = [3, 4, 5, 6, 8, 10, 12, 15]


def call_range_for(stack: float) -> str:
    key = max(k for k in CALL_RANGES if k <= stack)
    return CALL_RANGES[key]


class _DecisionTask(Task):
    game = "hu"
    higher_is_better = False

    def prompt(self, item):
        return render_state(item["situation"], extra=item["extra"])

    def score(self, item, response):
        st = item["situation"]
        act = parse_action(response)
        j = judge(st, act)
        evs = item["ev"]
        if j.valid and j.action in evs:
            ev, valid = evs[j.action], True
        else:
            ev, valid = min(evs.values()), False  # unreadable/illegal answers get the worst EV
        best = max(evs.values())
        loss = best - ev
        out = {
            "valid": valid,
            "strict_format": j.strict,
            "correct": valid and j.action == item["best"],
            "correct_clear": (valid and j.action == item["best"]) if not item["close"] else None,
            "ev_loss": loss,
            "action": j.action,
        }
        if "pot_facing" in item:
            out["ev_loss_pct_pot"] = 100 * loss / item["pot_facing"]
        return out

    def random_response(self, item, rng):
        return f"ANSWER: {random_legal_action(item['situation'], rng)}"

    def oracle_response(self, item):
        return f"ANSWER: {item['best']}"


# --------------------------------------------------------------------------- push / fold

class PushFold(_DecisionTask):
    name = "pushfold"
    level = 2
    description = "SB shove-or-fold at 3-15bb vs a known BB calling range; EV loss in bb/hand"
    main_metric = "ev_loss"
    default_n = 120
    MC_SAMPLES = 30000
    SCREEN_SAMPLES = 1500

    @staticmethod
    def _ev_shove(S: float, p_call: float, eq: float) -> float:
        # BB folds -> SB wins the 1bb blind; BB calls -> all-in for S each.
        return (1 - p_call) * 1.0 + p_call * (eq * 2 * S - S)

    def build(self, rng, n):
        items = []
        for i in range(n):
            # Balance gold labels 50/50 within every stack depth, otherwise "always shove" scores high.
            target = "allin" if i % 2 == 0 else "fold"
            S = float(STACKS[(i // 2) % len(STACKS)])
            for _attempt in range(20000):
                hero = rng.sample(range(52), 2)
                rstr = call_range_for(S)
                live = range_combos(rstr, dead=hero)
                p_call = len(live) / 1225  # C(50, 2) possible BB hands
                eq, _ = equity_vs_range_mc(hero, live, [], self.SCREEN_SAMPLES, rng)
                if ("allin" if self._ev_shove(S, p_call, eq) > -0.5 else "fold") != target:
                    continue
                eq, se = equity_vs_range_mc(hero, live, [], self.MC_SAMPLES, rng)
                ev_shove = self._ev_shove(S, p_call, eq)
                ev_fold = -0.5
                best = "allin" if ev_shove > ev_fold else "fold"
                if best == target:
                    break
            else:
                raise RuntimeError(f"no '{target}' spot found at {S}bb; check CALL_RANGES")
            se_ev = p_call * 2 * S * se
            situation = {
                "street": "preflop",
                "hero_position": "SB",
                "hero_cards": [card_str(c) for c in hero],
                "board": [],
                "pot": 1.5,
                "to_call": 0.5,
                "hero_stack": S - 0.5,
                "villain_stack": S - 1.0,
                "hero_street_contrib": 0.5,
                "history": "You posted the small blind (0.5 bb), opponent posted the big blind (1 bb). Action is on you.",
                "legal": {"fold": True, "check": False, "call": None, "bet": None, "raise": None, "allin": True},
            }
            items.append({
                "situation": situation,
                "extra": (
                    f"Effective stacks: {S:g} bb. In this exercise you may only fold or go all-in.\n"
                    f"If you go all-in, your opponent calls ONLY with these hands and folds everything else: {rstr}"
                ),
                "hand_class": hand_class(*hero),
                "stack": S,
                "call_range": rstr,
                "p_call": round(p_call, 4),
                "equity_when_called": round(eq, 4),
                "ev": {"fold": ev_fold, "allin": round(ev_shove, 4)},
                "ev_se": round(se_ev, 4),
                "best": best,
                "close": abs(ev_shove - ev_fold) < max(0.05, 2 * se_ev),
            })
        return items

    def aggregate(self, scores):
        return {
            "ev_loss": mean(scores, "ev_loss"),
            "accuracy": rate(scores, "correct"),
            "accuracy_clear_spots": rate(scores, "correct_clear"),
            "valid": rate(scores, "valid"),
            "strict_format": rate(scores, "strict_format"),
        }


# --------------------------------------------------------------------------- river call

def _class_strengths(board: list[int]) -> dict[str, float]:
    """Mean strength percentile (0 = worst, 1 = best) of each hand class on this board."""
    dead = set(board)
    combos = [c for c in combinations(range(52), 2) if c[0] not in dead and c[1] not in dead]
    scored = sorted(combos, key=lambda c: evaluate([c[0], c[1], *board]))
    pct = {c: i / (len(scored) - 1) for i, c in enumerate(scored)}
    acc: dict[str, list[float]] = defaultdict(list)
    for c, p in pct.items():
        acc[hand_class(*c)].append(p)
    return {k: sum(v) / len(v) for k, v in acc.items()}


def _build_river_range(board: list[int], rng: random.Random) -> list[str]:
    strengths = _class_strengths(board)
    ordered = sorted(strengths, key=strengths.get, reverse=True)
    n_total = sum(len(range_combos([c], board)) for c in ordered)
    value_target = rng.uniform(0.06, 0.20) * n_total
    bluff_target = value_target * rng.uniform(0.15, 1.0)
    value, nv = [], 0
    for c in ordered:
        if nv >= value_target:
            break
        value.append(c)
        nv += len(range_combos([c], board))
    bluffs, nb = [], 0
    for c in reversed(ordered):
        if nb >= bluff_target or c in value:
            break
        bluffs.append(c)
        nb += len(range_combos([c], board))
    chosen = set(value) | set(bluffs)
    return [c for c in ALL_CLASSES if c in chosen]


class RiverCall(_DecisionTask):
    name = "river_call"
    level = 2
    description = "Call or fold a river bet vs a known betting range; EV loss in % of the pot"
    main_metric = "ev_loss_pct_pot"
    default_n = 120

    def build(self, rng, n):
        items = []
        while len(items) < n:
            target = "call" if len(items) % 2 == 0 else "fold"  # balance gold labels 50/50
            board = rng.sample(range(52), 5)
            classes = _build_river_range(board, rng)
            combos = [c for cls in classes for c in class_combos(cls)]
            # pick a hero hand that makes the decision non-trivial
            for _ in range(200):
                hero = rng.sample([c for c in range(52) if c not in board], 2)
                try:
                    eq = equity_vs_range_river(hero, combos, board)
                except ValueError:
                    continue
                if 0.05 <= eq <= 0.8:
                    break
            else:
                continue
            p0 = rng.choice([x / 2 for x in range(8, 121)])
            frac = rng.choice([0.33, 0.5, 0.75, 1.0, 1.5])
            bet = max(round(p0 * frac * 2) / 2, 1.0)
            stack = round(bet + rng.uniform(5, 100))
            ev_call = eq * (p0 + 2 * bet) - bet
            if ("call" if ev_call > 0 else "fold") != target:
                continue
            pot_facing = p0 + bet
            situation = {
                "street": "river",
                "hero_position": "BB",
                "hero_cards": [card_str(c) for c in hero],
                "board": [card_str(c) for c in board],
                "pot": pot_facing,
                "to_call": bet,
                "hero_stack": float(stack),
                "villain_stack": float(stack - bet),
                "hero_street_contrib": 0.0,
                "history": f"The pot is {p0:g} bb on the river. You checked, opponent bets {bet:g} bb.",
                "legal": {"fold": True, "check": False, "call": bet, "bet": None, "raise": None, "allin": False},
            }
            items.append({
                "situation": situation,
                "extra": (
                    "In this exercise you may only fold or call.\n"
                    "Assume your opponent bets here with exactly these hands (every combo equally likely, "
                    f"minus cards you can see): {format_range(classes)}"
                ),
                "villain_range": classes,
                "equity_vs_range": round(eq, 4),
                "required_equity": round(bet / (p0 + 2 * bet), 4),
                "ev": {"fold": 0.0, "call": round(ev_call, 4)},
                "best": "call" if ev_call > 0 else "fold",
                "pot_facing": pot_facing,
                "close": abs(ev_call) < 0.02 * pot_facing,
            })
        return items

    def aggregate(self, scores):
        return {
            "ev_loss_pct_pot": mean(scores, "ev_loss_pct_pot"),
            "ev_loss": mean(scores, "ev_loss"),
            "accuracy": rate(scores, "correct"),
            "accuracy_clear_spots": rate(scores, "correct_clear"),
            "valid": rate(scores, "valid"),
            "strict_format": rate(scores, "strict_format"),
        }
