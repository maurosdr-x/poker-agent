"""6-max versions of the legality and decision evals (the game the project targets).

As in the heads-up tasks, every opponent's range is given in the prompt, so the best action is computable:
  - legality_6max:   random 6-max states (limps, 3-bets, multiway pots, all-ins)
  - pushfold_6max:   open-shove from any seat, or call a shove from the big blind (2 or 3 players)
  - river_call_6max: last to act on the river vs a bettor, half of the time with a third player who called
"""

from __future__ import annotations

import random

from ..cards import card_str
from ..evaluator import evaluate
from ..ranges import ALL_CLASSES, class_combos, format_range, hand_class, range_combos
from ..stats import mean, rate
from ..table6 import POSTFLOP_ORDER, PREFLOP_ORDER, play_hand
from .level0_legality import Legality
from .level2_decisions import _build_river_range, _class_strengths, _DecisionTask

# --------------------------------------------------------------------------- legality

CELLS = ["pre_unraised", "pre_vs_raise", "pre_vs_3bet", "post_free_2way", "post_free_multi",
         "post_vs_bet_2way", "post_vs_bet_multi", "post_vs_raise", "call_is_allin"]


def _cell(st: dict) -> str:
    if st["to_call"] >= st["hero_stack"]:
        return "call_is_allin"
    if st["street"] == "preflop":
        return {0: "pre_unraised", 1: "pre_vs_raise"}.get(st["n_raises"], "pre_vs_3bet")
    if st["n_raises"] >= 2:
        return "post_vs_raise"
    side = "multi" if len(st["opponents"]) > 1 else "2way"
    return f"post_free_{side}" if st["to_call"] == 0 else f"post_vs_bet_{side}"


class Legality6Max(Legality):
    name = "legality_6max"
    game = "6max"
    description = "Readable answer + legal action + valid bet size in random 6-max states"
    default_n = 198

    def build(self, rng, n):
        items = []
        for i in range(n):
            want, found = CELLS[i % len(CELLS)], []
            while not found:
                if rng.random() < 0.5:
                    s = float(rng.choice([20, 40, 60, 100, 150, 200]))
                    stacks = {p: s for p in PREFLOP_ORDER}
                else:
                    stacks = {p: float(rng.choice([8, 15, 25, 40, 60, 100, 150])) for p in PREFLOP_ORDER}
                found = [s for s in play_hand(rng, stacks) if _cell(s) == want]
            items.append({"situation": {**rng.choice(found), "kind": want}})
        return items


# --------------------------------------------------------------------------- shared

def _share(h, others) -> float:
    """Share of the pot won by strength `h` against the other strengths (ties split)."""
    if h < max(others):
        return 0.0
    return 1.0 / (1 + sum(v == h for v in others))


def _mean_se(total: float, total_sq: float, n: int) -> tuple[float, float]:
    m = total / n
    return m, (max(total_sq / n - m * m, 0.0) / n) ** 0.5


class _SixMaxDecision(_DecisionTask):
    game = "6max"

    def score(self, item, response):
        return {**super().score(item, response), "kind": item["kind"]}

    def aggregate(self, scores):
        out = {}
        if any("ev_loss_pct_pot" in s for s in scores):
            out["ev_loss_pct_pot"] = mean(scores, "ev_loss_pct_pot")
        out["ev_loss"] = mean(scores, "ev_loss")
        for metric, key in [("accuracy", "correct"), ("accuracy_clear_spots", "correct_clear"),
                            ("valid", "valid"), ("strict_format", "strict_format")]:
            out[metric] = rate(scores, key)
        for kind in sorted({s["kind"] for s in scores}):
            out[f"acc[{kind}]"] = rate([s for s in scores if s["kind"] == kind], "correct")
        return out

    def random_response(self, item, rng):
        return f"ANSWER: {rng.choice(sorted(item['ev']))}"


# --------------------------------------------------------------------------- preflop all-in

# Ranges from tight to loose. Approximate and fixed on purpose: the eval measures the best response
# to the range written in the prompt, not an equilibrium strategy.
CALL_LEVELS = [
    "TT+, AQs+, AKo",
    "88+, AJs+, AQo+",
    "77+, ATs+, AJo+, KQs",
    "55+, A8s+, ATo+, KJs+, KQo",
    "33+, A4s+, A8o+, KTs+, KJo+, QJs",
    "22+, A2s+, A5o+, K8s+, KTo+, QTs+, QJo, JTs",
    "22+, A2+, K5s+, K8o+, Q8s+, QTo+, J9s+, JTo, T9s",
    "22+, A2+, K2s+, K5o+, Q5s+, Q8o+, J7s+, J9o+, T8s+, T9o, 98s",
    "22+, A2+, K2+, Q2s+, Q5o+, J4s+, J7o+, T6s+, T8o+, 96s+, 98o, 86s+, 76s",
]
# Calling level facing a shove from each seat, by stack. Calibrated so that shoving is profitable with
# some hands and losing with others everywhere (with tight callers, any two cards are a shove at 5bb).
CALL_LEVEL = {
    "UTG": {5: 4, 8: 2, 10: 1, 12: 1, 15: 0},
    "HJ": {5: 4, 8: 3, 10: 2, 12: 1, 15: 1},
    "CO": {5: 5, 8: 3, 10: 3, 12: 2, 15: 1},
    "BTN": {5: 6, 8: 5, 10: 4, 12: 3, 15: 3},
    "SB": {5: 7, 8: 7, 10: 7, 12: 6, 15: 5},
}
SHOVE_LEVELS = [
    "66+, A9s+, AJo+, KJs+, KQo",
    "44+, A7s+, ATo+, KTs+, KQo, QJs",
    "22+, A2s+, A8o+, K9s+, KJo+, QTs+, QJo, JTs",
    "22+, A2+, K6s+, K9o+, Q8s+, QTo+, J8s+, JTo, T8s+, 98s",
    "22+, A2+, K2+, Q5s+, Q8o+, J7s+, J9o+, T7s+, T9o, 97s+, 87s",
]
STACKS = [5, 8, 10, 12, 15]
POSTED = {"SB": 0.5, "BB": 1.0}


def _call_range(opener: str, caller: str, stack: float) -> str:
    """The big blind calls one level wider because it already has 1 bb in the pot."""
    lvl = CALL_LEVEL[opener][int(stack)] + (caller == "BB")
    return CALL_LEVELS[min(lvl, len(CALL_LEVELS) - 1)]


def ev_open_shove(hero: list[int], hero_pos: str, stack: float, ranges: dict[str, str], samples: int,
                  rng: random.Random) -> tuple[float, float]:
    """(EV, standard error) in bb vs the start of the hand. Players behind call independently."""
    deck = [c for c in range(52) if c not in hero]
    behind = [(p, {frozenset(c) for c in range_combos(r)}) for p, r in ranges.items()]
    blinds = {p: x for p, x in POSTED.items() if p != hero_pos}
    k = len(behind)
    total = total_sq = 0.0
    for _ in range(samples):
        cs = rng.sample(deck, 2 * k + 5)
        callers = [i for i, (_, combos) in enumerate(behind) if frozenset(cs[2 * i: 2 * i + 2]) in combos]
        if not callers:
            x = sum(blinds.values())
        else:
            board, names = cs[-5:], {behind[i][0] for i in callers}
            pot = stack * (1 + len(callers)) + sum(v for p, v in blinds.items() if p not in names)
            x = _share(evaluate(hero + board), [evaluate(cs[2 * i: 2 * i + 2] + board) for i in callers]) * pot - stack
        total += x
        total_sq += x * x
    return _mean_se(total, total_sq, samples)


def ev_call_shove(hero: list[int], stack: float, dead_money: float, ranges: list[str], samples: int,
                  rng: random.Random) -> tuple[float, float]:
    """(EV, standard error) of calling all-in, closing the action, vs players holding exactly `ranges`."""
    live = [range_combos(r, dead=hero) for r in ranges]
    deck = [c for c in range(52) if c not in hero]
    pot = stack * (1 + len(ranges)) + dead_money
    total = total_sq = 0.0
    n = 0
    while n < samples:
        hands = [rng.choice(r) for r in live]
        used = {c for h in hands for c in h}
        if len(used) < 2 * len(hands):
            continue  # two players cannot hold the same card: redraw everybody
        board = rng.sample([c for c in deck if c not in used], 5)
        x = _share(evaluate(hero + board), [evaluate([*h, *board]) for h in hands]) * pot - stack
        total += x
        total_sq += x * x
        n += 1
    return _mean_se(total, total_sq, n)


class PushFold6Max(_SixMaxDecision):
    name = "pushfold_6max"
    level = 2
    description = "6-max preflop all-in decisions at 5-15bb vs known ranges, 2 to 6 players; EV loss in bb/hand"
    main_metric = "ev_loss"
    default_n = 160
    MC_SAMPLES = 60000
    SCREEN_SAMPLES = 1500
    MAX_GAP = 0.25  # skip hands where one action is better by more than this share of the stack (too obvious)

    @staticmethod
    def _plan(n: int) -> list[tuple]:
        """60% open-shoves, 20% calls vs one player, 20% vs two. Every (seat, stack) cell appears as an
        allin/fold pair, so neither 'always all-in' nor 'always fold' scores well."""
        grids = {
            "open-shove": [(p, S) for S in STACKS for p in PREFLOP_ORDER[:5]],
            "call-2way": [(p, S) for S in STACKS for p in PREFLOP_ORDER[:5]],
            "call-3way": [(p, S) for S in STACKS for p in PREFLOP_ORDER[:4]],
        }
        calls = round(n * 0.1)
        pairs = {"open-shove": (n + 1) // 2 - 2 * calls, "call-2way": calls, "call-3way": calls}
        plan = []
        for kind, m in pairs.items():
            grid = grids[kind]
            for j in range(m):
                pos, stack = grid[j * len(grid) // m] if m <= len(grid) else grid[j % len(grid)]
                plan += [(kind, pos, float(stack), target) for target in ("allin", "fold")]
        return plan[:n]

    def build(self, rng, n):
        return [self._build_one(rng, *spec) for spec in self._plan(n)]

    def _build_one(self, rng, kind, pos, stack, target):
        i = PREFLOP_ORDER.index(pos)
        dead_money = 0.0
        if kind == "open-shove":
            hero_pos = pos
            ranges = {p: _call_range(pos, p, stack) for p in PREFLOP_ORDER[i + 1:]}
        else:
            hero_pos = "BB"
            ranges = {pos: SHOVE_LEVELS[i]}
            if kind == "call-3way":
                caller = rng.choice(PREFLOP_ORDER[i + 1: 5])
                ranges[caller] = _call_range(pos, caller, stack)
            dead_money = 0.0 if "SB" in ranges else 0.5
        posted = POSTED.get(hero_pos, 0.0)
        ev_fold = 0.0 - posted

        def ev(hero, samples):
            if kind == "open-shove":
                return ev_open_shove(hero, pos, stack, ranges, samples, rng)
            return ev_call_shove(hero, stack, dead_money, list(ranges.values()), samples, rng)

        for _ in range(5000):
            hero = rng.sample(range(52), 2)
            gap = ev(hero, self.SCREEN_SAMPLES)[0] - ev_fold
            if (gap > 0) != (target == "allin") or abs(gap) > self.MAX_GAP * stack:
                continue
            ev_in, se = ev(hero, self.MC_SAMPLES)
            # skip hands whose label the simulation cannot tell apart from a tie
            if abs(ev_in - ev_fold) > 2.5 * se and (ev_in > ev_fold) == (target == "allin"):
                break
        else:
            raise RuntimeError(f"no {target!r} spot found for {kind} {pos} {stack}bb")

        if kind == "open-shove":
            acts = [f"{p} folds" for p in PREFLOP_ORDER[:i]]
            opponents = [{"pos": p, "stack": stack - POSTED.get(p, 0.0)} for p in ranges]
            pot, to_call, legal_call = 1.5, 1.0 - posted, None
            extra = (
                f"Everyone started the hand with {stack:g} bb. In this exercise you may only fold or go all-in.\n"
                "If you go all-in, each player behind you calls ONLY with the hands below (no matter what the "
                "others do) and folds everything else:\n"
                + "\n".join(f"- {p} calls with: {r}" for p, r in ranges.items()))
        else:
            acts = [f"{p} goes all-in for {stack:g}" if p == pos
                    else f"{p} calls all-in for {stack:g}" if p in ranges else f"{p} folds"
                    for p in PREFLOP_ORDER[:5]]
            opponents = [{"pos": p, "stack": 0.0} for p in ranges]
            pot, to_call = stack * len(ranges) + dead_money + 1.0, stack - 1.0
            legal_call = to_call
            extra = (
                f"Everyone started the hand with {stack:g} bb. In this exercise you may only fold or call all-in.\n"
                "Assume these ranges (every combo equally likely, minus cards you can see):\n"
                + "\n".join(f"- {p} {'goes all-in' if p == pos else 'calls'} with exactly: {r}"
                            for p, r in ranges.items()))
        return {
            "situation": {
                "game": "6max",
                "street": "preflop",
                "hero_position": hero_pos,
                "hero_cards": [card_str(c) for c in hero],
                "board": [],
                "pot": pot,
                "to_call": to_call,
                "hero_stack": stack - posted,
                "villain_stack": max(o["stack"] for o in opponents),
                "opponents": opponents,
                "hero_street_contrib": posted,
                "history": "Preflop: " + ", ".join([*acts, "action is on you."]),
                "legal": {"fold": True, "check": False, "call": legal_call, "bet": None, "raise": None, "allin": True},
            },
            "extra": extra,
            "kind": kind,
            "hand_class": hand_class(*hero),
            "stack": stack,
            "ranges": ranges,
            "ev": {"fold": ev_fold, "allin": round(ev_in, 4)},
            "ev_se": round(se, 4),
            "best": target,
            "close": abs(ev_in - ev_fold) < 0.1,
        }


# --------------------------------------------------------------------------- river call

def river_share(hero: list[int], board: list[int], ranges: list[list[tuple[int, int]]]) -> float:
    """Exact expected share of the pot at showdown vs one or two opponents' ranges."""
    dead = set(hero) | set(board)
    h = evaluate(hero + board)
    live = [[(c, evaluate([*c, *board])) for c in r if c[0] not in dead and c[1] not in dead] for r in ranges]
    if any(not r for r in live):
        raise ValueError("range is empty after card removal")
    if len(live) == 1:
        return sum(_share(h, [v]) for _, v in live[0]) / len(live[0])
    won = total = 0.0
    for a, va in live[0]:
        for b, vb in live[1]:
            if a[0] in b or a[1] in b:
                continue
            total += 1
            if va <= h and vb <= h:
                won += _share(h, [va, vb])
    if not total:
        raise ValueError("ranges are incompatible")
    return won / total


def _caller_range(board: list[int], rng: random.Random) -> list[str]:
    """Medium-strong hands: good enough to call a river bet, usually not the nuts."""
    strengths = _class_strengths(board)
    lo = rng.uniform(0.70, 0.84)
    hi = lo + rng.uniform(0.06, 0.12)
    return [c for c in ALL_CLASSES if lo <= strengths.get(c, -1) <= hi]


class RiverCall6Max(_SixMaxDecision):
    name = "river_call_6max"
    level = 2
    description = ("Call or fold a river bet, last to act, vs one bettor (plus a caller in half the spots); "
                   "EV loss in % of the pot")
    main_metric = "ev_loss_pct_pot"
    default_n = 120

    def build(self, rng, n):
        items = []
        while len(items) < n:
            i = len(items)
            item = self._try_one(rng, target="call" if i % 2 == 0 else "fold", threeway=i % 4 >= 2)
            if item:
                items.append(item)
        return items

    @staticmethod
    def _try_one(rng, target, threeway):
        board = rng.sample(range(52), 5)
        classes = [_build_river_range(board, rng)]
        if threeway:
            classes.append(_caller_range(board, rng))
            if not classes[1]:
                return None
        combos = [[c for cls in r for c in class_combos(cls)] for r in classes]
        p0 = rng.choice([x / 2 for x in range(10, 121)])
        bet = max(round(p0 * rng.choice([0.33, 0.5, 0.75, 1.0, 1.5]) * 2) / 2, 1.0)
        final_pot = p0 + bet * (1 + len(classes))
        deck = [c for c in range(52) if c not in board]
        for _ in range(60):
            hero = rng.sample(deck, 2)
            try:
                share = river_share(hero, board, combos)
            except ValueError:
                continue
            ev_call = share * final_pot - bet
            if 0.03 <= share <= 0.8 and abs(ev_call) > 1e-6 and (ev_call > 0) == (target == "call"):
                break
        else:
            return None

        seats = sorted(rng.sample(POSTFLOP_ORDER, 1 + len(classes)), key=POSTFLOP_ORDER.index)
        b = rng.randrange(len(seats))
        line = seats[b:] + seats[:b]  # bettor, (caller,) hero: hero closes the action
        bettor, hero_pos = line[0], line[-1]
        hist = ["you check" if p == hero_pos else f"{p} checks" for p in seats[:b]]
        hist += [f"{bettor} bets {bet:g}"] + [f"{p} calls {bet:g}" for p in line[1:-1]]
        stack = float(round(bet + rng.uniform(5, 100)))
        opponents = [{"pos": p, "stack": stack - bet} for p in line[:-1]]
        pot_facing = p0 + bet * len(classes)
        return {
            "situation": {
                "game": "6max",
                "street": "river",
                "hero_position": hero_pos,
                "hero_cards": [card_str(c) for c in hero],
                "board": [card_str(c) for c in board],
                "pot": pot_facing,
                "to_call": bet,
                "hero_stack": stack,
                "villain_stack": stack - bet,
                "opponents": opponents,
                "hero_street_contrib": 0.0,
                "history": f"The pot was {p0:g} bb going into the river. River: {', '.join(hist)}, action is on you.",
                "legal": {"fold": True, "check": False, "call": bet, "bet": None, "raise": None, "allin": False},
            },
            "extra": (
                "In this exercise you may only fold or call, and your decision closes the action.\n"
                "Assume these ranges (every combo equally likely, minus cards you can see):\n"
                + "\n".join(f"- {p} {'bets' if p == bettor else 'calls'} with exactly: {format_range(r)}"
                            for p, r in zip(line, classes))),
            "kind": "3way" if threeway else "2way",
            "ranges": classes,
            "share_vs_ranges": round(share, 4),
            "required_share": round(bet / final_pot, 4),
            "ev": {"fold": 0.0, "call": round(ev_call, 4)},
            "best": target,
            "pot_facing": pot_facing,
            "close": abs(ev_call) < 0.02 * pot_facing,
        }
