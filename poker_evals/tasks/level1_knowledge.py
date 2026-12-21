"""Level 1: poker knowledge with exact, code-computed answers."""

from __future__ import annotations

import random
import re

from ..cards import card_str, cards_str
from ..equity import equity_vs_hand
from ..evaluator import CATEGORY_NAMES, evaluate
from ..stats import mean, rate
from .base import Task, answer_suffix, extract_answer, parse_number


def _deal(rng: random.Random, n: int) -> list[int]:
    return rng.sample(range(52), n)


def _common(correct: bool | None, strict: bool, parsed: bool, **extra) -> dict:
    return {"correct": bool(correct) if parsed else False, "strict_format": strict, "parsed": parsed, **extra}


# --------------------------------------------------------------------------- hand comparison

class HandCompare(Task):
    name = "hand_compare"
    level = 1
    description = "Which of two known hands wins on a complete board"
    main_metric = "accuracy"

    def build(self, rng, n):
        items = []
        for _ in range(n):
            cs = _deal(rng, 9)
            a, b, board = cs[:2], cs[2:4], cs[4:]
            ea, eb = evaluate(a + board), evaluate(b + board)
            gold = "A" if ea > eb else ("B" if eb > ea else "TIE")
            items.append({
                "situation": {"board": cards_str(board), "a": cards_str(a), "b": cards_str(b)},
                "gold": gold,
                "gold_hands": [CATEGORY_NAMES[ea[0]], CATEGORY_NAMES[eb[0]]],
            })
        return items

    def prompt(self, item):
        s = item["situation"]
        return (
            "Texas Hold'em showdown. Each player makes the best 5-card hand from their 2 cards plus the 5 board cards.\n"
            f"Board: {s['board']}\nPlayer A: {s['a']}\nPlayer B: {s['b']}\n"
            "Who wins? Answer A, B, or TIE."
        ) + answer_suffix("<A | B | TIE>")

    @staticmethod
    def _parse(text):
        if not text:
            return None
        t = text.upper()
        if re.search(r"\b(TIE|SPLIT|CHOP|DRAW)\b", t):
            return "TIE"
        m = re.search(r"\b(?:PLAYER\s*)?([AB])\b", t)
        return m.group(1) if m else None

    def score(self, item, response):
        text, strict = extract_answer(response)
        ans = self._parse(text)
        return _common(ans == item["gold"], strict, ans is not None, answer=ans)

    def aggregate(self, scores):
        return {"accuracy": rate(scores, "correct"), "strict_format": rate(scores, "strict_format"),
                "parsed": rate(scores, "parsed")}

    def random_response(self, item, rng):
        return f"ANSWER: {rng.choice(['A', 'B', 'TIE'])}"

    def oracle_response(self, item):
        return f"ANSWER: {item['gold']}"


# --------------------------------------------------------------------------- hand category

_CATEGORY_PATTERNS = [
    (8, r"straight\s*flush|royal"),
    (7, r"four\s*of\s*a\s*kind|quads|4\s*of\s*a\s*kind"),
    (6, r"full\s*house|boat"),
    (5, r"flush"),
    (4, r"straight"),
    (3, r"three\s*of\s*a\s*kind|trips|\bset\b|3\s*of\s*a\s*kind"),
    (2, r"two\s*pairs?|2\s*pairs?"),
    (1, r"\bpair\b|one\s*pair"),
    (0, r"high\s*card|no\s*pair|nothing"),
]


def parse_category(text: str | None) -> int | None:
    if not text:
        return None
    t = text.lower()
    for cat, pat in _CATEGORY_PATTERNS:
        if re.search(pat, t):
            return cat
    return None


class HandCategory(Task):
    name = "hand_category"
    level = 1
    description = "Name the best 5-card hand from 2 hole cards + 5 board cards (balanced over 9 categories)"
    main_metric = "accuracy"
    default_n = 108

    def build(self, rng, n):
        items = []
        for i in range(n):
            target = i % 9
            while True:
                cs = _deal(rng, 7)
                if evaluate(cs)[0] == target:
                    break
            items.append({
                "situation": {"hole": cards_str(cs[:2]), "board": cards_str(cs[2:])},
                "gold": target,
                "gold_name": CATEGORY_NAMES[target],
            })
        rng.shuffle(items)
        return items

    def prompt(self, item):
        s = item["situation"]
        return (
            f"Texas Hold'em. Your cards: {s['hole']}\nBoard: {s['board']}\n"
            "What is the best 5-card hand you can make? Use one of: " + ", ".join(CATEGORY_NAMES) + "."
        ) + answer_suffix("<hand category>")

    def score(self, item, response):
        text, strict = extract_answer(response)
        ans = parse_category(text)
        return _common(ans == item["gold"], strict, ans is not None, answer=ans, gold=item["gold"])

    def aggregate(self, scores):
        out = {"accuracy": rate(scores, "correct"), "strict_format": rate(scores, "strict_format"),
               "parsed": rate(scores, "parsed")}
        for cat, name in enumerate(CATEGORY_NAMES):
            out[f"acc[{name}]"] = rate([s for s in scores if s.get("gold") == cat], "correct")
        return out

    def random_response(self, item, rng):
        return f"ANSWER: {rng.choice(CATEGORY_NAMES)}"

    def oracle_response(self, item):
        return f"ANSWER: {item['gold_name']}"


# --------------------------------------------------------------------------- outs

class Outs(Task):
    name = "outs"
    level = 1
    description = "Count river cards that make you win, with both hands face up on the turn"
    main_metric = "accuracy"

    def build(self, rng, n):
        items = []
        while len(items) < n:
            cs = _deal(rng, 8)
            hero, vil, board = cs[:2], cs[2:4], cs[4:]
            if evaluate(hero + board) >= evaluate(vil + board):
                continue  # hero must be behind on the turn
            dead = set(cs)
            outs = sum(
                1 for c in range(52)
                if c not in dead and evaluate(hero + board + [c]) > evaluate(vil + board + [c])
            )
            items.append({
                "situation": {"hero": cards_str(hero), "villain": cards_str(vil), "board": cards_str(board)},
                "gold": outs,
            })
        return items

    def prompt(self, item):
        s = item["situation"]
        return (
            "Texas Hold'em, turn, both hands are face up.\n"
            f"Your cards: {s['hero']}\nOpponent's cards: {s['villain']}\nBoard (turn): {s['board']}\n"
            "You are currently behind. How many of the 44 unseen cards would give you the winning hand "
            "on the river? (Cards that only tie do not count.)"
        ) + answer_suffix("<integer>")

    def score(self, item, response):
        text, strict = extract_answer(response)
        x = parse_number(text)
        parsed = x is not None
        err = abs(x - item["gold"]) if parsed else None
        return _common(parsed and err < 0.5, strict, parsed, within_1=(err <= 1) if parsed else False,
                       abs_error=err)

    def aggregate(self, scores):
        return {"accuracy": rate(scores, "correct"), "within_1": rate(scores, "within_1"),
                "mae": mean(scores, "abs_error"), "parsed": rate(scores, "parsed"),
                "strict_format": rate(scores, "strict_format")}

    def random_response(self, item, rng):
        return f"ANSWER: {rng.randint(0, 20)}"

    def oracle_response(self, item):
        return f"ANSWER: {item['gold']}"


# --------------------------------------------------------------------------- pot odds

class PotOdds(Task):
    name = "pot_odds"
    level = 1
    description = "Break-even equity needed to call a bet (tolerance +/-1 percentage point)"
    main_metric = "accuracy"
    TOL = 1.0

    def build(self, rng, n):
        items = []
        for _ in range(n):
            p0 = rng.choice([x / 2 for x in range(4, 201)])
            frac = rng.choice([0.25, 0.33, 0.5, 0.66, 0.75, 1.0, 1.25, 1.5, 2.0])
            b = max(round(p0 * frac * 2) / 2, 0.5)
            req = 100 * b / (p0 + 2 * b)
            items.append({"situation": {"pot_before_bet": p0, "bet": b}, "gold": round(req, 2)})
        return items

    def prompt(self, item):
        s = item["situation"]
        p0, b = s["pot_before_bet"], s["bet"]
        return (
            f"Poker. The pot was {p0:g} bb and your opponent bets {b:g} bb, so the pot is now {p0 + b:g} bb. "
            f"You must call {b:g} bb.\n"
            "What is the minimum equity (your chance of winning, in %) you need for the call to break even?"
        ) + answer_suffix("<percentage>")

    def score(self, item, response):
        text, strict = extract_answer(response)
        x = parse_number(text)
        if x is not None and 0 < x < 1 and "%" not in (text or ""):
            x *= 100  # accept 0.25 meaning 25%
        parsed = x is not None
        err = abs(x - item["gold"]) if parsed else None
        return _common(parsed and err <= self.TOL, strict, parsed, abs_error=err)

    def aggregate(self, scores):
        return {"accuracy": rate(scores, "correct"), "mae_pp": mean(scores, "abs_error"),
                "parsed": rate(scores, "parsed"), "strict_format": rate(scores, "strict_format")}

    def random_response(self, item, rng):
        return f"ANSWER: {rng.uniform(5, 50):.1f}%"

    def oracle_response(self, item):
        return f"ANSWER: {item['gold']:.1f}%"


# --------------------------------------------------------------------------- equity

class Equity(Task):
    name = "equity"
    level = 1
    description = "Equity of a known hand vs a known hand on flop/turn (tolerance +/-5 pp)"
    main_metric = "accuracy"
    TOL = 5.0

    def build(self, rng, n):
        items = []
        for _ in range(n):
            nb = rng.choice([3, 4])
            cs = _deal(rng, 4 + nb)
            hero, vil, board = cs[:2], cs[2:4], cs[4:]
            eq = 100 * equity_vs_hand(hero, vil, board)
            items.append({
                "situation": {"hero": cards_str(hero), "villain": cards_str(vil), "board": cards_str(board)},
                "gold": round(eq, 2),
            })
        return items

    def prompt(self, item):
        s = item["situation"]
        street = "flop" if len(s["board"].split()) == 3 else "turn"
        return (
            f"Texas Hold'em, {street}, both hands are face up and all remaining cards will be dealt.\n"
            f"Your cards: {s['hero']}\nOpponent's cards: {s['villain']}\nBoard: {s['board']}\n"
            "What is your equity (chance to win, counting ties as half), in %?"
        ) + answer_suffix("<percentage>")

    def score(self, item, response):
        text, strict = extract_answer(response)
        x = parse_number(text)
        if x is not None and 0 < x < 1 and "%" not in (text or ""):
            x *= 100
        parsed = x is not None
        err = abs(x - item["gold"]) if parsed else None
        return _common(parsed and err <= self.TOL, strict, parsed, abs_error=err)

    def aggregate(self, scores):
        return {"accuracy": rate(scores, "correct"), "mae_pp": mean(scores, "abs_error"),
                "parsed": rate(scores, "parsed"), "strict_format": rate(scores, "strict_format")}

    def random_response(self, item, rng):
        return f"ANSWER: {rng.uniform(0, 100):.0f}%"

    def oracle_response(self, item):
        return f"ANSWER: {item['gold']:.1f}%"
