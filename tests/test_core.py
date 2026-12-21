import random
from collections import Counter
from itertools import combinations

import pytest

from poker_evals.cards import cards
from poker_evals.equity import equity_vs_hand, equity_vs_range_river
from poker_evals.evaluator import (
    FLUSH, FULL_HOUSE, HIGH_CARD, PAIR, QUADS, STRAIGHT, STRAIGHT_FLUSH, TRIPS, TWO_PAIR, evaluate,
)
from poker_evals.ranges import ALL_CLASSES, parse_range, range_combos
from poker_evals.state import judge, parse_action


# ---------------------------------------------------------------- reference 5-card evaluator

def _ref5(cs):
    ranks = sorted((c >> 2 for c in cs), reverse=True)
    suits = {c & 3 for c in cs}
    cnt = Counter(ranks)
    groups = sorted(cnt.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    uniq = sorted(set(ranks), reverse=True)
    straight = -1
    if len(uniq) == 5:
        if uniq[0] - uniq[4] == 4:
            straight = uniq[0]
        elif uniq == [12, 3, 2, 1, 0]:
            straight = 3
    flush = len(suits) == 1
    if flush and straight >= 0:
        return (STRAIGHT_FLUSH, straight)
    if groups[0][1] == 4:
        return (QUADS, groups[0][0], groups[1][0])
    if groups[0][1] == 3 and groups[1][1] == 2:
        return (FULL_HOUSE, groups[0][0], groups[1][0])
    if flush:
        return (FLUSH, *ranks)
    if straight >= 0:
        return (STRAIGHT, straight)
    if groups[0][1] == 3:
        return (TRIPS, groups[0][0], groups[1][0], groups[2][0])
    if groups[0][1] == 2 and groups[1][1] == 2:
        return (TWO_PAIR, groups[0][0], groups[1][0], groups[2][0])
    if groups[0][1] == 2:
        return (PAIR, groups[0][0], groups[1][0], groups[2][0], groups[3][0])
    return (HIGH_CARD, *ranks)


def _ref7(cs):
    return max(_ref5(c) for c in combinations(cs, 5))


def test_evaluator_matches_bruteforce_reference():
    rng = random.Random(7)
    for _ in range(20000):
        n = rng.choice([5, 6, 7])
        cs = rng.sample(range(52), n)
        assert evaluate(cs) == _ref7(cs), cs


@pytest.mark.parametrize("hand,cat", [
    ("AsKsQsJsTs2d3c", STRAIGHT_FLUSH),
    ("As2s3s4s5s9d9c", STRAIGHT_FLUSH),
    ("AhAdAcAs2d3c4h", QUADS),
    ("KhKdKc2s2d3c4h", FULL_HOUSE),
    ("KhKdKc2s2d2c4h", FULL_HOUSE),
    ("Ah9h7h4h2hKdKc", FLUSH),
    ("Ah2d3c4s5hKdQc", STRAIGHT),
    ("7h7d7c2s9dJcKh", TRIPS),
    ("7h7d2c2s9dJcJh", TWO_PAIR),
    ("7h7d2c3s9dJcKh", PAIR),
    ("Ah9d7c4s2hJcTh", HIGH_CARD),
])
def test_known_categories(hand, cat):
    assert evaluate(cards(hand))[0] == cat


def test_wheel_loses_to_six_high_straight():
    board = cards("2c3d4h5s Kd")
    assert evaluate(cards("Ah") + board) < evaluate(cards("6h") + board)


# ---------------------------------------------------------------- ranges & equity

def test_range_parsing():
    assert len(ALL_CLASSES) == 169
    assert parse_range("QQ+") == ["AA", "KK", "QQ"]
    assert parse_range("ATs+") == ["AKs", "AQs", "AJs", "ATs"]
    assert set(parse_range("KJ+")) == {"KQs", "KQo", "KJs", "KJo"}
    assert len(range_combos("AA, AKs, AKo")) == 6 + 4 + 12
    assert len(range_combos("AA", dead=cards("Ah"))) == 3
    assert sum(len(range_combos(c)) for c in ALL_CLASSES) == 1326


def test_equity_known_values():
    # set vs overpair on a dry flop, roughly 91% for the set
    eq = equity_vs_hand(cards("7c7d"), cards("AhAs"), cards("7h2c9d"))
    assert 0.88 < eq < 0.94
    # river: exact
    assert equity_vs_range_river(cards("AhAs"), range_combos("KK"), cards("2c3d7h9sJd")) == 1.0


# ---------------------------------------------------------------- action parsing / legality

STATE = {
    "hero_stack": 50.0, "hero_street_contrib": 0.0, "to_call": 5.0,
    "legal": {"fold": True, "check": False, "call": 5.0, "bet": None, "raise": [10.0, 50.0], "allin": True},
}


@pytest.mark.parametrize("text,kind,amount,strict", [
    ("I think... ANSWER: raise 12", "raise", 12.0, True),
    ("**ANSWER: Raise to 12bb**", "raise", 12.0, True),
    ("ANSWER: all-in", "allin", None, True),
    ("ANSWER: shove", "allin", None, True),
    ("I will call.", "call", None, False),
])
def test_parse_action(text, kind, amount, strict):
    a = parse_action(text)
    assert (a.kind, a.amount, a.strict) == (kind, amount, strict)


def test_judge():
    assert judge(STATE, parse_action("ANSWER: raise 12")).valid
    assert not judge(STATE, parse_action("ANSWER: raise 8")).valid  # below min raise
    assert not judge(STATE, parse_action("ANSWER: check")).valid  # facing a bet
    assert judge(STATE, parse_action("ANSWER: raise 50")).action == "allin"
    assert not judge(STATE, parse_action("no idea")).parsed
