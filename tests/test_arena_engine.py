"""poker_arena.engine: rules, accounting and showdowns of one 6-max hand."""

import copy
import random

import pytest

from poker_arena.engine import BB, POSITIONS, SB, SEATS, STACK, Hand, IllegalAction, new_deck, position_of
from poker_evals.cards import cards
from poker_evals.evaluator import evaluate

pytestmark = pytest.mark.filterwarnings("error")  # PokerKit warns about dubious operations
TOTAL = SEATS * STACK

# With button 0: seat 1 = SB, 2 = BB, 3 = UTG, 4 = HJ, 5 = CO.
HOLES = ["2c7d", "KcKd", "AhAd", "QcQd", "3c8d", "4c9d"]
BOARD = "2h5s9cJdTh"


def deck_of(holes=HOLES, board=BOARD):
    text = "".join(holes) + board
    return [text[i : i + 2] for i in range(0, len(text), 2)]


def play(hand, *actions):
    for a in actions:
        hand.apply(*a) if isinstance(a, tuple) else hand.apply(a)
    return hand


def snapshot(hand):
    return copy.deepcopy(
        (hand.actor, hand.done, hand.street, hand.board, hand.hole, hand.pot, hand.stacks,
         hand.street_bets, hand.folded, hand.history, hand.legal(), len(hand._state.operations))
    )


def test_new_deck():
    deck = new_deck()
    assert len(deck) == len(set(deck)) == 52
    assert sorted(cards(deck)) == list(range(52))
    assert new_deck(random.Random(1)) == new_deck(random.Random(1)) != new_deck(random.Random(2))


@pytest.mark.parametrize("button", range(SEATS))
def test_blinds_positions_and_cards(button):
    deck = new_deck(random.Random(button))
    hand = Hand(button, deck)
    sb, bb, utg = ((button + i) % SEATS for i in (1, 2, 3))
    assert [position_of((button + i) % SEATS, button) for i in range(SEATS)] == list(POSITIONS)
    assert hand.hole == [deck[2 * s : 2 * s + 2] for s in range(SEATS)]
    assert hand.history == [
        {"street": "preflop", "seat": sb, "position": "SB", "action": "post_sb", "amount": 50, "all_in": False},
        {"street": "preflop", "seat": bb, "position": "BB", "action": "post_bb", "amount": 100, "all_in": False},
    ]
    assert [hand.street_bets[s] for s in (sb, bb)] == [SB, BB] and sum(hand.street_bets) == hand.pot == 150
    assert hand.stacks == [STACK - b for b in hand.street_bets]
    assert (hand.actor, hand.street, hand.board, hand.done) == (utg, "preflop", [], False)
    # Order of action: UTG HJ CO BTN SB BB preflop, then from the SB.
    order = []
    for action in ["call"] * 5 + ["check"] * 7:
        order.append(position_of(hand.actor, button))
        hand.apply(action)
    assert order == ["UTG", "HJ", "CO", "BTN", "SB", "BB", "SB", "BB", "UTG", "HJ", "CO", "BTN"]
    assert (hand.street, hand.board) == ("turn", deck[12:16])


def test_legal_and_min_raise_preflop():
    hand = Hand(0, deck_of())
    assert hand.legal() == {"fold": True, "check": False, "call": 100, "raise": {"min": 200, "max": 10_000}}
    entry = hand.apply("raise", 300)
    assert entry == {"street": "preflop", "seat": 3, "position": "UTG", "action": "raise", "amount": 300, "all_in": False}
    assert hand.legal() == {"fold": True, "check": False, "call": 300, "raise": {"min": 500, "max": 10_000}}
    play(hand, ("raise", 1000), "fold", "fold")  # raise size 700
    assert hand.legal() == {"fold": True, "check": False, "call": 950, "raise": {"min": 1700, "max": 10_000}}
    assert hand.apply("call")["amount"] == 950  # chips added, not the total


def test_legal_and_min_raise_postflop():
    hand = play(Hand(0, deck_of()), "fold", "fold", "fold", "fold", "call", "check")
    assert (hand.street, hand.actor, hand.street_bets, hand.pot) == ("flop", 1, [0] * 6, 200)
    assert hand.legal() == {"fold": False, "check": True, "call": None, "raise": {"min": 100, "max": 9900}}
    assert hand.apply("bet", 150)["action"] == "raise"
    assert hand.legal() == {"fold": True, "check": False, "call": 150, "raise": {"min": 300, "max": 9900}}
    hand.apply("raise", 500)
    assert hand.legal() == {"fold": True, "check": False, "call": 350, "raise": {"min": 850, "max": 9900}}
    hand.apply("call")
    assert (hand.street, hand.pot, hand.legal()["raise"]) == ("turn", 1200, {"min": 100, "max": 9400})


def test_all_in_below_the_minimum_raise():
    hand = play(Hand(0, deck_of()), ("raise", 6000))
    assert hand.legal()["raise"] == {"min": 10_000, "max": 10_000}
    assert hand.apply("raise", 10_000)["all_in"] is True
    assert hand.legal() == {"fold": True, "check": False, "call": 10_000, "raise": None}
    play(hand, "fold", "fold", "fold", "fold")
    assert hand.legal() == {"fold": True, "check": False, "call": 4000, "raise": None}


def test_big_blind_option():
    hand = play(Hand(0, deck_of()), "call", "fold", "fold", "fold", "call")
    assert (hand.actor, hand.street) == (2, "preflop")
    assert hand.legal() == {"fold": False, "check": True, "call": None, "raise": {"min": 200, "max": 10_000}}
    raised = copy.deepcopy(hand)
    raised.apply("raise", 400)
    assert (raised.street, raised.actor) == ("preflop", 3)
    hand.apply("check")
    assert (hand.street, hand.actor) == ("flop", 1)


def test_walk():
    hand = play(Hand(0, deck_of()), *["fold"] * 5)
    assert (hand.done, hand.actor, hand.street, hand.board) == (True, None, "preflop", [])
    assert hand.result() == {"net": [0, -50, 50, 0, 0, 0], "winners": [2], "showdown": {}, "board": []}
    assert hand.pot == 100 and sum(hand.stacks) == TOTAL
    assert hand.legal() == {"fold": False, "check": False, "call": None, "raise": None}
    with pytest.raises(IllegalAction):
        hand.apply("check")


def test_showdown_shows_everybody_including_losers():
    hand = play(Hand(0, deck_of()), "fold", "fold", "fold", "call", "call", "check")
    play(hand, *["check"] * 9)
    board = ["2h", "5s", "9c", "Jd", "Th"]
    assert hand.result() == {
        "net": [-100, -100, 200, 0, 0, 0],
        "winners": [2],
        "showdown": {"0": ["2c", "7d"], "1": ["Kc", "Kd"], "2": ["Ah", "Ad"]},
        "board": board,
    }
    assert (hand.street, hand.board, hand.pot) == ("river", board, 300)


def test_result_needs_a_finished_hand():
    with pytest.raises(RuntimeError):
        Hand(0, deck_of()).result()


def test_split_pot_with_odd_chip():
    # UTG and HJ both hold ace-king; the BB calls 201 preflop and folds the flop, so the pot is odd.
    holes = ["2c7d", "3d8h", "4c9d", "AhKd", "AcKs", "4d8c"]
    hand = play(Hand(0, deck_of(holes, "AdKc5s5h9s")), ("raise", 201), "call", "fold", "fold", "fold", "call")
    play(hand, "check", ("bet", 100), "call", "fold", *["check"] * 4)
    assert hand.pot == 853
    assert hand.result()["net"] == [0, -50, -201, 126, 125, 0]  # odd chip: first winner after the button
    assert hand.result()["winners"] == [3, 4]


def test_split_pot_between_blinds_has_winners_with_zero_net():
    holes = ["2c7d", "AhKd", "AcKs", "3d8h", "4c9d", "4d8c"]
    hand = play(Hand(0, deck_of(holes, "AdKc5s5h9s")), *["fold"] * 4, "allin", "call")
    assert hand.result()["net"] == [0] * 6
    assert hand.result()["winners"] == [1, 2]


def test_uncalled_bet_is_returned():
    hand = play(Hand(0, deck_of()), ("raise", 300), "fold", "fold", "fold", "fold", "call")
    play(hand, "check", "allin", "fold")
    assert hand.result() == {"net": [0, -50, -300, 350, 0, 0], "winners": [3], "showdown": {}, "board": hand.board}
    assert (hand.pot, hand.street, len(hand.board)) == (650, "flop", 3)
    assert hand.stacks[3] == 10_350


def test_multiway_all_in_with_dead_money():
    # UTG opens and folds to the shoves: 300 + SB 50 are dead.
    hand = play(Hand(0, deck_of()), ("raise", 300), "allin", "fold", "allin", "fold", "allin")
    assert not hand.done and hand.pot == 30_350 and hand.board == []
    assert hand.history[-2]["action"] == "fold" and hand.history[-1]["action"] == "call" and hand.history[-1]["all_in"]
    hand.apply("fold")
    result = hand.result()
    assert result["net"] == [-10_000, -50, 20_350, -300, -10_000, 0]
    assert result["winners"] == [2] and set(result["showdown"]) == {"0", "2", "4"}
    assert result["board"] == ["2h", "5s", "9c", "Jd", "Th"] and hand.pot == 30_350


def test_illegal_actions_leave_the_state_unchanged():
    preflop = Hand(0, deck_of())
    flop = play(Hand(0, deck_of()), "call", "call", "call", "call", "call", "check")
    facing_all_in = play(Hand(0, deck_of()), "allin")
    over = play(Hand(0, deck_of()), *["fold"] * 5)
    bad_amounts = [None, True, 200.0, "200", 199, 10_001, 0, -200, float("nan"), [200]]
    cases = [(preflop, "check", None), (flop, "fold", None), (flop, "call", None)]
    cases += [(preflop, a, x) for a in ("raise", "bet") for x in bad_amounts]
    cases += [(facing_all_in, "raise", 10_000), (facing_all_in, "check", None)]
    cases += [(preflop, a, None) for a in ("", "FOLD", "post_bb", None, 3, ["fold"])]
    cases += [(over, a, 200) for a in ("fold", "check", "call", "raise", "allin")]
    for hand, action, amount in cases:
        before = snapshot(hand)
        with pytest.raises(IllegalAction) as error:
            hand.apply(action, amount)
        assert str(error.value)
        assert snapshot(hand) == before, (action, amount)


@pytest.mark.parametrize("button, deck", [(6, deck_of()), (True, deck_of()), (0, deck_of()[:16]), (0, ["Ah"] * 52)])
def test_bad_setup(button, deck):
    with pytest.raises(ValueError):
        Hand(button, deck)


def expected_net(hand):
    """Independent payout: best hand by poker_evals takes the pot, from contributions read off the history."""
    put, street_put, street = [0] * SEATS, [0] * SEATS, "preflop"
    for e in hand.history:
        if e["street"] != street:
            street, street_put = e["street"], [0] * SEATS
        added = (e["amount"] - street_put[e["seat"]]) if e["action"] == "raise" else (e["amount"] or 0)
        put[e["seat"]] += added
        street_put[e["seat"]] += added
    top = max(put)
    if put.count(top) == 1:  # uncalled part
        put[put.index(top)] = sorted(put)[-2]
    live = [s for s in range(SEATS) if not hand.folded[s]]
    if len(live) > 1:
        assert all(put[s] == max(put) for s in live)  # equal stacks: there are never side pots
        score = {s: evaluate(cards(hand.hole[s] + hand.board)) for s in live}
        winners = [s for s in live if score[s] == max(score.values())]
    else:
        winners = live
    share, odd = divmod(sum(put), len(winners))
    first = min(winners, key=lambda s: (s - hand.button - 1) % SEATS)  # odd chips: first after the button
    net = [share * (s in winners) + odd * (s == first) - put[s] for s in range(SEATS)]
    return net, winners, sum(put)


def test_fuzz_random_hands():
    rng = random.Random(2024)
    seen = {"showdown": 0, "fold": 0, "split": 0, "odd": 0, "all_in_runout": 0}
    for n in range(2000):
        deck = new_deck(rng)
        hand = Hand(n % SEATS, deck)
        looseness = rng.choice([0.05, 0.3, 0.8])  # chance of folding to a bet / being aggressive
        while not hand.done:
            seat, legal, pot, stacks = hand.actor, hand.legal(), hand.pot, hand.stacks
            assert pot + sum(stacks) == TOTAL and not hand.folded[seat] and stacks[seat] > 0
            assert legal["check"] != legal["fold"] == (legal["call"] is not None)
            options = [("fold", None)] * legal["fold"] + [("check", None)] * legal["check"]
            options += [("call", None)] * (legal["call"] is not None)
            if legal["raise"]:
                low, high = legal["raise"]["min"], legal["raise"]["max"]
                assert hand.street_bets[seat] < low <= high == hand.street_bets[seat] + stacks[seat]
                options += [("raise", a) for a in (low, high, rng.randint(low, high), min(high, low + rng.randint(0, 300)))]
                options.append(("allin", None))
                for amount in (low - 1, high + 1):
                    with pytest.raises(IllegalAction):
                        hand.apply("raise", amount)
            if n % 25 == 0:  # every legal option is accepted, not only the one that gets played
                for option in options:
                    copy.deepcopy(hand).apply(*option)
            quiet = [o for o in options if o[0] in ("check", "call")]
            action, amount = rng.choice(options if rng.random() < looseness else quiet)
            entry = hand.apply(action, amount)
            assert entry == hand.history[-1] and entry["seat"] == seat
            assert entry["all_in"] == (action not in ("fold", "check") and hand._put_in[seat] == STACK)
        result = hand.result()
        net, winners, pot = expected_net(hand)
        assert (result["net"], result["winners"], hand.pot) == (net, winners, pot)
        assert sum(result["net"]) == 0 and sum(hand.stacks) == TOTAL and not any(hand.street_bets)
        live = [s for s in range(SEATS) if not hand.folded[s]]
        assert result["showdown"] == ({str(s): deck[2 * s : 2 * s + 2] for s in live} if len(live) > 1 else {})
        assert result["board"] == hand.board == deck[12 : 12 + len(hand.board)]
        assert len(live) == 1 or len(hand.board) == 5
        seen["showdown" if len(live) > 1 else "fold"] += 1
        seen["split"] += len(winners) > 1
        seen["odd"] += pot % len(winners) > 0
        seen["all_in_runout"] += len(live) > 1 and hand.history[-1]["street"] != "river"
    assert min(seen.values()) > 10, seen
