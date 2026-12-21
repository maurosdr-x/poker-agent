"""6-max evals: betting engine, EV of multiway pots, label balance and run --append."""

import json
import random
from types import SimpleNamespace

import pytest

from poker_evals.__main__ import _task_list
from poker_evals.agents import make_agent
from poker_evals.cards import cards
from poker_evals.evaluator import evaluate
from poker_evals.ranges import range_combos
from poker_evals.runner import build, read_jsonl, run
from poker_evals.table6 import PREFLOP_ORDER, Table, play_hand
from poker_evals.tasks import TASKS
from poker_evals.tasks.sixmax import CELLS, PushFold6Max, _share, ev_call_shove, ev_open_shove, river_share


def _table(**stacks):
    deck = list(range(52))
    random.Random(0).shuffle(deck)
    return Table({p: stacks.get(p, 100.0) for p in PREFLOP_ORDER}, deck)


def test_min_raise_and_call_amounts():
    t = _table()
    assert t.legal("UTG")["raise"] == [2.0, 100.0]
    t.act("UTG", "raise", 3.0)
    assert t.legal("HJ")["raise"] == [5.0, 100.0]  # 3 + the last raise size (2)
    t.act("HJ", "raise", 9.0)
    lg = t.legal("BB")
    assert lg["call"] == 8.0 and lg["raise"] == [15.0, 100.0] and not lg["check"]


def test_big_blind_can_check_a_limped_pot_and_short_stack_can_only_jam():
    t = _table(CO=8.0)
    t.act("UTG", "call")
    assert t.legal("BB")["check"] and t.legal("BB")["raise"] == [2.0, 100.0]
    t.act("HJ", "raise", 5.0)
    lg = t.legal("CO")  # min raise would be 9, more than the 8bb stack
    assert lg["raise"] is None and lg["allin"] and lg["call"] == 5.0


def test_no_raise_when_everybody_else_is_allin():
    t = _table(UTG=10.0)
    t.act("UTG", "raise", 10.0)
    for p in ("HJ", "CO", "BTN", "SB"):
        t.act(p, "fold")
    lg = t.legal("BB")
    assert lg["call"] == 9.0 and lg["raise"] is None and not lg["allin"]


def test_random_hands_keep_chips_and_stay_legal():
    rng = random.Random(5)
    for _ in range(3000):
        stacks = {p: float(rng.choice([8, 20, 60, 100])) for p in PREFLOP_ORDER}
        for st in play_hand(rng, stacks):
            assert st["hero_stack"] > 0 and st["to_call"] >= 0 and st["opponents"]
            behind = st["hero_stack"] + sum(o["stack"] for o in st["opponents"])
            assert st["pot"] + behind <= sum(stacks.values()) + 1e-6
            lg = st["legal"]
            assert lg["check"] != lg["fold"]
            for k in ("bet", "raise"):
                if lg[k]:
                    assert lg[k][0] < lg[k][1] == pytest.approx(st["hero_stack"] + st["hero_street_contrib"])


def test_share_splits_ties():
    assert _share(5, [4, 3]) == 1.0
    assert _share(5, [5, 3]) == 0.5
    assert _share(5, [5, 5]) == pytest.approx(1 / 3)
    assert _share(5, [6, 5]) == 0.0


def test_river_share_matches_bruteforce_three_way():
    board, hero = cards("Ks9d4c2h7s"), cards("KdQd")
    r1, r2 = range_combos("KK, AKs, QJs"), range_combos("K9s, KJo, 77, KQs")
    dead = set(board) | set(hero)
    won = n = 0
    for a in r1:
        for b in r2:
            if len({*a, *b} | dead) != 4 + len(dead):
                continue
            hs = [evaluate([*h, *board]) for h in (hero, a, b)]
            n += 1
            won += (hs[0] == max(hs)) / hs.count(max(hs))
    assert river_share(hero, board, [r1, r2]) == pytest.approx(won / n)


def test_open_shove_ev_known_cases():
    rng = random.Random(1)
    # Only AcAd (1 combo) can call: the button practically always just wins the blinds.
    ev, se = ev_open_shove(cards("AsAh"), "BTN", 10.0, {"SB": "AA", "BB": "AA"}, 4000, rng)
    assert abs(ev - 1.5) < 0.05
    # Everybody always calls: AA wins about half of a 6-way pot of 60bb.
    every = "22+, A2+, K2+, Q2+, J2+, T2+, 92+, 82+, 72+, 62+, 52+, 42+, 32+"
    assert len(range_combos(every)) == 1326
    ev, se = ev_open_shove(cards("AsAh"), "UTG", 10.0, {p: every for p in PREFLOP_ORDER[1:]}, 20000, rng)
    assert abs(ev - (0.492 * 60 - 10)) < 1.0


def test_call_shove_ev_known_case():
    # AA vs KK is about 82%; pot = 2 x 10 + 0.5 dead.
    ev, se = ev_call_shove(cards("AsAh"), 10.0, 0.5, ["KK"], 20000, random.Random(2))
    assert abs(ev - (0.82 * 20.5 - 10)) < 0.3


def test_committed_datasets_are_balanced():
    from poker_evals.runner import DATA_DIR
    for name in ("pushfold_6max", "river_call_6max"):
        items = read_jsonl(DATA_DIR / f"{name}.jsonl")
        for kind in {it["kind"] for it in items}:
            best = [it["best"] for it in items if it["kind"] == kind]
            assert best.count("fold") * 2 == len(best), (name, kind)
    kinds = [it["situation"]["kind"] for it in read_jsonl(DATA_DIR / "legality_6max.jsonl")]
    assert all(kinds.count(c) == len(kinds) // len(CELLS) for c in CELLS)


def test_plan_pairs_labels():
    for n in (10, 160):
        plan = PushFold6Max._plan(n)
        assert len(plan) == n and sum(x[3] == "fold" for x in plan) * 2 == n


def test_default_tasks_are_6max():
    assert "legality_6max" in _task_list(None) and "pushfold" not in _task_list(None)
    assert set(_task_list("all")) == set(TASKS)
    assert _task_list("level2") == ["pushfold_6max", "river_call_6max"]


def test_truncated_answers_are_not_counted_as_answered():
    from poker_evals.runner import answered, task_metrics
    t = TASKS["hand_compare"]

    def row(text, truncated, item={"gold": "A"}):
        return {"score": t.score(item, text), "truncated": truncated}

    rows = [row("ANSWER: A", False), row("ANSWER: B", False), row("so the answer may be A", True), row("", True)]
    assert [answered(r) for r in rows] == [True, True, False, False]
    m = task_metrics(t, rows)
    assert m["answered"]["value"] == 0.5 and m["accuracy_answered"]["value"] == 0.5


def test_rescore_and_compare_on_common_items(tmp_path):
    from poker_evals.runner import compare, rescore
    data, results = tmp_path / "data", tmp_path / "results"
    build(1, data, ["river_call_6max"], {"river_call_6max": 8}, force=False)
    outs = [run(make_agent(SimpleNamespace(agent=a, seed=0)), ["river_call_6max"], data, results, None, 1, 1, a)
            for a in ("oracle", "random")]
    before = (outs[1] / "summary.json").read_text(encoding="utf-8")
    assert rescore(outs[1]) and (outs[1] / "summary.json").read_text(encoding="utf-8") == before
    # an unanswered item leaves the common table
    rows = read_jsonl(outs[1] / "responses.jsonl")
    rows[0]["score"]["valid"] = False
    (outs[1] / "responses.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    text = compare([o / "summary.json" for o in outs], None)
    assert "| river_call_6max | ev_loss_pct_pot ↓ | 7 |" in text


def test_append_keeps_other_tasks(tmp_path):
    data, results = tmp_path / "data", tmp_path / "results"
    names = ["hand_compare", "river_call_6max"]
    build(1, data, names, {n: 4 for n in names}, force=False)
    oracle = make_agent(SimpleNamespace(agent="oracle", seed=0))
    for n in names:
        out = run(oracle, [n], data, results, None, 1, 1, "o", append=True)
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert set(s["tasks"]) == set(names) == set(s["datasets"])
    assert len(read_jsonl(out / "responses.jsonl")) == 8
    with pytest.raises(SystemExit):
        run(make_agent(SimpleNamespace(agent="random", seed=0)), names, data, results, None, 1, 1, "o", append=True)
