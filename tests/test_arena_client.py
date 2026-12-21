import ast
import json
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from poker_arena import client as client_module
from poker_arena.bots import BOTS
from poker_arena.client import ArenaClient, ArenaError, create_session

KEY = "pk_super_secret"


# ---------------------------------------------------------------- bots


def turn_state(hand, number):
    """The turn state of PROTOCOL.md, built from an engine Hand."""
    from poker_arena import engine

    seat, legal = hand.actor, hand.legal()

    def player(s):
        return {
            "seat": s,
            "name": f"p{s}",
            "position": engine.position_of(s, hand.button),
            "stack": hand.stacks[s],
            "street_bet": hand.street_bets[s],
            "folded": hand.folded[s],
            "all_in": hand.stacks[s] == 0 and not hand.folded[s],
            "profit": 0,
        }

    me = player(seat)
    return {
        "status": "your_turn",
        "decision_id": f"h{number}-a{len(hand.history)}",
        "seconds_left": 10.0,
        "hand": number,
        "hands_total": 100,
        "small_blind": engine.SB,
        "big_blind": engine.BB,
        "button": hand.button,
        "street": hand.street,
        "board": list(hand.board),
        "pot": hand.pot,
        "to_call": legal["call"] or 0,
        "hero": {k: me[k] for k in ("seat", "name", "position", "stack", "street_bet", "profit")}
        | {"cards": list(hand.hole[seat])},
        "legal": legal,
        "players": [player(s) for s in range(engine.SEATS)],
        "history": list(hand.history),
        "last_hand": None,
    }


def is_legal(legal, action, amount):
    if action == "raise":
        span = legal["raise"]
        return span is not None and type(amount) is int and span["min"] <= amount <= span["max"]
    return amount is None and (legal["call"] is not None if action == "call" else legal[action] is True)


@pytest.mark.parametrize("lineup", [["random"] * 6, ["tight"] * 6, ["tight", "caller", "random"] * 2])
def test_bots_are_always_legal_and_fast(lineup):
    engine = pytest.importorskip("poker_arena.engine")
    rng = random.Random(7)
    spent, decisions, no_raise, streets = 0.0, 0, 0, set()
    for number in range(1, 121):
        hand = engine.Hand((number - 1) % 6, engine.new_deck(rng))
        while not hand.done:
            state = turn_state(hand, number)
            frozen = json.dumps(state)
            t = time.perf_counter()
            action, amount = BOTS[lineup[hand.actor]](state, rng)
            spent += time.perf_counter() - t
            assert json.dumps(state) == frozen, "bots must not change the state"
            assert is_legal(state["legal"], action, amount), (action, amount, state["legal"])
            decisions += 1
            no_raise += state["legal"]["raise"] is None
            streets.add(state["street"])
            hand.apply(action, amount)
        assert sum(hand.result()["net"]) == 0
    assert spent / decisions < 0.005
    assert streets == {"preflop", "flop", "turn", "river"}
    if "caller" in lineup:
        assert no_raise > 0  # the raise-is-null case really happened


def bare_state(cards, position="UTG", history=(), board=(), call=100, raise_=(200, 10_000), street_bet=0):
    return {
        "street": {0: "preflop", 3: "flop", 4: "turn", 5: "river"}[len(board)],
        "board": list(board),
        "big_blind": 100,
        "pot": 150 + (call or 0),
        "to_call": call or 0,
        "hero": {"seat": 0, "position": position, "cards": cards, "stack": 10_000, "street_bet": street_bet},
        "legal": {
            "fold": bool(call),
            "check": not call,
            "call": call,
            "raise": raise_ and {"min": raise_[0], "max": raise_[1]},
        },
        "players": [{"seat": s, "folded": s > 1} for s in range(6)],
        "history": list(history),
    }


def test_tight_makes_sensible_choices():
    tight, rng = BOTS["tight"], random.Random(1)
    assert tight(bare_state(["Ah", "Ad"]), rng)[0] == "raise"
    assert tight(bare_state(["7h", "2d"]), rng) == ("fold", None)
    assert tight(bare_state(["7h", "2d"], "BB", call=None), rng) == ("check", None)
    board = ["Qs", "7h", "2c"]
    assert tight(bare_state(["Qd", "Qh"], board=board, call=None), rng)[0] == "raise"
    assert tight(bare_state(["4d", "3h"], board=["Qs", "Kh", "9c"], call=150), rng) == ("fold", None)
    # Facing an all-in: no raise available.
    assert tight(bare_state(["Qd", "Qh"], board=board, raise_=None), rng) == ("call", None)


@pytest.mark.parametrize("name", sorted(BOTS))
def test_bots_without_a_legal_raise(name):
    rng = random.Random(3)
    for cards in (["Ah", "Ad"], ["7h", "2d"], ["Kh", "Qh"]):
        for board in ([], ["Qs", "7h", "2c"], ["Qs", "7s", "2c", "Jh", "Th"]):
            for call in (None, 100, 10_000):
                state = bare_state(cards, board=board, call=call, raise_=None)
                for _ in range(10):
                    assert is_legal(state["legal"], *BOTS[name](state, rng))


# ---------------------------------------------------------------- client against a fake server


def error(code, message="msg", **extra):
    return {"detail": {"code": code, "message": message, **extra}}


TURN = {"status": "your_turn", "decision_id": "h1-a1", "legal": {"fold": True, "check": False, "call": 100, "raise": None}}
DONE = {"status": "finished", "standings": []}
OK_DONE = (200, {"accepted": True, "applied": {"action": "fold"}, "next": DONE})


class FakeArena:
    """Answers with scripted (status, body) pairs, in order, and records the requests.

    status None drops the connection without an answer.
    """

    def __init__(self, *script):
        self.script, self.requests = list(script), []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def handle_any(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                fake.requests.append(
                    (self.command, self.path, json.loads(raw) if raw else None, self.headers.get("Authorization"))
                )
                status, body = fake.script.pop(0) if fake.script else (200, DONE)
                if status is None:
                    self.close_connection = True
                    return
                data = json.dumps(body).encode()
                self.send_response(status)
                if 300 <= status < 400:
                    self.send_header("Location", body)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = handle_any

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()

    def actions(self):
        return [(body["action"], body["amount"]) for _, path, body, _ in self.requests if "/api/action" in path]


def play(fake, decide, **kwargs):
    events = []
    final = ArenaClient(fake.url, KEY, **kwargs).play(decide, events.append)
    assert final == DONE
    return [e["type"] for e in events], events


def test_play_uses_the_turn_returned_by_act():
    second = {**TURN, "decision_id": "h1-a2"}
    with FakeArena((200, TURN), (200, {"accepted": True, "applied": {}, "next": second}), OK_DONE) as fake:
        answers = iter(["call", ("raise", 650)])
        kinds, _ = play(fake, lambda state: next(answers))
    assert kinds == ["action", "action", "finished"]
    assert fake.actions() == [("call", None), ("raise", 650)]
    assert [r[0] for r in fake.requests] == ["GET", "POST", "POST"]  # no extra poll
    assert fake.requests[1][1] == "/api/action?wait=25"
    assert all(r[3] == f"Bearer {KEY}" and KEY not in r[1] for r in fake.requests)


def test_null_next_and_lobby_keep_polling():
    script = [(200, {"status": "lobby"}), (200, TURN), (200, {"accepted": True, "applied": {}, "next": None})]
    with FakeArena(*script, (200, {"status": "waiting"}), (200, DONE)) as fake:
        play(fake, lambda state: "fold")
    assert [r[0] for r in fake.requests] == ["GET", "GET", "POST", "GET", "GET"]


def test_retries_5xx_and_dropped_connections():
    with FakeArena((503, {}), (None, None), (200, TURN), (500, {}), OK_DONE) as fake:
        kinds, _ = play(fake, lambda state: "fold")
    assert kinds == ["retry", "retry", "retry", "action", "finished"]


def test_gives_up_when_the_server_is_gone():
    with FakeArena() as fake:
        url = fake.url
    with pytest.raises(ArenaError) as e:
        ArenaClient(url, KEY, retry_seconds=0.3).play(lambda state: "fold", lambda event: None)
    assert e.value.code == "connection_error"


def test_stale_decision_just_continues():
    with FakeArena((200, TURN), (409, error("stale_decision")), (200, DONE)) as fake:
        kinds, _ = play(fake, lambda state: "fold")
    assert kinds == ["stale_decision", "finished"]
    assert len(fake.actions()) == 1


def test_illegal_action_asks_again_then_falls_back():
    seen = []

    def decide(state):
        seen.append(state.get("error"))
        return "raise", 5

    bad = (422, error("illegal_action", "raise minimo 200", legal={**TURN["legal"], "check": True}))
    with FakeArena((200, TURN), bad, bad, OK_DONE) as fake:
        kinds, _ = play(fake, decide)
    assert seen == [None, "raise minimo 200"]
    assert fake.actions() == [("raise", 5), ("raise", 5), ("check", None)]
    assert kinds == ["illegal_action", "illegal_action", "action", "finished"]


@pytest.mark.parametrize("broken", [lambda state: 1 / 0, lambda state: None, lambda state: ("raise", "muito")])
def test_decide_failure_folds_and_is_reported(broken):
    with FakeArena((200, TURN), OK_DONE) as fake:
        kinds, _ = play(fake, broken)
    assert fake.actions() == [("fold", None)]
    assert kinds == ["decide_error", "action", "finished"]


def test_default_report_goes_to_stderr_without_the_key(capsys):
    def decide(state):
        raise RuntimeError(f"boom {KEY}")

    with FakeArena((200, {**TURN, "legal": {**TURN["legal"], "check": True}}), OK_DONE) as fake:
        arena = ArenaClient(fake.url, KEY)
        arena.play(decide)
    captured = capsys.readouterr()
    assert "boom" in captured.err and captured.out == ""
    assert KEY not in captured.err and KEY not in repr(arena)
    assert fake.actions() == [("check", None)]


def test_auth_errors_and_redirects_are_not_retried():
    with FakeArena((401, error("unauthorized", "chave invalida")), (302, "http://127.0.0.1:1/evil")) as fake:
        arena = ArenaClient(fake.url, KEY)
        with pytest.raises(ArenaError, match="chave invalida"):
            arena.turn(0)
        with pytest.raises(ArenaError) as e:
            arena.turn(0)
    assert e.value.code == "redirect"
    assert len(fake.requests) == 2


def test_creating_a_session_is_never_repeated():
    with FakeArena((500, {})) as fake:
        with pytest.raises(ArenaError):
            create_session(fake.url, "maria")
    assert len(fake.requests) == 1


def test_client_is_a_standalone_file():
    tree = ast.parse(Path(client_module.__file__).read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            modules.add(node.module.split(".")[0])
    assert modules <= set(sys.stdlib_module_names)


# ---------------------------------------------------------------- end to end


def test_demo_against_the_real_server(capsys):
    pytest.importorskip("poker_arena.engine")
    pytest.importorskip("poker_arena.server")
    from poker_arena.__main__ import main

    assert main(["demo", "--hands", "8"]) == 0, capsys.readouterr()
    out = capsys.readouterr().out
    assert "8 mãos" in out and "0 timeouts" in out
