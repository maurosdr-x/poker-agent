"""Decision log and hindsight equity (PROTOCOL.md "Decision log and equity (history tab)")."""
import asyncio
import json
import random
import re
import sqlite3
from contextlib import asynccontextmanager

import httpx
import pytest
import uvicorn
from mcp.client import Client

from poker_arena import analysis, bots, engine
from poker_arena.analysis import equity, timeline
from poker_arena.server import create_app

STRATEGIES = dict(bots.BOTS)
DECISION_KEYS = {"decision_id", "seat", "name", "player", "channel", "street", "history_index", "pot", "to_call",
                 "legal", "opened_ms", "delivered_ms", "deliveries", "received", "received_text", "attempts",
                 "result", "timeout", "think_ms"}
POINT_KEYS = {"after", "kind", "street", "board", "pot", "live", "equity", "exact"}


# ---------------------------------------------------------------- helpers

@asynccontextmanager
async def serving(tmp_path, **options):
    """Over a real socket, because the MCP client needs one."""
    app = create_app(tmp_path / "arena.db", rate_limit_per_minute=None, **options)
    srv = uvicorn.Server(uvicorn.Config(app, port=0, log_level="warning"))
    task = asyncio.create_task(srv.serve())
    while not srv.started:
        await asyncio.sleep(0.01)
    url = f"http://127.0.0.1:{srv.servers[0].sockets[0].getsockname()[1]}"
    try:
        async with httpx.AsyncClient(base_url=url, timeout=30) as http:
            yield app, url, http
    finally:
        srv.should_exit = True
        await task


@asynccontextmanager
async def in_process(tmp_path, **options):
    app = create_app(tmp_path / "arena.db", rate_limit_per_minute=None, **options)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
            yield app, http


def bearer(key):
    return {"Authorization": f"Bearer {key}"}


async def lobby(http, names, hands):
    host = (await http.post("/api/sessions", json={"name": names[0], "hands": hands})).json()
    keys = [host["player_key"]]
    for name in names[1:]:
        keys.append((await http.post(f"/api/sessions/{host['session_code']}/join", json={"name": name})).json()
                    ["player_key"])
    return host["session_code"], keys


async def start(http, code, key):
    r = await http.post(f"/api/sessions/{code}/start", headers=bearer(key))
    assert r.status_code == 200, r.text


async def get_log(http, code, n):
    r = await http.get(f"/api/sessions/{code}/hands/{n}/log")
    assert r.status_code == 200, r.text
    return r.json()


def passive(legal):
    return "check" if legal["check"] else "call"


async def api_player(http, key, on_turn=None):
    """Plays check/call over HTTP until the match is over. on_turn(turn) may do extra calls first."""
    t = (await http.get("/api/turn?wait=5", headers=bearer(key))).json()
    while t["status"] != "finished":
        if t["status"] != "your_turn":
            t = (await http.get("/api/turn?wait=5", headers=bearer(key))).json()
            continue
        if on_turn:
            await on_turn(t)
        body = {"decision_id": t["decision_id"], "action": passive(t["legal"]), "amount": None}
        r = await http.post("/api/action?wait=5", json=body, headers=bearer(key))
        assert r.status_code == 200, r.text
        t = r.json()["next"]


def check_decisions(log, seats):
    """Contract checks that hold for every decision. seats: {seat: "api" | "mcp" | "bot"} of the expected channel."""
    hand, decisions = log["hand"], log["decisions"]
    history = hand["history"]
    assert [d["history_index"] for d in decisions] == list(range(2, len(history)))       # blinds are not decisions
    opened = [d["opened_ms"] for d in decisions]
    assert opened == sorted(opened) and all(type(x) is int and x >= 0 for x in opened)
    for d in decisions:
        assert set(d) == DECISION_KEYS
        entry = history[d["history_index"]]
        assert d["result"] == entry and (d["seat"], d["street"]) == (entry["seat"], entry["street"])
        assert d["name"] == hand["players"][d["seat"]]["name"]
        accepted = [a for a in d["attempts"] if a["result"] == "accepted"]
        assert len(accepted) <= 1
        for a in d["attempts"]:
            assert set(a) == {"ms", "action", "amount", "result", "message"} and type(a["ms"]) is int
            assert (a["message"] is None) == (a["result"] == "accepted")
        if d["received"] is not None:      # the situation at the moment of the decision
            assert (d["received"]["pot"], d["received"]["to_call"], d["received"]["legal"]) == (
                d["pot"], d["to_call"], d["legal"])
            assert d["received"]["history"] == history[:d["history_index"]]
            assert d["received"]["hero"]["seat"] == d["seat"]
        kind = seats[d["seat"]]
        if kind == "bot":
            assert (d["player"], d["channel"], d["decision_id"], d["deliveries"], d["delivered_ms"]) == (
                "bot", "bot", None, 1, 0)
            assert "status" not in d["received"] and d["received_text"] is None
        else:
            assert d["player"] == "agent" and re.fullmatch(r"h\d+-a\d+", d["decision_id"])
        if not d["timeout"] and accepted:
            assert d["think_ms"] == accepted[0]["ms"]
            assert passive(d["legal"]) == entry["action"] or kind == "bot"
        else:
            assert d["think_ms"] is None


def check_equity(log):
    """Every equity point against the contract and the hand record."""
    hand, points = log["hand"], log["equity"]
    history, board = hand["history"], hand["board"]
    assert all(set(p) == POINT_KEYS for p in points)
    kinds = [p["kind"] for p in points]
    deals = {0: 0, 3: 1, 4: 2, 5: 3}[len(board)]
    assert kinds[0] == "start" and kinds[-1] == "end" and kinds.count("start") == kinds.count("end") == 1
    assert kinds.count("action") == len(history) - 2 and kinds.count("deal") == deals
    assert [p["after"] for p in points if p["kind"] != "deal"] == list(range(1, len(history))) + [len(history) - 1]
    folded = set()
    for p in points:
        if p["after"] is not None and history[p["after"]]["action"] == "fold":
            folded.add(history[p["after"]]["seat"])
        assert p["live"] == [s not in folded for s in range(6)]
        assert p["board"] == board[:analysis.BOARD_SIZE[p["street"]]]
        live = [e for s, e in enumerate(p["equity"]) if p["live"][s]]
        assert all(e is None for s, e in enumerate(p["equity"]) if not p["live"][s])       # folded: null
        assert all(0 <= e <= 1 for e in live) and abs(sum(live) - 1) < 1e-9
        if p["kind"] == "deal":
            assert p["after"] is None
        if len(p["board"]) >= 3 or len(live) == 1 or p["kind"] == "end":
            assert p["exact"] is True
        else:
            assert p["exact"] is False
    end = points[-1]
    assert {s for s, e in enumerate(end["equity"]) if e} == set(hand["winners"])
    paid = put_in(history)
    for seat, share in enumerate(end["equity"]):
        if share is not None:       # the share of the awarded pot is what the seat got back
            assert round(share * end["pot"]) == hand["net"][seat] + paid[seat]
    if len(hand["winners"]) == 1:
        assert end["equity"][hand["winners"][0]] == 1.0


def put_in(history):
    """Chips each seat put in the awarded pot (uncalled chips returned)."""
    total, bets, street = [0] * 6, [0] * 6, "preflop"
    for h in history:
        if h["street"] != street:
            street, bets = h["street"], [0] * 6
        added = h["amount"] - bets[h["seat"]] if h["action"] == "raise" else h["amount"] or 0
        total[h["seat"]] += added
        bets[h["seat"]] += added
    called = sorted(total)[-2]
    return [min(x, called) for x in total]


# ---------------------------------------------------------------- the match

def test_log_of_a_match_with_api_mcp_and_bots(tmp_path, monkeypatch):
    monkeypatch.setattr(bots, "BOTS", {"caller": STRATEGIES["caller"], "tight": STRATEGIES["tight"]})

    async def run():
        async with serving(tmp_path, decision_seconds=5.0) as (app, url, http), Client(url + "/mcp") as client:
            code, (alice, bob) = await lobby(http, ["alice", "bob"], hands=3)
            await start(http, code, alice)
            notes = {"first": None, "stale": None, "seen": {}}

            async def alice_turn(t):
                if notes["first"] is None:       # hand 1 is running: its log is not readable yet
                    notes["first"] = t["decision_id"]
                    for n in (1, 2, 9999, -1):
                        r = await http.get(f"/api/sessions/{code}/hands/{n}/log")
                        assert r.status_code == 404 and r.json()["detail"]["code"] == "hand_not_found"
                    again = (await http.get("/api/turn?wait=0", headers=bearer(alice))).json()
                    assert again["decision_id"] == t["decision_id"]
                    r = await http.post("/api/action", headers=bearer(alice),
                                        json={"decision_id": t["decision_id"], "action": "raise", "amount": 101})
                    assert r.status_code == 422
                previous = notes["seen"].get(t["hand"])
                if previous and notes["stale"] is None:       # the old id of this same hand: stale
                    notes["stale"] = previous
                    r = await http.post("/api/action", headers=bearer(alice),
                                        json={"decision_id": previous, "action": "FOLD", "amount": [1, 2]})
                    assert r.status_code == 409
                notes["seen"][t["hand"]] = t["decision_id"]

            async def bob_plays():
                texts, text = {}, (await client.call_tool("wait_for_turn", {"player_key": bob})).content[0].text
                while "FINISHED" not in text:
                    if "YOUR TURN" in text:
                        decision = re.search(r"decision_id: (\S+)", text)[1]
                        texts[decision] = text
                        legal = re.search(r"Legal: (.*)", text)[1]
                        args = {"player_key": bob, "decision_id": decision,
                                "action": "check" if "check" in legal else "call"}
                        text = (await client.call_tool("act", args)).content[0].text
                    else:
                        text = (await client.call_tool("wait_for_turn", {"player_key": bob})).content[0].text
                return texts

            _, texts = await asyncio.gather(api_player(http, alice, alice_turn), bob_plays())
            assert notes["stale"] is not None

            logs = [await get_log(http, code, n) for n in (1, 2, 3)]
            hands = (await http.get(f"/api/sessions/{code}/hands")).json()["hands"]
            assert [log["hand"] for log in logs] == hands and "decisions" not in hands[0]
            seats = {0: "api", 1: "mcp", 2: "bot", 3: "bot", 4: "bot", 5: "bot"}
            decisions = [d for log in logs for d in log["decisions"]]
            for log in logs:
                check_decisions(log, seats)
                check_equity(log)

            for d in decisions:
                if d["seat"] == 0:
                    assert (d["channel"], d["received_text"], d["timeout"]) == ("api", None, False)
                    assert d["received"]["status"] == "your_turn"
                    assert d["received"]["decision_id"] == d["decision_id"]
                elif d["seat"] == 1:
                    assert (d["channel"], d["timeout"], d["deliveries"]) == ("mcp", False, 1)
                    assert d["received_text"] == texts[d["decision_id"]]
                    assert d["received"]["decision_id"] == d["decision_id"] and d["received"]["seconds_left"] > 4
                    assert [a["result"] for a in d["attempts"]] == ["accepted"]
                    assert d["attempts"][0]["action"] == d["result"]["action"]

            first = next(d for d in decisions if d["decision_id"] == notes["first"])
            assert first["deliveries"] == 2 and 0 <= first["delivered_ms"] < 1000
            assert [(a["result"], a["action"], a["amount"]) for a in first["attempts"]][:2] == [
                ("illegal", "raise", 101), ("accepted", passive(first["legal"]), None)]
            assert "101" in first["attempts"][0]["message"]
            assert first["attempts"][0]["ms"] <= first["attempts"][1]["ms"] == first["think_ms"]
            stale = next(d for d in decisions if d["decision_id"] == notes["stale"])
            assert [(a["result"], a["action"], a["amount"]) for a in stale["attempts"]][-1] == (
                "stale", "FOLD", [1, 2])

            # Concurrent first requests share one computation; afterwards it comes from SQLite.
            db = sqlite3.connect(tmp_path / "arena.db")
            db.execute("UPDATE hand_logs SET equity = NULL WHERE code = ?", (code,))
            db.commit()
            again = await asyncio.gather(*[get_log(http, code, 2) for _ in range(3)])
            assert again[0] == again[1] == again[2] == logs[1]        # same seed, same preflop values
            assert db.execute("SELECT COUNT(*) FROM hand_logs WHERE code = ? AND equity IS NOT NULL",
                              (code,)).fetchone()[0] == 1
            # A hand saved before the decision log existed.
            db.execute("DELETE FROM hand_logs WHERE code = ? AND number = 3", (code,))
            db.commit()
            old = await get_log(http, code, 3)
            assert old["decisions"] == [] and old["equity"] == logs[2]["equity"]

            dump = "\n".join(db.iterdump())
            db.close()
            for key in (alice, bob):        # no player key is ever stored or returned
                assert key not in dump and key not in json.dumps(logs) and key not in json.dumps(texts)
            assert (await http.get("/api/sessions/ZZZZZZ/hands/1/log")).json()["detail"]["code"] == "not_found"
    asyncio.run(run())


def test_log_of_timeouts_and_away(tmp_path):
    async def run():
        async with in_process(tmp_path, decision_seconds=0.2, away_seconds=0.05) as (app, http):
            code, (alice, bob) = await lobby(http, ["alice", "bob"], hands=6)       # bob never connects
            await start(http, code, alice)
            s = app.state.arena.sessions[code]
            t = (await http.get("/api/turn?wait=5", headers=bearer(alice))).json()     # BTN, after three bots
            assert t["hand"] == 1
            async with asyncio.timeout(5):
                while not (s.decision and s.decision.seat == 1):       # alice timed out; bob (SB) is waited for
                    await asyncio.sleep(0.01)
            assert s.hands_played == 0
            r = await http.post("/api/action", headers=bearer(alice),
                                json={"decision_id": t["decision_id"], "action": "call"})
            assert r.status_code == 409
            await api_player(http, alice)

            logs = [await get_log(http, code, n) for n in range(1, 7)]
            seats = {0: "api", 1: "api", **{seat: "bot" for seat in range(2, 6)}}
            for log in logs:
                check_decisions(log, seats)
                check_equity(log)
            first = logs[0]["decisions"][3]
            assert first["decision_id"] == t["decision_id"] and first["received"]["decision_id"] == t["decision_id"]
            assert (first["channel"], first["timeout"], first["think_ms"], first["deliveries"]) == ("api", True, None, 1)
            assert first["result"]["action"] == "fold"
            assert [(a["result"], a["action"]) for a in first["attempts"]] == [("stale", "call")]
            assert first["attempts"][0]["ms"] >= 150

            mine = [d for log in logs for d in log["decisions"] if d["seat"] == 1]
            assert len(mine) >= 6
            for d in mine:       # never delivered: the server played (timeout, then away)
                assert (d["channel"], d["timeout"], d["received"], d["received_text"]) == ("auto", True, None, None)
                assert (d["deliveries"], d["delivered_ms"], d["attempts"], d["think_ms"]) == (0, None, [], None)
                assert d["result"]["action"] in ("check", "fold")
            players = (await http.get(f"/api/sessions/{code}")).json()["players"]
            assert players[1]["away"] and players[1]["timeouts"] == len(mine)
            assert players[0]["timeouts"] == 1
            others = [d for log in logs for d in log["decisions"] if d["seat"] == 0 and d is not first]
            assert others and all(d["channel"] == "api" and not d["timeout"] for d in others)
    asyncio.run(run())


def test_bad_bot_is_logged(tmp_path, monkeypatch):
    def mutating(state, rng):
        state["history"].clear()
        state["legal"].clear()
        return "raise", 1
    monkeypatch.setattr(bots, "BOTS", {"bad": mutating})

    async def run():
        async with in_process(tmp_path, decision_seconds=5.0) as (app, http):
            code, (alice,) = await lobby(http, ["alice"], hands=1)
            await start(http, code, alice)
            await api_player(http, alice)
            log = await get_log(http, code, 1)
            check_decisions(log, {0: "api", **{seat: "bot" for seat in range(1, 6)}})
            check_equity(log)
            bad = [d for d in log["decisions"] if d["seat"] != 0]
            assert bad and all(d["received"]["legal"] == d["legal"] and d["think_ms"] is None for d in bad)
            assert all([(a["result"], a["action"], a["amount"]) for a in d["attempts"]] == [("illegal", "raise", 1)]
                       for d in bad)
    asyncio.run(run())


# ---------------------------------------------------------------- equity

def test_known_spots():
    aa_kk, exact = equity([["Ah", "As"], ["Kd", "Kc"]], [], [True, True])
    assert not exact and abs(aa_kk[0] - 0.82) < 0.02 and abs(sum(aa_kk) - 1) < 1e-9
    assert equity([["Ah", "2h"], ["Ks", "Kd"]], ["Kh", "Qh", "3h", "7c", "9d"], [True, True]) == ([1.0, 0.0], True)
    assert equity([["2c", "3d"], ["4h", "5c"]], ["As", "Ks", "Qs", "Js", "Ts"], [True, True]) == ([0.5, 0.5], True)
    three, _ = equity([["2c", "3d"], ["4h", "5c"], ["6d", "7c"]], ["As", "Ks", "Qs", "Js", "Ts"], [True] * 3)
    assert three == pytest.approx([1 / 3] * 3)
    # Exact from the flop; a folded player is null and their cards are dead (the 9s would make a flush).
    flop, exact = equity([["Ah", "Kh"], ["9s", "8s"], ["Qc", "Qd"]], ["2h", "7h", "Jc"], [True, False, True],
                         dead=["9s", "8s"])
    assert exact and flop[1] is None and abs(flop[0] + flop[2] - 1) < 1e-12
    assert equity([["Ah", "Kh"], ["Qc", "Qd"]], ["2h", "7h", "Jc"], [True, False]) == ([1.0, None], True)
    # Reproducible with the same rng.
    a = equity([["7c", "2d"], ["Ah", "Kh"], ["Qs", "Qd"]], [], [True] * 3, rng=random.Random("X:1"))
    b = equity([["7c", "2d"], ["Ah", "Kh"], ["Qs", "Qd"]], [], [True] * 3, rng=random.Random("X:1"))
    assert a == b


def play(holes, board, actions):
    """An engine hand with chosen cards (button 0) played with `actions` -> public hand record."""
    used = [c for h in holes for c in h.split()] + board.split()
    hand = engine.Hand(0, used + [c for c in engine.FULL_DECK if c not in used])
    for action in actions:
        hand.apply(*action) if isinstance(action, tuple) else hand.apply(action)
    r = hand.result()
    return {"hand": 1, "button": 0, "players": [{"seat": s, "name": f"p{s}", "position": engine.position_of(s, 0)}
                                                for s in range(6)],
            "hole": hand.hole, "board": r["board"], "history": hand.history, "net": r["net"],
            "winners": r["winners"], "showdown": r["showdown"]}


HOLES = ["Kd Kc", "2s 3s", "4d 6c", "Ah As", "8c 9d", "Tc Jh"]


def test_all_in_runout_gets_deal_points():
    record = play(HOLES, "2c 7d 9h Js 3c", ["allin", "fold", "fold", "call", "fold", "fold"])
    points = timeline(record, "T:1")
    check_equity({"hand": record, "equity": points})
    assert [p["kind"] for p in points] == ["start"] + ["action"] * 6 + ["deal"] * 3 + ["end"]
    assert [len(p["board"]) for p in points[-4:]] == [3, 4, 5, 5]
    assert all(p["pot"] == 20150 and p["exact"] for p in points[-4:])
    heads_up = points[6]       # after the big blind folds: AA against KK preflop
    assert heads_up["live"] == [True, False, False, True, False, False] and not heads_up["exact"]
    assert abs(heads_up["equity"][3] - 0.796) < 0.02        # 0.796 with 100k samples and these 8 dead cards
    dead = [c for s in (1, 2, 4, 5) for c in record["hole"][s]]
    assert heads_up["equity"] == equity(record["hole"], [], heads_up["live"], dead, random.Random("T:1"))[0]
    assert points[-1]["equity"] == [0.0, None, None, 1.0, None, None] and record["net"][3] == 10150
    assert timeline(record, "T:1") == points       # reproducible
    start = points[0]
    assert (start["after"], start["pot"], start["live"]) == (1, 150, [True] * 6)
    assert abs(sum(start["equity"]) - 1) < 1e-9 and not start["exact"]


def test_chopped_board_and_folds():
    record = play(["Kd Kc", "2s 3s", "4d 6c", "Ah Ad", "8c 9d", "Tc Jh"], "As Ks Qs Js Ts", ["allin", "fold", "fold", "call", "fold", "fold"])
    points = timeline(record, "T:2")
    check_equity({"hand": record, "equity": points})
    assert points[-2]["equity"] == points[-1]["equity"] == [0.5, None, None, 0.5, None, None]
    assert record["net"][0] == record["net"][3] == 75

    record = play(HOLES, "Qs Ks 7s Js Ts", ["fold"] * 5)        # everybody folds to the big blind
    points = timeline(record, "T:3")
    check_equity({"hand": record, "equity": points})
    assert [p["kind"] for p in points] == ["start"] + ["action"] * 5 + ["end"]
    assert points[-2]["equity"] == points[-1]["equity"] == [None, None, 1.0, None, None, None]
    assert points[-1]["pot"] == 100 and points[-2]["pot"] == 150      # the SB's uncalled 50 are not won


def test_street_by_street_and_cache():
    record = play(HOLES, "Qh 7d 9h 2c 3c", [
        ("raise", 300), "call", "fold", "call", "fold", "fold",      # preflop: UTG raises, HJ and BTN call
        "check", ("bet", 400), "call", "call",                       # flop: UTG, HJ, BTN, UTG
        "check", "check", "check", "check", "check", "check"])       # turn and river
    points = timeline(record, "T:4")
    check_equity({"hand": record, "equity": points})
    preflop = [p for p in points if p["street"] == "preflop"]
    same_live = {}
    for p in preflop:       # within a hand, one computation per (board, live set)
        same_live.setdefault(tuple(p["live"]), p["equity"])
        assert p["equity"] == same_live[tuple(p["live"])]
    assert [p["street"] for p in points if p["kind"] == "deal"] == ["flop", "turn", "river"]
