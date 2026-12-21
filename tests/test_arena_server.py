"""HTTP server of the arena, against poker_arena/PROTOCOL.md."""
import asyncio
import json
import re
import sqlite3
from contextlib import asynccontextmanager

import httpx
import pytest
import uvicorn

from poker_arena import bots, engine, server
from poker_arena.server import create_app

CARD = re.compile(r"(?<![A-Za-z0-9])(?:[2-9TJQKA][cdhs])+(?![A-Za-z0-9])")
STRATEGIES = dict(bots.BOTS)      # some tests replace bots.BOTS
NAMES = ["alice", "bob", "carol", "dave", "erin", "frank"]


@asynccontextmanager
async def arena(tmp_path, **options):
    options = {"decision_seconds": 5.0, "rate_limit_per_minute": None, **options}
    app = create_app(tmp_path / "arena.db", **options)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
            yield Api(http, app)


class Api:
    def __init__(self, http, app):
        self.http, self.app = http, app

    async def call(self, method, path, key=None, body=None, status=200):
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        r = await self.http.request(method, path, headers=headers, json=body)
        assert r.status_code == status, r.text
        return r.json() if status == 200 else r.json()["detail"]

    async def lobby(self, players=1, hands=3):
        """-> (code, [player keys])"""
        host = await self.call("POST", "/api/sessions", body={"name": NAMES[0], "hands": hands})
        code, keys = host["session_code"], [host["player_key"]]
        for name in NAMES[1:players]:
            joined = await self.call("POST", f"/api/sessions/{code}/join", body={"name": name})
            keys.append(joined["player_key"])
        return code, keys

    async def match(self, players=1, hands=3):
        code, keys = await self.lobby(players, hands)
        await self.call("POST", f"/api/sessions/{code}/start", keys[0])
        return code, keys

    async def turn(self, key, wait=5):
        return await self.call("GET", f"/api/turn?wait={wait}", key)

    async def act(self, key, turn, action, amount=None, wait=0, status=200):
        body = {"decision_id": turn["decision_id"], "action": action, "amount": amount}
        return await self.call("POST", f"/api/action?wait={wait}", key, body, status)

    async def session(self, code):
        return await self.call("GET", f"/api/sessions/{code}")

    async def play(self, key, strategy="caller"):
        """A remote agent: plays until the match is over."""
        t = await self.turn(key)
        while t["status"] != "finished":
            if t["status"] == "your_turn":
                t = (await self.act(key, t, *STRATEGIES[strategy](t, bots.random.Random(1)), wait=5))["next"]
            else:
                t = await self.turn(key)
        return t

    async def until(self, condition, seconds=10):
        async with asyncio.timeout(seconds):
            while not await condition():
                await asyncio.sleep(0.01)


def passive(turn):
    return "check" if turn["legal"]["check"] else "call"


def test_full_match_with_bots(tmp_path):
    async def run():
        async with arena(tmp_path) as api:
            code, keys = await api.lobby(players=2, hands=8)
            assert re.fullmatch(f"[{server.CODE_ALPHABET}]{{6}}", code) and keys[0].startswith("pk_")
            assert await api.turn(keys[1], wait=0) == {"status": "lobby"}
            view = await api.call("GET", "/api/me/view", keys[1])
            assert (view["status"], view["seat"], view["table"], view["seconds_left"]) == ("lobby", 1, None, None)

            agents = [asyncio.create_task(api.play(k)) for k in keys]      # already polling in the lobby
            await asyncio.sleep(0.05)
            started = await api.call("POST", f"/api/sessions/{code.lower()}/start", keys[0])
            assert started["status"] == "running"
            assert [p["name"] for p in started["players"]][:4] == ["alice", "bob", "bot-caller-2", "bot-tight-3"]
            results = await asyncio.gather(*agents)

            s = await api.session(code)
            assert (s["status"], s["hands_played"], s["hands_total"]) == ("finished", 8, 8)
            assert results[0] == results[1] == {"status": "finished", "standings": s["standings"]}
            assert sum(r["profit"] for r in s["standings"]) == 0
            assert [r["profit"] for r in s["standings"]] == sorted((p["profit"] for p in s["players"]), reverse=True)
            assert all(r["bb_per_100"] == round(r["profit"] / 8, 2) for r in s["standings"])
            assert all(p["connected"] and p["timeouts"] == 0 for p in s["players"])

            hands = (await api.call("GET", f"/api/sessions/{code}/hands"))["hands"]
            assert [h["hand"] for h in hands] == list(range(1, 9))
            assert [h["button"] for h in hands] == [(n - 1) % 6 for n in range(1, 9)]
            for seat, p in enumerate(s["players"]):
                assert p["profit"] == sum(h["net"][seat] for h in hands)
            assert set(hands[0]) == {"hand", "button", "players", "hole", "board", "history", "net", "winners",
                                     "showdown"}
            page = (await api.call("GET", f"/api/sessions/{code}/hands?after=3&limit=2"))["hands"]
            assert page == hands[3:5]
            assert (await api.call("GET", "/api/me/view", keys[0]))["table"] is None
            error = await api.call("POST", f"/api/sessions/{code}/start", keys[0], status=409)
            assert error["code"] == "already_started"
    asyncio.run(run())


def test_lobby_errors(tmp_path):
    async def run():
        async with arena(tmp_path) as api:
            code, keys = await api.lobby(players=2)
            join = f"/api/sessions/{code}/join"

            async def fails(status, error, *args, **kw):
                assert (await api.call(*args, **kw, status=status))["code"] == error

            for name in ("", "a b", "x" * 17, "é", "ok\n", None, 3):
                await fails(422, "invalid_request", "POST", join, body={"name": name})
                await fails(422, "invalid_request", "POST", "/api/sessions", body={"name": name})
            for hands in (0, 1001, "many"):
                await fails(422, "invalid_request", "POST", "/api/sessions", body={"name": "x", "hands": hands})
            await fails(422, "invalid_request", "GET", "/api/turn?wait=31", keys[0])
            await fails(422, "invalid_request", "GET", "/api/turn?wait=nan", keys[0])
            await fails(409, "name_taken", "POST", join, body={"name": "ALICE"})
            await fails(404, "not_found", "POST", "/api/sessions/ZZZZZZ/join", body={"name": "x"})
            await fails(404, "not_found", "GET", "/api/sessions/ZZZZZZ")
            await fails(404, "not_found", "GET", "/api/nothing")

            start = f"/api/sessions/{code}/start"
            for key in (None, "pk_wrong"):
                await fails(401, "unauthorized", "POST", start, key)
                await fails(401, "unauthorized", "GET", "/api/turn", key)
                await fails(401, "unauthorized", "GET", "/api/me/view", key)
                await fails(401, "unauthorized", "POST", "/api/action", key, {"decision_id": "x", "action": "fold"})
            await fails(403, "not_host", "POST", start, keys[1])
            await fails(403, "not_host", "POST", start, (await api.lobby())[1][0])      # host of another session
            assert (await api.session(code))["status"] == "lobby"

            for name in NAMES[2:]:
                await api.call("POST", join, body={"name": name})
            await fails(409, "full", "POST", join, body={"name": "late"})
            await api.call("POST", start, keys[0])
            await fails(409, "already_started", "POST", join, body={"name": "late"})
    asyncio.run(run())


def test_bot_name_already_used_by_a_human(tmp_path):
    async def run():
        async with arena(tmp_path) as api:
            host = await api.call("POST", "/api/sessions", body={"name": "Bot-Tight-3", "hands": 1})
            s = await api.call("POST", f"/api/sessions/{host['session_code']}/start", host["player_key"])
            assert len({p["name"].lower() for p in s["players"]}) == 6
    asyncio.run(run())


def test_limits(tmp_path):
    async def run():
        async with arena(tmp_path, rate_limit_per_minute=4, max_running_sessions=1) as api:
            await api.match(players=2)
            code, keys = await api.lobby()
            error = await api.call("POST", f"/api/sessions/{code}/start", keys[0], status=503)
            assert error["code"] == "server_busy"
            api.app.state.arena.tasks.clear()      # pretend the other match ended
            await api.call("POST", f"/api/sessions/{code}/join", body={"name": "bob"})
            error = await api.call("POST", "/api/sessions", body={"name": "x"}, status=429)
            assert error["code"] == "rate_limited"
            await api.call("POST", f"/api/sessions/{code}/start", keys[0])
    asyncio.run(run())


def test_turn_state_illegal_and_stale_actions(tmp_path):
    async def run():
        async with arena(tmp_path) as api:
            code, keys = await api.match(players=6)
            # Button is seat 0, so UTG is seat 3.
            t = await api.turn(keys[3])
            assert set(t) == {"status", "decision_id", "seconds_left", "hand", "hands_total", "small_blind",
                              "big_blind", "button", "street", "board", "pot", "to_call", "hero", "legal", "players",
                              "history", "last_hand"}
            assert (t["status"], t["hand"], t["street"], t["board"]) == ("your_turn", 1, "preflop", [])
            assert (t["pot"], t["to_call"], t["last_hand"], len(t["players"])) == (150, 100, None, 6)
            assert t["legal"] == {"fold": True, "check": False, "call": 100, "raise": {"min": 200, "max": 10000}}
            assert t["hero"]["name"] == "dave" and t["hero"]["position"] == "UTG" and len(t["hero"]["cards"]) == 2
            assert 4 < t["seconds_left"] <= 5

            for action, amount in (("check", None), ("raise", 150), ("raise", None), ("raise", 10001), ("dance", None)):
                error = await api.act(keys[3], t, action, amount, status=422)
                assert (error["code"], error["legal"]) == ("illegal_action", t["legal"]) and error["message"]
            assert (await api.act(keys[3], t, "x" * 99, status=422))["code"] == "invalid_request"
            again = await api.turn(keys[3])
            assert again["decision_id"] == t["decision_id"] and again["seconds_left"] <= t["seconds_left"]

            # Only the owner of the decision can play it, and only once.
            assert (await api.act(keys[4], t, "call", status=409))["code"] == "stale_decision"
            done = await api.act(keys[3], t, "raise", 300)
            assert done == {"accepted": True, "next": None,
                            "applied": {"street": "preflop", "seat": 3, "position": "UTG", "action": "raise",
                                        "amount": 300, "all_in": False}}
            assert (await api.act(keys[3], t, "call", status=409))["code"] == "stale_decision"

            assert (await api.turn(keys[3], wait=0)) == {"status": "waiting"}
            view = await api.call("GET", "/api/me/view", keys[3])
            assert view["table"]["actor"] == 4 and view["table"]["to_call"] == 0
            assert view["table"]["history"][-1] == done["applied"]
    asyncio.run(run())


def test_action_formatting_is_forgiven(tmp_path):
    async def run():
        async with arena(tmp_path) as api:
            _, keys = await api.match(players=6)
            t = await api.turn(keys[3])
            for amount in (650.5, "650.5", "abc", "", "1e3", "-650", True, [650], {"to": 650}, 1e300):
                error = await api.act(keys[3], t, "raise", amount, status=422)
                assert (error["code"], error["legal"]) == ("illegal_action", t["legal"]), amount
            assert (await api.turn(keys[3]))["decision_id"] == t["decision_id"]

            sent = [(" Raise\n", 300.0, "raise", 300), ("BET", "650", "raise", 650),
                    ("raise", " 1500.0 ", "raise", 1500), ("FOLD", "whatever", "fold", None),
                    ("All-In", None, "raise", 10000), ("all_in", None, "call", 9900)]
            for seat, (action, amount, played, total) in zip((3, 4, 5, 0, 1, 2), sent):
                t = await api.turn(keys[seat])
                if seat == 1:
                    assert t["legal"]["raise"]["max"] == 10000
                applied = (await api.act(keys[seat], t, action, amount))["applied"]
                assert (applied["action"], applied["amount"]) == (played, total)
            assert server.normalize_action("ALL IN", None) == ("allin", None)
    asyncio.run(run())


def test_concurrent_polls_and_racing_actions(tmp_path):
    async def run():
        async with arena(tmp_path) as api:
            code, keys = await api.lobby(players=6)
            polls = [asyncio.create_task(api.turn(keys[3])) for _ in range(2)]
            await asyncio.sleep(0.05)
            await api.call("POST", f"/api/sessions/{code}/start", keys[0])
            a, b = await asyncio.gather(*polls)
            assert a["status"] == "your_turn" and a["decision_id"] == b["decision_id"]
            body = {"decision_id": a["decision_id"], "action": "call"}
            headers = {"Authorization": f"Bearer {keys[3]}"}
            answers = await asyncio.gather(*[api.http.post("/api/action", json=body, headers=headers)
                                             for _ in range(5)])
            assert sorted(r.status_code for r in answers) == [200, 409, 409, 409, 409]
            history = (await api.turn(keys[4]))["history"]
            assert [h["seat"] for h in history] == [1, 2, 3]
    asyncio.run(run())


def test_action_racing_the_timeout_counts_once(tmp_path):
    async def run():
        async with arena(tmp_path, decision_seconds=0.1) as api:
            outcomes = set()
            for delay in (0.05, 0.09, 0.095, 0.1, 0.105, 0.11, 0.15):
                code, keys = await api.match(players=6)
                s = api.app.state.arena.sessions[code]
                t = await api.turn(keys[3])
                await asyncio.sleep(delay)
                r = await api.http.post("/api/action", json={"decision_id": t["decision_id"], "action": "call"},
                                        headers={"Authorization": f"Bearer {keys[3]}"})
                mine = [h["action"] for h in s.hand.history if h["seat"] == 3]
                assert (r.status_code, mine, s.players[3].timeouts) in ((200, ["call"], 0), (409, ["fold"], 1))
                outcomes.add(r.status_code)
            assert outcomes == {200, 409}
    asyncio.run(run())


def test_clock_starts_on_delivery_or_by_itself(tmp_path):
    async def run():
        async with arena(tmp_path, decision_seconds=0.3, pickup_seconds=0.5) as api:
            code, keys = await api.match(players=6)
            s = api.app.state.arena.sessions[code]
            await asyncio.sleep(0.2)
            view = await api.call("GET", "/api/me/view", keys[3])       # looking does not start the clock
            assert view["seconds_left"] is None and not s.decision.delivered
            t = await api.turn(keys[3])
            assert 0.2 < t["seconds_left"] <= 0.3
            assert 0 < (await api.call("GET", "/api/me/view", keys[0]))["seconds_left"] <= 0.3
            await asyncio.sleep(0.45)
            assert s.hand.folded[3] and s.players[3].timeouts == 1
            # Nobody picks up seat 4's decision: 0.5 s to pick up + 0.3 s of clock.
            await asyncio.sleep(0.4)
            assert s.decision.seat == 4 and (await api.call("GET", "/api/me/view", keys[0]))["seconds_left"] > 0
            await asyncio.sleep(0.35)
            assert s.hand.folded[4] and s.players[4].timeouts == 1
    asyncio.run(run())


def test_three_timeouts_make_a_player_away_until_they_return(tmp_path):
    async def run():
        async with arena(tmp_path, decision_seconds=0.6, pickup_seconds=0, away_seconds=0.15,
                         connected_seconds=0.1) as api:
            code, keys = await api.match(hands=1000)
            s = api.app.state.arena.sessions[code]
            p = s.players[0]

            async def away():
                return (await api.session(code))["players"][0]["away"]
            await api.until(away)
            assert p.timeouts == 3

            # Away: each decision waits away_seconds, not the full clock, and still counts as a timeout.
            start = asyncio.get_running_loop().time()

            async def four_more():
                return p.timeouts >= 7
            await api.until(four_more)
            assert 0.5 < asyncio.get_running_loop().time() - start < 1.5
            actions = {h["action"] for hand in (await api.call("GET", f"/api/sessions/{code}/hands"))["hands"]
                       for h in hand["history"] if h["seat"] == 0}
            assert actions <= {"post_sb", "post_bb", "check", "fold"}

            async def open_decision():
                return s.decision is not None and not s.decision.delivered
            await api.until(open_decision)
            view = await api.call("GET", "/api/me/view", keys[0])        # looking is not coming back
            assert view["seconds_left"] is None
            assert await away() and not (await api.session(code))["players"][0]["connected"]

            # Coming back during such a decision delivers it with the full clock.
            waiting = s.decision.id
            t = await api.turn(keys[0], wait=0)
            assert t["decision_id"] == waiting and 0.5 < t["seconds_left"] <= 0.6
            assert not await away() and (await api.session(code))["players"][0]["connected"]
            timeouts = p.timeouts
            await asyncio.sleep(0.3)         # longer than away_seconds
            await api.act(keys[0], t, passive(t))
            assert (p.streak, p.timeouts, p.away) == (0, timeouts, False)
    asyncio.run(run())


def test_dead_players_do_not_block_the_match(tmp_path):
    async def run():
        async with arena(tmp_path, decision_seconds=0.05, away_seconds=0.01) as api:
            code, keys = await api.match(players=3, hands=15)       # bob and carol never connect
            assert sum(r["profit"] for r in (await api.play(keys[0]))["standings"]) == 0
            players = (await api.session(code))["players"]
            assert [p["away"] for p in players[:3]] == [False, True, True]
            assert players[0]["timeouts"] == 0 and players[1]["timeouts"] > 3
    asyncio.run(run())


def test_answering_resets_the_timeout_streak(tmp_path):
    async def run():
        async with arena(tmp_path, decision_seconds=0.05) as api:
            code, keys = await api.match(hands=1000)
            p = api.app.state.arena.sessions[code].players[0]
            for expected in (1, 2):      # polling alone does not reset it
                await api.turn(keys[0])
                await asyncio.sleep(0.08)
                assert p.streak == expected and not p.away
            t = await api.turn(keys[0])
            await api.act(keys[0], t, passive(t))
            assert (p.streak, p.timeouts) == (0, 2)
    asyncio.run(run())


def test_secrecy_at_every_decision(tmp_path):
    """At each decision, read every endpoint as every player and as a spectator and look for hidden cards."""
    def check(response, mine, board, finished):
        """Only cards of finished hands (compared with the records), the caller's own and the dealt board."""
        response = json.loads(json.dumps(response))
        for part in (response, response.get("table") or {}, response.get("next") or {}):
            last = part.pop("last_hand", None)
            if last:
                record = finished[last["hand"]]
                assert last == {k: record[k] for k in ("hand", "board", "net", "winners", "showdown")}
                folded = {str(h["seat"]) for h in record["history"] if h["action"] == "fold"}
                assert not folded & set(last["showdown"])
        seen = {c for run in CARD.findall(json.dumps(response)) for c in re.findall("..", run)}
        assert seen <= set(mine) | set(board), f"leaked {seen - set(mine) - set(board)}"
        return seen

    async def run():
        async with arena(tmp_path) as api:
            code, keys = await api.match(players=6, hands=6)
            s = api.app.state.arena.sessions[code]
            rng = bots.random.Random(7)
            finished, decisions, streets = {}, 0, set()
            while True:
                if s.status == "finished":
                    break
                if not s.decision:
                    await asyncio.sleep(0)
                    continue
                seat, hole, board = s.hand.actor, [list(h) for h in s.hand.hole], list(s.hand.board)
                number = s.hands_played + 1
                decisions += 1
                streets.add(s.hand.street)

                hands = (await api.call("GET", f"/api/sessions/{code}/hands?limit=100"))["hands"]
                assert [h["hand"] for h in hands] == list(range(1, number))
                assert (await api.call("GET", f"/api/sessions/{code}/hands?after={number - 1}"))["hands"] == []
                finished = {h["hand"]: h for h in hands}
                public = await api.session(code)
                assert check(public, [], [], finished) == set()
                assert s.hand.actor == seat and not s.decision.delivered     # reading changed nothing

                for other, key in enumerate(keys):
                    view = await api.call("GET", "/api/me/view", key)
                    assert view["table"]["hero"]["cards"] == hole[other] and view["table"]["hand"] == number
                    assert check(view, hole[other], board, finished) == set(hole[other]) | set(board)
                    turn = await api.turn(key, wait=0)
                    assert turn["status"] == ("your_turn" if other == seat else "waiting")
                    check(turn, hole[other], board, finished)
                    if other == seat:
                        mine = turn
                    else:
                        error = await api.act(key, {"decision_id": s.decision.id}, "call", status=409)
                        assert check(error, [], [], finished) == set()
                error = await api.act(keys[seat], mine, "raise", 1, status=422)
                assert check(error, [], [], finished) == set()
                strategy = "random" if number % 2 else "caller"
                answer = await api.act(keys[seat], mine, *STRATEGIES[strategy](mine, rng))
                assert check(answer, [], [], finished) == set()
            assert decisions > 30 and streets == {"preflop", "flop", "turn", "river"}
    asyncio.run(run())


def test_restart_resumes_at_the_next_hand(tmp_path):
    async def run():
        async with arena(tmp_path, decision_seconds=0.02) as api:       # timeouts are counted and kept
            waiting_code, waiting_keys = await api.lobby(players=2, hands=1)
            code, keys = await api.match(players=2, hands=40)

            async def three_hands():
                return (await api.session(code))["hands_played"] >= 3
            await api.until(three_hands)
        old = api.app.state.arena.sessions[code]
        before = {"hands": old.hands_played, "counters": None}

        db = sqlite3.connect(tmp_path / "arena.db")
        before["counters"] = db.execute("SELECT profit, timeouts, away FROM players WHERE code = ? ORDER BY seat",
                                        (code,)).fetchall()
        dump = "\n".join(db.iterdump())
        db.close()
        assert not any(k in dump for k in keys + waiting_keys)          # only hashes are stored

        async with arena(tmp_path, decision_seconds=5) as api:
            s = api.app.state.arena.sessions[code]
            assert s.hands_played == before["hands"]
            assert [(p.profit, p.timeouts, p.away) for p in s.players] == before["counters"]
            results = await asyncio.gather(*[api.play(k) for k in keys])
            assert sum(r["profit"] for r in results[0]["standings"]) == 0
            hands = (await api.call("GET", f"/api/sessions/{code}/hands?limit=100"))["hands"]
            assert [h["hand"] for h in hands] == list(range(1, 41))
            final = await api.session(code)
            for p in final["players"]:
                assert p["profit"] == sum(h["net"][p["seat"]] for h in hands)

            # The lobby also survived: more players can join and it can start.
            s = await api.session(waiting_code)
            assert s["status"] == "lobby" and [p["name"] for p in s["players"]] == ["alice", "bob"]
            await api.call("POST", f"/api/sessions/{waiting_code}/join", body={"name": "carol"})
            await api.call("POST", f"/api/sessions/{waiting_code}/start", waiting_keys[0])

        async with arena(tmp_path) as api:      # finished sessions stay readable
            assert (await api.session(code))["standings"] == final["standings"]
            assert (await api.turn(keys[0]))["status"] == "finished"
    asyncio.run(run())


def test_old_decision_ids_are_stale_after_a_restart(tmp_path):
    async def run():
        async with arena(tmp_path) as api:
            _, keys = await api.match(players=6)
            old = await api.turn(keys[3])
        async with arena(tmp_path) as api:
            new = await api.turn(keys[3])
            assert new["hand"] == old["hand"] == 1
            assert (await api.act(keys[3], old, "call", status=409))["code"] == "stale_decision"
            await api.act(keys[3], new, "call")
    asyncio.run(run())


@pytest.mark.parametrize("bad_bot", [
    lambda state, rng: 1 / 0,
    lambda state, rng: ("raise", 1),
    lambda state, rng: None,
    lambda state, rng: ("raise", "a lot"),
    lambda state, rng: (state["history"].clear(), state["hero"].clear(), state["last_hand"].clear()),
])
def test_bad_bots_check_or_fold(tmp_path, monkeypatch, bad_bot):
    monkeypatch.setattr(bots, "BOTS", {"bad": bad_bot})

    async def run():
        async with arena(tmp_path) as api:
            code, keys = await api.match(hands=2)
            assert sum(r["profit"] for r in (await api.play(keys[0]))["standings"]) == 0
            for hand in (await api.call("GET", f"/api/sessions/{code}/hands"))["hands"]:
                actions = {h["action"] for h in hand["history"] if h["seat"] != 0}
                assert actions <= {"post_sb", "post_bb", "check", "fold"}
    asyncio.run(run())


def test_failed_hand_is_voided_and_dealt_again(tmp_path, monkeypatch):
    async def run():
        async with arena(tmp_path) as api:
            save, calls = api.app.state.arena.store.save_hand, []

            def flaky(*args):
                calls.append(args)
                if len(calls) == 1:
                    raise sqlite3.OperationalError("database is locked")
                save(*args)
            monkeypatch.setattr(api.app.state.arena.store, "save_hand", flaky)
            code, keys = await api.match(hands=2)
            assert sum(r["profit"] for r in (await api.play(keys[0]))["standings"]) == 0
            hands = (await api.call("GET", f"/api/sessions/{code}/hands"))["hands"]
            assert [h["hand"] for h in hands] == [1, 2] and len(calls) == 3
    asyncio.run(run())


def test_other_requests_are_served_during_a_bots_match(tmp_path):
    async def run():
        async with arena(tmp_path, decision_seconds=0.01, away_seconds=0) as api:
            code, _ = await api.match(hands=60)
            seen = set()

            async def finished():
                s = await api.session(code)
                seen.add(s["hands_played"])
                return s["status"] == "finished"
            await api.until(finished, 30)
            assert len(seen) > 30
    asyncio.run(run())


def test_disconnected_poll_does_not_start_the_clock(tmp_path, monkeypatch):
    """Over a real socket: the client leaves, its decision arrives later and waits for the next poll."""
    monkeypatch.setattr(server, "DISCONNECT_CHECK", 0.05)

    async def run():
        app = create_app(tmp_path / "arena.db", rate_limit_per_minute=None)
        uv = uvicorn.Server(uvicorn.Config(app, port=0, log_level="warning", timeout_graceful_shutdown=1))
        serving = asyncio.create_task(uv.serve())
        while not uv.started:
            await asyncio.sleep(0.01)
        url = f"http://127.0.0.1:{uv.servers[0].sockets[0].getsockname()[1]}"
        async with httpx.AsyncClient(base_url=url) as http:
            api = Api(http, app)
            code, keys = await api.lobby(players=6)
            s = app.state.arena.get(code)
            poll = asyncio.create_task(api.turn(keys[3], wait=20))
            await asyncio.sleep(0.2)
            assert s.players[3].polls == 1
            poll.cancel()
            await asyncio.sleep(0.2)
            assert s.players[3].polls == 0
            await api.call("POST", f"/api/sessions/{code}/start", keys[0])
            await asyncio.sleep(0.1)
            assert s.decision.seat == 3 and not s.decision.delivered
            t = await api.turn(keys[3])
            assert t["status"] == "your_turn" and t["seconds_left"] > 9.5
        uv.should_exit = True
        await serving
    asyncio.run(run())


def test_index_page(tmp_path, monkeypatch):
    async def run():
        async with arena(tmp_path) as api:
            page = tmp_path / "index.html"
            monkeypatch.setattr(server, "INDEX", page)
            missing = await api.http.get("/")
            assert missing.status_code == 404 and "index.html" in missing.text
            page.write_text("<h1>olá</h1>", encoding="utf-8")
            found = await api.http.get("/")
            assert found.status_code == 200 and "olá" in found.text and "text/html" in found.headers["content-type"]
    asyncio.run(run())
