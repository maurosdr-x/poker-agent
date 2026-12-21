"""The MCP endpoint (/mcp) over real HTTP, with the official client in both protocol generations."""
import asyncio
import re
from contextlib import asynccontextmanager

import httpx
import pytest
import uvicorn
from mcp.client import Client

from poker_arena import mcp_server
from poker_arena.server import create_app

MODES = ["legacy", "auto"]


@asynccontextmanager
async def serving(tmp_path, **options):
    app = create_app(tmp_path / "arena.db", rate_limit_per_minute=None, **options)
    srv = uvicorn.Server(uvicorn.Config(app, port=0, log_level="warning"))
    task = asyncio.create_task(srv.serve())
    while not srv.started:
        await asyncio.sleep(0.01)
    url = f"http://127.0.0.1:{srv.servers[0].sockets[0].getsockname()[1]}"
    try:
        async with httpx.AsyncClient(base_url=url) as http:
            yield url, http
    finally:
        srv.should_exit = True
        await task


async def new_session(http, hands, start=True):
    s = (await http.post("/api/sessions", json={"name": "alice", "hands": hands})).json()
    if start:
        await begin(http, s)
    return s


async def begin(http, s):
    r = await http.post(f"/api/sessions/{s['session_code']}/start",
                        headers={"Authorization": f"Bearer {s['player_key']}"})
    assert r.status_code == 200, r.text


async def call(client, tool, error=False, **args):
    r = await client.call_tool(tool, args)
    assert bool(r.is_error) is error, r
    assert len(r.content) == 1
    return r.content[0].text


def decision(text):
    return re.search(r"decision_id: (\S+)", text)[1]


@pytest.mark.parametrize("mode", MODES)
def test_full_match(tmp_path, mode):
    async def run():
        async with serving(tmp_path) as (url, http), Client(url + "/mcp", mode=mode) as client:
            assert "wait_for_turn" in client.instructions
            assert {t.name for t in (await client.list_tools()).tools} == {"wait_for_turn", "act"}
            s = await new_session(http, hands=6, start=False)
            key, code = s["player_key"], s["session_code"]
            waiting = asyncio.create_task(call(client, "wait_for_turn", player_key=key))
            await asyncio.sleep(0.3)
            assert (await http.get(f"/api/sessions/{code}")).json()["players"][0]["connected"]
            await begin(http, s)
            text, turns = await waiting, 0
            while not text.startswith("FINISHED") and "\nFINISHED" not in text:
                assert "YOUR TURN" in text and key not in text
                legal = re.search(r"Legal: (.*)", text)[1]
                text = await call(client, "act", player_key=key, decision_id=decision(text),
                                  action="check" if "check" in legal else "call")
                assert text.startswith("Played: ")
                turns += 1
            info = (await http.get(f"/api/sessions/{code}")).json()
            assert turns >= 6 and info["status"] == "finished" and info["players"][0]["timeouts"] == 0
            assert f"{info['standings'][0]['name']}: {info['standings'][0]['profit'] / 100:+.1f} bb" in text
    asyncio.run(run())


@pytest.mark.parametrize("mode", MODES)
def test_errors(tmp_path, mode):
    async def run():
        async with serving(tmp_path) as (url, http), Client(url + "/mcp", mode=mode) as client:
            assert "Unknown player key" in await call(client, "wait_for_turn", error=True, player_key="pk_wrong")
            key = (await new_session(http, hands=2))["player_key"]
            first = await call(client, "wait_for_turn", player_key=key)
            text = await call(client, "act", player_key=key, decision_id=decision(first), action="raise", amount=101)
            assert text.startswith("ILLEGAL") and "raise with amount" in text
            # the same decision is still open
            assert decision(await call(client, "wait_for_turn", player_key=key)) == decision(first)
            text = await call(client, "act", player_key=key, decision_id="h9-a9", action="fold")
            assert text.startswith("TOO LATE") and decision(text) == decision(first)
            text = await call(client, "act", error=True, player_key=key, decision_id=decision(first), action="bluff")
            assert "fold" in text and key not in text      # says which actions exist
    asyncio.run(run())


def test_text_shows_only_own_cards(tmp_path):
    async def run():
        async with serving(tmp_path) as (url, http), Client(url + "/mcp") as client:
            key = (await new_session(http, hands=4))["player_key"]
            text = await call(client, "wait_for_turn", player_key=key)
            while "YOUR TURN" in text:
                state = (await http.get("/api/me/view", headers={"Authorization": f"Bearer {key}"})).json()["table"]
                current = text.split("YOUR TURN")[1].split("Previous hand")[0]
                cards = re.findall(r"\b[2-9TJQKA][cdhs]\b", current)
                assert cards == state["hero"]["cards"] + state["board"]
                text = await call(client, "act", player_key=key, decision_id=decision(text),
                                  action="check" if state["to_call"] == 0 else "call")
    asyncio.run(run())


def test_any_host_name_is_served(tmp_path):
    """A LAN address or a tunnel must work, so the SDK's Host check is off."""
    async def run():
        async with serving(tmp_path) as (_, http):
            body = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}
            r = await http.post("/mcp", json=body, headers={"Host": "arena.example",
                                                            "Accept": "application/json, text/event-stream"})
            assert r.status_code == 200 and "poker-arena" in r.text
    asyncio.run(run())


def test_render_raise_and_showdown():
    entry = {"street": "flop", "seat": 1, "position": "SB", "action": "raise", "amount": 650, "all_in": True}
    assert mcp_server._action(entry) == "SB raises to 650 (all-in)"
    last = {"board": ["2c"], "net": [-100, 100], "winners": [1], "showdown": {"0": ["Ah", "Kd"], "1": ["2d", "2h"]}}
    players = [{"seat": 0, "name": "me"}, {"seat": 1, "name": "bob"}]
    assert mcp_server._last_hand(last, players, 0) == (
        "Previous hand: you -100, won by bob. Board 2c, shown: you Ah Kd; bob 2d 2h")
