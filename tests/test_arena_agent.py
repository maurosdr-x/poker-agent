import json
import random

import pytest

from arena_agent.__main__ import Player, run
from arena_agent.translate import KNOWN, make_prompt, situation, to_action

# Uma pergunta real do PokerBench, letra por letra.
POKERBENCH = """You are a specialist in playing 6-handed No Limit Texas Holdem. The following will be a game scenario and you need to make the optimal decision.

Here is a game summary:

The small blind is 0.5 chips and the big blind is 1 chips. Everyone started with 100 chips.
The player positions involved in this game are UTG, HJ, CO, BTN, SB, BB.
In this hand, your position is BTN, and your holding is [Ace of Club and King of Diamond].
Before the flop, BTN raise 2.5 chips, and BB call. Assume that all other players that is not mentioned folded.
The flop comes Jack Of Club, Jack Of Heart, and Four Of Spade, then BB check, and BTN check.
The turn comes Four Of Diamond, then BB check, BTN bet 4 chips, and BB call.
The river comes Ace Of Spade, then BB check, BTN bet 10 chips, and BB raise 32 chips.


Now it is your turn to make a move.
To remind you, the current pot size is 55.0 chips, and your holding is [Ace of Club and King of Diamond].

Decide on an action based on the strength of your hand on this board, your position, and actions before you. Do not explain your answer.
Your optimal action is:"""

DECK = [r + s for r in "23456789TJQKA" for s in "cdhs"]


def state_of(hand):
    seat = hand.actor
    from poker_arena.engine import position_of

    return {
        "street": hand.street, "board": list(hand.board), "big_blind": 100, "pot": hand.pot, "legal": hand.legal(),
        "hero": {"seat": seat, "position": position_of(seat, hand.button), "cards": hand.hole[seat]},
        "players": [{"seat": s, "folded": hand.folded[s]} for s in range(6)], "history": hand.history,
    }


def new_hand(hole, board=("2c", "7d", "9h", "Js", "3c")):
    """Mão com o botão no assento 0, que recebe `hole`."""
    engine = pytest.importorskip("poker_arena.engine")
    others = [c for c in DECK if c not in (*hole, *board)]
    return engine.Hand(0, [*hole, *others[:10], *board])


def test_prompt_is_identical_to_pokerbench():
    hand = new_hand(["Kd", "Ac"], ["Jc", "Jh", "4s", "4d", "As"])  # assento 0 = BTN
    for step in ["fold", "fold", "fold", ("raise", 250), "fold", "call",  # UTG HJ CO BTN SB BB
                 "check", "check", "check", ("raise", 400), "call", "check", ("raise", 1000), ("raise", 3200)]:
        hand.apply(*([step] if isinstance(step, str) else step))
    state = state_of(hand)
    assert make_prompt(state) == POKERBENCH
    assert situation(state) == KNOWN


def test_situations():
    hand = new_hand(["Kd", "Ac"])
    assert situation(state_of(hand)) == "abrir o pote"
    assert "there has been no action yet. Assume" in make_prompt(state_of(hand))
    hand.apply("call")
    assert situation(state_of(hand)) == "pré-flop com limp"
    for step in ["fold", "fold", "call", "fold", "check"]:
        hand.apply(step)
    assert situation(state_of(hand)) == "pós-flop com 3+ jogadores"
    hand.apply("raise", 200)
    hand.apply("fold")
    hand.apply("call")
    assert situation(state_of(hand)) == "primeiro a falar no pós-flop"


FREE = {"fold": False, "check": True, "call": None, "raise": {"min": 100, "max": 9750}}
FACING = {"fold": True, "check": False, "call": 400, "raise": {"min": 800, "max": 9750}}
NO_RAISE = {"fold": True, "check": False, "call": 400, "raise": None}


@pytest.mark.parametrize("answer, legal, action, amount, clean", [
    ("raise 13.5", FACING, "raise", 1350, True),
    ("bet 22", FREE, "raise", 2200, True),
    ("Call", FACING, "call", None, True),
    ("fold", FACING, "fold", None, True),
    ("all in", FACING, "raise", 9750, True),
    ("fold", FREE, "check", None, False),
    ("check", FACING, "fold", None, False),
    ("call", FREE, "check", None, False),
    ("raise 4", FACING, "raise", 800, False),
    ("raise 500", FACING, "raise", 9750, False),
    ("raise 20", NO_RAISE, "call", None, False),
    ("não sei", FREE, "check", None, False),
    (None, FACING, "fold", None, False),
])
def test_to_action(answer, legal, action, amount, clean):
    got = to_action(answer, {"legal": legal, "big_blind": 100})
    assert got[:2] == (action, amount) and (got[2] is None) is clean


def test_random_answers_are_always_legal():
    engine = pytest.importorskip("poker_arena.engine")
    rng = random.Random(7)
    words = ["fold", "check", "call", "raise 2.5", "raise 13.5", "bet 4", "bet 97", "all in", "raise", "??", "call"]
    for n in range(300):
        hand = engine.Hand(n % 6, engine.new_deck(rng))
        while not hand.done:
            state = state_of(hand)
            assert make_prompt(state).endswith("Your optimal action is:") and situation(state)
            hand.apply(*to_action(rng.choice(words), state)[:2])


def test_model_failure_does_not_stop_the_match():
    def broken(prompt, timeout):
        raise TimeoutError("slow")

    hand = new_hand(["Kd", "Ac"])
    player = Player(broken)
    assert player({**state_of(hand), "decision_id": "h1-a2", "hand": 1, "to_call": 100, "seconds_left": 10}
                  ) == ("fold", None)
    assert player.decisions[0]["failed"]


def test_full_match_over_http(tmp_path):
    pytest.importorskip("fastapi")
    from poker_arena.__main__ import _Server

    rng = random.Random(3)
    with _Server(str(tmp_path / "t.db"), 0) as server:
        summary = run(server.url, lambda prompt, timeout: rng.choice(["fold", "call", "raise 3.0", "bet 5", "check"]),
                      create=20, out_root=tmp_path)
    assert summary["hands"] == 20 and summary["failed"] == 0
    out = next(tmp_path.glob("*-qwen-poker"))
    rows = [json.loads(x) for x in (out / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == summary["decisions"]
    assert "pk_" not in (out / "decisions.jsonl").read_text(encoding="utf-8")
    me = next(r for r in summary["standings"] if r["name"] == "qwen-poker")
    assert me["profit"] / 100 == pytest.approx(summary["net_bb"], abs=0.06)


# ---------------------------------------------------------------- modo --mcp

from arena_agent.mcp_mode import McpClient, McpPlayer, model_tools, parse_tool_call, visible_text  # noqa: E402

QWEN_CALL = """Top pair, I check.

<tool_call>
<function=act>
<parameter=decision_id>
h7-a12
</parameter>
<parameter=action>
raise
</parameter>
<parameter=amount>
650.0
</parameter>
</function>
</tool_call><|im_end|>"""


def test_parse_tool_call():
    assert parse_tool_call(QWEN_CALL) == {"name": "act",
                                          "arguments": {"decision_id": "h7-a12", "action": "raise", "amount": 650}}
    assert parse_tool_call('<tool_call>{"name": "act", "arguments": {"action": "fold"}}</tool_call>') == \
        {"name": "act", "arguments": {"action": "fold"}}
    assert parse_tool_call("<think>hmm</think>raise 3") is None and parse_tool_call(None) is None
    assert visible_text("<think>a b</think>\nTop pair.<tool_call>x</tool_call><|im_end|>") == "Top pair."


def test_model_tools_hide_the_key():
    tools = [{"name": "wait_for_turn", "inputSchema": {"properties": {"player_key": {}}, "required": ["player_key"]}},
             {"name": "act", "description": "Play", "inputSchema": {"type": "object", "required": ["player_key", "action"],
              "properties": {"player_key": {"type": "string", "maxLength": 200}, "action": {"enum": ["fold"]},
                             "amount": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": None}}}}]
    [act] = model_tools(tools)
    params = act["function"]["parameters"]
    assert act["function"]["name"] == "act" and "player_key" not in params["properties"]
    assert params["required"] == ["action"] and params["properties"]["amount"] == {"type": "integer"}


def mcp_match(tmp_path, model, hands=6):
    pytest.importorskip("fastapi")
    from poker_arena.__main__ import _Server

    with _Server(str(tmp_path / "m.db"), 0) as server:
        return run(server.url, model, create=hands, out_root=tmp_path, mcp=True, show=False), server.url


def test_mcp_match_with_a_tool_calling_model(tmp_path):
    seen = []

    def model(messages, timeout):
        seen.append(messages)
        text = messages[-1]["content"]
        legal = text.split("Legal: ")[1].split("\n")[0]
        action = "check" if "check" in legal else "call" if "call" in legal else "fold"
        decision = text.split("decision_id: ")[1].split()[0]
        return (f"<tool_call>\n<function=act>\n<parameter=decision_id>\n{decision}\n</parameter>\n"
                f"<parameter=action>\n{action}\n</parameter>\n</function>\n</tool_call>")

    summary, _ = mcp_match(tmp_path, model)
    assert summary["mode"] == "mcp" and summary["hands"] == 6
    assert summary["decisions"] == len(seen) > 0 and summary["failed"] == 0 and summary["adjusted"] == 0
    assert all("pk_" not in json.dumps(m) for m in seen)  # o modelo nunca vê a chave
    out = next(tmp_path.glob("*-qwen-poker-mcp"))
    assert "pk_" not in (out / "decisions.jsonl").read_text(encoding="utf-8")


def test_mcp_bad_answers_fall_back_and_illegal_is_retried(tmp_path):
    answers = iter(["raise 3", '<tool_call>{"name": "act", "arguments": {"action": "raise", "amount": 1}}</tool_call>'] * 200)

    def model(messages, timeout):
        return next(answers)

    summary, _ = mcp_match(tmp_path, model, hands=3)
    rows = [json.loads(x) for x in next(tmp_path.glob("*-mcp")).joinpath("decisions.jsonl").read_text(
        encoding="utf-8").splitlines()]
    assert summary["hands"] == 3 and all(r["failed"] for r in rows)
    assert any("não chamou act" in r["adjusted"] for r in rows)
    assert any("ILLEGAL" in r["adjusted"] for r in rows)


def test_mcp_client_reads_the_server(tmp_path):
    pytest.importorskip("fastapi")
    from poker_arena.__main__ import _Server

    with _Server(str(tmp_path / "c.db"), 0) as server:
        client = McpClient(server.url + "/mcp")
        client.initialize()
        assert "wait_for_turn" in client.instructions
        assert {t["name"] for t in client.list_tools()} == {"wait_for_turn", "act"}
        text, error = client.call_tool("wait_for_turn", {"player_key": "pk_wrong"})
        assert error and "Unknown player key" in text
