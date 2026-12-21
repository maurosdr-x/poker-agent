"""Tradutor entre a arena e o modelo. Só texto e contas: não usa rede nem Tinker.

    estado da mesa (poker_arena/PROTOCOL.md)  ->  make_prompt  ->  pergunta no formato do PokerBench
    resposta do modelo ("raise 13.5")         ->  to_action    ->  ("raise", 1350, None)

O modelo só viu o texto do PokerBench no treino. Por isso make_prompt copia as convenções dele, inclusive
as estranhas: big blind = 1 ficha, "of" minúsculo na mão e "Of" na mesa, apostas pós-flop em números inteiros.
"""

from __future__ import annotations

import re

RANKS = dict(zip("23456789TJQKA", "Two Three Four Five Six Seven Eight Nine Ten Jack Queen King Ace".split()))
SUITS = dict(c="Club", d="Diamond", h="Heart", s="Spade")
STREETS = ("preflop", "flop", "turn", "river")

TEMPLATE = """\
You are a specialist in playing 6-handed No Limit Texas Holdem. The following will be a game scenario and you need to make the optimal decision.

Here is a game summary:

The small blind is 0.5 chips and the big blind is 1 chips. Everyone started with 100 chips.
The player positions involved in this game are UTG, HJ, CO, BTN, SB, BB.
In this hand, your position is {position}, and your holding is [{holding}].
{story}

Now it is your turn to make a move.
To remind you, the current pot size is {pot:.1f} chips, and your holding is [{holding}].

Decide on an action based on the strength of your hand on this board, your position, and actions before you. Do not explain your answer.
Your optimal action is:"""


def _card(card: str, of: str = "of") -> str:
    return f"{RANKS[card[0]]} {of} {SUITS[card[1]]}"


def _join(parts: list[str]) -> str:
    """["a", "b", "c"] -> "a, b, and c"; dois itens também levam vírgula, como no PokerBench."""
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + ", and " + parts[-1]


def _voluntary(state: dict, street: str) -> list[dict]:
    return [h for h in state["history"] if h["street"] == street and not h["action"].startswith("post_")]


def _preflop_line(state: dict) -> str:
    bb = state["big_blind"]
    unit = "" if state["street"] == "preflop" else " chips"
    said, spoke = [], set()
    for h in _voluntary(state, "preflop"):
        if h["action"] == "fold" and h["seat"] not in spoke:
            continue  # "all other players that is not mentioned folded"
        spoke.add(h["seat"])
        if h["action"] == "raise":
            what = "all in" if h["all_in"] else f"raise {h['amount'] / bb:.1f}{unit}"
        else:
            what = h["action"]
        said.append(f"{h['position']} {what}")
    story = _join(said) if said else "there has been no action yet"
    return f"Before the flop, {story}. Assume that all other players that is not mentioned folded."


def _postflop_line(state: dict, street: str) -> str:
    n = STREETS.index(street)
    cards = state["board"][:3] if street == "flop" else [state["board"][n + 1]]
    line = f"The {street} comes {_join([_card(c, 'Of') for c in cards])}"
    said, opened = [], False
    for h in _voluntary(state, street):
        what = h["action"]
        if what == "raise":
            word = "raise" if opened or h["all_in"] else "bet"  # no PokerBench, abrir apostando tudo é "raise"
            what = f"{word} {max(1, round(h['amount'] / state['big_blind']))} chips"
            opened = True
        said.append(f"{h['position']} {what}")
    return line + (f", then {_join(said)}." if said else ".")


def make_prompt(state: dict) -> str:
    hero, street = state["hero"], state["street"]
    lines = [_preflop_line(state)]
    pot = state["pot"] / state["big_blind"]
    if street != "preflop":
        lines += [_postflop_line(state, s) for s in STREETS[1 : STREETS.index(street) + 1]]
        lines.append("")  # o PokerBench pula uma linha a mais depois do flop
        pot = int(pot)
    order = "23456789TJQKA", "cdhs"
    cards = sorted(hero["cards"], key=lambda c: (order[0].index(c[0]), order[1].index(c[1])), reverse=True)
    return TEMPLATE.format(position=hero["position"], holding=" and ".join(map(_card, cards)),
                           story="\n".join(lines), pot=pot)


# ---------------------------------------------------------------- resposta -> jogada

_ANSWER = re.compile(r"\b(fold|check|call|all[\s-]?in|raise|bet)\b(?:\s*(?:to\s*)?\$?(\d+(?:\.\d+)?))?", re.I)


def to_action(answer: str, state: dict) -> tuple[str, int | None, str | None]:
    """-> (ação, total em fichas da arena, ajuste). A ação é sempre válida; `ajuste` explica o que foi mudado."""
    legal = state["legal"]
    span = legal["raise"]
    give_up = "check" if legal["check"] else "fold"
    found = _ANSWER.search(answer or "")
    if not found:
        return give_up, None, f"resposta não entendida: {answer!r}"
    word, number = found[1].lower(), found[2]

    if word == "fold":
        return (give_up, None, None if legal["fold"] else "fold com check de graça virou check")
    if word == "check":
        return (give_up, None, None if legal["check"] else "check diante de aposta virou fold")
    if word == "call":
        return ("call", None, None) if legal["call"] is not None else ("check", None, "call sem aposta virou check")

    # raise, bet ou all in
    if not span:
        return ("call", None, "não era possível aumentar: virou call")
    if word.startswith("all"):
        return "raise", span["max"], None
    if number is None:
        return "raise", span["min"], "aumento sem valor: usado o mínimo"
    wanted = round(float(number) * state["big_blind"])
    total = min(span["max"], max(span["min"], wanted))
    return "raise", total, None if total == wanted else f"valor {wanted} ajustado para {total}"


# ---------------------------------------------------------------- o modelo já viu isto?

KNOWN = "parecida com o treino"


def situation(state: dict) -> str:
    """Marca as decisões que fogem do que existe nos exemplos do PokerBench."""
    street = state["street"]
    if street == "preflop":
        spoke = [h for h in _voluntary(state, "preflop") if h["action"] != "fold"]
        if not spoke:
            return "abrir o pote"  # existe no treino, mas com 94% de respostas "raise"
        if spoke[0]["action"] == "call" and spoke[0]["position"] != "SB":
            return "pré-flop com limp"
        return KNOWN
    if sum(not p["folded"] for p in state["players"]) > 2:
        return "pós-flop com 3+ jogadores"
    if not _voluntary(state, street):
        return "primeiro a falar no pós-flop"
    return KNOWN
