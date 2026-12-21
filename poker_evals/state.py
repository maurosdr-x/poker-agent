"""NLHE decision state (heads-up, or 6-max when game == "6max"): rendering, action parsing and legality.

A state is a plain dict (so it can live in JSONL):
    street            "preflop" | "flop" | "turn" | "river"
    hero_position     "SB" (button, acts first preflop) | "BB"
    hero_cards        ["Ah", "Kd"]
    board             ["Qs", "7h", "2c"]
    pot               chips in the middle, including bets on this street (bb)
    to_call           amount hero must add to call (bb)
    hero_stack        hero chips behind (bb)
    villain_stack     villain chips behind (bb)
    opponents         6-max only: [{"pos", "stack"}] for every opponent still in the hand
    history           free text describing the action so far
    legal             {"fold": bool, "check": bool, "call": float|None,
                       "bet": [min, max]|None, "raise": [min, max]|None, "allin": bool}

Bet / raise amounts are "to" amounts: the total hero has put in on this street after acting.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

EPS = 1e-6

ANSWER_FORMAT_DECISION = "ANSWER: <fold | check | call | bet X | raise X | allin>"


def fmt(x: float) -> str:
    return f"{x:.1f}" if abs(x - round(x, 1)) < EPS else f"{x:.2f}"


def _header(state: dict) -> list[str]:
    if state.get("game") == "6max":
        opp = ", ".join(f"{o['pos']} ({fmt(o['stack'])} bb behind)" if o["stack"] > EPS else f"{o['pos']} (all-in)"
                        for o in state["opponents"])
        lines = [
            "Game: 6-max No-Limit Texas Hold'em. All amounts are in big blinds (bb).",
            "Seats, in preflop acting order: UTG, HJ, CO, BTN, SB, BB. Blinds: SB 0.5 bb, BB 1 bb.",
            f"Your position: {state['hero_position']}",
            f"Your cards: {' '.join(state['hero_cards'])}",
            f"Board: {' '.join(state['board']) if state['board'] else '(none)'} [{state['street']}]",
            f"Action so far: {state['history']}",
            f"Opponents still in the hand: {opp}",
            f"Pot: {fmt(state['pot'])} bb",
            f"Your stack: {fmt(state['hero_stack'])} bb",
        ]
        if state["hero_street_contrib"] > EPS:
            lines.append(f"You have already put in {fmt(state['hero_street_contrib'])} bb on this street.")
        return lines
    pos = "small blind (button)" if state["hero_position"] == "SB" else "big blind"
    return [
        "Game: Heads-up No-Limit Texas Hold'em. All amounts are in big blinds (bb).",
        f"Your position: {pos}",
        f"Your cards: {' '.join(state['hero_cards'])}",
        f"Board: {' '.join(state['board']) if state['board'] else '(none)'} [{state['street']}]",
        f"Action so far: {state['history']}",
        f"Pot: {fmt(state['pot'])} bb",
        f"Your stack: {fmt(state['hero_stack'])} bb | Opponent stack: {fmt(state['villain_stack'])} bb",
    ]


def render_state(state: dict, extra: str = "") -> str:
    lg = state["legal"]
    lines = _header(state)
    lines.append(
        f"Amount to call: {fmt(state['to_call'])} bb" if state["to_call"] > EPS else "There is no bet to call."
    )
    if extra:
        lines.append(extra)
    lines.append("Legal actions:")
    if lg.get("fold"):
        lines.append("- fold")
    if lg.get("check"):
        lines.append("- check")
    if lg.get("call") is not None:
        lines.append(f"- call ({fmt(lg['call'])} bb)")
    if lg.get("bet"):
        lo, hi = lg["bet"]
        lines.append(f"- bet X, with X between {fmt(lo)} and {fmt(hi)} bb")
    if lg.get("raise"):
        lo, hi = lg["raise"]
        lines.append(f"- raise X (raise to a total of X bb), with X between {fmt(lo)} and {fmt(hi)} bb")
    if lg.get("allin"):
        lines.append("- allin")
    lines.append("")
    lines.append("Give your final decision on the last line, exactly in this format:")
    lines.append(ANSWER_FORMAT_DECISION)
    return "\n".join(lines)


# --------------------------------------------------------------------------- parsing

@dataclass
class Action:
    kind: str  # fold | check | call | bet | raise | allin
    amount: float | None = None
    strict: bool = True  # found after an "ANSWER:" tag


_ALLIN_WORDS = r"(?:all[\s\-_]*in|allin|shove|jam|push)"
_ACTION_RE = re.compile(
    rf"\b({_ALLIN_WORDS}|fold|check|call|bet|raise)\b(?:\s*(?:to|of)?\s*\$?(\d+(?:\.\d+)?))?",
    re.IGNORECASE,
)
_ANSWER_RE = re.compile(r"ANSWER\s*[:\-]\s*(.+)", re.IGNORECASE)


def _strip_markup(text: str) -> str:
    return text.replace("*", "").replace("`", "")


def _first_action(fragment: str) -> tuple[str, float | None] | None:
    m = _ACTION_RE.search(fragment)
    if not m:
        return None
    word = m.group(1).lower()
    kind = "allin" if re.fullmatch(_ALLIN_WORDS, word, re.IGNORECASE) else word
    amount = float(m.group(2)) if m.group(2) else None
    return kind, amount


def parse_action(text: str) -> Action | None:
    """Prefer the last 'ANSWER:' line; fall back to the last non-empty line only.

    The fallback deliberately ignores the rest of the text: picking an action word out of
    (possibly truncated) reasoning would give credit for answers the model never gave.
    """
    text = _strip_markup(text or "")
    answers = _ANSWER_RE.findall(text)
    if answers:
        got = _first_action(answers[-1])
        if got:
            return Action(got[0], got[1], strict=True)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if lines:
        matches = list(_ACTION_RE.finditer(lines[-1]))
        if matches:
            got = _first_action(matches[-1].group(0))
            if got:
                return Action(got[0], got[1], strict=False)
    return None


# --------------------------------------------------------------------------- legality

@dataclass
class Judgement:
    action: str | None  # normalized action kind actually taken, or None if unparseable/illegal
    parsed: bool
    strict: bool
    legal_type: bool
    size_ok: bool  # True for unsized actions; for bet/raise: amount present and in range

    @property
    def valid(self) -> bool:
        return self.parsed and self.legal_type and self.size_ok


def judge(state: dict, act: Action | None) -> Judgement:
    if act is None:
        return Judgement(None, False, False, False, False)
    lg = state["legal"]
    kind, amt = act.kind, act.amount

    if kind in ("bet", "raise"):
        rng = lg.get("bet") or lg.get("raise")
        max_to = state["hero_stack"] + _hero_street_contrib(state)
        # A sized bet/raise that uses the whole stack is an all-in.
        if amt is not None and lg.get("allin") and abs(amt - max_to) < 0.05:
            return Judgement("allin", True, act.strict, True, True)
        if not rng:
            return Judgement(None, True, act.strict, False, False)
        size_ok = amt is not None and rng[0] - EPS <= amt <= rng[1] + EPS
        return Judgement(kind, True, act.strict, True, size_ok)

    ok = {
        "fold": bool(lg.get("fold")),
        "check": bool(lg.get("check")),
        "call": lg.get("call") is not None,
        "allin": bool(lg.get("allin")),
    }[kind]
    # Calling all-in for less is the same as going all-in.
    if kind == "call" and ok and lg["call"] >= state["hero_stack"] - EPS:
        kind = "allin"
    return Judgement(kind if ok else None, True, act.strict, ok, True)


def _hero_street_contrib(state: dict) -> float:
    return float(state.get("hero_street_contrib", 0.0))
