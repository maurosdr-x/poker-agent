"""Card encoding: a card is an int 0..51, rank = c >> 2 (0='2' .. 12='A'), suit = c & 3."""

from __future__ import annotations

from typing import Iterable, Sequence

RANKS = "23456789TJQKA"
SUITS = "cdhs"
DECK: tuple[int, ...] = tuple(range(52))


def card(s: str) -> int:
    s = s.strip()
    if len(s) != 2:
        raise ValueError(f"invalid card: {s!r}")
    return RANKS.index(s[0].upper()) * 4 + SUITS.index(s[1].lower())


def cards(text: str | Iterable[str]) -> list[int]:
    """Parse 'AhKd' / 'Ah Kd' / ['Ah', 'Kd'] into ints."""
    if isinstance(text, str):
        t = text.replace(" ", "").replace(",", "")
        return [card(t[i : i + 2]) for i in range(0, len(t), 2)]
    return [card(x) for x in text]


def card_str(c: int) -> str:
    return RANKS[c >> 2] + SUITS[c & 3]


def cards_str(cs: Sequence[int]) -> str:
    return " ".join(card_str(c) for c in cs)


def rank(c: int) -> int:
    return c >> 2


def suit(c: int) -> int:
    return c & 3
