"""Task interface shared by every eval."""

from __future__ import annotations

import hashlib
import json
import random
import re
from typing import Any

_ANSWER_RE = re.compile(r"ANSWER\s*[:\-]\s*(.+)", re.IGNORECASE)
_NUMBER_RE = re.compile(r"-?\d+(?:[.,]\d+)?")


class Task:
    name: str = ""
    level: int = 0
    game: str = "any"  # "any" (game-agnostic) | "hu" | "6max"
    description: str = ""
    main_metric: str = ""
    higher_is_better: bool = True
    default_n: int = 100

    # ---- dataset
    def build(self, rng: random.Random, n: int) -> list[dict]:
        raise NotImplementedError

    def finalize(self, items: list[dict]) -> list[dict]:
        """Add id / task / fingerprint to freshly built items."""
        for i, it in enumerate(items):
            it["id"] = f"{self.name}-{i:04d}"
            it["task"] = self.name
            it["fp"] = fingerprint(it.get("situation", it))
        return items

    # ---- evaluation
    def prompt(self, item: dict) -> str:
        raise NotImplementedError

    def score(self, item: dict, response: str) -> dict:
        raise NotImplementedError

    def aggregate(self, scores: list[dict]) -> dict[str, dict]:
        raise NotImplementedError

    # ---- reference agents (used to validate the harness itself)
    def random_response(self, item: dict, rng: random.Random) -> str:
        raise NotImplementedError

    def oracle_response(self, item: dict) -> str:
        raise NotImplementedError


def fingerprint(obj: Any) -> str:
    """Stable hash of a situation. Use it to keep eval situations out of training data."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def extract_answer(response: str) -> tuple[str | None, bool]:
    """Return (answer_text, strict). strict=True when an 'ANSWER:' tag was found;
    otherwise the last non-empty line is used as a lenient fallback."""
    text = (response or "").replace("*", "").replace("`", "")
    found = _ANSWER_RE.findall(text)
    if found:
        return found[-1].strip(), True
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return (lines[-1], False) if lines else (None, False)


def parse_number(text: str | None) -> float | None:
    if not text:
        return None
    m = _NUMBER_RE.search(text)
    return float(m.group(0).replace(",", ".")) if m else None


def answer_suffix(fmt: str) -> str:
    return f"\n\nGive your final answer on the last line, exactly in this format:\nANSWER: {fmt}"
