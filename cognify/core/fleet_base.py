"""ROUND 22 — the fleet base layer: one uniform shape for fifty
micro-modules registered through MindBuilder. A fleet module is a
trigger plus an honest reply; the mind's band consults the fleet only
when nothing else answered (no dialogue, no knowledge lookup, no
arithmetic, no reasoning answer), so fleet modules are last-resort
helpers, never overrides."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional


class MicroModule:
    """One fleet module: `matches` on the lowercased stimulus, `reply`
    returning the spoken line or None to pass the turn on."""

    name = "fleet-module"

    def matches(self, low: str) -> bool:
        raise NotImplementedError

    def reply(self, text: str, mind: Any) -> Optional[str]:
        raise NotImplementedError


def after(low: str, marker: str) -> Optional[str]:
    """The payload after a trigger marker, or None when absent."""
    i = low.find(marker)
    if i < 0:
        return None
    rest = low[i + len(marker):].strip().strip('"').strip()
    return rest or None


def rotate(mind: Any, key: str, options: List[str]) -> str:
    """Deterministic rotation — same input sequence, same replies, so
    tests are stable without a random source."""
    i = mind._fleet_state.get(key, 0)
    mind._fleet_state[key] = i + 1
    return options[abs(i) % len(options)]


def honest(topic: str) -> str:
    """The fleet's honest fallback for an unknown payload."""
    return (f"I don't have {topic} on record yet — teach me one and "
            "I will remember it.")


def fmt2(value: float) -> str:
    """Two-decimal money formatting."""
    return f"{value:.2f}"


def number(word: str) -> Optional[float]:
    """Parse a plain number, tolerating commas."""
    try:
        return float(word.replace(",", ""))
    except ValueError:
        return None


WORD_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def count_word(word: str) -> Optional[int]:
    """A digit or a number word, for "roll three dice" style triggers."""
    if word in WORD_NUMBERS:
        return WORD_NUMBERS[word]
    n = number(word)
    return int(n) if n is not None and 0 < n <= 20 else None


_MONTHS = {"january": 1, "february": 2, "march": 3, "april": 4, "may": 5,
           "june": 6, "july": 7, "august": 8, "september": 9,
           "october": 10, "november": 11, "december": 12}


def month_day(payload: str) -> Optional[tuple]:
    """Parse "march 15" / "15 march" into (month, day)."""
    m = re.search(r"([a-z]+)\s+(\d{1,2})", payload)
    if m and m.group(1) in _MONTHS:
        return _MONTHS[m.group(1)], int(m.group(2))
    m = re.search(r"(\d{1,2})\s+([a-z]+)", payload)
    if m and m.group(2) in _MONTHS:
        return _MONTHS[m.group(2)], int(m.group(1))
    return None


def month_only(payload: str) -> Optional[int]:
    """A bare month name inside a payload."""
    for name, num in _MONTHS.items():
        if name in payload:
            return num
    return None
