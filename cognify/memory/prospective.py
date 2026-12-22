"""Round 10, FEATURE 11 — prospective memory: remembering to DO later.

The mind stores a trigger (words to watch for) and an action; every cycle,
incoming text is checked against pending triggers (ALL trigger words present
or the trigger contained verbatim). One-shot intentions fire once; recurring
ones stay pending. Mirrors the C# ProspectiveBook.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import List


@dataclass
class Reminder:
    trigger: str
    action: str
    one_shot: bool = True


def _tokens(text: str) -> set:
    return {t for t in (w.strip(",.!?:;\"'") for w in text.lower().split()) if len(t) > 1}


class ProspectiveBook:
    """Stored intentions that fire on future input."""

    def __init__(self):
        self._lock = threading.Lock()
        self._items: List[tuple] = []   # (Reminder, fired: bool)

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._items)

    @property
    def pending(self) -> int:
        with self._lock:
            return sum(1 for _, fired in self._items if not fired)

    def add(self, trigger: str, action: str, one_shot: bool = True) -> bool:
        if not trigger or not trigger.strip() or not action or not action.strip():
            return False
        with self._lock:
            self._items.append((Reminder(trigger.strip(), action.strip(), one_shot), False))
            return True

    def check(self, text: str) -> List[str]:
        """Fires matching pending intentions; returns their actions."""
        fired: List[str] = []
        if not text or not text.strip():
            return fired
        tokens = _tokens(text)
        with self._lock:
            snapshot = list(self._items)
        for item, was_fired in snapshot:
            if was_fired and item.one_shot:
                continue
            trigger_words = _tokens(item.trigger)
            hit = (item.trigger.lower() in text.lower()
                   or (trigger_words and trigger_words.issubset(tokens)))
            if not hit:
                continue
            fired.append(item.action)
            with self._lock:
                for i, (it, _) in enumerate(self._items):
                    if it is item:
                        self._items[i] = (it, True)
                        break
        return fired
