"""Round 10, FEATURE 6 — the curiosity engine (python mirror).

The mind notices words it USES but cannot EXPLAIN (no meaning entry);
repeated sightings become information gaps, and a periodic scan turns the
biggest gaps into real goals ("learn about X"). Teaching the word removes
the gap. "Known" = has a meaning, NOT merely seen — the language models
learn every observed word, so vocabulary membership would hide every gap.
"""

from __future__ import annotations

import threading
from typing import Callable, Dict, List, Optional, Tuple


class CuriosityEngine:
    """Information-gap bookkeeping that becomes real goals."""

    def __init__(self, known_words: Callable[[], List[str]]):
        self._known_words = known_words
        self._lock = threading.Lock()
        self._gaps: Dict[str, int] = {}
        self._known: set = set()

    def observe(self, token: str) -> None:
        if len(token) < 4 or not token.isalpha():
            return
        key = token.lower()
        with self._lock:
            if key in self._known:
                return
            self._gaps[key] = min(self._gaps.get(key, 0) + 1, 60)

    def refresh_known(self) -> None:
        with self._lock:
            self._known = {w.lower() for w in self._known_words()}
            for word in self._known:
                self._gaps.pop(word, None)

    def top_gaps(self, max_n: int = 5) -> List[Tuple[str, int]]:
        with self._lock:
            ranked = sorted(self._gaps.items(),
                            key=lambda kv: (-kv[1], kv[0]))
            return [(w, c) for w, c in ranked[:max_n]]

    def ensure_goals(self, goal_manager, max_new: int = 2) -> List:
        """Turns the top gaps into goals; returns the goals created.
        GoalManager keeps its goals in `.goals` (Goal.description/done)."""
        created: List = []
        if goal_manager is None:
            return created
        existing = [getattr(g, "description", "")
                    for g in getattr(goal_manager, "goals", [])]
        for word, count in self.top_gaps(max_new + 2):
            if count < 2:                 # one sighting is noise
                continue
            name = f"learn about {word}"
            if name in existing:
                continue
            created.append(goal_manager.add_goal(
                name, priority=min(0.8, max(0.3, 0.3 + count / 60.0))))
        return created

    def mark_learned(self, word: str) -> None:
        with self._lock:
            self._known.add(word.lower())
            self._gaps.pop(word.lower(), None)
