"""Round 18 — memory band (python mirror of the C# Memory/RecallRanker.cs;
see FEATURES2.md).

FEATURE 51 ranked recall (position prior + recency + importance),
FEATURE 52 topic index, FEATURE 55 Ebbinghaus spacing, FEATURE 56
episodic tag extraction.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any, Dict, List, Optional, Set, Tuple

_STOPWORDS: Set[str] = {
    "cause", "causes", "does", "make", "makes", "like", "just",
    "because", "been", "being", "want", "wants", "know", "tell",
    "that", "this", "with", "from", "have", "just", "really", "about",
    "would", "could", "should", "there", "their", "they", "them",
    "then", "than", "what", "when", "where", "which", "while", "very",
}

_COMMON_UPPER = {"I", "I'm", "I've", "Monday", "Tuesday", "Wednesday",
                 "Thursday", "Friday", "Saturday", "Sunday"}


def topics_of(content: str) -> List[str]:
    out = []
    for raw in content.lower().replace(",", " ").replace(".", " ") \
            .replace("!", " ").replace("?", " ").replace(";", " ").split():
        w = raw.strip()
        if len(w) > 3 and w not in _STOPWORDS and w not in out:
            out.append(w)
    return out


def extract_tags(content: str, when: Optional[_dt.datetime] = None) -> List[str]:
    """FEATURE 56 — capitalized non-initial words plus the weekday."""
    tags: List[str] = []
    words = content.split()
    for i, raw in enumerate(words):
        w = raw.strip(",.!?;:\"")
        if i >= 1 and len(w) > 1 and w[0].isupper() and w not in _COMMON_UPPER:
            if w not in tags:
                tags.append(w)
    tags.append((when or _dt.datetime.now()).strftime("%a"))
    return tags[:4]


def spaced_decay(base_rate: float, recall_count: int) -> float:
    """FEATURE 55 — retrieval practice slows the decay (spacing effect)."""
    return base_rate * max(0.35, 1.0 - 0.1 * recall_count)


def ranked(pairs: List[Tuple[Any, float]], now: Optional[_dt.datetime] = None) -> List[Tuple[Any, float]]:
    """FEATURE 51 — blend the incoming order (which already carries
    relevance and mood-congruence) with recency and stored importance."""
    if len(pairs) <= 1:
        return pairs
    now = now or _dt.datetime.now()
    n = len(pairs)
    out = []
    for i, (rec, act) in enumerate(pairs):
        position = (n - i) / n
        last = getattr(rec, "last_access", None) or getattr(rec, "created", now.timestamp())
        if isinstance(last, (int, float)):
            age_minutes = max(0.0, now.timestamp() - float(last))
        else:
            age_minutes = max(0.0, (now - last).total_seconds() / 60.0)
        recency = 1.0 / (1.0 + age_minutes / 1800.0)  # 30-min half-life
        importance = float(getattr(rec, "importance", 0.5))
        score = 0.40 * position + 0.30 * recency + 0.30 * importance
        out.append((rec, score))
    out.sort(key=lambda p: p[1], reverse=True)
    return out


class TopicIndex:
    """FEATURE 52 — keyword index over stored memories."""

    def __init__(self) -> None:
        self._by_topic: Dict[str, List[Any]] = {}

    def update(self, record: Any) -> None:
        for topic in topics_of(getattr(record, "content", "")):
            bucket = self._by_topic.setdefault(topic, [])
            if record not in bucket:
                bucket.append(record)

    def lookup(self, topic: str) -> List[Any]:
        return list(self._by_topic.get(topic.strip().lower(), []))

    def top_terms(self, max_terms: int = 5) -> List[str]:
        ranked_topics = sorted(self._by_topic.items(),
                               key=lambda kv: (-len(kv[1]), kv[0]))
        return [t for t, _ in ranked_topics[:max_terms]]
