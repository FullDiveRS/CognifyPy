"""Round 10, FEATURES 1+2 — the slow mood with mood-congruent recall.

A baseline feeling that drifts over many cycles (events nudge it, it decays
toward neutral) and colors recall: memories whose tone is closest to the
current mood surface first, with a same-sign congruence bonus so even mild
moods pull matching traces forward. Mirrors the C# SlowMood.
"""

from __future__ import annotations

import math
import threading
from typing import Iterable, List, Optional, Sequence, Tuple

_POSITIVE = {"good", "great", "happy", "love", "win", "bright", "joy", "best",
             "nice", "calm", "fun", "sunny", "winning", "loved", "wonderful",
             "glad", "peaceful"}
_NEGATIVE = {"bad", "sad", "hate", "lose", "dark", "fear", "worst", "angry",
             "pain", "fail", "cold", "lonely", "failed", "loss", "tense",
             "restless", "awful"}

_VALENCE_BY_EMOTION = {
    "joy": 0.8, "love": 0.6, "trust": 0.6, "anticipation": 0.3,
    "surprise": 0.0, "fear": -0.8, "anger": -0.7, "sadness": -0.9,
    "disgust": -0.6,
}


def tone(text: str) -> float:
    """Tone of a text in -1..1 (public for tests and reuse)."""
    if not text or not text.strip():
        return 0.0
    pos = neg = 0
    for raw in text.lower().split():
        word = raw.strip(",.!?:;\"'")
        if word in _POSITIVE:
            pos += 1
        elif word in _NEGATIVE:
            neg += 1
    total = pos + neg
    if total == 0:
        return 0.0
    return max(-1.0, min(1.0, (pos - neg) / total))


class SlowMood:
    """Baseline valence (-1..1) + arousal (0..1), drifting per cycle."""

    def __init__(self, plasticity: float = 0.18, decay: float = 0.03):
        self.plasticity = plasticity
        self.decay = decay
        self._lock = threading.Lock()
        self._valence = 0.0
        self._arousal = 0.3

    @property
    def valence(self) -> float:
        with self._lock:
            return self._valence

    @property
    def arousal(self) -> float:
        with self._lock:
            return self._arousal

    def update(self, emotions=None, modality: str = "text") -> None:
        """Nudges the baseline from this cycle's felt emotion; decays toward
        neutral first. `emotions` is the mind's EmotionalState (or None)."""
        with self._lock:
            self._valence *= 1.0 - self.decay
            self._arousal += (0.3 - self._arousal) * self.decay
        if emotions is None:
            return
        dominant = emotions.dominant()
        if dominant is None:
            return
        # Mirror of C# DominantIntensity: the strongest active emotion.
        # EmotionalState keeps its values in `_values` (no public property).
        values = getattr(emotions, "intensities", None)
        if values is None:
            values = getattr(emotions, "_values", {})
        intensity = max(values.values()) if values else 0.0
        v = _VALENCE_BY_EMOTION.get(str(dominant).lower(), 0.0)
        k = self.plasticity * min(1.0, max(0.0, 0.4 + 0.6 * intensity))
        with self._lock:
            self._valence = max(-1.0, min(1.0, self._valence + (v - self._valence) * k))
            self._arousal = min(1.0, max(0.0,
                                self._arousal + (min(1.0, max(0.0, intensity)) - self._arousal) * k))

    def word(self) -> str:
        v, a = self.valence, self.arousal
        if v > 0.35 and a > 0.55:
            return "bright"
        if v > 0.35:
            return "content"
        if v < -0.35 and a > 0.55:
            return "tense"
        if v < -0.35:
            return "low"
        if a > 0.6:
            return "restless"
        return "steady"

    def order_recall(self, records: Sequence) -> List:
        """FEATURE 2 — mood-congruent ordering (closest tone first, with a
        same-sign congruence bonus)."""
        if len(records) <= 1:
            return list(records)
        v = self.valence

        def key(record):
            t = tone(getattr(record, "content", str(record)))
            distance = abs(t - v)
            if v != 0 and t != 0 and (t > 0) == (v > 0):
                distance -= 0.4
            return distance

        return sorted(records, key=lambda r: (key(r), getattr(r, "created_at", 0) or 0))
