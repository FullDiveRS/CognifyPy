"""Round 10, FEATURES 28/37/41/45 — expression + metacognition mirrors.

response_governor: answer length matches question weight (trim-only).
calibration: predicted confidence vs outcomes, Brier score, plain verdict.
self_model: capability registry answering "can you …?" honestly.
decision_trace: the "why did you say that?" decision path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

_SENTENCE_SPLIT = re.compile(r"[.!?]")


# ---- FEATURE 28: length governor ----------------------------------------

def target_sentences(stimulus: str) -> int:
    if not stimulus or not stimulus.strip():
        return 1
    text = stimulus.strip()
    tokens = len(text.split())
    asks = (text.lower().startswith(("what", "why", "how", "explain", "describe"))
            or "?" in text)
    clauses = text.count(",") + text.count(";") + text.count(" ")
    if tokens <= 3 and not asks:
        return 1
    if not asks:
        return 1 if tokens <= 8 else 2
    return 3 if (clauses > 12 or tokens > 16) else 2


def trim(content: str, target: int) -> str:
    if not content or not content.strip() or target < 1:
        return content
    sentences: List[str] = []
    start = 0
    for i, ch in enumerate(content):
        if ch in ".!?" and not (0 < i and content[i - 1].isdigit()
                                and i + 1 < len(content) and content[i + 1].isdigit()):
            piece = content[start:i + 1].strip()
            if piece:
                sentences.append(piece)
            start = i + 1
    tail = content[start:].strip()
    if tail:
        sentences.append(tail)
    if len(sentences) <= target:
        return content
    return " ".join(sentences[:target])


# ---- FEATURE 37: calibration ----------------------------------------------

class CalibrationTracker:
    """Brier score over (claimed confidence, outcome) pairs."""

    def __init__(self, max_samples: int = 512):
        self._samples: List[Tuple[float, bool]] = []
        self._max = max_samples

    @property
    def count(self) -> int:
        return len(self._samples)

    def record(self, confidence: float, correct: bool) -> None:
        self._samples.append((max(0.0, min(1.0, float(confidence))), bool(correct)))
        if len(self._samples) > self._max:
            self._samples.pop(0)

    def brier_score(self) -> float:
        if not self._samples:
            return 0.0
        return sum((c - (1.0 if ok else 0.0)) ** 2 for c, ok in self._samples) / len(self._samples)

    def mean_confidence(self) -> float:
        return sum(c for c, _ in self._samples) / len(self._samples) if self._samples else 0.0

    def accuracy(self) -> float:
        return sum(1.0 for _, ok in self._samples if ok) / len(self._samples) if self._samples else 0.0

    def report(self) -> str:
        if self.count < 3:
            return "not enough outcomes to judge my own certainty yet"
        brier = self.brier_score()
        gap = self.mean_confidence() - self.accuracy()
        verdict = ("my certainty is trustworthy" if brier < 0.15
                   else "I am over-confident — I should hedge more" if gap > 0.12
                   else "I am too timid — my guesses are better than I admit" if gap < -0.12
                   else "reasonably calibrated")
        return (f"brier {brier:.2f} over {self.count} outcomes, "
                f"claimed {self.mean_confidence():.2f} vs actual {self.accuracy():.2f} — {verdict}")


# ---- FEATURE 41: self-model --------------------------------------------------

@dataclass
class Skill:
    name: str
    keywords: Tuple[str, ...]
    proficiency: float
    evidence: int = 0


class SelfModel:
    """Capability registry behind honest 'can you …?' answers."""

    def __init__(self):
        self._skills: Dict[str, Skill] = {}

    @property
    def skills(self) -> List[Skill]:
        return sorted(self._skills.values(), key=lambda s: -s.proficiency)

    def register(self, name: str, keywords: List[str], proficiency: float = 0.6) -> None:
        self._skills[name] = Skill(name, tuple(keywords),
                                   max(0.0, min(1.0, float(proficiency))))

    def note_use(self, name: str, success: bool) -> None:
        skill = self._skills.get(name)
        if skill is None:
            return
        p = skill.proficiency + (0.1 if success else -0.1) * (1 - skill.proficiency)
        self._skills[name] = Skill(skill.name, skill.keywords,
                                   max(0.05, min(0.99, p)), skill.evidence + 1)

    def try_answer_can_you(self, stimulus: str) -> Optional[str]:
        text = (stimulus or "").strip().lower()
        if not text.startswith(("can you", "could you", "do you know how to")):
            return None
        request = (text.replace("can you", "").replace("could you", "")
                   .replace("do you know how to", "").strip(" ?."))

        best, best_overlap = None, 0
        for skill in self._skills.values():
            overlap = sum(1 for k in skill.keywords if k in request)
            if overlap > best_overlap:
                best, best_overlap = skill, overlap

        if best is None or best_overlap == 0:
            names = [s.name for s in self.skills[:3]]
            if names:
                return f"not yet — I cannot {request}. What I can do: {', '.join(names)}."
            return f"not yet — I cannot {request}; nothing is registered yet."
        if best.proficiency >= 0.5:
            return (f"yes — {best.name} (skill {best.proficiency:.2f}, {best.evidence} uses). "
                    f"{request}: that is within my range.")
        return (f"partly — {best.name} is still new to me (skill {best.proficiency:.2f}), "
                f"so I would try {request} carefully.")


# ---- FEATURE 45: decision trace ------------------------------------------------

@dataclass
class DecisionTrace:
    source: str = "unknown"
    confidence: float = 0.0
    style_name: str = "unknown"
    recalled: int = 0
    mood: str = "steady"
    stimulus: str = ""
    note: Optional[str] = None

    def render(self) -> str:
        base = (f"my last reply came from the {self.source} (style {self.style_name}, "
                f"confidence {self.confidence:.2f}) while feeling {self.mood}, "
                f"with {self.recalled} memory surface{'s' if self.recalled == 1 else ''} "
                f"— you said: {self.stimulus[:50]}")
        if self.note:
            base += f"; also: {self.note}"
        return base
