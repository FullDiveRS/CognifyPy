"""Round 17 — knowledge services (python mirror of the C# QuizBook and
the Mind knowledge-service band; see FEATURES2.md).

FEATURE 91 spaced-repetition bookkeeping, 92 quiz mode, 63 question
classification helper, plus parse helpers for contradiction detection
(57).
"""

from __future__ import annotations

import datetime as _dt
import re
from typing import Any, List, Optional, Tuple


class QuizBook:
    """Quiz mode with spaced-repetition bookkeeping over taught facts."""

    def __init__(self) -> None:
        self.log: dict = {}
        self.pending: Optional[Tuple[str, str]] = None
        self._asked = 0

    @property
    def has_pending(self) -> bool:
        return self.pending is not None

    @property
    def score(self) -> Tuple[int, int]:
        """Quiz tally for progress reports (FEATURE 94)."""
        return (self._asked, sum(v[1] for v in self.log.values()))

    @staticmethod
    def is_quiz_request(text: str) -> bool:
        flat = text.lower().strip()
        return "quiz me" in flat or "test me" in flat

    def next_question(self, facts: List[Any]) -> Optional[str]:
        """Pick the least-recently-asked fact (weakest first)."""
        cands = [f for f in facts
                 if getattr(f, "predicate", "") in ("is", "is-a", "have", "has")]
        if not cands:
            return None
        self._asked += 1
        cands.sort(key=lambda f: self.log.get(f.subject, (_dt.datetime.min, 0))[0])
        f = cands[0]
        prev = self.log.get(f.subject, (_dt.datetime.min, 0))
        self.log[f.subject] = (_dt.datetime.utcnow(), prev[1])
        self.pending = (f.subject, f.object)
        return f"Quick quiz: what is {f.subject}? (answer in your next message)"

    def check_answer(self, text: str) -> Optional[Tuple[bool, str]]:
        if not self.pending:
            return None
        subject, answer = self.pending
        self.pending = None
        correct = bool(text and text.strip()) and answer.lower() in text.lower()
        if correct and subject in self.log:
            self.log[subject] = (self.log[subject][0], self.log[subject][1] + 1)
        return (correct, answer)


# ---- FEATURE 63: question classification --------------------------------------------

_QUESTION_KINDS = (
    ("why", "why"), ("how", "how"), ("who", "who"),
    ("when", "when"), ("where", "where"), ("what", "what"),
)


def classify_question(text: str) -> Optional[str]:
    flat = text.lower().strip()
    for token, kind in _QUESTION_KINDS:
        if flat.startswith(token):
            return kind
    return None


# ---- FEATURE 57: teaching-pattern parse for contradiction detection -------------------

_TEACH_RE = re.compile(
    r"^([a-z][a-z ]{2,30}?)\s+(?:is|are)\s+(?:a|an|the)?\s*([a-z][a-z -]{2,30})$",
    re.I)


def parse_teaching(text: str) -> Optional[Tuple[str, str]]:
    """("a quokka is a bird") → ("quokka", "bird"); articles stripped."""
    m = _TEACH_RE.match(text.strip())
    if not m:
        return None
    subj = re.sub(r"^(the|a|an)\s+", "", m.group(1).strip(), flags=re.I)
    return (subj, m.group(2).strip())
