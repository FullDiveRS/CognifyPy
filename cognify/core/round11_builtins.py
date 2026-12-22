"""Round 11 — consolidation, coreference, debate, error diary (python
mirror of the C# Core/Consolidator.cs, Core/CoreferenceTracker.cs,
Core/DebateEngine.cs and Learning/ErrorDiary.cs; see FEATURES.md).

Consolidator (FEATURE 13): re-summarizes raw transcripts into compact
semantic facts, each episode ONCE (tracked by record id).

CoreferenceTracker (FEATURE 23): remembers the last content word of the
user's turn (the antecedent) and resolves pronoun-only follow-ups —
"where does it live?" swaps "it" for the antecedent.

DebateEngine (FEATURE 35): two internal personas argue "should …?"
questions from stored evidence — positively-toned memories count FOR,
negatively-toned ones AGAINST, the judge weighs the points, ties stay
honest ("it depends").

ErrorDiary (FEATURE 43): the mind remembers its own mistakes (situation +
correction); a matching situation surfaces the note before answering.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Set

from ..util import tokenize

_STOP = {
    "the", "a", "an", "and", "or", "but", "if", "then", "so", "because",
    "of", "to", "in", "on", "at", "by", "for", "with", "about", "as",
    "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "does", "did", "doing", "have", "has", "had", "having",
    "will", "would", "can", "could", "should", "shall", "may", "might",
    "must", "not", "no", "yes", "it", "its", "this", "that", "these",
    "those", "there", "here", "he", "she", "they", "them", "him", "her",
    "his", "hers", "their", "theirs", "i", "me", "my", "we", "us", "our",
    "you", "your", "what", "which", "who", "whom", "where", "when", "why",
    "how", "from", "up", "down", "out", "over", "under", "than", "too",
    "very", "just", "now", "also", "at", "near", "into", "onto",
}

_PRONOUNS = {"it", "he", "she", "they", "him", "her", "them"}

_QUESTION_OPENERS = {
    "where", "when", "who", "what", "why", "how", "does", "do", "did",
    "is", "are", "was", "were", "can", "could", "will", "would",
}

_DEBATE_FILLERS = {
    "should", "i", "you", "we", "do", "does", "is", "are", "the", "a", "an",
    "or", "not", "to", "for", "against", "yes", "no", "me", "my", "it",
    "this", "that", "what", "how", "why", "can", "could", "would",
}


def content_tokens(text: str) -> List[str]:
    return [t for t in tokenize(text) if len(t) > 2 and t not in _STOP]


def topic_of(text: str) -> str:
    """Compact subject of a line: the last long content word, like the C#
    ResponseComposer.TopicOf."""
    words = content_tokens(text)
    while len(words) > 1 and words[-1] in {"have", "be", "do", "did", "will",
                                           "may", "might", "must", "get", "got",
                                           "way", "one"}:
        words.pop()
    for w in reversed(words):
        if len(w) >= 4:
            return w
    return words[-1] if words else "that"


# ---- FEATURE 13: consolidation --------------------------------------------

class Consolidator:
    """Distills transcripts into semantic facts, each once."""

    def __init__(self):
        self._lock = threading.Lock()
        self._done: Set[int] = set()

    @property
    def done(self) -> int:
        with self._lock:
            return len(self._done)

    def run(self, records: Iterable, topic: Callable[[str], str],
            max_count: int) -> List[str]:
        summaries: List[str] = []
        with self._lock:
            for rec in sorted((r for r in records
                               if getattr(r, "id", None) not in self._done),
                              key=lambda r: getattr(r, "created", 0))[:max(0, max_count)]:
                clause = (rec.content or "").rstrip(".!?")
                first = clause.split(".")[0].strip() if clause else ""
                if len(first) > 90:
                    first = first[:90] + "..."
                summaries.append(f"earlier I learned about {topic(rec.content)} — {first}")
                self._done.add(rec.id)
        return summaries


# ---- FEATURE 23: coreference -------------------------------------------------

class CoreferenceTracker:
    """Antecedent tracking + pronoun-only resolution."""

    def __init__(self):
        self._antecedent: Optional[str] = None

    def update(self, text: str) -> None:
        if not text or not text.strip():
            return
        last = None
        for tok in tokenize(text):
            if len(tok) < 4 or tok in _STOP or tok in _PRONOUNS:
                continue
            last = tok
        if last is not None:
            self._antecedent = last

    def resolve(self, text: str) -> str:
        if not text or not text.strip() or self._antecedent is None:
            return text
        tokens = tokenize(text)
        if not any(t in _PRONOUNS for t in tokens):
            return text
        pronoun_only = not any(len(t) >= 4 and t not in _STOP and t not in _PRONOUNS
                               for t in tokens)
        is_question = ("?" in text
                       or any(t in _QUESTION_OPENERS for t in tokens[:2]))
        if not pronoun_only and not is_question:
            return text
        for raw in text.split(" "):
            bare = raw.strip(",.!?:;\"'")
            if bare.lower() in _PRONOUNS:
                return text.replace(bare, self._antecedent, 1)
        return text


# ---- FEATURE 35: debate -------------------------------------------------------

@dataclass
class Verdict:
    topic: str
    side: str
    pro: int
    con: int
    pro_points: List[str]
    con_points: List[str]

    def render(self) -> str:
        pro_txt = "; ".join(self.pro_points) if self.pro_points else "nothing stored supports it"
        con_txt = "; ".join(self.con_points) if self.con_points else "nothing stored opposes it"
        return (f"I weighed both sides of {self.topic}: the case FOR ({self.pro}): {pro_txt}; "
                f"the case AGAINST ({self.con}): {con_txt}. So I lean {self.side}.")


def debate_topic(question: str) -> str:
    words = [t for t in tokenize(question)
             if len(t) >= 3 and t not in _DEBATE_FILLERS]
    return " ".join(words) if words else (question or "").strip().lower()


def debate_weigh(question: str, evidence: Iterable) -> Verdict:
    from ..emotions.slow_mood import tone
    topic_words = set(debate_topic(question).split())
    pro: List[str] = []
    con: List[str] = []
    for rec in evidence:
        content = getattr(rec, "content", str(rec))
        if not topic_words & set(tokenize(content)):
            continue                       # off-topic: not evidence
        t = tone(content)
        gist = content[:70] + ("..." if len(content) > 70 else "")
        if t > 0.15:
            pro.append(gist)
        elif t < -0.15:
            con.append(gist)
    side = ("for" if len(pro) > len(con)
            else "against" if len(con) > len(pro)
            else "it depends")
    return Verdict(debate_topic(question), side, len(pro), len(con), pro, con)


# ---- FEATURE 43: error diary ---------------------------------------------------

@dataclass
class DiaryEntry:
    situation: str
    correction: str
    flawed_reply: str


class ErrorDiary:
    """Remembered mistakes, matched by situation-token overlap."""

    def __init__(self, max_entries: int = 64):
        self._lock = threading.Lock()
        self._entries: List[DiaryEntry] = []
        self._max = max_entries

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._entries)

    def note(self, situation: str, correction: str, flawed_reply: str = "") -> bool:
        if not situation or not situation.strip():
            return False
        with self._lock:
            self._entries.append(DiaryEntry(situation.strip(),
                                            (correction or "").strip(),
                                            (flawed_reply or "").strip()))
            if len(self._entries) > self._max:
                self._entries.pop(0)
            return True

    def match(self, text: str) -> Optional[DiaryEntry]:
        if not text or not text.strip():
            return None
        tokens = {t for t in tokenize(text) if t not in _STOP}
        if not tokens:
            return None
        best, best_score = None, 0.0
        with self._lock:
            snapshot = list(self._entries)
        for e in snapshot:
            sit = {t for t in tokenize(e.situation) if t not in _STOP}
            if not sit:
                continue
            overlap = len(sit & tokens) / len(sit)
            if overlap > best_score:
                best, best_score = e, overlap
        return best if best_score >= 0.5 else None
