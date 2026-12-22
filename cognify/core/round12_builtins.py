"""Round 12 — timeline, turn policy, user model, idioms (python mirror of
the C# Core/Timeline.cs, Core/TurnPolicy.cs, Core/UserModel.cs and
Core/IdiomTable.cs; see FEATURES.md).

Timeline (FEATURE 12): a cycle-stamped diary of significant moments —
milestones (first dialogues, first consolidation, first dream) plus vivid
moments (flashbulb-grade emotion or a high-intensity stimulus).

TurnPolicy (FEATURE 48): trivial back-channels ("ok", "hmm", "lol")
get a brief acknowledgment instead of a performance — trained dialogue
replies still win.

UserModel (FEATURE 46): observed aggregates about the speaker — turns,
average length, recurring topics, mood trend — answering "what do you
know about me" with exactly what was seen, nothing invented.

IdiomTable (FEATURE 25): idiom meaning questions are answered from the
table; an idiom in ordinary text gets a transparency note so the mind
never silently takes it literally.
"""

from __future__ import annotations

import threading
from typing import Dict, List, Optional, Tuple

from ..util import tokenize

_BACKCHANNELS = {
    "ok", "okay", "hmm", "hmmm", "hm", "lol", "lmao", "haha", "hehe",
    "yes", "yeah", "yep", "yup", "no", "nope", "nah", "sure", "fine",
    "wow", "oh", "uh", "um", "hey", "hi", "hello", "bye", "thanks",
    "thank", "great", "nice", "cool",
}

_STOP_SHORT = {
    "the", "a", "an", "and", "or", "but", "if", "then", "so", "of", "to",
    "in", "on", "at", "by", "for", "with", "is", "are", "was", "were",
    "do", "does", "did", "it", "this", "that", "i", "you", "me", "my",
    "we", "us", "our", "be", "am", "as", "about",
}

_IDIOMS: Tuple[Tuple[str, str], ...] = (
    ("break a leg", "good luck"),
    ("piece of cake", "something very easy"),
    ("spill the beans", "reveal the secret"),
    ("hit the books", "start studying hard"),
    ("under the weather", "feeling slightly ill"),
    ("raining cats and dogs", "raining very heavily"),
    ("the ball is in your court", "it is your decision now"),
    ("once in a blue moon", "very rarely"),
    ("cost an arm and a leg", "very expensive"),
    ("let the cat out of the bag", "reveal a secret by accident"),
    ("bite the bullet", "face something painful bravely"),
    ("hit the nail on the head", "describe a problem exactly"),
)


def is_trivial(text: str) -> bool:
    """True when the input deserves only a brief acknowledgment."""
    if not text or not text.strip():
        return True
    # Gratitude is a protocol turn (FEATURE 21), not a back-channel: it
    # deserves the warm you're-welcome, not a bare "noted."
    from .round14_builtins import is_thanks
    if is_thanks(text):
        return False
    tokens = tokenize(text)
    if "?" in text:
        return False
    if len(tokens) > 3:
        return False
    return all(t in _BACKCHANNELS or t in _STOP_SHORT for t in tokens)


ACKNOWLEDGMENT = "noted."


# ---- FEATURE 12: timeline ---------------------------------------------------

class Timeline:
    """Cycle-stamped diary of significant moments, newest last, capped."""

    def __init__(self, max_entries: int = 64):
        self._lock = threading.Lock()
        self._entries: List[Tuple[int, str]] = []
        self._max = max_entries

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._entries)

    def record(self, cycle: int, moment: str) -> None:
        if not moment or not moment.strip():
            return
        with self._lock:
            if (self._entries and self._entries[-1][0] == cycle
                    and self._entries[-1][1] == moment.strip()):
                return
            self._entries.append((cycle, moment.strip()))
            if len(self._entries) > self._max:
                self._entries.pop(0)

    def recent(self, max_items: int = 8) -> List[str]:
        with self._lock:
            snapshot = list(self._entries)
        return [f"cycle {c}: {m}" for c, m in snapshot[-max(0, max_items):]]


# ---- FEATURE 46: user model ----------------------------------------------------

class UserModel:
    """Observed aggregates about the speaker; nothing invented."""

    def __init__(self):
        self._lock = threading.Lock()
        self._turns = 0
        self._total_words = 0
        self._tone_sum = 0.0
        self._topics: Dict[str, int] = {}

    def observe(self, text: str, tone: float) -> None:
        if not text or not text.strip():
            return
        tokens = tokenize(text)
        with self._lock:
            self._turns += 1
            self._total_words += len(tokens)
            self._tone_sum += tone
            for t in tokens:
                if len(t) < 4 or t in _STOP_SHORT:
                    continue
                self._topics[t] = self._topics.get(t, 0) + 1

    def profile(self) -> Dict[str, str]:
        with self._lock:
            turns = self._turns
            avg = round(self._total_words / turns, 1) if turns else 0
            mood = ("unknown" if turns == 0
                    else "positive" if self._tone_sum / turns > 0.15
                    else "negative" if self._tone_sum / turns < -0.15
                    else "neutral")
            topics = [t for t, n in sorted(self._topics.items(),
                                           key=lambda kv: -kv[1]) if n >= 2][:3]
        return {
            "turns": str(turns),
            "avg_words": str(avg),
            "mood_trend": mood,
            "favorite_topics": ", ".join(topics) if topics else "not enough data",
        }

    def summarize(self) -> str:
        p = self.profile()
        return (f"so far I've heard {p['turns']} turns from you; your messages "
                f"average {p['avg_words']} words; you keep coming back to "
                f"{p['favorite_topics']}; and the mood of our exchange reads "
                f"{p['mood_trend']}.")


# ---- FEATURE 25: idioms ----------------------------------------------------------

def find_idiom(text: str) -> Optional[Tuple[str, str]]:
    if not text:
        return None
    flat = text.lower()
    for phrase, meaning in _IDIOMS:
        if phrase in flat:
            return (phrase, meaning)
    return None


def idiom_meaning_question(text: str) -> Optional[Tuple[str, str]]:
    """The idiom when the text ASKS what it means, else None."""
    if not text:
        return None
    hit = find_idiom(text)
    if hit is None:
        return None
    tokens = tokenize(text)
    asks = (any(t in {"what", "mean", "means", "define"} for t in tokens[:4])
            or "mean" in tokens or "means" in tokens
            or "what does" in text.lower())
    return hit if asks else None


def idiom_note(hit: Tuple[str, str]) -> str:
    return f"(I know that idiom — '{hit[0]}' means {hit[1]})"
