"""Round 13 — honesty, time, tone, night-life (python mirror of the C#
Core/CalendarSense.cs, Core/BoundaryPolicy.cs and Learning/DreamJournal.cs;
see FEATURES.md).

CalendarSense (FEATURE 49): the mind knows what day it is; the clock is
injectable so tests can pin "today".

BoundaryPolicy (FEATURE 19): lookup questions are answered from taught
facts when they exist and met with an honest "I don't know" when they
don't — trained dialogues still win, and "what does X mean" stays with
the morphology handler.

Emotion-aware style (FEATURE 44): the reply's tone bends toward the
speaker's feeling — gentle when they are down, upbeat when elated,
steadying when afraid. Composer fallbacks only, feeling >= 0.15.

DreamJournal (FEATURE 51): every dreaming session is written down and
visitable via "what did you dream about?".
"""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional, Tuple

from ..util import tokenize

_DATE_STARTS = ("what day", "what's the date", "whats the date",
                "what is the date")


def describe_day(now: datetime) -> str:
    return now.strftime("%A, %B %-d, %Y")


def is_date_question(text: str) -> bool:
    if not text or not text.strip():
        return False
    flat = text.lower()
    if "?" not in flat and not flat.startswith(_DATE_STARTS):
        return False
    return ("what day" in flat or "date" in flat or "today" in flat)


def is_lookup_question(text: str) -> bool:
    if not text or not text.strip():
        return False
    tokens = tokenize(text)
    if not tokens:
        return False
    if tokens[0] not in {"what", "who", "when", "where"}:
        return False
    flat = text.lower()
    # Not a meta/lookup question the other builtins own.
    for marker in ("about me", "did you say", "day is it", "the date",
                   "dream", "mean", "define", "on your mind",
                   "thinking about", " plus ", " minus ", " times ",
                   "divided by", "what do you know about",
                   "list what you know about", " cause", " causes",
                   " is to ", "hypothes", "my name", "who am i",
                   "session summary", "talked about", "progress report",
                   "status report", "steelman", "argue against", "define",
                   "who did i mention", "who have i mentioned",
                   "introduce yourself", "who are you",
                   "tell me about yourself", "who am i talking to",
                   " + ", " * ", " / ", " - ",
                   "stand for", "what language", "what do ", "date today",
                   "my notes", "my list", "my pronouns", "in numbers",
                   "in decimal", "what percent", "riddle", "weekday",
                   "how many letters", "how many words", "how long to read",
                   "how old is someone born", "palindrome", "plural of",
                   "morse", "acronym", "metaphor for", "simile for",
                   "zodiac", "birthstone", "emoji for", "rhyme with",
                   "opposite of", "another word for", "how do you say",
                   "capital of", "currency of", "leetspeak", "pig latin",
                   "backwards", "binary", "tip on", "split ", "born in",
                   "number guess", "nickname for", "tell me a joke",
                   "pun about", "magic 8", "dice", "flip a coin",
                   "rock paper scissors", "shout ", "whisper ", "spell ",
                   "reading time", "note to self", "gcd of", "lcm of"):
        if marker in flat:
            return False
    # Questions about the MIND itself ("what are your goals?") are
    # self-knowledge, never world-knowledge lookups.
    if "your " in flat:
        return False
    return True


def topic_of(text: str) -> str:
    best = ""
    skip = {"what", "who", "when", "where", "is", "are", "was", "the",
            "mean", "means", "a", "an"}
    for t in tokenize(text):
        if len(t) < 3 or t in skip:
            continue
        if not best or len(t) > len(best):
            best = t
    return best


# ---- FEATURE 44: emotion-aware style ----------------------------------------

_SAD = {"sadness", "suffering", "lowspirits", "weeping",
        "grief", "dejection", "despair"}
_UPBEAT = {"joy", "highspirits", "love"}
_AFRAID = {"fear", "anxiety"}
_ANGRY = {"anger", "hatred", "illtemper"}

_PREFIXES = [
    (_SAD, "I'm sorry — that sounds heavy. "),
    (_UPBEAT, "That's wonderful! "),
    (_AFRAID, "Take a breath — it's going to be alright. "),
    (_ANGRY, "That sounds frustrating. "),
]


def emotion_prefix(dominant: Optional[str], peak: float) -> Optional[str]:
    """The empathetic opener for a clearly present feeling, else None."""
    if dominant is None or peak < 0.15:
        return None
    key = dominant.lower().replace(" ", "").replace("_", "")
    for names, prefix in _PREFIXES:
        if key in names:
            return prefix
    return None


# ---- FEATURE 51: dream journal --------------------------------------------------

class DreamJournal:
    """Cycle-stamped record of dreaming sessions, newest last, capped."""

    def __init__(self, max_sessions: int = 32):
        self._sessions: List[Tuple[int, List[str]]] = []
        self._max = max_sessions

    @property
    def count(self) -> int:
        return len(self._sessions)

    def record(self, cycle: int, lines: List[str]) -> None:
        if not lines:
            return
        self._sessions.append((cycle, list(lines)))
        if len(self._sessions) > self._max:
            self._sessions.pop(0)

    def latest(self) -> Optional[List[str]]:
        return self._sessions[-1][1] if self._sessions else None

    def recent(self, max_sessions: int = 3) -> List[str]:
        return [f"cycle {c}: " + " | ".join(lines)
                for c, lines in self._sessions[-max(0, max_sessions):]]
