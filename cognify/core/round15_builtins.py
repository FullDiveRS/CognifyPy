"""Round 15 — input guards, preference learning, social protocol and
abbreviation expansion (python mirror of the C# Core/InputGuard.cs,
Core/PreferenceBook.cs, Core/SocialResponses.cs and the
InputRepair.ExpandAbbreviations extension; see FEATURES2.md).

FEATURE 97 duplicate detection, 98 silence handling, 99 breadth
acknowledgment, 79 preference learning, 80 empathy mirroring,
81 celebration, 84 gracious thanks, 66 abbreviation expansion.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

# ---- FEATURES 97/98/99: input guards ---------------------------------------

def is_silence(text: str) -> bool:
    return not text or not text.strip()


def is_duplicate(current: str, last: str) -> bool:
    """Repeatable self-directed commands (dream visits) are exempt — the
    caller decides what may legitimately be done twice."""
    if not current or not current.strip() or not last or not last.strip():
        return False
    if "dream" in current.lower():
        return False
    return current.strip().lower() == last.strip().lower()


def word_count(text: str) -> int:
    return len([w for w in text.split(" ") if w])


def is_very_long(text: str) -> bool:
    return word_count(text) > 60


def silence_line() -> str:
    return "I'm here — did you want to say something?"


def duplicate_line() -> str:
    return "You sent that twice — I heard it the first time."


def breadth_line() -> str:
    return "That's a lot to take in — I've got all of it; tell me where to start."


# ---- FEATURE 79: preference learning ------------------------------------------

class PreferenceBook:
    """Keeps the speaker's likes and dislikes; TryLearn parses statements."""

    def __init__(self) -> None:
        self.likes: List[str] = []
        self.dislikes: List[str] = []

    def try_learn(self, text: str) -> Optional[Tuple[bool, str]]:
        if not text or not text.strip():
            return None
        flat = text.strip()
        low = flat.lower()
        for s in ("i like ", "i love ", "i enjoy "):
            if low.startswith(s):
                return self._remember(True, flat[len(s):])
        for s in ("i hate ", "i dislike ", "i don't like ", "i do not like "):
            if low.startswith(s):
                return self._remember(False, flat[len(s):])
        return None

    def _remember(self, liked: bool, raw: str) -> Optional[Tuple[bool, str]]:
        thing = raw.strip().rstrip(".!?").strip()[:40]
        if not thing:
            return None
        bucket = self.likes if liked else self.dislikes
        if not any(t.lower() == thing.lower() for t in bucket):
            bucket.append(thing)
        return (liked, thing)


# ---- FEATURES 80/81/84/82/83: social protocol ----------------------------------

def is_sad_news(text: str) -> bool:
    flat = text.lower()
    return any(k in flat for k in (
        "i'm sad", "i am sad", "i feel sad", "upset", "exhausted", "so tired",
        "worried", "anxious", "stressed", "had a rough", "i'm struggling",
        "i am struggling"))


def empathy_line() -> str:
    return "I'm sorry — that sounds heavy. I'm here if you want to talk it through."


def is_good_news(text: str) -> bool:
    flat = text.lower()
    return any(k in flat for k in (
        "i passed", "got the job", "got promoted", "i won", "i graduated",
        "got accepted", "got engaged", "my birthday", "new job", "i finished"))


def celebrate_line() -> str:
    return "That's wonderful — congratulations! Well done."


def is_compliment(text: str) -> bool:
    flat = text.lower()
    return any(k in flat for k in (
        "you're smart", "you are smart", "you're great", "you're awesome",
        "you're the best", "you're helpful", "good job", "well done",
        "nice work", "love your"))


def thanks_line() -> str:
    return "Thank you — that's kind. I'll keep earning it."


def is_correction(text: str) -> bool:
    flat = text.lower().strip()
    return (flat.startswith("no, ") or flat.startswith("no ") or
            any(k in flat for k in (
                "that's wrong", "that is wrong", "you're wrong",
                "you are wrong", "incorrect", "not right",
                "you made a mistake", "actually,")))


def apology_line() -> str:
    return "You're right — I had that wrong. Thank you for correcting me."


def patient_prefix() -> str:
    return "Happy to go over this again — "


# ---- FEATURE 66: abbreviation expansion ------------------------------------------

_ABBREVIATIONS = {
    "btw": "by the way", "fyi": "for your information",
    "asap": "as soon as possible", "idk": "I don't know",
    "tbh": "to be honest", "imho": "in my opinion",
    "omg": "oh my goodness", "brb": "be right back",
}


def expand_abbreviations(text: str) -> str:
    if not text or not text.strip():
        return text
    parts = text.split(" ")
    for i, part in enumerate(parts):
        bare = part.strip(",.!?").lower()
        if bare in _ABBREVIATIONS:
            parts[i] = part.lower().replace(bare, _ABBREVIATIONS[bare])
    return " ".join(parts)
