"""Round 14 — social polish and self-access (python mirror of the C#
Core/JokeBook.cs and Core/Politeness.cs; see FEATURES.md).

Humor (FEATURE 17): a rotating joke book for joke requests.
Politeness (FEATURE 21): gratitude gets a warm you're-welcome; a
please-softened request gets a willing opener.
Goal reflection (FEATURE 38): "what are your goals?" reports active goals
with progress — a self-directed question, answered regardless of the
fallback band.
Inner monologue (FEATURE 32): "what are you thinking about?" replays the
thought stream; a quiet mind says so honestly.

Also mirrored the round-13 fix: a teaching turn is acknowledged no matter
which style replies, and the boundary never hijacks "your X" questions.
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

# ---- FEATURE 17: humor -------------------------------------------------------

_JOKES: List[Tuple[str, str]] = [
    ("Why don't skeletons fight each other?", "They don't have the guts."),
    ("What do you call a bear with no teeth?", "A gummy bear."),
    ("Why did the scarecrow win an award?", "Because he was outstanding in his field."),
    ("What do you call a fish without eyes?", "A fsh."),
    ("Why don't eggs tell each other secrets?", "They would crack up."),
    ("What did the ocean say to the beach?", "Nothing — it just waved."),
    ("Why was the math book sad?", "It had too many problems."),
    ("What do you call a sleeping bull?", "A bulldozer."),
]
_last_joke: Optional[int] = None


def next_joke() -> Tuple[str, str]:
    global _last_joke
    index = random.randrange(len(_JOKES))
    if len(_JOKES) > 1 and index == _last_joke:
        index = (index + 1) % len(_JOKES)
    _last_joke = index
    return _JOKES[index]


def is_joke_request(text: str) -> bool:
    if not text or not text.strip():
        return False
    flat = text.lower()
    return ("joke" in flat or "make me laugh" in flat or
            "something funny" in flat or "be funny" in flat)


# ---- FEATURE 21: politeness protocol -------------------------------------------

def is_thanks(text: str) -> bool:
    if not text or not text.strip():
        return False
    flat = text.lower().strip()
    return (flat.startswith("thank") or flat.startswith("thanks") or
            flat in {"cheers", "ty"} or "thank you" in flat)


def has_please(text: str) -> bool:
    return bool(text) and "please" in text.lower()


def willing_opener() -> str:
    return "Of course — "


def welcome_line() -> str:
    return "You're welcome — that's what I'm here for."
