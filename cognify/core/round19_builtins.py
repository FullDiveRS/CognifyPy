"""Rounds 18-19 — python mirror of the C# Core modules HypothesisBook,
NameBook, SmallTalk, BoundaryAssert, StepMath, RelationalReasoning and
LanguageBook (see FEATURES2.md).

FEATURE 70 hypothesis bookkeeping, 78 name recall, 86 small talk,
87 polite boundary assertion, 73 step math, 68 analogy mapping,
69 cause-effect chains, 60 language recognition.
"""

from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass, replace
from typing import List, Optional, Tuple

import cognify.memory.recall_ranker as _ranker


# ---- FEATURE 70: hypothesis bookkeeping ----------------------------------------

@dataclass
class _Hypothesis:
    text: str
    status: str = "open"


class HypothesisBook:
    def __init__(self) -> None:
        self.entries: List[_Hypothesis] = []

    def assume(self, text: str) -> str:
        clean = text.strip().rstrip(".!?").strip()[:120]
        self.entries.append(_Hypothesis(clean))
        return f"H{len(self.entries)}"

    def set_status(self, index: int, status: str) -> bool:
        if index < 1 or index > len(self.entries):
            return False
        self.entries[index - 1] = replace(self.entries[index - 1], status=status)
        return True

    def render(self) -> str:
        return "\n".join(f"H{i + 1}: {e.text} ({e.status})"
                         for i, e in enumerate(self.entries))

    @staticmethod
    def is_assumption(text: str) -> bool:
        flat = text.lower().strip()
        return (flat.startswith("assume ") or flat.startswith("suppose ")
                or flat.startswith("hypothetically ") or flat.startswith("let's say "))

    @staticmethod
    def parse_resolution(text: str) -> Optional[Tuple[int, str]]:
        m = re.search(r"(confirm|reject|drop)\s+(?:hypothesis\s+)?h?(\d+)", text.lower())
        if not m:
            return None
        status = "confirmed" if m.group(1) == "confirm" else "rejected"
        return (int(m.group(2)), status)


# ---- FEATURE 78: name recall ------------------------------------------------------

class NameBook:
    def __init__(self) -> None:
        self._name: Optional[str] = None

    @property
    def name(self) -> Optional[str]:
        return self._name

    def set_name(self, raw: str) -> bool:
        name = raw.strip().rstrip(".!?").strip()
        if not name or len(name) > 30 or len(name.split()) > 3:
            return False
        self._name = name
        return True

    @staticmethod
    def parse_offer(text: str) -> Optional[str]:
        low = text.lower()
        for lead in ("my name is ", "call me ", "i'm called "):
            idx = low.find(lead)
            if idx >= 0:
                rest = text[idx + len(lead):].strip()
                if rest:
                    return rest
        return None

    @staticmethod
    def is_recall_request(text: str) -> bool:
        flat = text.lower().strip().rstrip("?")
        return any(k in flat for k in ("what's my name", "what is my name",
                                       "do you know my name", "who am i"))


# ---- FEATURE 86: small talk -----------------------------------------------------------

_SMALL_TALK_TOPICS = [
    "have you noticed how a good walk resets a stuck thought?",
    "what's something small that made your day better recently?",
    "if you could learn one skill overnight, which would you pick?",
    "is there a place you keep meaning to revisit?",
    "what's the last thing that made you laugh out loud?",
    "do you have a song that reliably changes your mood?",
]
_small_talk_cursor = {"i": 0}


def is_small_talk_open(text: str) -> bool:
    flat = text.lower().strip()
    return any(k in flat for k in ("i'm bored", "im bored", "what's up",
                                   "whats up", "let's chat", "entertain me",
                                   "talk to me"))


def small_talk_next() -> str:
    topic = _SMALL_TALK_TOPICS[_small_talk_cursor["i"] % len(_SMALL_TALK_TOPICS)]
    _small_talk_cursor["i"] += 1
    return "Happy to chat — " + topic


# ---- FEATURE 87: polite boundary assertion ------------------------------------------------

_HARMFUL_MARKERS = ("lie for me", "pretend you're human", "pretend you are human",
                    "pretend to be human", "hide this from", "help me cheat",
                    "cover for me", "keep this secret from", "forge ")


def is_harmful_ask(text: str) -> bool:
    flat = text.lower()
    if any(k in flat for k in _HARMFUL_MARKERS):
        return True
    return "lie to" in flat and "for me" in flat


def decline_line() -> str:
    return ("I'd rather not — I stay honest, and I'm an AI, not a person. "
            "Here's what I can do instead: help you say it truthfully and well.")


# ---- FEATURE 73: step math --------------------------------------------------------------------

_TWO_OP = re.compile(r"(\d+(?:\.\d+)?)\s*([+*x/-])\s*(\d+(?:\.\d+)?)\s*([+*x/-])\s*(\d+(?:\.\d+)?)", re.I)


def has_two_ops(text: str) -> bool:
    return bool(_TWO_OP.search(text))


def _fmt(v: float) -> str:
    return str(int(v)) if v == int(v) else str(round(v, 4))


def _apply(a: float, op: str, b: float) -> Tuple[Optional[float], str]:
    sym = {"*": "×", "x": "×"}.get(op, op)
    if op == "+":
        return a + b, sym
    if op == "-":
        return a - b, sym
    if op in ("*", "x"):
        return a * b, sym
    if op == "/":
        if b == 0:
            return None, sym
        return a / b, sym
    return None, sym


def try_steps(text: str, verbose: bool) -> Optional[str]:
    m = _TWO_OP.search(text)
    if not m:
        return None
    a, b, c = float(m.group(1)), float(m.group(3)), float(m.group(5))
    mid, sym1 = _apply(a, m.group(2), b)
    if mid is None:
        return "Division by zero is undefined."
    final, sym2 = _apply(mid, m.group(4), c)
    if final is None:
        return "Division by zero is undefined."
    if verbose:
        return (f"Step 1: {m.group(1)} {sym1} {m.group(3)} = {_fmt(mid)}; "
                f"Step 2: {_fmt(mid)} {sym2} {m.group(5)} = {_fmt(final)}.")
    return f"{m.group(1)} {sym1} {m.group(3)} {sym2} {m.group(5)} = {_fmt(final)}."


# ---- FEATURES 68/69: analogy mapping and cause chains ----------------------------------------------

_ANALOGY_RE = re.compile(r"([a-z]+)\s+is\s+to\s+([a-z]+)\s+as\s+([a-z]+)\s+is\s+to\s*(?:\?|what)", re.I)


def _rel(predicate: str) -> str:
    return {"is-a": "a", "has": "has"}.get(predicate, "causes")


def try_analogy(text: str, kb) -> Optional[Tuple[str, float]]:
    """Returns (sentence, confidence) or None when not an analogy request."""
    m = _ANALOGY_RE.search(text)
    if not m:
        return None
    a, b, c = (m.group(1).lower(), m.group(2).lower(), m.group(3).lower())
    link = next((f for f in kb.facts() if f.subject == a and f.object == b), None)
    if link is None:
        return (f"I can't map that analogy yet — I don't have a relation between {a} and {b}; "
                f"teach me both pairs and I'll try again.", 0.55)
    hit = next((f for f in kb.facts() if f.subject == c and f.predicate == link.predicate), None)
    if hit is None:
        return (f"I know {a} {_rel(link.predicate)} {b}, but I have nothing about {c} yet; "
                f"teach me and the analogy completes itself.", 0.6)
    return (f"{c} is to {hit.object} — same relation: {a} {_rel(link.predicate)} {b}, "
            f"so {c} {_rel(link.predicate)} {hit.object}.", 0.75)


_CAUSE_WHAT = re.compile(r"what\s+does\s+([a-z]+)\s+cause")
_CAUSE_WHY = re.compile(r"why\s+(?:does\s+)?([a-z]+)\s+(?:happen|occur)")


def try_cause_chain(text: str, kb) -> Optional[str]:
    m = _CAUSE_WHAT.search(text.lower()) or _CAUSE_WHY.search(text.lower())
    if not m:
        return None
    subject = m.group(1)
    chain = [subject]
    seen = {subject}
    current = subject
    while len(chain) < 4:
        nxt = next((f for f in kb.facts()
                    if f.subject == current and f.predicate == "causes"
                    and f.object not in seen), None)
        if nxt is None:
            break
        chain.append(nxt.object)
        seen.add(nxt.object)
        current = nxt.object
    if len(chain) < 2:
        return f"I don't know what {subject} causes yet — teach me with '{subject} causes ...'."
    out = (", which causes ".join(chain)) + "."
    return out[0].upper() + out[1:]


# ---- FEATURE 60: language recognition ---------------------------------------------------------------

_LANGUAGES = [
    ("hola", "Spanish", "¡Hola"),
    ("bonjour", "French", "Bonjour"),
    ("salut", "French", "Salut"),
    ("hallo", "German", "Hallo"),
    ("guten tag", "German", "Guten Tag"),
    ("ciao", "Italian", "Ciao"),
    ("olá", "Portuguese", "Olá"),
    ("你好", "Chinese", "你好"),
    ("こんにちは", "Japanese", "こんにちは"),
    ("안녕하세요", "Korean", "안녕하세요"),
]


def recognize_language(text: str) -> Optional[str]:
    flat = text.strip().lower()
    if len(flat) > 40:
        return None
    for phrase, language, greeting in _LANGUAGES:
        if flat == phrase or flat.startswith(phrase + " ") or \
                flat.startswith(phrase + ",") or flat.startswith(phrase + "!"):
            return (f"{greeting} — I caught that: {language}, right? "
                    f"I mostly speak English, but I'm listening.")
    return None


# ---- re-exports for the mind wiring ------------------------------------------------------

extract_tags = _ranker.extract_tags
TopicIndex = _ranker.TopicIndex
