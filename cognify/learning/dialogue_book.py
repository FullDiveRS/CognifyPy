"""DialogueBook: the mind's book of trained DIALOGUE EXEMPLARS —
(user utterance → reply) pairs it retrieves verbatim at reply time.

Mirrors the C# ``Cognify.Learning.DialogueBook``: the "trained on a corpus,
so it knows how to respond to Hello / How are you" mechanism. Matching is
deliberately fuzzy — normalized tokens (lowercased, punctuation-stripped)
scored by Jaccard overlap with a lead bonus for the sentence opener — so
"hey how's it going" matches "how is it going" even though a tiny corpus
cannot cover every opener. The language models stay the fallback for
everything the book has not seen.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

_NORMALIZE_RE = re.compile(r"[^a-z0-9 ']")

DEFAULT_MIN_SCORE = 0.5


def normalize(text: str) -> str:
    if not text or not text.strip():
        return ""
    cleaned = _NORMALIZE_RE.sub("", text.strip().lower())
    return re.sub(r"\s+", " ", cleaned.replace("'", "")).strip()


def _tokens(norm: str) -> set:
    return set(norm.split()) if norm else set()


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


class DialogueBook:
    """Trained (user → reply) exemplars with fuzzy retrieval."""

    def __init__(self) -> None:
        # synonym fold table (word → synonym, both directions) — tokens are
        # canonicalized through it at MATCH time, so "hi there" matches a
        # "hello there" exemplar (mirrors the C# DialogueBook fold).
        self._synonyms: Dict[str, str] = {}
        # entry: (normalized_user, reply, source, token set)
        self._entries: List[Tuple[str, str, str, set]] = []

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def count(self) -> int:
        return len(self._entries)

    def all(self) -> List[Tuple[str, str, str]]:
        """Every stored pair (user, reply, source), oldest first."""
        return [(u, r, s) for u, r, s, _t in self._entries]

    def add(self, user: str, reply: str, source: str = "dialogue") -> bool:
        """Trains one exemplar. Empty or token-less inputs and duplicate
        pairs are ignored. Returns True when the pair was new."""
        norm = normalize(user)
        if not norm or not reply or not reply.strip():
            return False
        tokens = _tokens(norm)
        if not tokens:
            return False
        reply = reply.strip()
        for u, r, _s, _t in self._entries:
            if u == norm and r == reply:
                return False
        self._entries.append((norm, reply, source, tokens))
        return True

    def set_synonyms(self, synonyms: Optional[Dict[str, str]]) -> None:
        """Sets the synonym fold table used during matching."""
        self._synonyms = dict(synonyms or {})

    @staticmethod
    def _fold(tokens, synonyms: Dict[str, str]):
        """Canonicalizes tokens through the synonym table: both words of a
        taught pair fold to the same key (lexicographically smaller)."""
        if not synonyms:
            return tokens
        return {min(t, synonyms[t]) if t in synonyms else t for t in tokens}

    def best_match(self, text: str,
                   min_score: float = DEFAULT_MIN_SCORE) -> Optional[Tuple[str, float]]:
        """The best matching trained reply for ``text``, or None when nothing
        reaches ``min_score``. Same-opener pairs get a small bonus; ties
        prefer the EARLIEST trained pair (the corpus's canonical reply)."""
        norm = normalize(text)
        tokens = _tokens(norm)
        if not tokens:
            return None
        first = next(iter(sorted(tokens)))
        best_reply, best_score = "", 0.0
        query = self._fold(tokens, self._synonyms)
        for _u, reply, _s, entry_tokens in self._entries:
            score = _jaccard(query, self._fold(entry_tokens, self._synonyms))
            if first in entry_tokens:
                score = min(1.0, score + 0.1)
            if score > best_score:
                best_reply, best_score = reply, score
        if best_score >= min_score and best_reply:
            return (best_reply, best_score)
        return None

    def snapshot(self) -> List[List[str]]:
        """Serializes the book (user, reply, source triples)."""
        return [[u, r, s] for u, r, s, _t in self._entries]

    def restore(self, entries) -> None:
        """Restores the book from a snapshot."""
        self._entries = []
        for entry in entries or []:
            if len(entry) < 2 or not entry[0]:
                continue
            tokens = _tokens(normalize(entry[0]))
            if not tokens:
                continue
            self._entries.append((
                normalize(entry[0]), entry[1],
                entry[2] if len(entry) > 2 else "dialogue", tokens))
