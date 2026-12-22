"""EffortTrainingLines: chat-format training material that teaches the
``effort <level>`` cue the exported chat template renders — and the
GREETING conversation openings a corpus-trained mind must handle crisply.

Mirrors the C# ``Cognify.Core.EffortTrainingLines``: the effort rungs, the
fixed-order thought pool, the arc prompts (questions AND greetings) and
``generate_arcs`` — one structured dialogue turn per rung, higher effort
speaking more of the pool phrases before the think-close marker.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

LEVELS = ("low", "medium", "high", "xhigh", "max")

THOUGHT_POOL = (
    "i weigh the words",
    "i recall the facts",
    "i consider what follows",
    "i check the reply",
    "i settle the answer",
)

# Question→answer pairs the effort arcs are built from — including the
# GREETING prompts (conversational openings the way people actually open a
# chat), with answers short enough that even the longest effort arc fits a
# 24-token training window whole.
ARC_PROMPTS: Tuple[Tuple[str, str], ...] = (
    ("hello", "hello there"),
    ("hi there", "hi, how can i help"),
    ("hey how's it going", "pretty great, ready for the day"),
    ("how are you", "i am doing well, thanks"),
    ("what is up", "not much, what is next"),
    ("good morning", "good morning"),
    ("good evening", "good evening to you too"),
    ("who is mira", "mira is a baker"),
    ("what does honey mean", "honey is sweet"),
    ("what is two plus two", "two plus two is four"),
    ("tell me about the market", "the market sells fruit"),
    ("where do ducks swim", "in the pond"),
    ("goodbye", "see you tomorrow"),
)


@dataclass
class Arc:
    """One structured dialogue turn — feed it to
    ``mind.observe_dialogue(arc.user, arc.thought, arc.answer, arc.effort)``
    (a None thought trains the direct-answer arc)."""

    user: str
    thought: Optional[str]
    answer: str
    effort: Optional[str] = None


def generate_arcs(repeats_per_level: int = 2) -> List[Arc]:
    """Generates the STRUCTURED dialogue arcs — the chat shape the exported
    template and llama.cpp's reasoning protocol actually produce. Per prompt:
    the direct-answer arc, the plain first-pool-phrase arc, then one arc per
    effort rung (level i speaks the FIRST i+1 pool phrases in fixed order)."""
    arcs: List[Arc] = []
    repeats = max(1, repeats_per_level)
    for _repeat in range(repeats):
        for user, answer in ARC_PROMPTS:
            arcs.append(Arc(user, None, answer, None))
            arcs.append(Arc(user, THOUGHT_POOL[0], answer, None))
            for i, level in enumerate(LEVELS):
                thought = " ".join(THOUGHT_POOL[: i + 1])
                arcs.append(Arc(user, thought, answer, level))
    return arcs


def generate_effort_lines(word_tokenizer_mode: bool = True,
                          repeats_per_level: int = 2) -> List[str]:
    """Generates effort training lines: for every level, one
    ``effort <level>`` line followed by an ``assistant thought …`` line whose
    thought grows with the level (the pairing teaches "higher effort, longer
    deliberation" from the shape alone)."""
    lines: List[str] = []
    sep = " " if word_tokenizer_mode else ": "
    repeats = max(1, repeats_per_level)
    for repeat in range(repeats):
        for i, level in enumerate(LEVELS):
            thought = " ".join(
                THOUGHT_POOL[(s + repeat + i) % len(THOUGHT_POOL)]
                for s in range(i + 1))
            lines.append("effort" + sep + level)
            lines.append("assistant" + sep + "thought" + sep + thought)
    return lines
