"""Round 16 — python mirror tests: quick math (number words, units,
percent, dates, self-checked arithmetic) and feedback loops (jokes,
corrections, patience). See FEATURES2.md."""

from __future__ import annotations

import datetime as dt

from cognify import MindBuilder
from cognify.core.round16_builtins import (try_arithmetic, try_convert,
                                           try_date_math, try_number_word,
                                           try_percent)


def small_mind():
    return (MindBuilder("R16")
            .with_memory()
            .with_reasoning()
            .with_emotions()
            .build())


# ---- FEATURE 65: number words -----------------------------------------------

def test_number_words_are_comprehended():
    assert try_number_word("twenty-two") == 22
    assert try_number_word("two hundred five") == 205
    assert try_number_word("quokka") is None


def test_number_word_arithmetic_is_answered():
    mind = small_mind()
    reply = mind.observe("what is twenty plus five")
    assert "25" in reply.text


# ---- FEATURE 75: units ----------------------------------------------------------

def test_units_convert():
    out = try_convert("convert 5 km to miles")
    assert out is not None and "miles" in out
    temp = try_convert("100 f to c")
    assert temp is not None and "37.78" in temp
    assert try_convert("5 apples to pears") is None


# ---- FEATURE 76: percentages -----------------------------------------------------

def test_percentages_compute():
    out = try_percent("what is 20% of 50")
    assert out is not None and "10" in out


# ---- FEATURE 77: date math --------------------------------------------------------

def test_date_math_works():
    out = try_date_math("how many days until 2026-12-31", dt.date(2026, 12, 20))
    assert out is not None and "11" in out
    since = try_date_math("how many days since 2026-01-01", dt.date(2026, 12, 20))
    assert since is not None and "353" in since


# ---- FEATURE 100: self-checked arithmetic --------------------------------------------

def test_arithmetic_is_self_checked():
    out = try_arithmetic("12 * 15")
    assert out is not None and "180" in out and "checked twice" in out


# ---- FEATURE 85: joke feedback loop ---------------------------------------------------

def test_joke_feedback_loops():
    mind = small_mind()
    mind.observe("tell me a joke")
    laugh = mind.observe("haha that was funny")
    assert laugh.text != ""

    mind.observe("tell me another joke")
    groan = mind.observe("meh, not funny")
    assert "didn't land" in groan.text.lower()


# ---- FEATURE 82: apology protocol -------------------------------------------------------

def test_corrections_get_apology():
    mind = small_mind()
    reply = mind.observe("no, that is wrong")
    assert "right" in reply.text.lower()


# ---- FEATURE 83: patience -----------------------------------------------------------------

def test_repeated_question_gets_patient_tone():
    mind = small_mind()
    mind.observe("do you like music?")
    mind.observe("moving on")
    second = mind.observe("do you like music?")
    assert "Happy to go over this again" in second.text
