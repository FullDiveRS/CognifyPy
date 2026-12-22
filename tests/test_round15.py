"""Round 15 — python mirror tests: input guards, preference learning,
social protocol, abbreviation expansion. See FEATURES2.md."""

from __future__ import annotations

from cognify import MindBuilder
from cognify.core.round15_builtins import expand_abbreviations


def small_mind():
    return (MindBuilder("R15")
            .with_memory()
            .with_reasoning()
            .with_emotions()
            .build())


# ---- FEATURES 97/98: guards ---------------------------------------------------

def test_silence_is_acknowledged():
    mind = small_mind()
    reply = mind.observe("   ")
    assert "here" in reply.text.lower()


def test_duplicate_is_called_out():
    mind = small_mind()
    mind.observe("good morning")
    second = mind.observe("good morning")
    assert "twice" in second.text.lower()


# ---- FEATURE 99: breadth --------------------------------------------------------

def test_very_long_input_gets_breadth():
    mind = small_mind()
    long_text = " ".join(["please consider this detail"] * 20)
    reply = mind.observe(long_text)
    assert "a lot" in reply.text.lower()


# ---- FEATURE 79: preference learning ---------------------------------------------

def test_preferences_are_learned_and_acknowledged():
    mind = small_mind()
    like = mind.observe("i like green tea")
    assert "green tea" in like.text.lower()
    assert any("green tea" in t.lower() for t in mind.preferences.likes)

    dislike = mind.observe("i hate loud noise")
    assert "loud noise" in dislike.text.lower()
    assert mind.preferences.dislikes


# ---- FEATURES 80/81/84: social protocol ---------------------------------------------

def test_sad_news_gets_empathy():
    mind = small_mind()
    reply = mind.observe("i feel really exhausted today")
    assert "sorry" in reply.text.lower()


def test_good_news_is_celebrated():
    mind = small_mind()
    reply = mind.observe("i passed my driving test")
    assert "congratulations" in reply.text.lower()


def test_compliments_get_gracious_thanks():
    mind = small_mind()
    reply = mind.observe("you're awesome")
    assert "thank" in reply.text.lower()


# ---- FEATURE 66: abbreviations ----------------------------------------------------

def test_abbreviations_are_expanded():
    assert expand_abbreviations("btw the sky is blue").startswith("by the way")
    assert expand_abbreviations("FYI").startswith("for your information")
