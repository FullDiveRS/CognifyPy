"""Round 20 — python mirror tests: spelling confidence (61), sentence-shape
variety (62), third-party facts (64) and the verbatim-echo audit (67).
See FEATURES2.md."""

from __future__ import annotations

from cognify import MindBuilder
from cognify.core.round20_builtins import (acknowledgment_rotation,
                                           check_echo, explain_fold,
                                           promise_for)


def small_mind():
    return (MindBuilder("R20")
            .with_memory()
            .with_reasoning()
            .with_emotions()
            .build())


# ---- FEATURE 62: sentence-shape variety ----------------------------------------

def test_acknowledgments_rotate():
    assert acknowledgment_rotation(0) != acknowledgment_rotation(1)
    assert acknowledgment_rotation(0) == acknowledgment_rotation(5)


def test_promises_rotate_and_keep_the_marker():
    assert promise_for(0, 1) != promise_for(1, 1)
    assert "new fact" in promise_for(3, 2)


def test_teaching_turns_never_repeat_the_template():
    mind = small_mind()
    replies = [mind.observe(line).text for line in
               ("2 + 2 is 4", "3 + 3 is 6", "10 + 10 is 20", "5 + 5 is 10")]
    for i in range(len(replies)):
        for j in range(i + 1, len(replies)):
            assert replies[i] != replies[j]


# ---- FEATURE 61: spelling confidence ----------------------------------------------

def test_fold_notes_name_the_correction():
    assert explain_fold("i like teh cat", "i like the cat") == ' (I read "teh" as "the")'
    assert explain_fold("same text", "same text") is None


# ---- FEATURE 64: third-party facts ---------------------------------------------------

def test_remember_that_stores_a_fact_about_a_person():
    mind = small_mind()
    reply = mind.observe("remember that bob is a chef")
    assert "bob" in reply.text.lower()
    assert mind.kb.about("bob")
    who = mind.observe("who did i mention?")
    assert "bob" in who.text.lower()


def test_person_index_is_honest_when_empty():
    mind = small_mind()
    who = mind.observe("who did i mention?")
    assert "no names" in who.text.lower()


# ---- FEATURE 67: verbatim-echo audit ---------------------------------------------------

def test_unframed_echoes_get_framing():
    verdict = check_echo("the quick brown fox jumps over lazy dogs",
                         "the quick brown fox jumps over lazy dogs")
    assert verdict is not None
    assert verdict[1].startswith("I heard you:")

    assert check_echo("short", "short") is None
    assert check_echo("the quick brown fox jumps over lazy dogs",
                      "I registered 'the quick brown fox jumps over lazy dogs' as new.") is None
    assert check_echo("the quick brown fox jumps over lazy dogs",
                      "Foxes are quick; dogs are lazy by nature, mostly.") is None
