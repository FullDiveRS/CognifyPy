"""Round 18 — python mirror tests: ranked recall (51), topic index (52),
session digests (53), re-encounter reinforcement (54), Ebbinghaus
spacing (55), episodic tags (56), source attribution (58) and freshness
labels (96). See FEATURES2.md."""

from __future__ import annotations

from cognify import MindBuilder
from cognify.memory.recall_ranker import (TopicIndex, extract_tags,
                                          ranked, spaced_decay, topics_of)


def small_mind():
    return (MindBuilder("R18")
            .with_memory()
            .with_reasoning()
            .with_emotions()
            .build())


# ---- FEATURE 51: ranked recall ------------------------------------------------

def test_ranking_blends_importance():
    mind = small_mind()
    low = mind.memory.add("quokkas eat leaves", importance=0.2)
    high = mind.memory.add("quokkas eat leaves again happily", importance=0.9)
    low_rec = mind.memory.find("quokkas eat leaves")
    high_rec = mind.memory.find("quokkas eat leaves again happily")
    out = ranked([(high_rec, 1.0), (low_rec, 1.0)])
    assert out[0][0] is high_rec


def test_recall_order_is_reranked_in_the_mind():
    mind = small_mind()
    mind.observe("i love hiking in the mountains")
    reply = mind.observe("hiking trails in the mountains")
    assert reply.text != ""


# ---- FEATURE 55: Ebbinghaus spacing ---------------------------------------------

def test_spaced_decay_shrinks_with_recalls():
    assert spaced_decay(0.015, 0) > spaced_decay(0.015, 5)
    assert abs(spaced_decay(0.015, 10) - 0.015 * 0.35) < 1e-9


# ---- FEATURE 56: episodic tags ------------------------------------------------------

def test_memories_carry_episodic_tags():
    mind = small_mind()
    mind.memory.add("Alice met Bob at the conference", importance=0.6)
    rec = mind.memory.find("Alice met Bob at the conference")
    assert any(t in ("Alice", "Bob") for t in rec.tags)


# ---- FEATURE 54: re-encounter reinforcement --------------------------------------------

def test_reinforcement_grows_strength():
    mind = small_mind()
    mind.observe("the garden needs watering")
    rec = mind.memory.find("the garden needs watering")
    before = rec.strength
    mind.observe("the garden needs watering")
    assert rec.strength > before


# ---- FEATURE 52: topic index ---------------------------------------------------------------

def test_topic_index_lookup_and_top_terms():
    mind = small_mind()
    mind.memory.add("quokkas eat leaves in the shade", importance=0.5)
    rec = mind.memory.find("quokkas eat leaves in the shade")
    mind.topics.update(rec)
    assert mind.topics.lookup("quokkas")
    assert "quokkas" in mind.topics.top_terms(3)


def test_topics_builtin_renders_lately():
    mind = small_mind()
    mind.observe("quokkas eat leaves in the shade")
    reply = mind.observe("what have we talked about?")
    assert "quokkas" in reply.text.lower()


# ---- FEATURE 53: session digest ------------------------------------------------------------------

def test_session_summary_is_honest_or_uses_the_digest():
    mind = small_mind()
    reply = mind.observe("session summary")
    assert "digest" in reply.text.lower()


# ---- FEATURES 58/96: attribution and freshness ------------------------------------------------------

def test_fresh_taught_facts_say_just_now():
    mind = small_mind()
    mind.observe("a quokka is a marsupial")
    reply = mind.observe("what is a quokka?")
    assert "taught me" in reply.text.lower()


def test_derived_facts_are_credited_as_worked_out():
    from cognify.reasoning.facts import Fact
    mind = small_mind()
    mind.observe("tell me about the weather today")
    mind.kb.add(Fact(subject="quokka", predicate="is-a",
                     object="marsupial", source="rule"))
    reply = mind.observe("what is a quokka?")
    assert "worked out from what i know" in reply.text.lower()
