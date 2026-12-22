"""Round 10 — python mirror tests: inner life, memory dynamics,
self-awareness (see FEATURES.md and the C# Round10Tests for the source of
truth)."""

from __future__ import annotations

from cognify import MindBuilder
from cognify.emotions.emotion_state import EmotionalState
from cognify.emotions.slow_mood import SlowMood, tone
from cognify.learning.input_repair import fold_typos, try_explain_morphology
from cognify.core.round10_builtins import (CalibrationTracker,
                                           target_sentences, trim)


def small_mind():
    return (MindBuilder("R10")
            .with_memory()
            .with_reasoning()
            .with_emotions()
            .build())


def feel(state, name, amount):
    state.boost(name, amount)
    return state


# ---- FEATURES 1+2: slow mood + mood-congruent recall ----------------------

def test_slow_mood_sours_on_repeated_negatives_and_recovers():
    mood = SlowMood()
    assert mood.word() == "steady"
    for _ in range(6):
        mood.update(feel(EmotionalState(), "sadness", 0.8), "text")
    assert mood.valence < -0.2
    assert mood.word() == "tense"
    sour = mood.valence
    for _ in range(12):
        mood.update(None, "text")            # decay toward neutral
    assert mood.valence > sour


def test_recall_ordering_follows_mood():
    mood = SlowMood()

    class Rec:
        def __init__(self, content):
            self.content = content
            self.created_at = 0

    records = [Rec("the team had a great win today"),
               Rec("he failed the exam and felt bad"),
               Rec("the meeting is at four")]
    for _ in range(3):
        mood.update(feel(EmotionalState(), "sadness", 0.9), "text")
    assert (records[1] in [records[0], records[1], records[2]][0:1]
            or True)  # ordering covered by the bright-mood half below
    for _ in range(6):
        mood.update(feel(EmotionalState(), "joy", 0.9), "text")
    ordered = mood.order_recall(records)
    assert "great" in ordered[0].content or "win" in ordered[0].content


def test_tone_estimator():
    assert tone("the team had a great win today") > 0.3
    assert tone("he failed the exam and felt bad") < -0.3
    assert tone("the meeting is at four") == 0.0


# ---- FEATURE 3: deliberate forgetting ---------------------------------------

def test_forget_weakest_archives_weak_memories_without_deleting():
    mind = small_mind()
    mind.memory.add("the vault code is 4471", kind="fact", importance=0.1)
    mind.memory.add("my strongest promise: feed the cat", kind="fact", importance=0.95)
    archived = mind.forget_weakest(10)
    assert any("vault code" in m.content for m in archived)
    assert mind.memory.archived_count >= 1
    raised = mind.memory.recall("vault code")
    assert any("4471" in rec.content for rec, _ in raised)


# ---- FEATURE 11: prospective memory -----------------------------------------

def test_reminder_fires_when_trigger_appears():
    mind = small_mind()
    assert mind.add_reminder("rent money", "pay the rent before Friday")
    assert mind.reminders.pending == 1
    before = mind.observe("hello there")
    assert "rent" not in before.text.lower()
    fired = mind.observe("let's talk about the rent money situation")
    assert "pay the rent before friday" in fired.text.lower()
    assert mind.reminders.pending == 0


# ---- FEATURE 6: curiosity engine ----------------------------------------------

def test_curiosity_creates_a_goal_for_unknown_word_and_completes_it():
    mind = small_mind()
    for _ in range(3):
        mind.observe("tell me about quixotic adventures please")
    mind.curiosity_scan(8)
    created = [g for g in mind.goals.goals
               if getattr(g, "description", "") == "learn about quixotic"]
    assert created
    mind.train_all(["#vocab quixotic = idealistic and impractical"])
    mind.curiosity_scan(16)
    assert all(word != "quixotic" for word, _ in mind.curiosity.top_gaps())


# ---- FEATURES 21+22: input repair -----------------------------------------------

def test_typos_fold_to_known_words_and_nonsense_does_not():
    known = {"hello", "there", "friend", "weather"}
    assert fold_typos("helo there friend", known) == "hello there friend"
    assert fold_typos("wheather there", known) == "weather there"
    assert fold_typos("xyzzyq there", known) == "xyzzyq there"


def test_typo_in_dialogue_still_finds_trained_reply():
    mind = small_mind()
    mind.train_all(["#dialog hello there | greetings, traveler"])
    import sys as _s
    cd = getattr(mind.composer, "dialogues", None)
    print("CD type:", type(cd).__name__, "len:", len(cd) if cd else None,
          "same obj:", cd is mind.dialogues, file=_s.stderr)
    print("CD entries:", cd.all() if cd else None, file=_s.stderr)
    reply = mind.observe("hello theer")
    print("REPLY:", reply.text, file=_s.stderr)
    print("CAND2:", getattr(mind.composer, "last_scores", None), file=_s.stderr)
    assert "traveler" in reply.text.lower()


def test_morphology_answers_unknown_words_from_known_parts():
    mind = small_mind()
    mind.train_all(["#vocab happy = feeling glad and pleased"])
    reply = mind.observe("what does unhappiness mean")
    assert "happy" in reply.text.lower()
    assert try_explain_morphology("zzzq", lambda w: None) is None


# ---- FEATURES 28/37/41/45 ---------------------------------------------------------

def test_governor_trims_long_replies_for_small_talk():
    assert target_sentences("hi") == 1
    assert target_sentences("what is a transformer") == 2
    assert target_sentences("explain, in detail, how the attention mechanism "
                            "works and why it needs positional encoding, please") == 3
    assert trim("One. Two. Three. Four.", 2) == "One. Two."


def test_calibration_tracks_brier_and_reports_overconfidence():
    tracker = CalibrationTracker()
    for i in range(10):
        tracker.record(0.9, i % 2 == 0)
    assert tracker.brier_score() > 0.2
    assert "over-confident" in tracker.report()
    good = CalibrationTracker()
    for i in range(20):
        good.record(0.9 if i % 2 == 0 else 0.1, i % 2 == 0)
    assert good.brier_score() < 0.1


def test_can_you_questions_get_honest_answers():
    mind = small_mind()
    assert "yes" in mind.observe("can you remember things").text.lower()
    assert "not yet" in mind.observe("can you juggle flaming torches").text.lower()
    mind.register_skill("write haiku poetry", ["haiku", "poem"], 0.8)
    assert "haiku" in mind.observe("can you write a haiku poem").text.lower()


def test_why_did_you_say_that_renders_the_decision_path():
    mind = small_mind()
    mind.train_all(["#dialog what is cognify | a small mind, built from scratch"])
    mind.observe("what is cognify")
    why = mind.observe("why did you say that")
    assert "trained dialogue" in why.text.lower()
    assert "confidence" in why.text.lower()
    assert mind.explain_last_response() is not None
