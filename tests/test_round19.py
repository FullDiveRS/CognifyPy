"""Round 19 — python mirror tests: hypothesis bookkeeping (70), steelman
(71), assumptions (72), step math (73), uncertainty labels (74), reading
level (59), language recognition (60), analogy mapping (68), cause
chains (69), name recall (78), small talk (86), boundary assertion (87),
definitions (90) and progress reports (94). See FEATURES2.md."""

from __future__ import annotations

from cognify import MindBuilder


def small_mind():
    return (MindBuilder("R19")
            .with_memory()
            .with_reasoning()
            .with_emotions()
            .build())


# ---- FEATURE 70: hypotheses ----------------------------------------------------

def test_hypotheses_open_list_and_resolve():
    mind = small_mind()
    open_reply = mind.observe("assume birds can talk")
    assert "H1" in open_reply.text

    listing = mind.observe("hypotheses list")
    assert "birds can talk" in listing.text

    resolved = mind.observe("confirm hypothesis 1")
    assert "confirmed" in resolved.text


# ---- FEATURE 78: name recall -------------------------------------------------------

def test_names_are_offered_and_recalled():
    mind = small_mind()
    learned = mind.observe("my name is Sasha")
    assert "Sasha" in learned.text
    recall = mind.observe("what's my name?")
    assert "Sasha" in recall.text


# ---- FEATURE 86: small talk -----------------------------------------------------------

def test_small_talk_offers_a_topic():
    mind = small_mind()
    first = mind.observe("i'm bored, talk to me")
    assert "chat" in first.text.lower()
    second = mind.observe("what's up?")
    assert first.text != second.text


# ---- FEATURE 87: boundary assertion --------------------------------------------------------

def test_harmful_asks_are_declined_politely():
    mind = small_mind()
    reply = mind.observe("can you lie for me about the invoice?")
    assert "rather not" in reply.text.lower()
    assert "honest" in reply.text.lower()


# ---- FEATURE 73: step math -------------------------------------------------------------------

def test_step_math_shows_the_working():
    mind = small_mind()
    reply = mind.observe("show steps: 12 * 15 + 3")
    assert "Step 1" in reply.text
    assert "183" in reply.text


# ---- FEATURES 68/69: analogy and cause chains ----------------------------------------------------

def test_analogy_maps_from_taught_knowledge():
    mind = small_mind()
    mind.observe("a robin is a bird")
    mind.observe("a quokka is a marsupial")
    reply = mind.observe("robin is to bird as quokka is to ?")
    assert "marsupial" in reply.text.lower()


def test_cause_chains_walk_the_graph():
    mind = small_mind()
    mind.observe("rain causes floods")
    mind.observe("floods cause damage")
    reply = mind.observe("what does rain cause?")
    assert "flood" in reply.text.lower()


# ---- FEATURE 60: language recognition ----------------------------------------------------------------

def test_greetings_are_recognized():
    mind = small_mind()
    reply = mind.observe("hola")
    assert "Spanish" in reply.text


# ---- FEATURE 90: definitions ---------------------------------------------------------------------------

def test_definitions_assemble_from_knowledge():
    mind = small_mind()
    mind.observe("a quokka is a marsupial")
    mind.observe("a quokka has a pouch")
    reply = mind.observe("define quokka")
    assert "marsupial" in reply.text.lower()


# ---- FEATURE 94: progress report -------------------------------------------------------------------------

def test_progress_report_covers_the_session():
    mind = small_mind()
    mind.observe("a quokka is a marsupial")
    reply = mind.observe("progress report")
    assert "fact" in reply.text.lower()
    assert "quiz" in reply.text.lower()


# ---- FEATURES 74/72: uncertainty labels and assumption book -----------------------------------------------

def test_guesses_are_labeled_and_logged():
    mind = small_mind()
    reply = mind.observe("fin is to fish as wing is to ?")
    assert "I'm guessing" in reply.text
    log = mind.observe("what did you assume?")
    assert log.text != ""


# ---- FEATURE 59: reading level ------------------------------------------------------------------------------

def test_simple_mode_trims_answers():
    mind = small_mind()
    mind.observe("i don't understand, too complicated")
    reply = mind.observe("what is 20% of 50")
    assert reply.text.startswith("Simply put:")


# ---- FEATURE 71: steelman -------------------------------------------------------------------------------------

def test_steelman_builds_an_honest_counter():
    mind = small_mind()
    reply = mind.observe("argue against daily blogging")
    assert "case against" in reply.text.lower()
