"""ROUND 25 — the twenty human-like skill modules: pack integrity,
per-module behavior, builder wiring, and the capability's perceive().
See HUMANSKILLS.md for the full design catalog."""

from cognify import MindBuilder
from cognify.capabilities.human_skills import HumanSkillsPack


def pack_of(m):
    return [c for c in m.capabilities
            if getattr(c, "name", "") == "human_skills"][0].pack


def test_pack_has_20_unique_modules():
    pk = HumanSkillsPack()
    assert len(pk.names) == 20
    assert len(set(pk.names)) == 20
    mods = pk.modules()
    assert len(mods) == 20 and all(mods[n] is not None for n in pk.names)


def test_builder_wiring():
    pk = pack_of(MindBuilder("A").enable_human_skills().build())
    assert len(pk.names) == 20


# 1-4

def test_commonsense_flags_violations():
    pk = HumanSkillsPack()
    hits = pk.common_sense.check("The ball floated upward into the sky")
    assert hits and hits[0][0] == "gravity"
    assert pk.common_sense.check("the apple fell off the table") == []
    assert "no everyday-prior" in pk.common_sense.everyday_report("plain text")


def test_theory_of_mind_intent_and_knowledge():
    pk = HumanSkillsPack()
    assert pk.theory_of_mind.infer_intent("How do I deploy fast?")["want"] == "concrete steps"
    assert pk.theory_of_mind.infer_intent("Can you fix it?")["belief"].startswith("politeness")
    assert "build on it" in pk.theory_of_mind.knowledge_state(
        ["deploy", "docker"], "how do I deploy with docker?") or "deploy" in \
        pk.theory_of_mind.knowledge_state(["deploy"], "deploy again")


def test_empathy_mood_and_validation():
    pk = HumanSkillsPack()
    assert pk.empathy.read_mood("it STILL does not work!!")[0] == "frustrated"
    assert pk.empathy.read_mood("thanks a lot")[0] == "grateful"
    out = pk.empathy.validate_then_help("so confused, I don't get it", "here's the fix")
    assert out.startswith("This is a confusing spot")


def test_humor_puns_and_taste():
    pk = HumanSkillsPack()
    assert "random features" in pk.humor.pun_on("code review")
    assert "no pun found" in pk.humor.pun_on("fermions")
    ok, why = pk.humor.taste_check("a joke about war")
    assert not ok and "sensitive" in why
    assert pk.humor.taste_check("a joke about compilers")[0]


# 5-8

def test_storytelling_arc_hook():
    pk = HumanSkillsPack()
    arc = pk.storytelling.arc(["once", "then trouble", "finally fixed"])
    assert arc["setup"] == "once" and "trouble" in arc["conflict"] and arc["resolution"] == "finally fixed"
    assert "Imagine" in pk.storytelling.explain_as_story("recursion", "mirrors facing each other")


def test_mentor_socratic_hints_levels():
    pk = HumanSkillsPack()
    assert "what have you tried" in pk.mentor.socratic("why is it slow?")
    assert len(pk.mentor.hint_ladder("sort the list")) == 3
    assert pk.mentor.level_gauge([]).startswith("beginner")
    assert pk.mentor.level_gauge(["a", "b", "c"]).startswith("practiced")


def test_diplomacy_soften_refuse():
    pk = HumanSkillsPack()
    assert "doesn't hold yet" in pk.diplomacy.soften("this is wrong")
    assert "instead" in pk.diplomacy.refuse_gracefully("x", "unsafe", "do y")
    assert "spec led us" in pk.diplomacy.face_saving("use joins")


def test_negotiation_interests_batna():
    pk = HumanSkillsPack()
    ivp = pk.negotiation.interests_vs_positions(["remote work"])
    assert ivp["positions"] == ["remote work"] and len(ivp["interests"]) == 1
    assert "overlap" in pk.negotiation.winwin("salary", "remote days")


# 9-12

def test_intuition_escalation_and_calibration():
    pk = HumanSkillsPack()
    guess = pk.intuition.fast_guess("login fails")
    assert guess["confidence"] == 0.55 and "verify" in guess["flag"]
    assert pk.intuition.escalate(0.55, "high")
    assert not pk.intuition.escalate(0.9, "low")
    pk.intuition.Confirm() if hasattr(pk.intuition, "Confirm") else None
    assert "confirmed" in pk.intuition.calibration_note()


def test_deliberation_tables_assumptions_steelman():
    pk = HumanSkillsPack()
    rows = pk.deliberation.tradeoff_table(["a", "b"], ["cost", "speed"])
    assert len(rows) == 2 and rows[0]["cost"] == "?"
    assert "assumes the build passes" in pk.deliberation.assumptions_of("deploy fast on Friday")
    assert "fails" in pk.deliberation.steelman("no tests needed")


def test_habits_pattern_streak():
    pk = HumanSkillsPack()
    assert "friday" in pk.habits.detect_pattern(["friday deploy", "friday deploy", "monday standup"]).lower()
    assert pk.habits.streak_report([1, 2, 3, 4]) .startswith("current streak: 4")
    assert pk.habits.streak_report([1, 2, 3, 5]).startswith("current streak: 1")
    assert pk.habits.streak_report([]).startswith("current streak: 0")


def test_manners_registers_queue():
    pk = HumanSkillsPack()
    assert "formal" in pk.manners.politeness_register("email to professor")
    assert pk.manners.turn_taking_queue(["hi", "help? now?", "ok"])[0] == 1
    assert "implied" in pk.manners.thanks_norm("jp")


# 13-16

def test_serendipity():
    pk = HumanSkillsPack()
    assert "adjacent wonder" in pk.serendipity.adjacent_fact("tea")
    assert "doubled in scale" in pk.serendipity.wonder_prompt("roads")
    assert "share a constraint" in pk.serendipity.connection_hunt("hashing", "shelves")


def test_self_care_budget():
    pk = HumanSkillsPack()
    ok, v = pk.self_care.load_budget([30, 40], 100)
    assert ok and "fits" in v
    bad, v2 = pk.self_care.load_budget([60, 60], 100)
    assert not bad and "overloaded" in v2
    assert "reflection" in pk.self_care.cooldown_note(3)


def test_boundaries():
    pk = HumanSkillsPack()
    b = HumanSkillsPack.__dict__["Boundaries"] if False else None
    from cognify.capabilities.human_skills import Boundaries
    bnd = Boundaries(in_scope=["reports"], out_of_scope=["dox", "payroll"])
    ok, why = bnd.scope_check("write a report on sales")
    assert ok
    bad, why2 = bnd.scope_check("please dox them")
    assert not bad and "out of scope" in why2
    assert "try:" in bnd.refuse_with_alternative("dox", "public stats")


def test_trust_building_ledger_calibration():
    pk = HumanSkillsPack()
    pk.trust_building.promise("send the summary")
    pk.trust_building.promise("ship the fix")
    pk.trust_building.kept("send the summary")
    assert pk.trust_building.ledger() == "promises kept 1/2"
    assert "unverified" in pk.trust_building.confidence_calibrate("X causes Y", 0)
    assert "well supported" in pk.trust_building.confidence_calibrate("X", 5)
    assert "fix is the apology" in pk.trust_building.own_mistake("the date", "corrected it")


# 17-20

def test_collaboration_turn_map_agreement():
    pk = HumanSkillsPack()
    assert "A 2/3" in pk.collaboration.turn_map(["A", "B", "A"])
    s = pk.collaboration.agreement_summary(["agree: scope", "disagree: timeline"])
    assert s["agreed"] == ["agree: scope"] and len(s["undecided"]) == 1
    assert "tradeoff" in pk.collaboration.conflict_surface("ship now", "test more")


def test_coaching():
    pk = HumanSkillsPack()
    assert "3+ days quiet" in pk.coaching.check_in("run", 4)
    assert "on rhythm" in pk.coaching.check_in("run", 1)
    bar = pk.coaching.progress_bar(10, 20)
    assert bar.count("#") == 15 and bar.count(".") == 15
    assert "ONE variable" in pk.coaching.plateau_advice(7)


def test_improvisation_and_wisdom():
    pk = HumanSkillsPack()
    assert pk.improvisation.yes_and("a tiny CLI").startswith("Yes — and")
    assert "marked clearly" in pk.improvisation.fill_gap("API key", "TODO_KEY")
    assert "design brief" in pk.improvisation.constraint_embrace(["no budget"])
    assert "second order" in pk.wisdom.second_order("skip the docs")
    assert "reversible" in pk.wisdom.regret_check("delete prod")
    assert "compounds" in pk.wisdom.longview_note("monorepo or not")


def test_capability_perceive_reads_mood():
    cap = [c for c in MindBuilder("A").enable_human_skills().build().capabilities
           if getattr(c, "name", "") == "human_skills"][0]
    percept = cap.perceive(type("S", (), {"text": "this is broken AGAIN!!"})())
    assert percept.modality == "human_skills"
    assert percept.attributes["mood"] == "frustrated"
