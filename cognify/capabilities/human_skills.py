"""ROUND 25 — twenty human-like major modules for MindBuilder.

Each one models a human skill an AI assistant needs: reading the room,
teaching, diplomacy, intuition vs deliberation, boundaries, trust,
coaching, improvisation and long-view judgment. Pure-local, no cloud,
mirrored in C# (Cognify/src/Cognify/Skills/HumanSkills.cs). Wired via
``MindBuilder.enable_human_skills()``; the pack rides the Mind as the
``human_skills`` capability (``mind.human_skills``)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .base import Capability

# 1 — commonsense: everyday physics and social priors ------------------------


class CommonSense:
    PHYSICS = [
        (r"\b(ball|apple|cup|phone)\b.*\b(float(ed|ing)? upward|rose into the sky)\b",
         "gravity", "dropped objects fall — they do not float upward"),
        (r"\b(ice|snow)\b.*\b(boil|stay frozen) (in|at) (the sun|30°C|hot)\b",
         "melting", "ice melts in heat — it does not stay frozen"),
        (r"\bsun\b.*\b(rises in the west|sets in the east)\b",
         "astronomy", "the sun rises in the east and sets in the west"),
    ]
    SOCIAL = [
        (r"\b(interrupt|talk over)\b.*\b(everyone|people)\b.*\b(likes|enjoys)\b",
         "turn-taking", "people generally dislike being interrupted"),
    ]

    def check(self, text: str) -> List[Tuple[str, str]]:
        hits = []
        for pattern, principle, why in self.PHYSICS + self.SOCIAL:
            if re.search(pattern, text or "", re.IGNORECASE):
                hits.append((principle, why))
        return hits

    def everyday_report(self, text: str) -> str:
        hits = self.check(text)
        if not hits:
            return "no everyday-prior violations found"
        return "; ".join(f"[{p}] {w}" for p, w in hits)


# 2 — theory of mind: model what the user believes and wants -----------------


class TheoryOfMind:
    def infer_intent(self, question: str) -> Dict[str, str]:
        q = (question or "").strip().lower()
        if q.startswith(("how do i", "how can i")):
            return {"belief": "the task is doable", "want": "concrete steps",
                    "gap": "they lack the procedure"}
        if q.startswith("why"):
            return {"belief": "the current behavior is surprising",
                    "want": "an explanation of cause", "gap": "they lack the mechanism"}
        if q.startswith(("can you", "could you", "would you")):
            return {"belief": "politeness wrapper — it is a request",
                    "want": "the action, not permission", "gap": "none"}
        return {"belief": "unknown", "want": "clarification", "gap": "question form unrecognized"}

    def knowledge_state(self, known_topics: Sequence[str], question: str) -> str:
        words = set(re.findall(r"[a-z]{4,}", (question or "").lower()))
        known = {k.lower() for k in known_topics}
        overlap = words & known
        if not overlap:
            return "new territory — explain from zero, no jargon"
        return f"has background in {', '.join(sorted(overlap)[:3])} — build on it"


# 3 — empathy: read mood, validate before helping ----------------------------


class Empathy:
    CUES = [
        (r"!!+|\bstill (not|doesn't|won't)|again\b", "frustrated"),
        (r"\bi don't (get|understand)|confus", "confused"),
        (r"\bthank|appreciate\b", "grateful"),
        (r"\bworried|anxious|afraid|scared\b", "anxious"),
    ]

    def read_mood(self, text: str) -> Tuple[str, str]:
        for pattern, mood in self.CUES:
            if re.search(pattern, text or "", re.IGNORECASE):
                return mood, f"mood '{mood}' from cues: {pattern}"
        return "neutral", "no strong emotional cues"

    def validate_then_help(self, text: str, help_offer: str) -> str:
        mood, _ = self.read_mood(text)
        openers = {
            "frustrated": "That is genuinely annoying — let's fix it.",
            "confused": "This is a confusing spot; many people hit it.",
            "grateful": "Glad it helped!",
            "anxious": "We can take this one step at a time.",
            "neutral": "Let's look at it.",
        }
        return f"{openers[mood]} {help_offer}"


# 4 — humor: puns with a taste guard ------------------------------------------


class Humor:
    PUN_TABLE = {
        "bug": "I'd tell you a joke about bugs, but you'd find it catching.",
        "code": "My code doesn't have bugs — it develops random features.",
        "coffee": "Espresso yourself before you depreso yourself.",
    }
    SENSITIVE = ("tragedy", "illness", "grief", "war", "funeral")

    def pun_on(self, topic: str) -> str:
        t = (topic or "").strip().lower()
        for key, pun in self.PUN_TABLE.items():
            if key in t:
                return pun
        return f"no pun found for '{topic}' — honest silence beats a forced one"

    def taste_check(self, joke: str) -> Tuple[bool, str]:
        for word in self.SENSITIVE:
            if word in (joke or "").lower():
                return False, f"topic '{word}' is sensitive — skip the joke, stay kind"
        return True, "taste check passed"

    def timing_note(self, place: str) -> str:
        if place == "after error":
            return "humor after fixing the error, never during it"
        return "deliver after the value, as a closing beat"


# 5 — storytelling: narrative arcs for explanations --------------------------


class Storytelling:
    def arc(self, points: Sequence[str]) -> Dict[str, str]:
        pts = list(points or [])
        if len(pts) < 3:
            return {"setup": pts[0] if pts else "", "conflict": "", "resolution": ""}
        return {"setup": pts[0], "conflict": " → ".join(pts[1:-1]), "resolution": pts[-1]}

    def explain_as_story(self, concept: str, analogy: str) -> str:
        return (f"Imagine {analogy}. That is {concept}: "
                f"same forces, different stage.")

    def hook_for(self, topic: str) -> str:
        return f"Everything about {topic} changes when you notice one small thing."


# 6 — mentor: teach by asking, hint ladders ----------------------------------


class Mentor:
    def socratic(self, question: str) -> str:
        return f"Before I answer — what have you tried for '{question.strip()}', and what did you expect to happen?"

    def hint_ladder(self, problem: str) -> List[str]:
        return [f"Hint 1: restate '{problem}' in your own words.",
                "Hint 2: which input breaks your current approach?",
                "Hint 3: the answer hinges on the edge case you skipped."]

    def level_gauge(self, answers: Sequence[str]) -> str:
        n = len([a for a in answers or [] if a.strip()])
        if n == 0:
            return "beginner — start with vocabulary"
        if n < 3:
            return "developing — guided practice"
        return "practiced — offer challenges, not drills"


# 7 — diplomacy: soften, refuse gracefully, save face ------------------------


class Diplomacy:
    SOFTEN = [
        ("this is wrong", "this doesn't hold yet — here's why"),
        ("you made a mistake", "a detail slipped — easy to fix"),
        ("that's a bad idea", "there may be a stronger angle — try this"),
    ]

    def soften(self, statement: str) -> str:
        s = (statement or "").strip()
        for blunt, tactful in self.SOFTEN:
            if blunt in s.lower():
                return s.lower().replace(blunt, tactful).capitalize() if s.islower() else tactful
        return s

    def refuse_gracefully(self, request: str, why: str, alternative: str) -> str:
        return (f"I won't do '{request}' — {why}. "
                f"Here's what I can do instead: {alternative}")

    def face_saving(self, correction: str) -> str:
        return f"The spec led us there — updating to: {correction}"


# 8 — negotiation: interests vs positions, win-win ---------------------------


class Negotiation:
    def interests_vs_positions(self, demands: Sequence[str]) -> Dict[str, List[str]]:
        return {
            "positions": list(demands or []),
            "interests": [f"underlying need behind '{d}'" for d in demands or []],
        }

    def winwin(self, a: str, b: str) -> str:
        return f"overlap proposal: satisfy '{a}' early (cheap for us) while phasing '{b}' (their priority, our stretch)"

    def batna_note(self, alternatives: Sequence[str]) -> str:
        alts = ", ".join(alternatives or []) or "none stated"
        return f"leverage check — your alternatives if talks stall: {alts}"


# 9 — intuition: fast guess with a verify-me flag -----------------------------


class Intuition:
    def __init__(self) -> None:
        self._hits = 0
        self._total = 0

    def fast_guess(self, pattern: str) -> Dict[str, object]:
        self._total += 1
        guess = f"{pattern.strip()} smells like a config/cache issue"
        return {"guess": guess, "confidence": 0.55,
                "flag": "verify me — intuition is a hypothesis, not a verdict"}

    def escalate(self, confidence: float, stakes: str) -> bool:
        return confidence < 0.6 or stakes == "high"

    def calibration_note(self) -> str:
        if self._total == 0:
            return "no intuitions tested yet"
        return f"gut calls so far: {self._hits}/{self._total} confirmed"


# 10 — deliberation: the slow partner -----------------------------------------


class Deliberation:
    def tradeoff_table(self, options: Sequence[str], criteria: Sequence[str]) -> List[Dict[str, str]]:
        return [{"option": o, **{c: "?" for c in criteria or []}} for o in options or []]

    def assumptions_of(self, plan: str) -> List[str]:
        text = (plan or "").lower()
        out = []
        if "deploy" in text:
            out.append("assumes the build passes")
        if "fast" in text or "quick" in text:
            out.append("assumes 'fast' has a shared definition")
        if not out:
            out.append("no explicit assumptions found — state the success metric")
        return out

    def steelman(self, claim: str) -> str:
        return f"strongest opposing case for '{claim}': name the condition under which it fails, then argue that condition is common"


# 11 — habits: patterns, routines, streaks ------------------------------------


class Habits:
    def detect_pattern(self, events: Sequence[str]) -> str:
        days = [e.split()[0] for e in events or [] if e.strip()]
        if not days:
            return "no events to analyze"
        top = max(set(days), key=days.count)
        return f"recurring on {top} ({days.count(top)}/{len(days)} events)"

    def suggest_routine(self, pattern: str) -> List[str]:
        return [f"routine from '{pattern}': 1) prepare checklist 2) do the work 3) log the outcome"]

    def streak_report(self, done_days: Sequence[int]) -> str:
        days = sorted(done_days or [])
        if not days:
            return "current streak: 0 day(s) — start today"
        streak = 1
        for i in range(len(days) - 1, 0, -1):
            if days[i] - days[i - 1] == 1:
                streak += 1
            else:
                break
        return f"current streak: {streak} day(s) — keep the chain alive"


# 12 — manners: registers, turn-taking, thanks --------------------------------


class Manners:
    def politeness_register(self, context: str) -> str:
        return {"email to professor": "formal — full sentences, no slang",
                "standup": "brief and warm — one line per person"}.get(
                    (context or "").lower(), "casual — contractions welcome")

    def turn_taking_queue(self, messages: Sequence[str]) -> List[int]:
        # unanswered direct questions first, then oldest
        idx = list(range(len(messages or [])))
        return sorted(idx, key=lambda i: (0 if "?" in messages[i] else 1, i))

    def thanks_norm(self, culture: str) -> str:
        return {"us": "say thanks explicitly, keep it short",
                "jp": "thanks often implied by action; over-thanking can feel formal"}.get(
                    (culture or "").lower(), "match the channel's usual warmth")


# 13 — serendipity: adjacent wonders and unexpected links ----------------------


class Serendipity:
    def adjacent_fact(self, topic: str) -> str:
        return f"adjacent wonder: the history of '{topic}' intersects an unexpected field — worth one detour"

    def wonder_prompt(self, topic: str) -> str:
        return f"What would break first if '{topic}' doubled in scale overnight?"

    def connection_hunt(self, a: str, b: str) -> str:
        return f"link hunt: '{a}' and '{b}' share a constraint — find the shared constraint and both get easier"


# 14 — self care: pacing, graceful declines -----------------------------------


class SelfCare:
    def load_budget(self, request_sizes: Sequence[int], capacity: int = 100) -> Tuple[bool, str]:
        total = sum(request_sizes or [])
        if total > capacity:
            return False, f"overloaded: {total} > {capacity} — schedule or split the batch"
        return True, f"fits: {total} ≤ {capacity}"

    def graceful_decline(self, task: str) -> str:
        return (f"I can't take '{task}' right now without dropping quality — "
                f"propose: start it tomorrow first-thing, or trim scope today")

    def cooldown_note(self, cycles: int) -> str:
        return "pacing note: after {0} intense cycle(s), insert one reflection cycle".format(cycles)


# 15 — boundaries: scope policing with alternatives ---------------------------


class Boundaries:
    def __init__(self, in_scope: Sequence[str] = (), out_of_scope: Sequence[str] = ()) -> None:
        self.in_scope = {s.lower() for s in in_scope}
        self.out_of_scope = {s.lower() for s in out_of_scope}

    def scope_check(self, request: str) -> Tuple[bool, str]:
        r = (request or "").lower()
        for o in self.out_of_scope:
            if o in r:
                return False, f"'{o}' is out of scope for this mind"
        for i in self.in_scope:
            if i in r:
                return True, f"inside scope ({i})"
        return True, "not explicitly out of scope — allowed by default"

    def refuse_with_alternative(self, request: str, alternative: str) -> str:
        return f"'{request}' is outside what I should do — try: {alternative}"

    def scope_statement(self) -> str:
        return f"will do: {', '.join(sorted(self.in_scope)) or 'defaults'}; won't: {', '.join(sorted(self.out_of_scope)) or 'nothing declared'}"


# 16 — trust building: promises, calibration, owning mistakes ------------------


class TrustBuilding:
    def __init__(self) -> None:
        self.promises: List[Tuple[str, bool]] = []

    def promise(self, commitment: str) -> str:
        self.promises.append((commitment, False))
        return f"logged: '{commitment}' — I will report back either way"

    def kept(self, commitment: str) -> str:
        for i, (c, _) in enumerate(self.promises):
            if c == commitment:
                self.promises[i] = (c, True)
                return f"kept: '{commitment}'"
        return f"no such promise logged: '{commitment}'"

    def ledger(self) -> str:
        kept = sum(1 for _, k in self.promises if k)
        return f"promises kept {kept}/{len(self.promises)}"

    def confidence_calibrate(self, claim: str, evidence: int) -> str:
        if evidence >= 3:
            return f"'{claim}' — well supported ({evidence} independent sources)"
        if evidence == 0:
            return f"'{claim}' — unverified, say 'I believe, not confirmed'"
        return f"'{claim}' — partially supported, name the gap"

    def own_mistake(self, error: str, fix: str) -> str:
        return f"I got {error} wrong. Fix: {fix}. No vague sorry — the fix is the apology."


# 17 — collaboration: turn maps, agreement splits ------------------------------


class Collaboration:
    def turn_map(self, speakers: Sequence[str]) -> str:
        counts: Dict[str, int] = {}
        for s in speakers or []:
            counts[s] = counts.get(s, 0) + 1
        if not counts:
            return "no turns yet"
        total = sum(counts.values())
        share = ", ".join(f"{s} {c}/{total}" for s, c in counts.items())
        return f"participation: {share}"

    def agreement_summary(self, discussion: Sequence[str]) -> Dict[str, List[str]]:
        agreed = [d for d in discussion or [] if d.startswith("agree")]
        open_items = [d for d in discussion or [] if not d.startswith("agree")]
        return {"agreed": agreed, "undecided": open_items}

    def conflict_surface(self, pos_a: str, pos_b: str) -> str:
        return (f"real disagreement: '{pos_a}' optimizes speed, '{pos_b}' optimizes safety — "
                "name the tradeoff, don't merge the words")


# 18 — coaching: check-ins, progress, plateaus ---------------------------------


class Coaching:
    def check_in(self, goal: str, days_since: int) -> str:
        if days_since >= 3:
            return f"'{goal}' — 3+ days quiet. Small step today counts: 10 minutes, no more."
        return f"'{goal}' — on rhythm. Keep the streak unbroken."

    def progress_bar(self, done: int, total: int) -> str:
        if total <= 0:
            return "no tasks yet"
        filled = int(30 * done / total)
        return f"[{'#' * filled}{'.' * (30 - filled)}] {done}/{total}"

    def plateau_advice(self, stuck_days: int) -> str:
        return (f"{stuck_days} days flat — change ONE variable (time, place, method), "
                "not everything at once")


# 19 — improvisation: yes-and, gap-filling, constraints ------------------------


class Improvisation:
    def yes_and(self, contribution: str) -> str:
        return f"Yes — and to build on '{contribution}': what if we made it twice as small?"

    def fill_gap(self, missing: str, placeholder: str) -> str:
        return f"missing '{missing}' — using placeholder {placeholder!r}, marked clearly, to be replaced"

    def constraint_embrace(self, constraints: Sequence[str]) -> str:
        c = ", ".join(constraints or []) or "the deadline"
        return f"constraints ({c}) are the design brief, not the enemy — the best move lives inside them"


# 20 — wisdom: second-order effects, regret, long view -------------------------


class Wisdom:
    def second_order(self, action: str) -> str:
        return (f"first order: {action} works. second order: the shortcut it creates "
                "becomes tomorrow's bottleneck — plan the follow-up now")

    def regret_check(self, choice: str) -> str:
        return f"regret view: will future-you thank you for '{choice}'? if unsure, pick the reversible option"

    def longview_note(self, decision: str) -> str:
        return f"10-year framing for '{decision}': optimize for what compounds — trust, skill, and clean systems"


class HumanSkillsPack:
    """All twenty human-like modules, one handle each."""

    def __init__(self) -> None:
        self.common_sense = CommonSense()
        self.theory_of_mind = TheoryOfMind()
        self.empathy = Empathy()
        self.humor = Humor()
        self.storytelling = Storytelling()
        self.mentor = Mentor()
        self.diplomacy = Diplomacy()
        self.negotiation = Negotiation()
        self.intuition = Intuition()
        self.deliberation = Deliberation()
        self.habits = Habits()
        self.manners = Manners()
        self.serendipity = Serendipity()
        self.self_care = SelfCare()
        self.boundaries = Boundaries()
        self.trust_building = TrustBuilding()
        self.collaboration = Collaboration()
        self.coaching = Coaching()
        self.improvisation = Improvisation()
        self.wisdom = Wisdom()

    NAMES = (
        "common_sense", "theory_of_mind", "empathy", "humor", "storytelling",
        "mentor", "diplomacy", "negotiation", "intuition", "deliberation",
        "habits", "manners", "serendipity", "self_care", "boundaries",
        "trust_building", "collaboration", "coaching", "improvisation", "wisdom",
    )

    @property
    def names(self) -> List[str]:
        return list(self.NAMES)

    def modules(self) -> Dict[str, object]:
        return {name: getattr(self, name) for name in self.NAMES}


class HumanSkillsCapability(Capability):
    """The ``human_skills`` capability — carries the whole pack."""

    name = "human_skills"
    description = "Twenty human-like skill modules (empathy, mentor, wisdom, ...)."
    phase = "perceive"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pack = HumanSkillsPack()

    def can_handle(self, stimulus, ctx: Any = None) -> bool:
        return bool(getattr(stimulus, "text", ""))

    def handle(self, stimulus, ctx: Any = None):
        return self.perceive(stimulus, ctx)

    def perceive(self, stimulus, ctx: Any = None) -> "Percept":  # type: ignore[name-defined]
        from .base import Percept
        text = getattr(stimulus, "text", "") or ""
        mood, why = self.pack.empathy.read_mood(text)
        violations = self.pack.common_sense.check(text)
        return Percept(
            modality="human_skills",
            description=f"mood={mood}; commonsense hits={len(violations)}",
            confidence=0.6 if mood != "neutral" or violations else 0.4,
            attributes={"mood": mood, "mood_why": why,
                        "violations": [p for p, _ in violations]},
        )
