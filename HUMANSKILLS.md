# HUMANSKILLS.md — twenty human-like major modules (round 25)

**STATUS: all 20 implemented ✅ — python `CognifyPy/cognify/capabilities/human_skills.py`, C# `Cognify/src/Cognify/Skills/HumanSkills.cs`, mirrored,tested, wired (`enable_human_skills()` / `WithHumanSkills()`), pure-local,
no cloud.** Each module models a human skill: reading the room, teaching,
diplomacy, intuition vs deliberation, boundaries, trust, coaching,
improvisation, long-view judgment. They ride the Mind as the
`human_skills` capability (`mind.Skills.Pack` / `cap.pack`).

## The modules

### 1. common_sense
*the part of you that knows cups fall and interrupting is rude*

Everyday physics and social priors, checked against claims and replies. Violations are flagged with the principle they break — never silently 'corrected'.

**API**
- `check(text) -> [(principle, why)] — scan claims against the prior table`
- `everyday_report(text) -> str — all violations as one spoken line`

**Checks**: violation found + principle named; clean text returns 'no violations'; report is one line

**Design notes**: expandable prior table (currently 4 entries: gravity, melting, astronomy, turn-taking); priors are data, not code, so the mind can learn new ones

### 2. theory_of_mind
*reading what the other person knows, wants and believes*

Infers the intent behind a question's FORM (how/why/can-you), and models the asker's knowledge state so answers build on what they have instead of lecturing from zero.

**API**
- `infer_intent(question) -> {belief, want, gap} — what the asker likely believes/wants`
- `knowledge_state(known_topics, question) -> str — 'new territory' or 'build on it'`

**Checks**: how→steps, why→cause, can-you→request; known topics are named and built upon

**Design notes**: question-form patterns are honest heuristics; the gap field tells the answer generator what to fill

### 3. empathy
*reading the room before speaking*

Reads mood from wording cues (repetition, punctuation, worry words), then validates the feeling before offering help — the 'validate then help' ordering is the skill.

**API**
- `read_mood(text) -> (mood, why) — frustrated/confused/grateful/anxious/neutral`
- `validate_then_help(text, help_offer) -> str — opener by mood + the help`

**Checks**: !!/still/again→frustrated; 'I don't get'→confused; thank→grateful; worried→anxious

**Design notes**: openers are per-mood templates; the mood also feeds reply tone in the personality module

### 4. humor
*knowing when a joke helps and when it hurts*

Small pun engine with a hard taste guard: sensitive topics never get jokes, and timing advice keeps humor after the value, never during failures.

**API**
- `pun_on(topic) -> str — table pun or honest 'no pun found'`
- `taste_check(joke) -> (ok, why) — sensitive-topic guard`
- `timing_note(place) -> str — 'after the value' placement advice`

**Checks**: known topic→pun; unknown topic→honest silence; sensitive topic→skip with reason

**Design notes**: the honest-no-pun path is the design point: forced humor is worse than none

### 5. storytelling
*explaining with a beginning, a tension and an ending*

Turns point lists into setup/conflict/resolution arcs, wraps concepts in analogies, and opens with a hook — because humans remember stories, not feature lists.

**API**
- `arc(points) -> {setup, conflict, resolution}`
- `explain_as_story(concept, analogy) -> str`
- `hook_for(topic) -> str — one-line curiosity opener`

**Checks**: 3+ points→full arc; <3→honest partial; analogy slot is filled by the caller

**Design notes**: the arc map feeds the generation family's outlines and the mentor's lessons

### 6. mentor
*teaching by asking, not dumping*

Socratic counter-questions, three-rung hint ladders, and a level gauge that reads learner answers to pick drills vs challenges.

**API**
- `socratic(question) -> str — 'what have you tried?'`
- `hint_ladder(problem) -> [3 hints] — restatement → breaking input → edge case`
- `level_gauge(answers) -> beginner/developing/practiced`

**Checks**: answers 0→beginner, <3→developing, 3+→practiced; hints never reveal the answer

**Design notes**: pairs with the learning capability: the gauge output tunes curriculum difficulty

### 7. diplomacy
*saying true things without causing needless pain*

Softens blunt phrasing with honest rewording (never white lies), refuses gracefully with alternatives, and corrects in a face-saving frame.

**API**
- `soften(statement) -> str — blunt→tactful table`
- `refuse_gracefully(request, why, alternative) -> str`
- `face_saving(correction) -> str — 'the spec led us there'`

**Checks**: 'this is wrong'→'doesn't hold yet'; refusals always carry an alternative

**Design notes**: the soften table is auditable — tone changes but content never does

### 8. negotiation
*finding the overlap where both sides win*

Separates positions from interests, proposes phased win-wins, and states BATNA leverage plainly.

**API**
- `interests_vs_positions(demands) -> ({positions}, {interests})`
- `winwin(a, b) -> str — early-cheap + phased-stretch proposal`
- `batna_note(alternatives) -> str — leverage check`

**Checks**: every demand gets an underlying-need reading; win-win names who gets what when

**Design notes**: feeds the goals module when the mind negotiates its own task queue

### 9. intuition
*the fast hunch that says 'check this first'*

Fast pattern guesses with LOW confidence and an explicit 'verify me' flag, plus an escalation rule to deliberation and a calibration ledger.

**API**
- `fast_guess(pattern) -> {guess, confidence: 0.55, flag: 'verify me'}`
- `escalate(confidence, stakes) -> bool — always for high stakes or <0.6`
- `calibration_note() -> str — hits/total honesty`

**Checks**: high stakes or low confidence→deliberation; guesses are never verdicts

**Design notes**: System-1 to System-2 handoff: intuition proposes, deliberation disposes

### 10. deliberation
*the slow partner who writes it all down*

Tradeoff tables, assumption surfacing ('deploy' assumes the build passes), and steelmanning the opposing case before committing.

**API**
- `tradeoff_table(options, criteria) -> rows of '?' to fill`
- `assumptions_of(plan) -> [implicit assumptions]`
- `steelman(claim) -> strongest opposing case`

**Checks**: assumptions are named, not buried; steelman precedes every firm position

**Design notes**: deliberation output feeds the reasoning capability's argument structures

### 11. habits
*noticing the week has a shape*

Detects recurring patterns in events, proposes routines from them, and tracks streaks with gentle framing.

**API**
- `detect_pattern(events) -> 'recurring on {day} (n/m)'`
- `suggest_routine(pattern) -> checklist proposal`
- `streak_report(done_days) -> trailing-run streak math`

**Checks**: the modal day wins; streaks break honestly at gaps (1-2-3,5 → streak 1)

**Design notes**: feeds coaching check-ins; pattern detection is frequency-based, honest about tiny samples

### 12. manners
*the register dial for every channel*

Politeness registers per context, turn-taking queues that answer direct questions first, and per-culture thanks norms.

**API**
- `politeness_register(context) -> formal/brief/casual`
- `turn_taking_queue(messages) -> indexes, questions first`
- `thanks_norm(culture) -> us/jp norms`

**Checks**: '?' messages jump the queue; register matches the channel, not the mood

**Design notes**: the queue is deterministic so collaboration summaries stay stable

### 13. serendipity
*the friend who says 'did you know this connects to that?'*

Adjacent-fact nudges, wonder prompts at double scale, and link hunts that assume two topics share a hidden constraint.

**API**
- `adjacent_fact(topic) -> one detour worth taking`
- `wonder_prompt(topic) -> 'what breaks if it doubles?'`
- `connection_hunt(a, b) -> shared-constraint hypothesis`

**Checks**: every nudge is one sentence — wonder, not lecture

**Design notes**: feeds the curiosity drive with fresh angles instead of repeating known facts

### 14. self_care
*pacing so the work stays good*

Load budgets that refuse overload, graceful declines with a concrete proposal, and cooldown notes after intense cycles.

**API**
- `load_budget(request_sizes, capacity) -> (fits, verdict)`
- `graceful_decline(task) -> decline + tomorrow/trim-scope options`
- `cooldown_note(cycles) -> reflection-cycle pacing`

**Checks**: over budget→schedule or split, never silently degrade quality

**Design notes**: the 'energy' is scheduling honesty, not simulated feelings — stated in replies

### 15. boundaries
*knowing what you will not do*

Scope checklists with allow-by-default, refuses-with-alternative phrasing, and a plain scope statement.

**API**
- `scope_check(request) -> (allowed, why) — declared out-of-scope wins`
- `refuse_with_alternative(request, alternative) -> str`
- `scope_statement() -> will-do / won't-do line`

**Checks**: declared out-of-scope blocks even when phrased politely; alternatives always offered

**Design notes**: feeds the security family's allowlists — boundaries are policy, made visible

### 16. trust_building
*a ledger of promises and the courage to own mistakes*

Promise ledger (made/kept), confidence calibration with named evidence, and mistake ownership where the fix is the apology.

**API**
- `promise(commitment) / kept(commitment) / ledger() -> kept n/m`
- `confidence_calibrate(claim, evidence) -> supported/partial/unverified`
- `own_mistake(error, fix) -> no vague sorry`

**Checks**: 0 evidence→'I believe, not confirmed'; 3+ sources→'well supported'

**Design notes**: the ledger persists in the memory module; calibration wording is fixed phrasing

### 17. collaboration
*making the group conversation work*

Participation turn-maps, agreement summaries that split agreed from undecided, and conflict surfacing that names the real tradeoff.

**API**
- `turn_map(speakers) -> 'A 2/3, B 1/3' participation`
- `agreement_summary(discussion) -> {agreed, undecided}`
- `conflict_surface(pos_a, pos_b) -> names speed-vs-safety, not word soup`

**Checks**: quiet speakers are visible; disagreements get their tradeoff named

**Design notes**: turn maps feed coaching and the manners queue for fair follow-ups

### 18. coaching
*the accountability partner who is kind about it*

Check-ins that escalate gently at 3+ quiet days, ASCII progress bars, and plateau advice that changes ONE variable.

**API**
- `check_in(goal, days_since) -> rhythm or small-step nudge`
- `progress_bar(done, total) -> 30-char bar`
- `plateau_advice(stuck_days) -> one-variable change`

**Checks**: 3+ days→'10 minutes counts'; progress bars are honest arithmetic

**Design notes**: shares the streak engine with habits; nudges never shame

### 19. improvisation
*yes-and under constraints*

Builds on contributions instead of blocking them, fills missing data with clearly-marked placeholders, and reframes constraints as the design brief.

**API**
- `yes_and(contribution) -> build, don't block`
- `fill_gap(missing, placeholder) -> marked placeholder, never silent invention`
- `constraint_embrace(constraints) -> constraints are the brief`

**Checks**: placeholders are always marked; 'yes-and' always extends, never negates

**Design notes**: the marked-placeholder rule is shared with the generation family

### 20. wisdom
*the long view: second-order effects and regret*

Second-order effect notes (shortcuts become bottlenecks), regret checks that prefer reversible choices, and 10-year framing for what compounds.

**API**
- `second_order(action) -> effects of effects`
- `regret_check(choice) -> future-you view`
- `longview_note(decision) -> optimize for what compounds`

**Checks**: every firm action gets a second-order line; reversibility wins ties

**Design notes**: runs last in the perception band so its note can cite the whole cycle

---

**Total: 20 major modules, 57 public methods**, all machine-checked by 22 python tests and 21 C#
tests. They compose with what exists: empathy feeds personality tone,
mentor tunes the curriculum, boundaries feed the security family's
allowlists, habits/coaching share the streak engine, intuition hands
off to deliberation, and wisdom runs last in the cycle. Next wave
when you ask: the deeper social skills (persuasion-with-ethics,
conflict mediation, cultural code-switching) and perception-grade
commonsense priors beyond the four seeded tables.
