"""Mind: the cognitive kernel that runs the full loop every cycle.

Loop order per cycle:
    perception -> memory -> emotions -> reasoning -> goals -> thinking ->
    tools -> learning -> composition -> response
"""
from __future__ import annotations

import math
import random
from datetime import datetime
import os
import urllib.parse
from typing import Any, Dict, List, Optional

from ..compose.composer import ResponseComposer, IMPULSE_PRONE
from ..learning.dialogue_book import DialogueBook
from ..senses import MediaSenseBook
from ..senses import video_sources as _video_sources
from ..senses import audio_signal as _audio_signal
from ..senses import visual_signal as _visual_signal
from ..emotions.appraisal import appraise_with_triggers
from ..emotions.emotion_state import EmotionalState
from ..emotions.feeling import FeelingSnapshot
from ..emotions.personality import Personality
from ..goals.goals import GoalManager
from ..learning.encoder import HashingEncoder
from ..learning.hybrid_next_token import fluency as _hybrid_fluency
from ..learning.hybrid_next_token import predict_next as _hybrid_predict
from ..learning.learner import LearningModule
from ..learning.next_token import NextTokenModel, TokenPrediction
from ..learning.byte_tokenizer import ModelTokenizer
from ..learning.self_improvement import SelfImprovement, SelfImprovementReport
from ..learning.transformer import TransformerConfig, TransformerLM, TransformerTrainOptions, TransformerTrainingReport
from ..memory.memory import AssociativeMemory
from ..reasoning.facts import Fact, FactParser
from ..reasoning.inference import InferenceEngine
from ..reasoning.knowledge import KnowledgeBase
from ..reasoning.arithmetic import ArithmeticEngine
from ..thinking.chain_of_thought import ChainOfThought
from ..thinking.thought_generator import generate as _generate_thoughts
from ..util import clamp, tokenize
from .context import CognitiveContext, Response, ReasoningAnswer
from .events import EventBus
from .gender import GenderOptions, UNSPECIFIED
from .jinja import cognify_chat_template, generate_chat_template, render
from .options import (ConversationalOptions, ExpressionOptions,
                      ReasoningCeiling, ReasoningLevel, ReasoningOptions,
                      ThinkingCeiling, ThinkingLevel, ThinkingOptions)
from .phrases import PhrasePool
from .stimulus import Modality, Stimulus
from .round15_builtins import (PreferenceBook, apology_line, breadth_line,
                               celebrate_line, duplicate_line, empathy_line,
                               expand_abbreviations, is_compliment, is_correction,
                               is_duplicate, is_good_news, is_sad_news, is_silence,
                               is_very_long, patient_prefix, silence_line, thanks_line)
from .round16_builtins import (is_joke_groan, is_joke_laughter, try_arithmetic,
                               try_convert, try_date_math, try_number_word, try_percent)
from .round17_builtins import QuizBook, parse_teaching
from .round20_builtins import check_echo, explain_fold, parse_remember_that
from .round19_builtins import (HypothesisBook, NameBook, decline_line,
                               has_two_ops, is_harmful_ask, is_small_talk_open,
                               recognize_language, small_talk_next,
                               try_analogy, try_cause_chain, try_steps)
import re

from .thought_stream import ThoughtStage

# Lines that assert nothing (questions, conditionals) never become sayings —
# they are requests or setups, not things to say.
_QUESTION_STARTERS = frozenset({
    "what", "who", "when", "where", "why", "how", "is", "are", "do", "does",
    "did", "can", "could", "would", "will", "tell", "say", "name"})


def _is_sayable(line: str) -> bool:
    t = line.strip()
    if len(t) < 3 or len(t) > 300 or "?" in t:
        return False
    first = t.split()[0].strip(",.!:;").lower() if t.split() else ""
    return first != "if" and first not in _QUESTION_STARTERS


class TrainingReport:
    """What one training pass added: lines read, facts learned, sayings added
    to the mind's spoken vocabulary and number lines taught to its arithmetic.
    When train_file ran with a validation split, the validation_* fields carry
    how the held-out lines score under the trained transformer — the
    generalization check a re-train loop can't give you."""

    def __init__(self) -> None:
        self.lines = 0
        self.facts_learned = 0
        self.sayings_added = 0
        self.sequences_taught = 0
        # Words taught with an explicit meaning (train_word / #vocab) and
        # trained dialogue exemplars (#dialog / #think / structured turns).
        self.words_taught = 0
        self.dialogues_taught = 0
        # Validation split (train_file): the fraction held out (0 = none),
        # the held-out line count, and their cross-entropy under the
        # transformer in nats/token — the SAME metric deep training
        # minimizes, computed forward-only (no weight updates, no buffer
        # growth). NaN when the model is untrained or nothing scored.
        self.validation_split = 0.0
        self.validation_lines = 0
        self.validation_loss = float("nan")
        self.validation_words = 0

    def __str__(self) -> str:
        s = (f"{self.lines} line(s): {self.facts_learned} fact(s), "
             f"{self.sayings_added} saying(s), {self.sequences_taught} number line(s).")
        if self.validation_split > 0:
            if self.validation_lines > 0 and not math.isnan(self.validation_loss):
                s += (f" Validation: {self.validation_lines} line(s) held out, "
                      f"loss {self.validation_loss:.3f} nats/token over "
                      f"{self.validation_words} token(s).")
            else:
                s += (f" Validation: {self.validation_lines} line(s) held out "
                      "(no score — train the deep model first).")
        return s

    def __repr__(self) -> str:  # pragma: no cover
        return f"TrainingReport({self!s})"


class Mind:
    """A cognitive agent: perceives, feels, reasons, thinks, learns, acts."""

    def __init__(self, *, name: str = "Cognify", seed: int = 42,
                 personality: Personality, emotion_sensitivity: float,
                 memory_capacity: int, encoder_dims: int,
                 transformer_config: Optional["TransformerConfig"] = None,
                 gender: Optional[GenderOptions] = None,
                 thinking: Optional[ThinkingOptions] = None,
                 reasoning: Optional[ReasoningOptions] = None,
                 expression: Optional[ExpressionOptions] = None,
                 conversational: Optional[ConversationalOptions] = None,
                 allow_web_search: bool = False,
                 auto_fetch_web: bool = False,
                 web_search_backend: Any = None,
                 explore_max_pages: int = 3,
                 flags: Dict[str, bool], capabilities: List[Any],
                 tools_registry: Any, user_tools: List[Any]) -> None:
        self.name = name
        self.seed = seed
        self.events = EventBus()
        self.cycle_count = 0
        self.personality = personality
        self.gender = gender or GenderOptions()
        self.emotions = EmotionalState(sensitivity=emotion_sensitivity)
        self.flags = dict(flags)
        # Thinking levels + expression (what chat shows) — developer-facing
        # options, mirror of the C# ThinkingOptions / ExpressionOptions.
        self.thinking_options = thinking or ThinkingOptions()
        # Reasoning levels + trace budget — the SAME ladder as thinking
        # (levels, ceiling, default budgets), mirror of the C#
        # ReasoningOptions: the level sizes the inference depth and the
        # explanation trace the reasoning step may spend per cycle.
        self.reasoning_options = reasoning or ReasoningOptions()
        self.expression = expression or ExpressionOptions()
        # Conversational options — how TALKATIVE she is and how much she
        # collects from the conversation (mirror of C# ConversationalOptions).
        self.conversational = conversational or ConversationalOptions()
        # Web switches (manual-only by default; see search_web/explore_url).
        self.allow_web_search = bool(allow_web_search)
        self.auto_fetch_web = bool(auto_fetch_web)
        self.explore_max_pages = max(1, min(6, int(explore_max_pages)))
        # The thought generator's output from the LAST cycle — the silent
        # self-talk produced before the reply was composed. Empty when
        # thinking is disabled. Hosts show it only when
        # expression.show_thinking is on.
        self.last_thoughts: List[str] = []
        self.encoder = HashingEncoder(dims=encoder_dims)
        self.kb = KnowledgeBase()
        self.parser = FactParser()
        self.engine = InferenceEngine()
        self.arithmetic = ArithmeticEngine()
        self.cot = ChainOfThought()
        self.composer = ResponseComposer(seed=seed)
        self.composer.expression = self.expression
        self.composer.conversational = self.conversational
        # The composer's conversational extension reads related knowledge.
        self.composer.knowledge = self.kb
        self.phrases = PhrasePool()
        # Trained dialogue exemplars + taught word meanings (the corpus
        # directives #vocab/#dialog/#think and structured dialogue turns
        # land here — retrieval beats re-deriving a greeting from word
        # statistics on a small model).
        self.dialogues = DialogueBook()
        # Native media senses (round 9): trained signal→caption bindings.
        self.senses = MediaSenseBook()
        self.media_directory = "media"
        # Round 10 — inner life, memory dynamics, self-awareness (FEATURES.md).
        from ..emotions.slow_mood import SlowMood
        from ..memory.prospective import ProspectiveBook
        from ..goals.curiosity import CuriosityEngine
        from .round10_builtins import CalibrationTracker, SelfModel
        self.slow_mood = SlowMood()
        self.reminders = ProspectiveBook()
        self.calibration = CalibrationTracker()
        self.self_model = SelfModel()
        self.last_trace = None
        self.curiosity = CuriosityEngine(lambda: list(self.meanings.keys()))
        self._self_seeded = False
        self._repair_vocab: Optional[set] = None
        self._repair_vocab_cycle = -16
        # Round 11 - consolidation, coreference, debate, error diary.
        from .round11_builtins import Consolidator, CoreferenceTracker, ErrorDiary
        self.consolidator = Consolidator()
        self._coref = CoreferenceTracker()
        self._error_diary = ErrorDiary()
        self._prev_stimulus_text: Optional[str] = None
        # Round 12 - timeline, turn policy, user model, idioms.
        from .round12_builtins import Timeline, UserModel
        self.life_timeline = Timeline()
        self.user = UserModel()
        self._milestone_dialogue = False
        self._milestone_consolidate = False
        self._milestone_dream = False
        # Round 13 - knowledge boundaries, calendar, dream journal.
        from .round13_builtins import DreamJournal
        self.dream_journal = DreamJournal()
        self._clock = datetime.utcnow
        # ROUND 22: the fleet + its state, plus addon bookkeeping.
        self._fleet = []
        self._fleet_state = {}
        self._tool_log = []
        self._confidence_log = []
        self._cycles_total = 0
        self._milestone_dream13 = False
        # Rounds 15-17 state: guards, preferences, patience, joke feedback,
        # quiz book (spaced repetition over taught facts).
        self._last_input = ""
        self._repeat_count = 0
        self._last_question = None
        self._question_repeat = 0
        self._last_was_joke = False
        self.quiz = QuizBook()
        self.preferences = PreferenceBook()
        # Rounds 18-19 state: freshness, hypotheses, names, assumptions,
        # reading-level mode, session digest, topic index.
        self._digest_counter = 0
        self._digest = None
        self._facts_this_session = set()
        self._known_fact_keys = set()
        self._assumptions = []
        self._simplify_mode = False
        self.hypotheses = HypothesisBook()
        self.names = NameBook()
        self._ack_counter = 0
        self._promise_counter = 0
        self._persons = set()
        self._fold_note = None
        from ..memory.recall_ranker import TopicIndex
        self.topics = TopicIndex()
        self._last_thoughts: List[Any] = []
        self.meanings: Dict[str, str] = {}
        # Synonym table (#synonym a = b directives) — feeds the augmentation.
        self.synonyms: Dict[str, str] = {}
        self.composer.dialogues = self.dialogues
        self.tools = tools_registry
        self._user_tools = list(user_tools)
        self.capabilities = list(capabilities)

        # memory (embedding-aware similarity when the embedder is on)
        self._embedder = next((c for c in self.capabilities
                               if getattr(c, "name", "") == "embeddings"), None)
        self.memory = AssociativeMemory(capacity=memory_capacity,
                                        similarity=self._similarity)

        # goals
        self.goals = GoalManager()
        self.goals.drives["curiosity"].growth += 0.02 * personality.openness

        # learning
        self.learner: Optional[LearningModule] = None
        if self.flags.get("learning", True):
            self.learner = LearningModule(self.encoder, seed=seed)
        self._last_reward: Optional[float] = None
        self._novel_seen: set = set()
        # topics the self-grown-sayings mechanism already covered
        self._grown_from: set = set()

        # Next-token prediction: an n-gram language model that observes
        # everything the mind reads and says (conversation, training corpora,
        # web results) and powers fluency-aware composition + /predict.
        self.language_model = NextTokenModel()
        # The NEURAL half: a tiny decoder-only transformer (pure Python,
        # no dependencies) that observes the same text stream and trains
        # lazily — automatic when enough language accumulates, or explicit
        # via train_deep_model(). Predictions blend both models.
        self.neural_language_model = TransformerLM(transformer_config)
        # Self-improvement: implied feedback from the user's next message
        # grades the previous reply (wording reputations + Q rewards).
        self.improvement = SelfImprovement()
        # Pluggable web-search backend (manual-only — see search_web()).
        self.web_search_backend = web_search_backend
        # Conversational understanding: the talk's last topic (topic-shift
        # notes live in memory with the "conversation" tag).
        self._last_conversation_topic: Optional[str] = None
        # Topics the autonomous lookup already tried this session — one
        # lookup per unfamiliar topic, success or fail.
        self._auto_lookup_topics: set = set()

    # ------------------------------------------------------------------ public
    def process(self, stimulus: Stimulus | str) -> Response:
        """Run one full cognitive cycle on a stimulus."""
        if isinstance(stimulus, str):
            stimulus = Stimulus.text(stimulus)
        self.cycle_count += 1
        cycle = self.cycle_count
        self._cycle_note = None
        self.events.emit("stimulus_received", cycle, text=stimulus.text[:100],
                         modality=stimulus.modality.value)

        ctx = CognitiveContext(cycle=cycle, stimulus=stimulus,
                               personality=self.personality, emotions=self.emotions)

        # CONVERSATIONAL UNDERSTANDING — when with_conversational(understand)
        # is on (the default), the mind tracks how the talk moves from topic
        # to topic; each shift leaves a compact note in memory (tag
        # "conversation"), so recall knows the SHAPE of the conversation.
        self._track_conversation_topic(stimulus)

        # 1. perception (capabilities, phase="perceive")
        for cap in self._caps("perceive"):
            if not cap.enabled:
                continue
            try:
                if cap.can_handle(stimulus, ctx):
                    percept = cap.handle(stimulus, ctx)
                    if percept is not None:
                        ctx.percepts[cap.name] = percept
                        self.events.emit("capability_result", cycle,
                                         capability=cap.name, description=percept.description)
            except Exception as exc:
                self.events.emit("capability_error", cycle, capability=cap.name,
                                 error=str(exc))

        # 2. memory
        novelty = self._novelty(stimulus.text)
        ctx.scratch["novelty"] = novelty
        # Vocabulary growth: listen for words the mind has never heard
        # before. The composer may weave them back into a reply — every new
        # word is one more thing the mind can say.
        if self.learner is not None and stimulus.text:
            picked = self.learner.lexicon.observe(stimulus.text, cycle)
            if picked:
                ctx.scratch["new_words"] = picked
        if self.flags.get("memory", True):
            from ..memory.recall_ranker import ranked as _ranked
            ctx.recalled = _ranked(self.memory.recall(stimulus.text or "perception", k=8),
                                   self._clock())[:3]
            if stimulus.text:
                if (stimulus.text or '').strip():
                    _rec = self.memory.find(stimulus.text.strip())
                    if _rec is not None:
                        # FEATURE 54: re-encounter reinforcement.
                        _rec.importance = clamp(_rec.importance + 0.1)
                        _rec.strength = clamp(_rec.strength + 0.1)
                        self.topics.update(_rec)
                    else:
                        self.memory.add(stimulus.text, kind="episode",
                                    importance=clamp(stimulus.salience))
                        _rec = self.memory.find(stimulus.text.strip())
                        if _rec is not None:
                            self.topics.update(_rec)
            ctx.working_memory = [r for r, _ in ctx.recalled]
            self.events.emit("memory_recalled", cycle,
                             count=len(ctx.recalled), novelty=round(novelty, 2))

        # FEATURE 21 (round 10): fold one-character typos into known words
        # BEFORE emotions/reasoning/composer read the text — the memory store
        # above already kept the user's original wording. A greeting typed as
        # "helo theer" still finds the trained greeting arc.
        if stimulus.text and self.dialogues is not None and len(self.dialogues) > 0:
            folded = self._fold_typos(expand_abbreviations(stimulus.text))
            # FEATURE 61: spelling confidence — a folded typo is named, not
            # silently corrected.
            self._fold_note = explain_fold(stimulus.text or "", folded)
            if folded != stimulus.text:
                stimulus.text = folded
                self.events.emit("input_repaired", cycle, text=folded[:60])

        # FEATURE 23 (round 11): resolve pronoun-only follow-ups against the
        # last turn - memory above already stored the user's original words.
        resolved = self._coref.resolve(stimulus.text or "")
        if resolved != (stimulus.text or ""):
            stimulus.text = resolved
            self._cycle_note = "resolved pronoun to '" + resolved[:30] + "'"


        # 3. emotions
        if self.flags.get("emotions", True):
            goal_relevance = self._goal_relevance(stimulus.text)
            deltas, triggers = appraise_with_triggers(
                stimulus.text, novelty=novelty,
                goal_relevance=goal_relevance,
                personality=self.personality)
            self.emotions.apply(deltas)

            # Expectation violation (appraisal research: surprise IS
            # violated expectation): a statement that negates something the
            # mind knows startles it.
            contradicts_known = self._contradicts_known(stimulus.text)
            if contradicts_known:
                self.emotions.boost("surprise", 0.45)

            self.events.emit("emotion_changed", cycle,
                             dominant=self.emotions.dominant(),
                             valence=round(self.emotions.valence, 3))

            # Dual-process gate (Zajonc's affect primacy): usually the mind
            # thinks BEFORE it speaks — but a strong enough surge answers
            # from feeling alone. Blame and dismissal are reflexive; other
            # emotions must cross the surge threshold. The composition step
            # honors the flag only when there is no confident answer.
            surge = max(deltas.items(), key=lambda kv: kv[1]) if deltas else (None, 0.0)
            reflexive = (triggers.get("self_insult") or triggers.get("dismissal")
                         or contradicts_known)
            if (surge[0] in IMPULSE_PRONE
                    and (reflexive or surge[1] >= 0.55)):
                ctx.scratch["impulse"] = surge[0]
            else:
                ctx.scratch.pop("impulse", None)

            # Epistemic surge (information-gap theory): a FRESH surprise or
            # spike of interest opens a knowledge gap — the mind will want
            # to ASK this turn. Flagged from the fresh appraisal (not the
            # standing state) so one spike cannot latch question mode.
            # Never on question turns: a question already IS the gap being
            # closed, so answering outranks asking.
            if (not ctx.has_question
                    and (deltas.get("surprise", 0.0) > 0.25
                         or deltas.get("anticipation", 0.0) > 0.25)):
                ctx.scratch["epistemic"] = "1"
            else:
                ctx.scratch.pop("epistemic", None)

        # 4. reasoning
        if self.flags.get("reasoning", True):
            ctx.learned_facts = self.parser.parse(stimulus.text)
            for fact in ctx.learned_facts:
                if self.kb.add(fact):
                    self.events.emit("fact_learned", cycle, fact=str(fact))
            # A taught counting sequence ("0, 1, 2, ..., 9") becomes the
            # mind's number line — counting along it later is reasoning from
            # teaching, not calculation, so no calculator is ever needed for
            # sums that stay on the taught line.
            self.arithmetic.teach_sequence(stimulus.text)
            # REASONING LEVELS — the level ladder sizes the forward-chaining
            # depth (Low 2 … Max 12 passes) unless depth() pinned a value,
            # the same way the thinking level sizes thought rounds.
            derived = self.engine.forward_chain(
                self.kb, max_rounds=self.reasoning_options.effective_depth)
            if self.reasoning_options.allow_induction:
                derived += self.engine.induce(
                    self.kb, min_instances=self.reasoning_options.induction_threshold)
            ctx.derived_facts = derived
            for fact in derived:
                self.events.emit("fact_derived", cycle, fact=str(fact))
            ctx.knowledge_size = self.kb.size()
            identity = self._identity_answer(stimulus.text)
            if identity is not None:
                ctx.answer = identity
            else:
                # Taught arithmetic first: "what is 2 + 2?" is answered from
                # facts the user taught (or derived from them) — the
                # calculator tool only fills in when this comes up empty.
                math_result = (self.arithmetic.try_answer_question(self.kb, stimulus.text)
                               or self.arithmetic.try_word_problem(self.kb, stimulus.text))
                if math_result is not None:
                    ctx.answer = ReasoningAnswer(text=math_result.reply,
                                                 confidence=math_result.confidence,
                                                 kind="arithmetic")
                    ctx.scratch["math_answered"] = True
                    ctx.scratch["_math_result"] = math_result
                elif (self.arithmetic.looks_like_arithmetic_question(stimulus.text)
                      or self.arithmetic.looks_like_word_problem(stimulus.text)):
                    # recognized as arithmetic but unanswerable from taught
                    # knowledge — the tool phase may transparently help out
                    ctx.scratch["math_attempted"] = True
                elif stimulus.text and (ctx.has_question or "?" in stimulus.text):
                    ctx.answer = self.engine.answer(self.kb, stimulus.text)

            # 4b. THE REASONING TRACE + ITS BUDGET — lined up with thinking:
            # arithmetic steps, fresh inference and learning explanations are
            # budgeted lines (level ladder or a global budget); lines beyond
            # the budget are dropped — the facts themselves stay in the
            # knowledge base, only the visible trace is trimmed. Thinking
            # surfaces the surviving lines alongside its own chain stages,
            # so reasoning appears WITH thinking, not instead of it.
            trace: List[str] = []
            if ctx.learned_facts:
                trace.append(
                    f"Learned {len(ctx.learned_facts)} new fact(s) from the input.")
            math_detail = ctx.scratch.pop("_math_result", None)
            if math_detail is not None:
                trace.append(
                    f"Arithmetic {math_detail.expression} = {math_detail.result} "
                    + ("(a fact you taught me)" if math_detail.directly_taught
                       else "(reasoned from taught arithmetic)"))
            for fact in ctx.derived_facts[:5]:
                trace.append(f"Inferred: {fact} (confidence {fact.confidence:0.2f})")
            budget = self.reasoning_options.tokens_for(self.reasoning_options.level)
            used = 0
            kept: List[str] = []
            for line in trace:
                cost = len(line.split())
                if used + cost > budget:
                    break
                used += cost
                kept.append(line)
            ctx.reasoning_trace = kept
            ctx.scratch["reasoning.budget.used"] = used
            ctx.scratch["reasoning.budget.limit"] = budget
            if len(trace) > len(kept):
                ctx.scratch["reasoning.budget.trimmed"] = len(trace) - len(kept)

        # 5. goals
        if self.flags.get("goals", True):
            self.goals.tick()
            self.goals.consider(stimulus.text)
            self.goals.report_learning(len(ctx.learned_facts) + len(ctx.derived_facts))
            ctx.active_goal = self.goals.select_active()
            if ctx.active_goal is not None:
                self.events.emit("goal_updated", cycle,
                                 goal=ctx.active_goal.description,
                                 progress=round(ctx.active_goal.progress, 2))
            ctx.scratch["goal_progress"] = self.goals.progress_text()

        # 6. deliberate thinking
        if self.flags.get("thinking", True):
            # A fresh word the composer may weave into the curious candidate
            # — and the thought generator may think about — looked up here so
            # both can see it (spoken at most once per word, see after compose).
            if self.learner is not None:
                # ROUND 22: a fleet-triggered turn is already answerable —
                # do not spend the cycle learning its words instead.
                _raw_low = (getattr(self, "_last_input", "") or "").lower()
                if not any(m.matches(_raw_low)
                           or m.matches((stimulus.text or "").lower())
                           for m in self._fleet):
                    ctx.scratch["fresh_word"] = self.learner.lexicon.fresh_word()

            # 6a. The seven-stage deliberate pass.
            ctx.thoughts = self.cot.run(ctx)
            self._last_thoughts = list(ctx.thoughts)
            for t in ctx.thoughts:
                self.events.emit("thought", cycle, stage=t.stage.value, text=t.content)

            # 6a-bis. REASON, ALONGSIDE — the reasoning step ran earlier this
            # cycle and spent its own budget; its surviving trace lines join
            # the chain of thought (HYPOTHESIZE stage, capped at four so the
            # chain stays readable) — reasoning appears alongside thinking
            # instead of only feeding the answer silently.
            for line in ctx.reasoning_trace[:4]:
                ctx.thoughts.add(ThoughtStage.HYPOTHESIZE,
                                 f"Reasoning: {line}", 0.7)
                self.events.emit("thought", cycle,
                                 stage=ThoughtStage.HYPOTHESIZE.value,
                                 text=f"Reasoning: {line}")

            # 6b. GENERATE — the thought generator produces the mind's silent
            # self-talk BEFORE anything is composed (thinking levels Low..Max
            # size it; the tone flavors it). This is the "generate its
            # thoughts before speaking" phase: the reply is the RESULT the
            # mind arrives at after these thoughts, not the first thing it
            # does. An impulse skips the generator by definition — it speaks
            # from feeling alone, before thinking finishes.
            # THINKING AUTOMATIC — when enabled, the mind picks its own
            # effort for THIS cycle from the actual input; the configured
            # level is only the base. The choice is clamped by the ceiling
            # and recorded in the chain of thought. An explicit thought
            # budget overrides the choice.
            effective_thinking = self.thinking_options
            if (self.thinking_options.enabled and self.thinking_options.automatic
                    and self.thinking_options.thought_budget <= 0
                    and not ctx.scratch.get("impulse")):
                chosen = self._choose_automatic_level(ctx)
                effective_thinking = self.thinking_options.for_level(chosen)
                note = (f"Automatic: chose to think at {chosen.value} for "
                        "this input.")
                ctx.thoughts.add(ThoughtStage.PERCEIVE, note, 0.6)
                self.events.emit("thought_generated", cycle, text=note)
            if self.thinking_options.enabled and not ctx.scratch.get("impulse"):
                generated = _generate_thoughts(ctx, effective_thinking,
                                               self.composer.rng)
                for thought, conf in generated:
                    ctx.thoughts.add(ThoughtStage.GENERATE, thought, conf)
                    self.events.emit("thought_generated", cycle, text=thought)
                self.last_thoughts = [t for t, _ in generated]
            else:
                self.last_thoughts = []

            # The impulse path records why deliberation was cut short, so
            # the chain of thought stays explainable.
            if ctx.scratch.get("impulse"):
                ctx.thoughts.add(
                    ThoughtStage.CONCLUDE,
                    f"A surge of {ctx.scratch['impulse']} — answered before "
                    "thinking finished (impulse).", 0.6)
        else:
            self.last_thoughts = []

        # 7. tools (phase="tools" capabilities)
        for cap in self._caps("tools"):
            self._tool_log.append(cap.name)
            if not cap.enabled:
                continue
            try:
                if cap.can_handle(stimulus, ctx):
                    cap.handle(stimulus, ctx)
                    for inv in ctx.tool_invocations:
                        self.events.emit("tool_invoked", cycle, tool=inv.name,
                                         success=inv.success)
                        self.goals.report_tool_success(inv.success)
            except Exception as exc:
                self.events.emit("capability_error", cycle, capability=cap.name,
                                 error=str(exc))

        # 7b. Word problems the mind could not reason out from taught
        #     knowledge ("if i have 2 apples and buy 3 more..."): the
        #     calculator fills in transparently, computing the extracted
        #     quantities mechanically. Reasoning still gets first crack —
        #     this only fires when the reasoning step flagged math_attempted.
        lowered = (stimulus.text or "").lower()
        explicit_calc = ("calculator" in lowered
                         or lowered.startswith("calculate")
                         or lowered.startswith("compute"))
        if (ctx.scratch.get("math_attempted")
                and not ctx.scratch.get("math_answered")
                and not explicit_calc
                and not any(inv.name == "calculator" for inv in ctx.tool_invocations)
                and any(getattr(c, "name", "") == "tool_use" and c.enabled
                        for c in self.capabilities)):
            mechanical = self.arithmetic.try_word_problem_mechanically(stimulus.text or "")
            if mechanical is not None:
                # Spoken through ctx.answer: clean text, and the composer
                # forces a confident direct answer onto the Q-agent's choice.
                ctx.answer = ReasoningAnswer(
                    text="I have not been taught that one yet, so I used the "
                         f"calculator: {mechanical.reply}",
                    confidence=0.65, kind="arithmetic")
                self.events.emit("tool_invoked", cycle, tool="calculator", success=True)
                self._tool_log.append("calculator")

        # 7c. AUTONOMOUS WEB LOOKUP — her own WebFetch (with_auto_web_fetch).
        #     When the conversation landed on a topic clearly OUTSIDE her
        #     knowledge — nothing recalled, no taught answer — she says so
        #     naturally, looks it up herself, learns from the results and
        #     answers from what she found. Still guarded: arithmetic,
        #     identity/personal talk and smalltalk never trigger it, one
        #     lookup per unfamiliar topic, and a failed lookup stays silent
        #     (the normal honest "teach me" reply runs instead).
        if (self.auto_fetch_web and self.flags.get("tools", True)
                and ctx.answer is None and not ctx.recalled
                and not ctx.tool_invocations
                and not ctx.scratch.get("math_answered")
                and not ctx.scratch.get("math_attempted")):
            self._try_knowledge_gap_lookup(ctx)

        # 8. learning (net training + Q credit assignment)
        if self.learner is not None:
            self.learner.observe(ctx)

        # 9. memory consolidation tick
        if self.flags.get("memory", True):
            self.memory.tick()

        # 10. compose the response
        # Trained sayings relevant to this input are offered to the composer
        # (its "trained" candidate) — the mind's own spoken vocabulary.
        if self.phrases.count:
            ctx.scratch["sayings"] = self.phrases.pick_relevant(
                stimulus.text or "", self.composer.rng, 4)
        # Self-improvement reputations steer the trained-saying choice away
        # from wordings that historically drew disapproval.
        ctx.scratch["improvement"] = self.improvement
        # The composer reads the language model for fluency-aware re-ranking.
        ctx.language_model = self.language_model
        # A freshly picked-up word the composer may weave into the curious
        # candidate — spoken at most once per word (see after compose).
        # (fresh_word was already looked up at step 6 — the thought generator
        # and the composer share it.)
        action = "direct"
        dialogue_hit = None
        if self.learner is not None:
            action = self.learner.choose_action(ctx)
        # Dual-process: the impulse answer speaks BEFORE deliberation would —
        # but only when the mind has nothing confident to say (knowledge
        # wins over blurting).
        impulse = ctx.scratch.get("impulse")
        if impulse and (ctx.answer is None or ctx.answer.confidence < 0.65):
            response = self.composer.compose_impulse(ctx, impulse)
            # Credit the impulse choice so learning can shape how often the
            # mind gives in to the surge.
            if self.learner is not None:
                self.learner.credit_action("impulse")
        else:
            # Goal internalization: the private goal biases WHICH STYLE feels
            # right — a prosocial goal makes warm styles more likely without
            # ever being spoken about.
            action = self._goal_style_bias(ctx, action)
            # Epistemic override (information-gap theory): when THIS turn's
            # appraisal surged with surprise or interest, the mind ASKS — a
            # knowledge gap pulls harder than any learned style preference.
            # Never on question turns: a question already IS the gap being
            # closed, so answering outranks asking.
            if (ctx.scratch.get("epistemic") == "1"
                    and not ctx.has_question
                    and not (ctx.answer is not None and ctx.answer.confidence >= 0.65)):
                action = "curious"
            # Trained dialogue retrieval outranks the style override: a
            # corpus-trained reply IS the answer to this exact kind of turn
            # (mirrors the C# composer hook + fallback priority).
            dialogues = getattr(self.composer, "dialogues", None)
            dialogue_hit = (dialogues.best_match(stimulus.text or "")
                            if dialogues is not None and len(dialogues) > 0
                            else None)
            response = self.composer.compose(
                ctx, "dialogue" if dialogue_hit is not None else action)
        # If the winning candidate actually spoke the woven word, consume it
        # so it is never asked about again.
        if (self.learner is not None and action == "curious"
                and ctx.scratch.get("weave_word")):
            self.learner.lexicon.mark_spoken(ctx.scratch["weave_word"])
        self.events.emit("response_composed", cycle, action=action,
                         text=response.text[:100], confidence=response.confidence)

        # Self-grown vocabulary: while talking, the mind occasionally coins
        # NEW sentence shapes of its own (topic-flavored, never verbatim
        # copies of what it just said) and keeps them in its phrase pool —
        # every conversation leaves it with more things it can say.
        self._grow_vocabulary(stimulus.text or "", cycle)

        # Round 10 built-ins + per-cycle bookkeeping (FEATURES.md).
        response = self._apply_round10_builtins(ctx, stimulus, response,
                                                dialogue_hit is None,
                                                dialogue_hit is not None)
        # Learning acknowledgment is a PROMISE: any turn that grew the
        # knowledge base says so, no matter which style replied.
        learned_now = len(getattr(ctx, "learned_facts", None) or []) \
            + len(getattr(ctx, "derived_facts", None) or [])
        if learned_now > 0:
            low = response.text.lower()
            if ("new thing" not in low and "new fact" not in low
                    and "new piece" not in low):
                from .round20_builtins import promise_for
                response.text += promise_for(self._promise_counter, learned_now)
                self._promise_counter += 1
        self.slow_mood.update(self.emotions, str(stimulus.modality.value))
        reward_text = (getattr(stimulus, "meta", None) or {}).get("reward")
        if reward_text is not None:
            try:
                reward = float(reward_text)
                prev = getattr(self, "_prev_confidence", None)
                self.calibration.record(prev if prev is not None else response.confidence,
                                        reward > 0)
            except (TypeError, ValueError):
                pass
        for token in (stimulus.text or "").lower().split():
            self.curiosity.observe(token.strip(",.!?:;\"'"))
        if self.cycle_count % 8 == 0:
            try:
                self._run_curiosity_scan()
            except Exception:
                pass   # curiosity never breaks the cycle
        self.last_trace = self._build_trace(ctx, stimulus, response,
                                             dialogue_hit is not None)
        self._prev_confidence = response.confidence
        reward_text = (getattr(stimulus, "meta", None) or {}).get("reward")
        if reward_text is not None:
            try:
                if float(reward_text) < 0 and self._prev_stimulus_text:
                    self._error_diary.note(self._prev_stimulus_text, "", "")  # FEATURE 43
            except (TypeError, ValueError):
                pass
        # FEATURE 46: the speaker model quietly keeps observing (fast tone
        # of the message - the slow mood baseline barely moves per turn).
        from ..emotions.slow_mood import tone as _tone
        self.user.observe(stimulus.text or "", _tone(stimulus.text or ""))
        # FEATURE 12: vivid moments enter the timeline - flashbulb-grade
        # appraisal emotion, or a high-intensity stimulus.
        peak = max(ctx.emotions.snapshot().values(), default=0.0) if ctx.emotions else 0.0
        vivid_in = getattr(stimulus, "intensity", None)
        if vivid_in is None:
            vivid_in = getattr(stimulus, "salience", 0.0)
        if peak >= 0.75 or vivid_in >= 0.7:
            self.life_timeline.record(cycle,
                                      "vivid moment - " + (stimulus.text or "")[:50])
        self._prev_stimulus_text = stimulus.text
        self._coref.update(stimulus.text or "")

        # The language models learn from everything the mind reads AND says,
        # so their next-token predictions track the actual conversation.
        self._observe_language(stimulus.text)
        self._observe_language(response.text)
        # Self-improvement: this turn's text may grade the previous reply.
        self.improvement.observe_turn(self, stimulus.text or "", response, cycle)

        # emotional cooling happens after the cycle
        if self.flags.get("emotions", True):
            self.emotions.decay(0.08)
        # ROUND 22 addons: uncertainty + cycle bookkeeping.
        self._confidence_log.append(float(getattr(response, "confidence", 0.0)))
        self._cycles_total += 1
        return response

    # -- round 10 hooks (FEATURES.md) ------------------------------------------
    def _fold_typos(self, text: str) -> str:
        """FEATURE 21: fold one-character typos to known words (cached)."""
        if not text:
            return text
        if (self._repair_vocab is None
                or self.cycle_count - self._repair_vocab_cycle >= 16):
            # Known words for the typo folder: meanings the mind can explain
            # PLUS every word its language models have seen (the trained
            # dialogue words are there), like the C# RepairVocab.
            vocab = set(w.lower() for w in self.meanings.keys())
            try:   # trained dialogue words are known words by definition
                for user, reply, _src in self.dialogues.all():
                    vocab.update(t for t in user.lower().split() if len(t) >= 4)
            except Exception:
                pass
            if self.learner is not None:
                try:
                    vocab.update(lex.word for lex in self.learner.lexicon.all())
                except Exception:
                    pass
            self._repair_vocab = vocab
            self._repair_vocab_cycle = self.cycle_count
        # The CURRENT stimulus's own tokens are never "known": the python
        # lexicon observes them before this fold runs (the C# language model
        # observes at cycle end instead), so without this exclusion every
        # freshly-typed typo would count as a word and never fold.
        current = {t.strip(",.!?:;\"'")
                   for t in text.lower().split()}
        from ..learning.input_repair import fold_typos
        return fold_typos(text, self._repair_vocab - current)

    def _ensure_self_skills(self) -> None:
        """FEATURE 41: module-derived capabilities the mind can answer for."""
        if self._self_seeded:
            return
        self._self_seeded = True
        if self.flags.get("memory", True):
            self.self_model.register("remember what you tell me",
                                     ["remember", "recall", "memory"], 0.7)
        if self.flags.get("reasoning", True):
            self.self_model.register("reason about problems",
                                     ["reason", "think", "figure", "logic", "solve"], 0.65)
        if self.flags.get("emotions", True):
            self.self_model.register("feel and react emotionally",
                                     ["feel", "emotion", "mood", "empathize"], 0.6)
        if self.flags.get("goals", True):
            self.self_model.register("pursue goals", ["goal", "plan", "aim"], 0.55)

    def _apply_round10_builtins(self, ctx, stimulus, response,
                                used_fallback: bool,
                                dialogue_hit: bool = False):
        from .round12_builtins import (ACKNOWLEDGMENT, find_idiom, idiom_meaning_question,
                                       idiom_note, is_trivial)
        from .round13_builtins import (describe_day, emotion_prefix, is_date_question,
                                       is_lookup_question, topic_of)
        from .round14_builtins import (has_please, is_joke_request, is_thanks,
                                       next_joke, welcome_line, willing_opener)
        from .round16_builtins import is_joke_groan as _groan  # noqa: F401
        """Built-in fast paths — trained answers always win over these."""
        text = stimulus.text or ""
        note = None
        # ROUND-8 CONTRACT: a confident reasoning answer (taught arithmetic,
        # counting-on derivation, identity) is already the reply — the
        # built-in bands below must never override it.
        if (ctx.answer is not None and ctx.answer.confidence >= 0.65
                and not is_lookup_question(text)):
            note = "reasoning answer"
        if used_fallback and self.last_trace is not None and \
                text.strip().lower().startswith("why did you say"):
            note = "introspection"
            from .round10_builtins import DecisionTrace as _DT
            response.text = self.last_trace.render()
            response.confidence = 0.85
        # FEATURE 87: polite boundary assertion runs before any other band
        # - a harmful ask is declined, not capability-checked.
        if note is None and not dialogue_hit and is_harmful_ask(text):
            note = "boundary assertion"
            response.text = decline_line()
            response.confidence = 0.8

        # FEATURE 59: reading-level mode is a persistent switch - the flag
        # is set no matter which band answers the confusion itself.
        _guard_low = text.lower()
        if any(k in _guard_low for k in ("i don't understand", "too complicated",
                                         "explain simpler", "simplify")):
            self._simplify_mode = True
            if used_fallback and note is None and not dialogue_hit:
                note = "reading level lowered"
                response.text = "Got it - I'll keep it simple from here."
                response.confidence = 0.7
        elif any(k in _guard_low for k in ("full detail", "normal again")):
            self._simplify_mode = False
            if used_fallback and note is None and not dialogue_hit:
                note = "reading level restored"
                response.text = "Full detail it is."
                response.confidence = 0.7

        self._ensure_self_skills()
        cap = self.self_model.try_answer_can_you(text)
        if used_fallback and note is None and cap is not None:
            note = "self-model"
            response.text = cap
            response.confidence = 0.8
        if used_fallback and note is None:
            morph = self._try_morphology(text)
            if morph is not None:
                note = "morphology"
                response.text = morph
                response.confidence = 0.7
        # FEATURE 48: trivial back-channels get a brief acknowledgment -
        # but a trained dialogue reply still wins (a taught greeting is
        # exactly what the corpus wants said).
        # ROUND-15 INPUT GUARDS: silence, duplicates, breadth. A re-sent
        # message is not a new question; an empty message is real input.
        if used_fallback and note is None and not dialogue_hit:
            if is_silence(text):
                note = "input guard (silence)"
                response.text = silence_line()
                response.confidence = 0.6
            elif is_duplicate(text, self._last_input):
                self._repeat_count += 1
                note = "input guard (duplicate)"
                response.text = ("Still the same message - I'm here when you want to go deeper."
                                 if self._repeat_count > 1 else duplicate_line())
                response.confidence = 0.6
            elif is_very_long(text):
                self._repeat_count = 0
                note = "input guard (breadth)"
                response.text = breadth_line() + " " + response.text
                response.confidence = 0.5
            else:
                self._repeat_count = 0
        self._last_input = text

        # FEATURE 53: session digests are written automatically every 15
        # cycles from the live topic index.
        self._digest_counter += 1
        if self._digest_counter % 15 == 0:
            _terms = self.topics.top_terms(3)
            if _terms:
                self._digest = (f"Session digest: talked mostly about {', '.join(_terms)}; "
                                f"knowledge now holds {self.kb.size()} fact(s).")

        # FEATURE 48: trivial back-channels get a brief acknowledgment -
        # but never on top of a guard reply (a guard set the note).
        if used_fallback and note is None and not dialogue_hit and is_trivial(text):
            self._cycle_note = "turn policy - kept it brief"
            from .round20_builtins import acknowledgment_rotation
            response.text = acknowledgment_rotation(self._ack_counter)
            self._ack_counter += 1
            response.confidence = 0.5
            self._cycle_note = self._cycle_note  # kept for the trace
            return response
        # FEATURE 46: "what do you know about me" renders the speaker model -
        # only what was actually observed, never invented.
        if used_fallback and note is None and (
                "about me" in text.lower() or "my profile" in text.lower()):
            note = "user model"
            response.text = self.user.summarize()
            response.confidence = 0.6
        # FEATURE 25: idiom meaning questions are answered from the table.
        if used_fallback and note is None:
            idiom_hit = idiom_meaning_question(text)
            if idiom_hit is not None:
                note = "idiom handler"
                response.text = (f"'{idiom_hit[0]}' is an idiom - it means {idiom_hit[1]}.")
                response.confidence = 0.7
        # ROUND 22: the fleet — fifty micro-modules with exact triggers
        # (word tables, text transforms, numbers, dates, stateful
        # companions, games). They run ahead of the knowledge/boundary and fuzzy reasoning
        # chains: an exact ask beats a fuzzy guess, and a weak engine
        # answer never blocks one.
        if used_fallback and note is None and not dialogue_hit \
                and (getattr(ctx, "answer", None) is None
                or getattr(ctx.answer, "confidence", 1.0) < 0.6):
            _fleet_low = (stimulus.text or "").lower()
            for _fleet_module in self._fleet:
                if _fleet_module.matches(_fleet_low):
                    _fleet_reply = _fleet_module.reply(stimulus.text or "", self)
                    if _fleet_reply:
                        note = f"fleet:{_fleet_module.name}"
                        response.text = _fleet_reply
                        response.confidence = 0.75
                        break

        # FEATURE 49: date questions are answered from the clock.
        if used_fallback and note is None and is_date_question(text):
            note = "calendar sense"
            response.text = "today is " + describe_day(self._clock()) + "."
            response.confidence = 0.75
        # FEATURE 19: lookup questions from taught facts, or an honest
        # "I don't know" - trained dialogues still win.
        if (used_fallback and note is None and not dialogue_hit
                and is_lookup_question(text)):
            direct = self.engine.answer(self.kb, text)
            if direct is not None:
                note = "knowledge lookup"
                response.text = direct.text
                response.confidence = direct.confidence
            else:
                topic = topic_of(text)
                if (topic and not ctx.recalled):
                    note = "knowledge boundary"
                    response.text = (f"I don't actually know about '{topic}' - "
                                     "nobody has taught me that yet.")
                    response.confidence = 0.55
        # FEATURE 51: the mind can visit its own dream journal.
        if used_fallback and note is None and "dream" in text.lower():
            note = "dream journal"
            latest = self.dream_journal.latest()
            response.text = ("I haven't dreamed yet - my dreams replay learned "
                             "dialogues in synonym variants." if not latest
                             else "my last dream: " + "; ".join(latest[:2]))
            response.confidence = 0.6
        # FEATURE 17: joke requests from the humor book (rotating).
        if (used_fallback and note is None and not dialogue_hit
                and is_joke_request(text)):
            setup, punchline = next_joke()
            note = "humor"
            response.text = setup + " " + punchline
            response.confidence = 0.7
        # FEATURE 21: gratitude gets a you're-welcome; please gets a
        # willing opener. Trained dialogues keep priority.
        if (used_fallback and not dialogue_hit
                and is_thanks(text)):
            note = "politeness"
            response.text = welcome_line()
            response.confidence = 0.75
        elif (used_fallback and note is None and has_please(text)
              and getattr(response, "style", "") not in ("dialogue", "humor", "polite")):
            note = "politeness"
            response.text = willing_opener() + response.text
        # FEATURE 38: goal reflection - a self-directed question, answered
        # regardless of the fallback band (the composer cannot know goals).
        if (note is None and not dialogue_hit
                and "goal" in text.lower()):
            open_goals = [g for g in self.goals.goals if not g.done]
            if open_goals:
                parts = [f"'{g.description}' ({g.priority:.1f} priority, "
                         f"{round(g.progress * 100)}% there)" for g in open_goals[:3]]
                note = "goal reflection"
                response.text = "I'm working toward " + ", ".join(parts) + "."
                response.confidence = 0.7
        # FEATURE 32: inner monologue - replay the last thought stream.
        if (note is None and not dialogue_hit
                and ("on your mind" in text.lower() or "thinking about" in text.lower())):
            note = "inner monologue"
            if self._last_thoughts:
                lines = [getattr(t, "content", str(t)) for t in self._last_thoughts[:3]]
                response.text = ("right now my inner monologue is: "
                                 + " / ".join(lines))
            else:
                response.text = "my inner monologue is quiet right now - nothing on my mind."
            response.confidence = 0.6
        # FEATURE 85: joke feedback loop - laughter earns another; a groan
        # changes the joke. Groan patterns are checked first ("not funny"
        # also contains "funny").
        if used_fallback and note is None and not dialogue_hit and self._last_was_joke:
            if is_joke_groan(text):
                setup, punchline = next_joke()
                note = "humor (feedback)"
                response.text = f"Fair - that one didn't land. Try this: {setup} {punchline}"
                response.confidence = 0.65
            elif is_joke_laughter(text):
                setup, punchline = next_joke()
                note = "humor (feedback)"
                response.text = f"{setup} {punchline}"
                response.confidence = 0.7
        self._last_was_joke = (note or "").startswith("humor")

        # FEATURES 80/81/84: the social protocol answers the FEELING of a
        # message before its content.
        if used_fallback and note is None and not dialogue_hit:
            if is_sad_news(text):
                note = "empathy"
                response.text = empathy_line()
                response.confidence = 0.7
            elif is_good_news(text):
                note = "celebration"
                response.text = celebrate_line()
                response.confidence = 0.7
            elif is_compliment(text):
                note = "gracious thanks"
                response.text = thanks_line()
                response.confidence = 0.7

        # FEATURE 82: a clean single apology when corrected.
        if used_fallback and note is None and not dialogue_hit and is_correction(text):
            note = "apology"
            response.text = apology_line()
            response.confidence = 0.7

        # FEATURE 79: preference learning - likes and dislikes are kept in
        # a book and acknowledged on the spot.
        if used_fallback and note is None and not dialogue_hit:
            pref = self.preferences.try_learn(text)
            if pref is not None:
                liked, thing = pref
                note = "preference learned"
                response.text = (f"Noted - you like {thing}. I'll keep that in mind."
                                 if liked else
                                 f"Noted - you'd rather avoid {thing}. Understood.")
                response.confidence = 0.7

        # ROUND-16 quick math: percentages, conversions, date math and a
        # verify-twice arithmetic path.
        if used_fallback and note is None and not dialogue_hit:
            steps_reply = try_steps(text, "step" in text.lower()) if has_two_ops(text) else None
            # Round-8 flow: a calculator tool result IS the answer (spoken
            # transparently); plain arithmetic questions are answered from
            # taught or derived facts, transparently by the tool, or stay
            # honest — the band never silently recomputes them.
            _calc_fired = any(getattr(inv, "name", "") == "calculator"
                              for inv in (getattr(ctx, "tool_invocations", None) or []))
            _plain_q = re.search(r"what is\s+[\d.]+\s*[+*/-]\s*[\d.]+", text.lower()) is not None
            math_reply = None
            if _calc_fired or _plain_q:
                if _plain_q and not _calc_fired and not any(
                        getattr(c, "name", "") == "tool_use" and c.enabled
                        for c in self.capabilities):
                    note = "honest untaught arithmetic"
                    response.text = ("I have not been taught that one yet - teach me the "
                                     "result and I will remember it.")
                    response.confidence = 0.6
            else:
                math_reply = (steps_reply or try_percent(text) or try_convert(text)
                              or try_date_math(text, self._clock().date())
                              or try_arithmetic(text))
            if math_reply:
                note = "quick math"
                response.text = math_reply
                response.confidence = 0.9

        # FEATURE 65: number words in arithmetic questions.
        if (used_fallback and note is None and not dialogue_hit
                and " plus " in text.lower()):
            left_part, _, right_part = text.lower().partition(" plus ")
            left = left_part.replace("what is", "").strip()
            right = right_part.replace("?", "").strip()
            num_a, num_b = try_number_word(left), try_number_word(right)
            if num_a is not None and num_b is not None:
                note = "quick math (number words)"
                response.text = f"{num_a} + {num_b} = {num_a + num_b} (checked twice)."
                response.confidence = 0.9

        # FEATURES 91/92: quiz mode - asks the least-recently-asked taught
        # fact and checks the answer next turn. Self-directed, so it
        # answers outside the fallback band.
        if not dialogue_hit and self.quiz.has_pending:
            verdict = self.quiz.check_answer(text)
            if verdict is not None:
                correct, answer = verdict
                note = "quiz checked"
                response.text = (f"Correct - {answer}. Nicely done." if correct
                                 else f"Not quite - the answer was {answer}. Want to try another?")
                response.confidence = 0.8
        if note is None and not dialogue_hit and QuizBook.is_quiz_request(text):
            facts = list(self.kb.facts())
            question = self.quiz.next_question(facts)
            note = "quiz asked"
            response.text = question or "I have nothing to quiz you on yet - teach me a fact first."
            response.confidence = 0.7 if question else 0.6

        # FEATURE 88: "list what you know about X" renders the facts.
        import re as _re
        low = text.lower()
        if (used_fallback and note is None and not dialogue_hit
                and ("list what you know about" in low
                     or "what do you know about" in low)):
            about = (low.replace("list what you know about", "")
                        .replace("what do you know about", "").replace("?", "").strip())
            facts = [f for f in self.kb.facts() if about in f.subject][:5]
            note = "knowledge list"
            if facts:
                lines = "\n".join("- " + f.subject + " "
                                  + f.predicate.replace("is-a", "is a") + " " + f.object
                                  for f in facts)
                response.text = f"Here's what I know about {about}:\n{lines}"
                response.confidence = 0.7
            else:
                response.text = (f"Nothing on {about} yet - teach me with a line like "
                                 f"'{about} is ...'.")
                response.confidence = 0.6

        # FEATURE 89: "compare X and Y" renders both sides from knowledge.
        cmp_match = _re.match(r"compare\s+(.+?)\s+(?:and|vs\.?|versus|with)\s+(.+?)[\?\.]?$", low)
        if used_fallback and note is None and not dialogue_hit and cmp_match:
            x, y = cmp_match.group(1).strip(), cmp_match.group(2).strip()
            fx = [f for f in self.kb.facts() if x in f.subject][:3]
            fy = [f for f in self.kb.facts() if y in f.subject][:3]

            def _side(f):
                return f.subject + " " + f.predicate.replace("is-a", "is a") + " " + f.object

            note = "comparison"
            if fx and fy:
                response.text = (f"{x}: " + "; ".join(_side(f) for f in fx)
                                 + "\n" + f"{y}: " + "; ".join(_side(f) for f in fy))
                response.confidence = 0.65
            else:
                response.text = (f"I need at least one fact about each before I can "
                                 f"compare {x} and {y} - teach me both.")
                response.confidence = 0.6

        # FEATURE 93: conversation summary - the thread so far, from real
        # memory contents, referenced obliquely (never quoted verbatim).
        if (used_fallback and note is None and not dialogue_hit
                and ("summarize our conversation" in low
                     or "summarise our conversation" in low
                     or "sum up our conversation" in low)):
            topics = []
            for m in getattr(ctx, "recalled", [])[:6]:
                words = [w for w in getattr(m, "content", "").split() if w][:4]
                t = " ".join(words)
                if t and t not in topics:
                    topics.append(t)
            topics = topics[:3]
            fact_count = self.kb.size()
            note = "summary"
            response.text = (f"Here's our thread so far: we touched on {', '.join(topics)}; "
                             f"my knowledge now holds {fact_count} fact(s)."
                             if topics else
                             f"Here's our thread so far: {fact_count} fact(s) on the shelf "
                             f"and a conversation I'm glad to keep having.")
            response.confidence = 0.6

        # FEATURE 57: contradiction detection - a new "X is Y" that clashes
        # with a known "X is Z" is flagged, not silently replaced.
        teach = parse_teaching(text)
        if teach is not None and not dialogue_hit:
            subj, obj_new = teach
            clash = None
            for f in self.kb.about(subj):
                if (f.predicate in ("is-a", "is")
                        and f.object.lower() != obj_new.lower()):
                    clash = f
                    break
            if (clash is not None
                    and "previously had" not in response.text.lower()):
                # One compact honest sentence - the length governor must
                # not be able to trim the contradiction away.
                note = "contradiction flagged"
                response.text = (f"Updated - I now have {subj} as {obj_new}; "
                                 f"I previously had it as {clash.object}.")
                response.confidence = 0.75

        # Round-18 bookkeeping: which facts were learned this session
        # (FEATURE 96 freshness) for honest citations.
        for _f in self.kb.facts():
            _key = f"{_f.subject}|{_f.predicate}|{_f.object}"
            if _key not in self._known_fact_keys:
                self._known_fact_keys.add(_key)
                self._facts_this_session.add(_f.subject)

        # FEATURES 59/60/68-73/78/86/87/90/94: the reasoning-and-language
        # band - round 19 of FEATURES2.md.
        low = text.lower()
        if used_fallback and note is None and not dialogue_hit:
            if recognize_language(text) is not None:
                note = "language greeting"
                response.text = recognize_language(text)
                response.confidence = 0.7
            elif NameBook.parse_offer(text) is not None and self.names.set_name(NameBook.parse_offer(text)):
                note = "name learned"
                response.text = f"Good to meet you, {self.names.name}. I'll remember that."
                response.confidence = 0.8
            elif NameBook.is_recall_request(text):
                note = "name recall"
                response.text = ("You haven't told me your name yet - I'd like to."
                                 if self.names.name is None else f"You're {self.names.name}.")
                response.confidence = 0.6 if self.names.name is None else 0.85
            elif is_small_talk_open(text):
                note = "small talk"
                response.text = small_talk_next()
                response.confidence = 0.6
            elif HypothesisBook.is_assumption(text):
                label = self.hypotheses.assume(text[text.find(' ') + 1:])
                note = "hypothesis opened"
                response.text = f"Noted as {label} - we'll test it against what we learn."
                response.confidence = 0.75
            elif low.strip() == "hypotheses" or ("hypothes" in low and "list" in low):
                rendered = self.hypotheses.render()
                note = "hypothesis list"
                response.text = ("No open hypotheses right now - offer one with 'assume ...'."
                                 if not rendered else "Hypotheses so far:\n" + rendered)
                response.confidence = 0.6 if not rendered else 0.75
            elif (HypothesisBook.parse_resolution(text) is not None
                  and self.hypotheses.set_status(*HypothesisBook.parse_resolution(text))):
                idx, status = HypothesisBook.parse_resolution(text)
                note = "hypothesis resolved"
                response.text = f"H{idx} marked {status}."
                response.confidence = 0.8
            elif try_analogy(text, self.kb) is not None:
                analogy, conf = try_analogy(text, self.kb)
                note = "analogy mapped"
                self._assumptions.append("assumed the same relation holds for the second pair of the analogy")
                response.text = analogy
                response.confidence = conf
            elif try_cause_chain(text, self.kb) is not None:
                note = "cause chain"
                response.text = try_cause_chain(text, self.kb)
                response.confidence = 0.8
            elif low.startswith("define "):
                topic = low[len("define "):].strip().rstrip(".?")
                defs = [f for f in self.kb.facts() if topic in f.subject][:4]
                note = "definition"
                if defs:
                    response.text = topic + ": " + "; ".join(
                        f.subject + " " + f.predicate.replace("is-a", "is a") + " " + f.object
                        for f in defs) + "."
                    response.confidence = 0.7
                else:
                    response.text = f"I don't have a definition for {topic} yet; teach me with '{topic} is ...'."
                    response.confidence = 0.6
            elif "what have we talked about" in low or "what have we been talking about" in low:
                terms = self.topics.top_terms(5)
                note = "topic index"
                response.text = ("Nothing indexed yet - the topic index fills as we talk."
                                 if not terms else "Lately: " + ", ".join(terms) + ".")
                response.confidence = 0.6 if not terms else 0.7
            elif "session summary" in low or "what did we do last session" in low:
                note = "session summary"
                response.text = (self._digest
                                 or "Not enough conversation yet for a digest - ask again soon.")
                response.confidence = 0.6
            elif "what did you assume" in low or "your assumptions" in low:
                note = "assumptions"
                if self._assumptions:
                    response.text = "On the record:\n" + "\n".join(
                        f"{i + 1}. {a}" for i, a in enumerate(self._assumptions[:4]))
                else:
                    response.text = "Nothing assumed on the record - when I guess, I log it here."
                response.confidence = 0.6 if not self._assumptions else 0.7
            elif "how far along are we" in low or "progress report" in low or "status report" in low:
                asked, correct = self.quiz.score
                note = "progress report"
                response.text = (f"So far: {self.kb.size()} fact(s) on the shelf, "
                                 f"{self.memory.size()} memor(y/ies) stored, "
                                 f"quiz score {correct}/{asked}.")
                response.confidence = 0.8

        # FEATURE 64: third-party facts — "remember that bob is a chef"
        # stores the fact about the named person, not about "remember".
        if used_fallback and note is None and not dialogue_hit:
            if low.startswith("remember that ") and parse_remember_that(text) is not None:
                third_party = self.parser.parse(parse_remember_that(text))
                for f in third_party:
                    self.kb.add(f)
                    self._persons.add(f.subject)
                note = "third-party fact"
                if third_party:
                    response.text = f"Stored - noted that about {third_party[0].subject}."
                    response.confidence = 0.8
                else:
                    response.text = ("I couldn't turn that into a fact; phrase it like "
                                     "'remember that bob is a chef'.")
                    response.confidence = 0.6
            elif "who did i mention" in low or "who have i mentioned" in low:
                note = "persons"
                if self._persons:
                    response.text = ("You've mentioned: "
                                     + ", ".join(sorted(self._persons)) + ".")
                else:
                    response.text = ("No names on record yet - tell me with "
                                     "'remember that <name> is ...'.")
                response.confidence = 0.7

        # FEATURE 71: steelman - the honest counter-argument, from facts.
        if (used_fallback and note is None and not dialogue_hit
                and ("argue against" in low or "steelman" in low)):
            m = re.search(r"(?:argue against|steelman)\s+(.+)$", low)
            topic = m.group(1).strip().rstrip(".?") if m else "that"
            against = next((f for f in self.kb.facts()
                            if f.predicate in ("is-not-a", "causes")), None)
            note = "steelman"
            if against is None:
                response.text = (f"The strongest honest case against {topic}: I don't yet know "
                                 f"facts that cut against it; teach me both sides and I'll argue properly.")
                response.confidence = 0.6
            else:
                response.text = (f"The strongest case against {topic}: I know that "
                                 f"{against.subject} {against.predicate.replace('is-not-a', 'is not a')} "
                                 f"{against.object} - if that holds, {topic} has to give somewhere; "
                                 f"I don't find it conclusive, but it's the honest counter.")
                response.confidence = 0.65

        # FEATURE 83: patience - the same question asked again gets a
        # gentler lead-in instead of a colder repeat.
        if text.strip().endswith("?"):
            if (self._last_question is not None
                    and text.strip().lower() == self._last_question.strip().lower()):
                self._question_repeat += 1
            else:
                self._question_repeat = 0
            self._last_question = text
            if self._question_repeat >= 1 and note is None and not dialogue_hit:
                note = "patience"
                response.text = patient_prefix() + response.text

        # FEATURE 35: debate for should-questions - two internal personas
        # argue from stored evidence; the judge weighs the points.
        if used_fallback and note is None and (
                text.strip().lower().startswith("should ")
                or "yes or no" in text.lower()):
            from .round11_builtins import debate_weigh, debate_topic
            verdict = debate_weigh(text,
                                   [r for r, _ in self.memory.recall(debate_topic(text), k=5)])
            note = "debate"
            response.text = verdict.render()
            response.confidence = 0.65
        # FEATURE 28: trim-only length governor (before reminders add text).
        # Fleet replies are exact artifacts (morse, numerals, spelled words)
        # — their punctuation is payload, not prose; the trim stays off.
        from .round10_builtins import trim as _trim
        if note is None or not note.startswith("fleet:"):
            response.text = _trim(response.text, self._governor_target(text))

        # FEATURE 74: uncertainty labels - honesty about confidence, on
        # factual bands only (never on guards or social replies).
        # Honest boundary answers are already fully labeled - they never
        # take an uncertainty suffix (an "I don't know" is not a guess).
        if (note is not None
                and (note.startswith("analogy") or note.startswith("definition")
                     or note.startswith("steelman"))
                and not response.text.endswith("(I think)")
                and not response.text.endswith("(I'm guessing)")):
            if response.confidence < 0.6:
                self._assumptions.append(response.text[:80])
                response.text += " (I'm guessing)"
            elif response.confidence < 0.9:
                response.text += " (I think)"

        # FEATURE 59: reading level - simple mode trims factual answers to
        # the first sentence.
        if self._simplify_mode and note is not None:
            cut = max(response.text.find("."), response.text.find("!"),
                      response.text.find("?"))
            if cut > 0:
                response.text = "Simply put: " + response.text[:cut + 1]

        # FEATURES 95/58/96: citation habit upgraded with source
        # attribution and freshness - answers credit their origin honestly.
        if (note is not None and note.startswith("knowledge")
                and getattr(ctx, "recalled", None)
                and "taught" not in response.text.lower()):
            cite = " (from what you taught me earlier)"
            for _raw in low.split():
                _word = _raw.strip("?,.!:;")
                if len(_word) < 4 or _word in ("what", "know", "about", "does", "your", "tell"):
                    continue
                backing = next((f for f in self.kb.facts()
                                if f.subject == _word or _word in f.subject), None)
                if backing is None:
                    continue
                if backing.source is not None and backing.source not in ("user", "parsed"):
                    cite = " (worked out from what I know)"
                elif backing.subject in self._facts_this_session:
                    cite = " (from what you taught me just now)"
                break
            response.text += cite

        # FEATURE 61: the fold note rides on any non-dialogue reply.
        if self._fold_note and not dialogue_hit:
            response.text += self._fold_note

        # FEATURE 67: verbatim-echo audit — an unframed echo of the
        # speaker's own words gets honest framing, not an answer's costume.
        # Fleet replies are computed answers (they quote the question's
        # words by design) and stay exempt.
        if (used_fallback and (note is None or not note.startswith("fleet:"))
                and check_echo(text, response.text) is not None):
            response.text = check_echo(text, response.text)[1]
        # FEATURE 43: surface a matching mistake from the diary.
        mistake = self._error_diary.match(text)
        if mistake is not None:
            note = note or "error diary"
            correction = mistake.correction or "be careful this time"
            response.text = (response.text + " (note to self: last time I handled '" +
                             mistake.situation[:40] + "' poorly - " + correction + ")")
        # FEATURE 44: the reply's tone bends toward the speaker's emotion -
        # composer fallbacks only, only when the feeling is clearly present.
        if used_fallback and not dialogue_hit and ctx.emotions is not None:
            snap = ctx.emotions.snapshot()
            peak = max(snap.values(), default=0.0)
            dom = ctx.emotions.dominant()
            prefix = emotion_prefix(dom, peak)
            if prefix is not None:
                note = note or "emotion-aware style"
                response.text = prefix + response.text
        # FEATURE 25: an idiom in ordinary text never lands literally.
        idiom_in_text = find_idiom(text)
        if (used_fallback and idiom_in_text is not None and not dialogue_hit
                and idiom_meaning_question(text) is None):
            note = note or "idiom noted"
            response.text = response.text + " " + idiom_note(idiom_in_text)
        # FEATURE 11: fire due reminders (exempt from the trim).
        due = self.reminders.check(text)
        if due:
            note = "reminder fired"
            response.text = (response.text + " " +
                             " ".join(f"(a reminder comes due now: {a})" for a in due))
            self.memory.add("; ".join(due), kind="episode", importance=0.6)
        self._cycle_note = note or getattr(self, "_cycle_note", None)
        return response

    def _governor_target(self, text: str) -> int:
        from .round10_builtins import target_sentences
        return target_sentences(text)

    def _try_morphology(self, stimulus: str) -> Optional[str]:
        t = stimulus.strip().lower()
        if not t.startswith("what does "):
            return None
        word = t[len("what does "):].strip("?.! ").strip()
        if word.endswith(" mean"):
            word = word[:-5].strip()
        if not word or " " in word or word in self.meanings:
            return None
        from ..learning.input_repair import try_explain_morphology
        return try_explain_morphology(word, lambda w: self.meanings.get(w))

    def curiosity_scan(self, cycle: int) -> None:
        """Diagnostic hook: forces a curiosity scan right now (otherwise it
        runs every 8th cycle)."""
        if cycle % 8 != 0:
            return
        try:
            self._run_curiosity_scan()
        except Exception:
            pass

    def _run_curiosity_scan(self) -> None:
        self.curiosity.refresh_known()
        self.curiosity.ensure_goals(self.goals)
        for goal in getattr(self.goals, "goals", []):
            name = getattr(goal, "description", "")
            if name.startswith("learn about ") and name[12:] in self.meanings:
                self.curiosity.mark_learned(name[12:])
                goal.advance(1.0)     # the gap is closed — the goal completes

    def _build_trace(self, ctx, stimulus, response, dialogue_hit: bool = False):
        from .round10_builtins import DecisionTrace
        return DecisionTrace(
            source=("trained dialogue" if dialogue_hit else "composer"),
            confidence=response.confidence,
            style_name=getattr(response, "action", getattr(response, "style", "composer")),
            recalled=len(getattr(ctx, "recalled", []) or []),
            mood=self.slow_mood.word(),
            stimulus=stimulus.text or "",
            note=getattr(self, "_cycle_note", None),
        )

    # -- round 10 public shortcuts ------------------------------------------------
    def add_reminder(self, trigger: str, action: str, one_shot: bool = True) -> bool:
        """FEATURE 11: store a remember-the-future intention."""
        return self.reminders.add(trigger, action, one_shot)

    def register_skill(self, name: str, keywords, proficiency: float = 0.6) -> None:
        """FEATURE 41: register a capability the mind can answer for."""
        self.self_model.register(name, list(keywords), proficiency)

    def explain_last_response(self) -> Optional[str]:
        """FEATURE 45: how the last reply came to be."""
        return self.last_trace.render() if self.last_trace else None

    def calibration_report(self) -> str:
        """FEATURE 37: the plain-language calibration verdict."""
        return self.calibration.report()

    def forget_weakest(self, max_count: int = 10) -> list:
        """FEATURE 3: demote weak memories into the archive."""
        return self.memory.archive_weakest(max_count)

    # -- round 11 public shortcuts ------------------------------------------------
    def consolidate(self, max_count: int = 3) -> List[str]:
        "FEATURE 13: re-summarize raw transcripts into semantic facts."
        from .round11_builtins import topic_of
        pool = [r for r in getattr(self.memory, "_records", [])
                if getattr(r, "kind", "") == "episode"]
        summaries = self.consolidator.run(pool, topic_of, max_count)
        for s in summaries:
            self.memory.add(s, kind="semantic", importance=0.55)
        if summaries and not self._milestone_consolidate:
            self._milestone_consolidate = True
            self.life_timeline.record(self.cycle_count, "consolidated my first memories")
        return summaries

    def dream(self, max_steps: int = 4) -> List[str]:
        """FEATURE 50: idle-time rehearsal - replay trained dialogues through
        the language models (with synonym augmentation), then consolidate."""
        report: List[str] = []
        synonyms: Dict[str, str] = getattr(self.dialogues, "_synonyms", {}) or {}
        for user, reply, _src in sorted(self.dialogues.all())[:max(0, max_steps)]:
            variant = user
            for key, value in synonyms.items():
                if key.lower() in variant.lower():
                    variant = variant.replace(key, value)
            self._observe_language(variant)
            self._observe_language(reply)
            report.append("rehearsed: " + user + " -> " + reply +
                          ("" if variant == user else " (variant: " + variant + ")"))
        for s in self.consolidate(2):
            report.append("consolidated - " + s)
        if report:
            self.dream_journal.record(self.cycle_count, report)   # FEATURE 51
            if not self._milestone_dream:
                self._milestone_dream = True
                self.life_timeline.record(self.cycle_count, "dreamed for the first time")
        return report

    @property
    def clock(self):
        """FEATURE 49: the mind's clock - injectable so tests can pin
        \"today\" (set to a zero-arg callable returning a datetime)."""
        return self._clock

    @clock.setter
    def clock(self, value) -> None:
        if callable(value):
            self._clock = value

    def recent_dreams(self, max_sessions: int = 3) -> List[str]:
        """FEATURE 51: the recent dreaming sessions, oldest first."""
        return self.dream_journal.recent(max_sessions)

    def note_mistake(self, situation: str, correction: str) -> bool:
        "FEATURE 43: remember a mistake and (optionally) its correction."
        flawed = self.last_trace.stimulus if self.last_trace else ""
        return self._error_diary.note(situation, correction, flawed)

    # -- shortcuts -------------------------------------------------------------
    def ask(self, text: str) -> str:
        """Process a question and return just the reply text."""
        return self.process(Stimulus.text(text)).text

    def observe(self, text: str) -> Response:
        return self.process(Stimulus.text(text))

    def teach(self, text: str) -> List[Fact]:
        """Explicitly parse + store facts; returns what was learned."""
        facts = self.parser.parse(text)
        added: List[Fact] = []
        for fact in facts:
            if self.kb.add(fact):
                added.append(fact)
                self.events.emit("fact_learned", self.cycle_count, fact=str(fact))
            self.memory.add(str(fact), kind="fact", importance=0.7)
        self.goals.report_learning(len(added))
        self._observe_language(text)
        return added

    # -- training --------------------------------------------------------------
    def train(self, text: str) -> "TrainingReport":
        """Trains the mind on a piece of text — the train option for growing
        a mind's knowledge AND its vocabulary. Each line can teach three
        kinds of things:

          * facts ("birds are animals", "2 + 2 = 4") become knowledge,
          * a counting sequence ("0, 1, 2, ..., 9") becomes the number line,
          * plain conversational lines become SAYINGS — sentence shapes the
            mind may speak in its own voice later. The more sayings a mind
            owns, the more varied its replies and the less it repeats the
            same few sentences.

        Questions and conditional setups are requests, not knowledge or
        speech — they are skipped."""
        report = TrainingReport()
        for line in (text or "").split("\n"):
            self._train_line(line, report)
        return report

    def train_all(self, lines) -> "TrainingReport":
        """Bulk-trains the mind on a sequence of lines."""
        report = TrainingReport()
        for line in lines or []:
            self._train_line(line, report)
        if getattr(report, "dialogues_taught", 0) > 0 and not self._milestone_dialogue:
            self._milestone_dialogue = True
            self.life_timeline.record(self.cycle_count, "learned my first dialogues")
        return report

    def train_word(self, word: str, meaning: str) -> "TrainingReport":
        """Teaches one WORD and its MEANING — the explicit "understand what a
        word is" option (mirrors the C# ``mind.Train(word, meaning)`` and the
        ``#vocab word = meaning`` corpus directive). Teaching a word grows
        BOTH language models' vocabulary with it, files "word is meaning" as
        knowledge and memory, and trains the question arc
        "what does word mean" -> "word is meaning" through the dialogue path,
        so the reply lands in ``self.dialogues`` for retrieval too."""
        report = TrainingReport()
        self._train_word(word, meaning, report)
        return report

    def _train_word(self, word: Optional[str], meaning: Optional[str],
                    report: "TrainingReport") -> None:
        if not word or not word.strip() or not meaning or not meaning.strip():
            return
        w = word.strip().lower()
        m = meaning.strip()
        report.lines += 1

        # 1. Vocabulary growth in both language models + the lexicon.
        self.language_model.observe(w)
        if self.neural_language_model is not None:
            self.neural_language_model.ensure_word(w)
        if self.learner is not None and getattr(self.learner, "lexicon", None) is not None:
            self.learner.lexicon.observe(w, self.cycle_count)
        self.meanings[w] = m

        # HOT-START: seed the new word's embedding from its meaning's words
        # plus any taught synonym — it enters the model already near its
        # semantic neighbors (mirrors the C# wiring).
        if self.neural_language_model is not None:
            seeds = [tok for tok in _seed_words(m)]
            syn = self.synonyms.get(w)
            if syn:
                seeds.append(syn)
            if seeds:
                self.neural_language_model.seed_word_embedding(w, seeds)

        # 2. The meaning as knowledge / saying / memory / language — the
        #    plain "word is meaning" line goes through the normal path.
        self._train_line(f"{w} is {m}", report)

        # 3. The question arc, so asking for the word works verbatim.
        self.observe_dialogue(f"what does {w} mean", None, f"{w} is {m}")
        self._observe_language(f"{w} means {m}")
        report.words_taught += 1

    _DIRECTIVE_KINDS = {"vocab", "dialog", "think", "say", "fact", "synonym",
                        "sound", "video"}

    @staticmethod
    def _is_directive(line: str) -> bool:
        t = line.lstrip()
        if not t.startswith("#"):
            return False
        word = t[1:].lstrip()
        kind = word.split(" ", 1)[0] if word else ""
        return kind in Mind._DIRECTIVE_KINDS

    # ------------------------------------------------------------------
    # Native media senses — hear sound clip files, watch video clip files.
    # No transcription, no frame files: the signals are tokenized directly.
    # ------------------------------------------------------------------

    def _train_sound_binding(self, path: str, caption: str,
                             report: "TrainingReport") -> bool:
        """Tokenizes a WAV clip and files the binding (False = unopenable →
        the directive stays a comment)."""
        try:
            with open(path, "rb") as fh:
                data = fh.read()
        except OSError:
            if getattr(self, "stream", None) is not None:
                self.stream.add("train", f"sound clip missing: {path}")
            return False
        try:
            from ..senses.wav_reader import read_wav
            signature = _audio_signal.tokenize(read_wav(data))
        except ValueError as exc:
            if getattr(self, "stream", None) is not None:
                self.stream.add("train", f"sound clip unreadable: {exc}")
            return False
        if self.senses.add("sound", caption, signature.vector):
            self._train_line(caption, report)   # the caption trains as language too
            if getattr(self, "stream", None) is not None:
                self.stream.add(
                    "train", f"taught sound: {os.path.basename(path)} = {caption[:40]}")
        report.lines += 1
        return True

    def _train_video_binding(self, path: str, caption: str,
                             report: "TrainingReport") -> bool:
        """Tokenizes a video clip (.rawvid natively, any container via the
        ffmpeg pipe when installed) and files the binding."""
        try:
            signature = _visual_signal.tokenize(_video_sources.open_video(path))
        except (ValueError, FileNotFoundError) as exc:
            if getattr(self, "stream", None) is not None:
                self.stream.add("train", f"video clip unreadable: {exc}")
            return False
        if self.senses.add("video", caption, signature.vector):
            self._train_line(caption, report)
            if getattr(self, "stream", None) is not None:
                self.stream.add(
                    "train", f"taught video: {os.path.basename(path)} = {caption[:40]}")
        report.lines += 1
        return True

    def hear_file(self, path: str) -> Optional[str]:
        """HEARS a sound clip file natively: the waveform is parsed and
        tokenized spectrally (never transcribed) and matched against the
        trained sound bindings. Returns the description, or None when the
        clip is unopenable. The description lands in episodic memory."""
        try:
            with open(path, "rb") as fh:
                data = fh.read()
        except OSError:
            return None
        try:
            from ..senses.wav_reader import read_wav
            signal = read_wav(data)
        except ValueError:
            signal = None
        if signal is None:
            from ..senses.video_sources import ffmpeg_decode_audio
            signal = ffmpeg_decode_audio(path)
        if signal is None or not signal.samples:
            return None
        sig = _audio_signal.tokenize(signal)
        hit = self.senses.recognize("sound", sig.vector)
        if hit is None:
            loud01 = max(0.0, min(1.0, sig.vector[_audio_signal.CODEBOOK_SIZE
                                                       + _audio_signal.BANDS]))
            description = (f"an unfamiliar sound ({sig.duration_seconds:.1f}s, "
                           f"loudness {loud01:.2f}, {sig.frame_count} frames)")
        else:
            description = (f"a sound the mind knows: {hit[0]} "
                           f"(match {hit[1]:.2f})")
        if self.memory is not None:
            self.memory.add(description, kind="episodic", importance=0.6)
        if getattr(self, "stream", None) is not None:
            self.stream.add("hear", description[:60])
        return description

    def watch_file(self, path: str) -> Optional[str]:
        """WATCHES a video clip file natively: frames stream in memory
        (never written as image files), get tokenized temporally and matched
        against the trained video bindings. Returns the description, or None
        when the clip is unopenable."""
        try:
            video = _video_sources.open_video(path)
            sig = _visual_signal.tokenize(video)
        except (ValueError, FileNotFoundError):
            return None
        hit = self.senses.recognize("video", sig.vector)
        if hit is None:
            description = (f"an unfamiliar scene ({len(video.frames)} frames / "
                           f"{sig.duration_seconds:.1f}s)")
        else:
            description = f"a scene the mind knows: {hit[0]} (match {hit[1]:.2f})"
        if self.memory is not None:
            self.memory.add(description, kind="episodic", importance=0.6)
        if getattr(self, "stream", None) is not None:
            self.stream.add("watch", description[:60])
        return description

    def _train_directive(self, line: str, report: "TrainingReport") -> bool:
        t = line.strip()
        if not t.startswith("#"):
            return False
        body = t[1:].strip()
        parts = body.split(" ", 1)
        kind = parts[0] if parts else ""
        rest = parts[1].strip() if len(parts) > 1 else ""
        if kind not in Mind._DIRECTIVE_KINDS:
            return False

        if kind == "vocab":
            if "=" not in rest:
                return False
            w, m = rest.split("=", 1)
            self._train_word(w.strip(), m.strip(), report)
            return True
        if kind == "dialog":
            parts = rest.split("|")
            if len(parts) != 2 or not parts[0].strip():
                return False
            self.observe_dialogue(parts[0].strip(), None, parts[1].strip())
            report.dialogues_taught += 1
            return True
        if kind == "think":
            parts = rest.split("|")
            if len(parts) != 3 or not parts[0].strip():
                return False
            self.observe_dialogue(parts[0].strip(), parts[1].strip(), parts[2].strip())
            report.dialogues_taught += 1
            return True
        if kind == "say":
            if not rest:
                return False
            if self.phrases.add(rest):
                report.sayings_added += 1
            self.memory.add(rest, kind="fact", importance=0.5)
            self._observe_language(rest)
            report.lines += 1
            return True
        if kind == "fact":
            if not rest:
                return False
            self._train_line(rest, report)
            return True
        if kind == "synonym":
            if "=" not in rest:
                return False
            a, b = rest.split("=", 1)
            a = a.strip().lower()
            b = b.strip().lower()
            if not a or not b:
                return False
            self.synonyms[a] = b
            self.synonyms[b] = a  # pairs work in both directions
            if self.dialogues is not None and hasattr(self.dialogues, "set_synonyms"):
                self.dialogues.set_synonyms(self.synonyms)   # retrieval folds too
            if self.neural_language_model is not None:
                self.neural_language_model.seed_word_embedding(a, [b])
                self.neural_language_model.seed_word_embedding(b, [a])
                for taught in (a, b):
                    mm = self.meanings.get(taught)
                    if mm:
                        self.neural_language_model.seed_word_embedding(
                            taught, _seed_words(mm))
            report.lines += 1
            return True
        if kind in ("sound", "video"):
            # #sound clip.wav = caption  /  #video clip.mp4 = caption —
            # NATIVE media teaching: the signal is tokenized by the sense
            # (spectral / temporal), the binding goes into the media-sense
            # book, and the caption trains through the normal language path.
            # No transcription, no frame files.
            if "=" not in rest:
                return False
            clip, caption = rest.split("=", 1)
            clip = clip.strip().strip('"')
            caption = caption.strip()
            if not clip or not caption:
                return False
            full = clip if os.path.isabs(clip) else os.path.join(
                self.media_directory, clip)
            return (self._train_sound_binding(full, caption, report)
                    if kind == "sound"
                    else self._train_video_binding(full, caption, report))
        return False

    def observe_dialogue(self, user: str, thought: Optional[str],
                         answer: str, effort: Optional[str] = None) -> None:
        """Witnesses one structured dialogue turn (mirrors the C#
        ``ObserveDialogue``): the rendered shape trains both language models
        and the pair lands in the dialogue book for retrieval."""
        self.language_model.observe(f"user {user}")
        if effort:
            self.language_model.observe(f"effort {effort}")
        if not thought or not thought.strip():
            self.language_model.observe(f"assistant {answer}")
        else:
            self.language_model.observe(f"assistant thought {thought}")
            self.language_model.observe(f"assistant {answer}")
        self.dialogues.add(user, answer, "dialogue")
        if self.neural_language_model is not None:
            self.neural_language_model.observe_dialogue(user, thought, answer, effort)

    def train_file(self, path: str, validation_split: float = 0.0,
                   split_seed: int = 42) -> "TrainingReport":
        """Trains the mind from a corpus file: one utterance per line, blank
        lines and '#' comment lines are ignored. Directive lines
        (#vocab / #dialog / #think / #say / #fact) are COMMANDS: they always
        train and never sit in the validation split.

        ``validation_split`` holds a fraction of the file OUT of training and
        scores it instead — 0.2 trains on 80% and validates on the rest. The
        split is a deterministic shuffle (seeded by ``split_seed``) so the
        same file and seed always hold out the same lines; the report carries
        the held-out lines' cross-entropy under the trained transformer
        (``validation_loss``, nats/token — the same metric deep training
        minimizes). Validation never touches the weights or the language
        buffer. The default (0.0) trains on every line, exactly like before."""
        with open(path, "r", encoding="utf-8") as fh:
            raw = fh.read().splitlines()
        # Directives are COMMANDS, not corpus content: they always train and
        # never sit in the validation split (mirrors the C# TrainFile).
        directives = [l for l in raw if l.strip() and self._is_directive(l)]
        lines = [l for l in raw if l.strip() and not (l.lstrip().startswith("#") and self._is_directive(l))]
        dir_report = self.train_all(directives)

        split = 0.0 if validation_split is None or math.isnan(validation_split) \
            else max(0.0, min(0.5, float(validation_split)))
        hold_out = max(1, min(len(lines) - 1, int(len(lines) * split))) \
            if len(lines) >= 2 and split > 0 else 0

        report = self.train_all(lines[:len(lines) - hold_out] if hold_out else lines)
        report.lines += dir_report.lines
        report.facts_learned += dir_report.facts_learned
        report.sayings_added += dir_report.sayings_added
        report.sequences_taught += dir_report.sequences_taught
        report.words_taught += dir_report.words_taught
        report.dialogues_taught += dir_report.dialogues_taught
        report.validation_split = split
        report.validation_lines = hold_out
        if hold_out:
            # Deterministic shuffle → the held-out lines are a random-but-
            # reproducible sample, not the file's tail (corpus files are
            # often ordered by topic; a tail split would skew validation).
            shuffled = list(lines)
            random.Random(split_seed).shuffle(shuffled)
            loss, tokens = self.neural_language_model.evaluate(shuffled[-hold_out:])
            report.validation_loss = loss
            report.validation_words = tokens
        return report

    def _train_line(self, raw: str, report: "TrainingReport") -> None:
        if raw is None or not raw.strip():
            return
        line = raw.strip()
        if line.startswith("#"):
            # '#' lines command (when they are directives) or comment.
            if not self._train_directive(line, report):
                return  # plain comment line in corpus files
            return
        report.lines += 1

        # 1. Knowledge: facts (plain or arithmetic) into the knowledge base.
        #    "facts_before" counts PARSED facts, not newly-added ones: a line
        #    whose fact we already know is still knowledge-shaped — it must
        #    never leak into the sayings vocabulary on re-training.
        facts_before = 0
        for fact in self.parser.parse(line):
            facts_before += 1
            if self.kb.add(fact):
                report.facts_learned += 1
                self.events.emit("fact_learned", self.cycle_count, fact=str(fact))
        if self.arithmetic.teach_sequence(line):
            report.sequences_taught += 1

        # 2. Vocabulary: a line that taught nothing and is not a request is
        #    conversational — it becomes a saying the mind can speak later.
        became_saying = facts_before == 0 and _is_sayable(line) and self.phrases.add(line)
        if became_saying:
            report.sayings_added += 1
            self.memory.add(line, kind="fact", importance=0.5)

        # Every training line also feeds the language models, so a trained
        # corpus directly improves the mind's language predictions.
        self._observe_language(line)

        self.emotions.apply({"joy": 0.08} if became_saying or facts_before else {})

    def feedback(self, reward: float) -> None:
        """Explicit user reward in [-1, 1]; consumed next cycle."""
        if self.learner is not None:
            self.learner.feedback(reward)
        self.events.emit("feedback", self.cycle_count, reward=reward)

    # ------------------------------------------------------------------ manual-only tools
    def search_web(self, query: str, max_results: int = 4,
                   focus: Optional[str] = None) -> str:
        """Explicit web search — the manual path to the internet.

        Runs the multi-engine chain (Google News → Wikipedia → Bing;
        DuckDuckGo was removed by design; a custom backend wins when
        assigned) and when it succeeds LEARNS from the results: snippets
        become recallable memories, clean "X is Y" sentences become facts
        (tagged "web"), the text feeds the next-token model, and the query's
        (and focus's) words count as known — she looked them up instead of
        asking.

        ``focus`` is the demo's suggestion argument — ``/searchweb "Flowers"
        Look for any information on flowers``: the quoted part stays the
        search query; the suggestion STEERS what she takes from the results
        (hits matching the focus words are learned and reported first).

        This is never fired by the cognitive cycle itself unless
        ``with_auto_web_fetch()`` turned the knowledge-gap lookup on — an
        explicit builder decision. Returns a formatted multi-line report (or
        a clean failure message)."""
        from ..capabilities.web_search import (
            MultiEngineBackend, WebSearchError, WebSearchFailure,
            rank_by_focus)
        if not query or not query.strip():
            return "No search query given."
        query = query.strip()
        try:
            results = self._run_web_search(query, max_results)
        except WebSearchError as exc:
            advice = {
                WebSearchFailure.OFFLINE:
                    "Web search needs an internet connection — check the "
                    "network and try again, or teach me directly.",
                WebSearchFailure.BLOCKED:
                    "The search engine sent a bot-check instead of results. "
                    "I can try again in a minute, or you can teach me directly.",
                WebSearchFailure.NO_RESULTS:
                    "The web answered, but nothing matched. Try different "
                    "words, or teach me directly.",
            }[exc.reason]
            return (f'I could not search the web for "{query}": {exc}. {advice}')
        if not results:
            return f'Nothing readable came back from the web for "{query}".'

        # The focus suggestion steers the report AND the learning order.
        if focus and focus.strip():
            results = rank_by_focus(results, focus.strip())
        lines = [f'Here is what I found on the web for "{query}"' +
                 (f' (focusing on: {focus.strip()[:60]})'
                  if focus and focus.strip() else "") + ":"]
        for i, r in enumerate(results, start=1):
            host = urllib.parse.urlparse(r.url).netloc if r.url else ""
            snippet = f" — {r.snippet[:140]}" if r.snippet else ""
            lines.append(f" {i}. {r.title}{snippet} ({host})")

        self._learn_from_web_results(query, results, focus)
        self.events.emit("web_search", self.cycle_count, query=query[:80],
                         results=len(results))
        return "\n".join(lines)

    def explore_url(self, url: str, focus: Optional[str] = None,
                    max_pages: Optional[int] = None) -> str:
        """Her own WebFetch-and-explore: reads a starting page and FOLLOWS its
        internal links (same host, focus-steered) so the mind is not locked
        to one page or one search engine — ``/explore <url> Look for any
        information on flowers`` reads the page plus related pages whose
        addresses/anchors match the suggestion. Everything read LEARNS: page
        texts become recallable memories (tag "web"), clean factual sentences
        become knowledge facts, and the text feeds the next-token language
        model. Focus words count as known afterwards. Manual by nature — only
        a caller (the demo command, a program) runs it."""
        from ..capabilities.web_fetch import WebExplorer
        from ..capabilities.web_search import WebSearchError, WebSearchFailure
        if not url or not url.strip():
            return "No web url given. Usage: /explore <url> [suggestion]."
        explorer = WebExplorer(
            max_pages=max_pages or self.explore_max_pages)
        try:
            pages = explorer.explore(url.strip(), focus)
        except WebSearchError as exc:
            advice = (WebSearchFailure.OFFLINE == exc.reason and
                      "Reading a page needs an internet connection — check "
                      "the network and try again." or
                      "That address did not look like a readable web page. "
                      "Try another url.")
            return f"I could not explore {url}: {exc}. {advice}"
        if not pages:
            return (f"I could not read anything at {url} — the site refused "
                    "or the page had no readable text. Try another url.")

        self._learn_from_pages(pages, focus)

        lines = [f'I explored "{pages[0].title}"' +
                 (f" and followed {len(pages) - 1} related page(s) inside "
                  "the site" if len(pages) > 1 else "") + ":"]
        for i, p in enumerate(pages, start=1):
            host = urllib.parse.urlparse(p.url).netloc if p.url else ""
            lines.append(f" {i}. {p.title} — {p.excerpt(160)} ({host})")
        lines.append("It is all in my memory now — ask me about it anytime.")
        return "\n".join(lines)

    # ------------------------------------------------------------------ web helpers
    def _run_web_search(self, query: str, max_results: int):
        """Runs the configured backend; raises WebSearchError honestly."""
        from ..capabilities.web_search import MultiEngineBackend
        backend = self.web_search_backend or MultiEngineBackend()
        return backend.search(query, max_results)

    def _learn_from_web_results(self, query: str, results, focus) -> None:
        """Search results → memories, facts, language models, vocabulary."""
        # 1. Recallable memories — she "remembers" what she read online.
        for r in results[:3]:
            self.memory.add(f"Web: {r.title}. {r.snippet} (source: {r.url})",
                            kind="fact", importance=0.6, tags={"web"})
        # 2. Knowledge: clean factual sentences in the snippets become facts.
        added = 0
        for r in results:
            if added >= 3:
                break
            for fact in self.parser.parse(f"{r.title}. {r.snippet}"):
                fact.confidence = min(fact.confidence, 0.7)
                fact.source = "web"
                if self.kb.add(fact):
                    added += 1
                if added >= 3:
                    break
        # 3. Language + vocabulary: the text feeds next-token prediction, and
        #    the query's (and focus suggestion's) words count as known now.
        self._observe_language(" ".join(
            f"{r.title}. {r.snippet}" for r in results))
        if self.learner is not None:
            from ..util import tokenize as _tokenize
            for word in _tokenize(query):
                if len(word) > 2:
                    self.learner.lexicon.mark_spoken(word)
            if focus and focus.strip():
                for word in _tokenize(focus):
                    if len(word) > 2:
                        self.learner.lexicon.mark_spoken(word)

    def _learn_from_pages(self, pages, focus) -> None:
        """Explored pages → memories, facts, language models."""
        # 1. Recallable memories — she "remembers" what she read.
        stored = 0
        for page in pages:
            for i in range(0, len(page.text), 400):
                chunk = page.text[i:i + 400]
                self.memory.add(f"Web: {page.title}. {chunk} (source: {page.url})",
                                kind="fact", importance=0.6, tags={"web"})
                stored += 1
                if stored >= 4 or i + 400 >= len(page.text):
                    break
            if stored >= 4:
                break
        # 2. Knowledge: clean factual sentences in the page text become facts.
        if self.flags.get("reasoning", True):
            added = 0
            for page in pages:
                for fact in self.parser.parse(page.text):
                    fact.confidence = min(fact.confidence, 0.6)
                    fact.source = "web"
                    if self.kb.add(fact):
                        added += 1
                    if added >= 5:
                        break
                if added >= 5:
                    break
        # 3. Language + vocabulary.
        for page in pages[:2]:
            self._observe_language(page.text[:2000])
        if focus and focus.strip() and self.learner is not None:
            from ..util import tokenize as _tokenize
            for word in _tokenize(focus):
                if len(word) > 2:
                    self.learner.lexicon.mark_spoken(word)

    def _try_knowledge_gap_lookup(self, ctx) -> None:
        """The knowledge-gap auto lookup: unknown topic → search, learn,
        answer from what she found. A failed lookup stays silent."""
        from ..compose.composer import ResponseComposer
        from ..capabilities.web_search import WebSearchError
        text = ctx.text or ""
        lowered = f" {text.lower()} "
        if any(w in lowered for w in (" you ", " your ", " yourself ")):
            return                      # identity / personal — never the web
        if ResponseComposer._mentions_unknown_person(text):
            return                      # "who are they" is about the user's people
        topic = ResponseComposer._memory_topic(text)
        if not topic or topic == "that" or len(topic) < 3:
            return
        # Memory has ground ONLY when a recalled memory actually mentions the
        # topic — loosely related chatter about other things is not knowledge
        # ("hey Yume, what is a quokka?" must still look it up). The mind's
        # own conversation bookkeeping (topic-shift notes) does not count.
        if any(topic in rec.content.lower()
               for rec, _ in (ctx.recalled or [])
               if "conversation" not in rec.tags):
            return
        if topic in self._auto_lookup_topics:
            return                      # one lookup per unfamiliar topic
        self._auto_lookup_topics.add(topic)
        try:
            results = self._run_web_search(topic, 4)
        except WebSearchError:
            # Failed lookup stays SILENT: no hijacked reply — the normal
            # honest "teach me" composition runs unchanged.
            self._auto_lookup_topics.discard(topic)
            return
        self._learn_from_web_results(topic, results, None)
        summary = "; ".join(
            f'"{r.title}"' + (f" — {r.snippet[:120]}" if r.snippet else "")
            for r in results[:2])
        ctx.answer = ReasoningAnswer(
            text=(f"I don't know much about {topic} yet, so I searched the "
                  "web to understand it a bit more. Here is what I found: "
                  f"{summary}"),
            confidence=0.65, kind="auto-web-lookup")
        self.events.emit("tool_invoked", self.cycle_count,
                         tool="web-search", success=True)

    # ------------------------------------------------------------------ conversational helpers
    def _track_conversation_topic(self, stimulus: Stimulus) -> None:
        """Conversational understanding: tracks the talk's topic from cycle
        to cycle and remembers each shift (tag "conversation")."""
        if not self.conversational.understand:
            return
        if stimulus.modality not in (Modality.TEXT, Modality.MIXED):
            return
        text = stimulus.text or ""
        if not text.strip():
            return
        from ..compose.composer import ResponseComposer
        topic = ResponseComposer._memory_topic(text)
        if not topic or topic == "that":
            return
        prev = self._last_conversation_topic
        if prev and prev.lower() != topic.lower():
            self.memory.add(f"The conversation moved from {prev} to {topic}.",
                            kind="episode", importance=0.5,
                            tags={"conversation"})
            self.events.emit("conversation_shift", self.cycle_count,
                             **{"from": prev, "to": topic})
        self._last_conversation_topic = topic

    # ------------------------------------------------------ thinking budgets
    def set_thinking_budget(self, tokens: int,
                            level: "ThinkingLevel | str | None" = None) -> "Mind":
        """Sets a thinking TOKEN budget at runtime. One argument: ONE global
        budget for every level (overrides the ladder AND the automatic
        choice — the developer named the exact budget). Two arguments
        ``set_thinking_budget(tokens, level)``: the budget for ONE level —
        the ladder from Low up to Max, or up to the ceiling's top level when
        a clamp is set (the level is clamped at write time, so a Max budget
        on an Only2-capped model lands on Medium). The level's budget sizes
        the generated thought set (roughly tokens/50 thoughts, 1..10); under
        automatic thinking the resolver only picks the level and this budget
        follows. ``tokens <= 0`` removes that level's custom entry. Chains.
        """
        self.thinking_options.budget(tokens, level)
        return self

    def thinking_tokens_for(self, level: "ThinkingLevel | str") -> int:
        """The thinking tokens the given level may spend right now."""
        return self.thinking_options.tokens_for(level)

    # ------------------------------------------------------ reasoning budgets
    def set_reasoning_budget(self, tokens: int,
                             level: "ReasoningLevel | str | None" = None) -> "Mind":
        """Sets a reasoning TOKEN budget at runtime — lined up with
        ``set_thinking_budget``. One argument: ONE global budget for every
        level (overrides the ladder). Two arguments
        ``set_reasoning_budget(tokens, level)``: the budget for ONE level —
        the ladder from Low up to Max, or up to the ceiling's top level when
        a clamp is set. The budget caps the reasoning TRACE tokens
        (arithmetic / inference / learning explanations) per cycle; facts
        stay in the knowledge base, only the visible trace is trimmed.
        ``tokens <= 0`` removes that level's custom entry. Chains."""
        self.reasoning_options.budget(tokens, level)
        return self

    def reasoning_tokens_for(self, level: "ReasoningLevel | str") -> int:
        """The reasoning tokens the given level may spend right now."""
        return self.reasoning_options.tokens_for(level)

    def set_reasoning_level(self, level: "ReasoningLevel | str",
                            ceiling: "ReasoningCeiling | str | None" = None) -> "Mind":
        """Sets the reasoning level at runtime on reasoning's own ladder
        (:class:`ReasoningLevel`, clamped by :class:`ReasoningCeiling`; a
        new ceiling may be set too) — the ladder re-sizes the inference
        depth unless depth() pinned one. Chains."""
        if ceiling is not None:
            self.reasoning_options.up_to(ceiling)
        self.reasoning_options.at(level)
        return self

    # why/how-style words that raise the automatic thinking effort
    _AUTOMATIC_WHY_WORDS = ("why", "how ", "explain", "imagine", "design",
                            "compare")

    def _choose_automatic_level(self, ctx) -> ThinkingLevel:
        """THINKING AUTOMATIC — the per-cycle effort choice, read straight
        off this cycle's facts; the ceiling clamps the result."""
        text = ctx.text or ""
        effort = 0.0
        if len(text) >= 140:
            effort += 1.0
        elif len(text) >= 45:
            effort += 0.5
        elif len(text) >= 15:
            effort += 0.3
        lowered = text.lower()
        if any(w in lowered for w in self._AUTOMATIC_WHY_WORDS):
            effort += 1.0
        if ctx.answer is None:
            effort += 0.4
        if ctx.derived_facts:
            effort += 0.5
        if not ctx.recalled:
            effort += 0.2
        values = self.emotions.snapshot().values()
        if values and max(values) > 0.5:
            effort += 0.25
        if effort < 0.7:
            level = ThinkingLevel.LOW
        elif effort < 1.4:
            level = ThinkingLevel.MEDIUM
        elif effort < 2.1:
            level = ThinkingLevel.HIGH
        elif effort < 2.8:
            level = ThinkingLevel.VERY_HIGH
        else:
            level = ThinkingLevel.MAX
        return self.thinking_options.ceiling.clamp(level)

    def self_improve(self) -> "SelfImprovementReport":
        """Runs one conscious self-improvement pass: retires sayings that
        consistently drew disapproval and reports everything the feedback
        ledger has learned so far."""
        return self.improvement.self_improve(self)

    def _observe_language(self, text: str) -> None:
        """Feeds a piece of text to BOTH language models — the n-gram counts
        it immediately, the transformer buffers it for its next (lazy)
        training pass, which runs automatically once enough accumulates."""
        self.language_model.observe(text)
        self.neural_language_model.observe(text)
        self.neural_language_model.auto_train()

    def predict_next(self, context: str, count: int = 5) -> List["TokenPrediction"]:
        """Next-token prediction: what would the mind say AFTER these words?
        A HYBRID: the n-gram model contributes exact local statistics, the
        transformer contributes generalization to unseen contexts (and while
        she has not trained her transformer yet, the n-gram answers alone)."""
        return _hybrid_predict(self.language_model, self.neural_language_model,
                               context, count)

    def score_fluency(self, text: str) -> float:
        """Blended fluency estimate for a candidate wording — how much it
        reads like the language the mind has absorbed (both models)."""
        return _hybrid_fluency(self.language_model, self.neural_language_model, text)

    def train_deep_model(self, epochs: "int | TransformerTrainOptions | None" = None) -> "TransformerTrainingReport":
        """Explicitly deep-trains the neural (transformer) language model on
        everything observed so far — the deep pass, with a full report. Pass a
        :class:`TransformerTrainOptions` for full loop control: per-run
        learning rate with per-epoch decay, early stopping on stalled loss,
        a progress callback per epoch, and per-epoch losses in the report."""
        return self.neural_language_model.train(epochs)

    def stats(self) -> Dict[str, Any]:
        stats: Dict[str, Any] = {
            "name": self.name,
            "cycles": self.cycle_count,
            "facts": self.kb.size(),
            "memories": self.memory.size(),
            "goals_open": len([g for g in self.goals.goals if not g.done]),
            "capabilities": [c.name for c in self.capabilities],
            "personality": self.personality.to_dict(),
            "emotions": self.emotions.snapshot(),
            "thinking": self.thinking_options.to_dict(),
            "expression": self.expression.to_dict(),
        }
        if self.learner is not None:
            stats["learning"] = self.learner.stats()
        return stats

    # ----------------------------------------------------------- chat templates
    def generate_chat_template(self, manifest_json: "str | None" = None) -> str:
        """Synthesize this mind's OWN llama.cpp chat template from its live
        state — thinking switch/level/ceiling, capabilities, tools, name and
        description go into a provenance comment (renders nothing,
        extractable from GET /props next to the manifest), and the format
        core gets only the branches this mind needs: a tools block exists
        only for minds with the tools capability, and the assistant cue
        carries the Qwen3 ``enable_thinking`` kwarg handling only for minds
        that can think. Deterministic; rendered by the built-in engine
        (:meth:`apply_chat_template` defaults to exactly this), accepted by
        llama.cpp's minja, and embedded into the GGUF by the exporter after
        a render self-verification. Pass ``manifest_json`` (the escaped
        capability-manifest JSON) to also embed the ``set`` line the exported
        file carries."""
        return generate_chat_template(self, manifest_json)

    def apply_chat_template(self,
                            messages: "List[Dict[str, Any] | tuple]",
                            template: "str | None" = None,
                            tools: "List[Dict[str, Any]] | None" = None,
                            add_generation_prompt: bool = False,
                            **kwargs: Any) -> str:
        """Render a conversation through a Jinja chat template — the same
        templates llama.cpp serves with ``--jinja`` (ChatML, Qwen3,
        Llama-3.1, Zephyr, the mind's own exported one), rendered by the
        built-in engine (:mod:`cognify.core.jinja`, a minja-compatible
        subset — no external dependency).

        ``messages`` are ``{"role": ..., "content": ...}`` dicts (or
        ``(role, content)`` tuples, normalized). ``template=None`` uses the
        mind's own format — the one the GGUF exporter embeds, minus the
        manifest line (that rides in the exported file for GET /props).
        Extra keyword arguments become template variables, so Qwen3's
        ``enable_thinking=False`` drops the thinking cue; ``bos_token`` /
        ``eos_token`` default to the mind's special tokens like llama-server
        does. Returns the full prompt string; thinking-tagged content in
        messages stays the caller's business, exactly as in llama.cpp.
        """
        normalized: List[Dict[str, Any]] = []
        for message in messages:
            if isinstance(message, dict):
                normalized.append(dict(message))
            else:
                role, content = message
                normalized.append({"role": role, "content": content})
        if template is None:
            template = self.generate_chat_template()
        variables: Dict[str, Any] = dict(kwargs)
        variables.setdefault("messages", normalized)
        variables.setdefault("bos_token", "<bos>")
        variables.setdefault("eos_token", "<eos>")
        variables["add_generation_prompt"] = bool(add_generation_prompt)
        if tools is not None:
            variables["tools"] = tools
        return render(template, variables)

    # ------------------------------------------------------------------ gender
    @property
    def gender_identity(self) -> str:
        """The mind's gender identity word ("" when none was configured)."""
        return self.gender.identity

    @property
    def feeling(self) -> FeelingSnapshot:
        """How the mind feels RIGHT NOW — the developer-facing read of what
        chat no longer announces.

        Example::

            print(yume.feeling.current_status)
            # "feeling anticipation (intensity 0.15) - mood positive (+0.00)"

        Also exposes ``name`` / ``intensity`` / ``valence`` / ``arousal`` /
        ``mood`` for programmatic use. (The C# counterpart is
        ``yume.Feeling.CurrentStatus``.)
        """
        return FeelingSnapshot.from_state(self.emotions)

    @property
    def pronouns(self):
        """The pronoun set others use for the mind (UNSPECIFIED by default)."""
        return self.gender.pronouns

    def set_gender(self, identity: str, pronouns=None) -> None:
        """Sets the mind's gender identity at runtime — applies to
        describe_self() and 'who are you?' immediately, and persists with the
        next snapshot."""
        self.gender.set(identity, pronouns)

    def set_pronouns(self, pronouns) -> None:
        """Sets just the mind's pronoun set at runtime. Only she/her, he/him
        and UNSPECIFIED are allowed — UNKNOWN_PERSON (they/them) raises
        ValueError: they/them is reserved for describing unknown people."""
        from .gender import validate_self_pronouns
        candidate = pronouns or UNSPECIFIED
        validate_self_pronouns(candidate)  # rejected attempts change nothing
        self.gender.pronouns = candidate

    def gender_clause(self) -> str:
        """The gender clause used in self-description — "I am a girl, and I
        go by she/her pronouns." — or "" when no gender was configured."""
        return self.gender.gender_clause()

    def describe_self(self) -> str:
        """A first-person self-introduction: name, purpose, gender (when the
        mind has one) and current mood. Also the answer to 'who are you?'."""
        desc = getattr(self, "description", "") or ""
        if not desc:
            self_ = f"I am {self.name}, a mind built with CognifyPy"
        elif desc.lower().startswith(self.name.lower()):
            self_ = desc.rstrip(".!")
        else:
            self_ = f"I am {self.name} - {desc}"

        parts = [self_ + "."]
        clause = self.gender_clause()
        if clause:
            parts.append(clause)
        # The numeric feeling readout is developer-facing introspection —
        # shown in chat only when expression.show_feeling_reads is on. The
        # live state stays on the `feeling` property regardless.
        if self.expression.show_feeling_reads:
            parts.append(f"Right now {self.emotions.describe()}.")
        return " ".join(parts)

    # ------------------------------------------------------------------ snapshot
    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "version": "1.0.0",
            "name": self.name,
            "cycles": self.cycle_count,
            "flags": dict(self.flags),
            "personality": self.personality.to_dict(),
            "emotions": self.emotions.snapshot(),
            "emotion_sensitivity": self.emotions.sensitivity,
            "facts": self.kb.to_list(),
            "memories": self.memory.to_list(),
            "goals": self.goals.to_list(),
            "drives": {n: d.level for n, d in self.goals.drives.items()},
            "novel_seen": sorted(self._novel_seen),
            "capabilities": [c.name for c in self.capabilities],
            "sayings": self.phrases.all(),
        }
        if not self.gender.is_unset:
            data["gender"] = self.gender.to_dict()
        # Developer-facing options persist with the mind, so a restored mind
        # keeps its thinking level, tone and presentation switches — and the
        # reasoning level/trace budget that lines up with them.
        data["thinking_options"] = self.thinking_options.to_dict()
        data["reasoning_options"] = self.reasoning_options.to_dict()
        data["expression"] = self.expression.to_dict()
        data["conversational"] = self.conversational.to_dict()
        data["web"] = {"allow": self.allow_web_search,
                       "auto_fetch": self.auto_fetch_web,
                       "explore_max_pages": self.explore_max_pages}
        if self.learner is not None:
            data["learning"] = self.learner.state_snapshot()
            data["encoder_dims"] = self.encoder.dims
            data["lexicon"] = self.learner.lexicon.to_dict()
        if self.language_model.is_trained:
            data["language_model"] = self.language_model.to_dict()
        if self.neural_language_model.is_trained:
            data["neural_language_model"] = self.neural_language_model.to_dict()
        data["improvement"] = self.improvement.to_dict()
        return data

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "Mind":
        """Rebuild a Mind from a snapshot (tools must be re-registered)."""
        from ..capabilities.tool_use import ToolRegistry
        from .builder import MindBuilder
        personality = Personality.from_dict(data["personality"])
        mind = MindBuilder(data.get("name", "Cognify")) \
            .with_personality(personality) \
            .with_emotion_sensitivity(data.get("emotion_sensitivity", 1.0)) \
            .with_memory_capacity(max(10, len(data.get("memories", [])) + 20)) \
            .build()
        mind.flags = dict(data.get("flags", mind.flags))
        mind.cycle_count = int(data.get("cycles", 0))
        mind.emotions.load(data.get("emotions", {}))
        mind.kb.load(data.get("facts", []))
        mind.memory.load(data.get("memories", []))
        mind.goals.load(data.get("goals", []))
        for name, level in data.get("drives", {}).items():
            if name in mind.goals.drives:
                mind.goals.drives[name].level = clamp(float(level))
        mind._novel_seen = set(data.get("novel_seen", []))
        mind.phrases.restore(data.get("sayings", []))
        mind.gender = GenderOptions.from_dict(data.get("gender"))
        mind.thinking_options = ThinkingOptions.from_dict(data.get("thinking_options"))
        mind.reasoning_options = ReasoningOptions.from_dict(data.get("reasoning_options"))
        mind.expression = ExpressionOptions.from_dict(data.get("expression"))
        mind.composer.expression = mind.expression
        mind.conversational = ConversationalOptions.from_dict(
            data.get("conversational"))
        mind.composer.conversational = mind.conversational
        mind.composer.knowledge = mind.kb
        web = data.get("web") or {}
        mind.allow_web_search = bool(web.get("allow", mind.allow_web_search))
        mind.auto_fetch_web = bool(web.get("auto_fetch", mind.auto_fetch_web))
        mind.explore_max_pages = max(1, min(6, int(
            web.get("explore_max_pages", mind.explore_max_pages))))
        if "learning" in data and mind.learner is not None:
            dims = int(data.get("encoder_dims", 128))
            if dims != mind.encoder.dims:
                mind.encoder = HashingEncoder(dims=dims)
                mind.learner.encoder = mind.encoder
            mind.learner.load_snapshot(data["learning"])
        if data.get("lexicon") and mind.learner is not None:
            mind.learner.lexicon.load_dict(data["lexicon"])
        if data.get("language_model"):
            mind.language_model.load_dict(data["language_model"])
        if data.get("neural_language_model"):
            nd = data["neural_language_model"]
            # The snapshot carries the model's own architecture: rebuild with
            # THAT config so a mind trained on a bigger transformer stays on
            # it instead of silently shrinking to current defaults.
            try:
                from ..learning.transformer import TransformerConfig
                cfg = TransformerConfig(
                    dim=int(nd.get("dim", mind.neural_language_model.cfg.dim)),
                    heads=int(nd.get("heads", mind.neural_language_model.cfg.heads)),
                    layers=int(nd.get("layers", mind.neural_language_model.cfg.layers)),
                    context_len=int(nd.get("context_len", mind.neural_language_model.cfg.context_len)),
                    ffn_mult=int(nd.get("ffn_mult", mind.neural_language_model.cfg.ffn_mult)),
                    dropout=float(nd.get("dropout", mind.neural_language_model.cfg.dropout)),
                    learning_rate=float(nd.get("learning_rate", mind.neural_language_model.cfg.learning_rate)),
                    seed=int(nd.get("seed", mind.neural_language_model.cfg.seed)),
                    max_vocab=int(nd.get("max_vocab", mind.neural_language_model.cfg.max_vocab)),
                    tokenizer=ModelTokenizer(
                        int(nd.get("tokenizer", int(mind.neural_language_model.cfg.tokenizer)))))
                if (cfg.dim, cfg.heads, cfg.layers, cfg.context_len, cfg.tokenizer) != (
                        mind.neural_language_model.cfg.dim,
                        mind.neural_language_model.cfg.heads,
                        mind.neural_language_model.cfg.layers,
                        mind.neural_language_model.cfg.context_len,
                        mind.neural_language_model.cfg.tokenizer):
                    mind.neural_language_model = TransformerLM(cfg)
            except (TypeError, ValueError):
                pass  # malformed config: keep the fresh default model
            mind.neural_language_model.load_dict(nd)
        mind.improvement.load_dict(data.get("improvement", {}))
        # ensure capabilities match snapshot list where possible
        wanted = set(data.get("capabilities", []))
        have = {c.name for c in mind.capabilities}
        if "tool_use" in wanted and "tool_use" not in have:
            from ..capabilities.tool_use import ToolUseCapability
            mind.capabilities.append(ToolUseCapability(ToolRegistry()))
        return mind

    # ------------------------------------------------------------------ helpers
    def _grow_vocabulary(self, text: str, cycle: int) -> None:
        """Occasionally coins a NEW topic-flavored sentence shape and keeps
        it in the phrase pool (never a verbatim copy of anything just said)."""
        if self.composer.rng.random() > 0.35 or self.learner is None:
            return
        from ..compose.composer import ResponseComposer
        topic = ResponseComposer._memory_topic(text) if text else ""
        if not topic or topic == "that":
            return
        key = f"grow:{topic}"
        if key in self._grown_from:
            return
        self._grown_from.add(key)

        fresh_word = self.learner.lexicon.fresh_word()
        shapes = [
            f"The more I think about {topic}, the more I want to know",
            f"I keep turning {topic} over in my mind - tell me more sometime",
            f"My notes on {topic} are growing - thank you for that",
            f"Something tells me {topic} is worth remembering",
        ]
        if fresh_word:
            shapes.append(f"Words like \"{fresh_word}\" are what make talking about {topic} interesting")
        pick = shapes[self.composer.rng.randrange(len(shapes))]
        template = ResponseComposer._template_key(pick)
        if not any(ResponseComposer._template_key(s) == template for s in self.phrases.all()):
            self.phrases.add(pick)

    def _caps(self, phase: str) -> List[Any]:
        return [c for c in self.capabilities if getattr(c, "phase", "perceive") == phase]

    def _identity_answer(self, text: str) -> Optional[ReasoningAnswer]:
        """Answer 'who are you' / 'introduce yourself' from the mind's identity
        (name, description, gender, mood) instead of treating it as an
        unknown topic."""
        t = (text or "").lower()
        if not any(p in t for p in (
                "introduce yourself", "who are you",
                "tell me about yourself", "who am i talking to")):
            return None
        return ReasoningAnswer(
            text=self.describe_self(),
            confidence=0.9,
            kind="describe",
        )

    # ROUND 22 addons — small public surfaces on existing machinery.
    def set_induction(self, on: bool) -> None:
        """Reasoning addon — flip forward-chaining induction at runtime."""
        self.reasoning_options.allow_induction = bool(on)

    def fleet_size(self) -> int:
        """How many fleet modules are registered."""
        return len(self._fleet)

    def tool_audit(self) -> dict:
        """Tools addon — invocation counts per capability/tool."""
        audit: dict = {}
        for entry in self._tool_log:
            audit[entry] = audit.get(entry, 0) + 1
        return audit

    def confidence_trend(self) -> float:
        """Uncertainty addon — mean of the last 10 confidences minus the
        mean of everything before them (positive = warming up)."""
        log = self._confidence_log
        if len(log) < 4:
            return 0.0
        recent = log[-10:]
        earlier = log[:-10] or recent
        return sum(recent) / len(recent) - sum(earlier) / len(earlier)

    def stats_snapshot(self) -> dict:
        """Core addon — a one-dict look at the mind's current size."""
        return {
            "cycles": self._cycles_total,
            "facts": self.kb.size(),
            "memories": len(self.memory.all()) if hasattr(self, "memory") else 0,
            "fleet_modules": len(self._fleet),
            "tools_used": len(self._tool_log),
        }

    def _similarity(self, a: str, b: str) -> float:
        if self._embedder is not None:
            return self._embedder.similarity(a, b)
        return 0.0

    def _novelty(self, text: str) -> float:
        tokens = set(tokenize(text))
        if not tokens:
            return 0.0
        known = set(self._novel_seen)
        for rec in self.memory.all():
            known.update(tokenize(rec.content))
        for f in self.kb.facts():
            known.update((f.subject, f.object))
        novel = len(tokens - known) / len(tokens)
        self._novel_seen.update(tokens)
        return clamp(novel)

    def _goal_relevance(self, text: str) -> float:
        goal = self.goals.active or self.goals.select_active()
        if goal is None:
            return 0.0
        goal_tokens = set(tokenize(goal.description))
        stim_tokens = set(tokenize(text))
        if not goal_tokens or not stim_tokens:
            return 0.0
        return clamp(len(goal_tokens & stim_tokens) / max(1, len(goal_tokens)))

    # -- dual-process helpers -------------------------------------------------

    def _contradicts_known(self, text: str) -> bool:
        """True when the statement NEGATES something the mind knows, or
        asserts something it has explicitly negated ("birds are not animals"
        vs. taught "birds are animals"). A violated expectation is the
        textbook surprise trigger."""
        if not text or not text.strip():
            return False
        try:
            facts = self.parser.parse(text)
        except Exception:
            return False
        for f in facts:
            if f.predicate == "is-not-a" and \
                    self.kb.get(f.subject, "is-a", f.object) is not None:
                return True
            if f.predicate == "is-a" and \
                    self.kb.contradicts(f.subject, "is-a", f.object) is not None:
                return True
        return False

    def _goal_style_bias(self, ctx: CognitiveContext, action: str) -> str:
        """The private goal biases WHICH STYLE feels right — a prosocial
        goal ("make the user smile") makes warm styles more likely without
        ever being spoken about. The goal is part of the mind's inner
        prompt; motivation is felt, never recited."""
        goal = ctx.active_goal
        if goal is None:
            return action
        if ctx.answer is not None and ctx.answer.confidence >= 0.65:
            return action          # a confident answer is never restyled
        text = (goal.description or "").lower()
        if any(w in text for w in ("smile", "kind", "comfort", "warm", "friend")):
            if action in ("trained", "curious", "share_thought"):
                return "emotional"
        if any(w in text for w in ("learn", "curios", "explore")):
            if action in ("trained", "share_thought"):
                return "curious"
        return action


def _seed_words(phrase: str) -> List[str]:
    """Splits a meaning phrase into seed words for hot-start embedding
    seeding (lowercased letter/digit runs; unknown seeds are skipped by
    seed_word_embedding)."""
    out: List[str] = []
    for tok in phrase.lower().split():
        clean = "".join(ch for ch in tok if ch.isalnum())
        if clean:
            out.append(clean)
    return out
