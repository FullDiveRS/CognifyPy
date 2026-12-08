# 04 — Thinking

> **C#:** `src/Cognify/Thinking/` (ThinkingModule.cs, ThoughtGenerator.cs, ResponseComposer.cs, ThinkingAuto.cs) · **Python:** `cognify/thinking/` · **Tests:** `ThinkingTests`, `ThinkingBudgetTests`, `ExpressionAndThinkingTests`, `ImpulseTests`, `AntiRepetitionTests`, `ConversationAndAutoThinkingTests` (+ `test_thinking_auto.py`, `test_thinking_budgets.py`, `test_thinking_ceiling.py`, `test_expression_thinking.py`, `test_impulse.py`)

## What it is

The inner voice and the composer. For every stimulus that no other module answered, thinking runs a chain of thought — observe, recall, feel, hypothesize, evaluate, generate, deliberate, conclude — and produces the reply. The thoughts are **template-grounded, not LM-generated**: they cite what the mind actually perceived, recalled, felt and inferred this cycle, which keeps them honest and cheap.

## The stages

1. **Observe / Recall / Feel** — echo the stimulus, the recalled memories (keyword+salience scoring), and the emotional state into the chain.
2. **Reasoning trace** — when reasoning produced facts/explanations, they join the chain.
3. **Hypothesize** — the answer guess with its confidence: direct knowledge (0.9), inference (0.7), memory+judgment (0.4).
4. **Evaluate** — the focus goal biases style scoring (`GoalStyleBias`: social wording nudges Encouraging/Empathetic/Curious). The goal itself is never spoken.
5. **Dual-process impulse gate** — if emotions flagged a reflexive surge (`Bag["emotions.impulse"]`) and there's no confident answer, the mind blurts a short emotion-appropriate line immediately (style 7 "impulse", confidence 0.6). Nineteen emotions are impulse-prone; calm ones (Patience, Reflection, Trust…) never blurt.
6. **Automatic thinking** — when `ThinkingOptions.Automatic` is on, per-cycle effort is *chosen* from measurable effort signals (text length bands, why/how/compare phrasing, missing direct answer, fresh inferences, missing recall, emotion intensity), tiered into Low…Max and clamped by the ceiling. The host-facing equivalent is the public static `ThinkingAuto.Choose(...)` — deterministic, no randomness.
7. **Generate** — `ThoughtGenerator` emits `ThoughtBudget/50` (1..10) thoughts per level, grounded in the cycle; the level's promise is always kept by padding from generic fillers.
8. **Deliberate** — compose response candidates in eight styles (`Informative, Empathetic, Curious, Concise, Reflective, Encouraging, Trained, Impulse`) and score them: learner hybrid score (or prior) **− 0.45**×recent-style reuse **− 1.2**×exact last-reply repeat **− 0.35**×same-sentence-template + goal bias + **0.15**×fluency + improvement boost/penalty ± ε-greedy noise (exploration rate comes from personality). An epistemic flag from emotions (`Bag["emotions.epistemic"]`) forces the Curious candidate — the mind shows curiosity about gaps.
9. **Conclude** — confidence = max(`ConfidenceFloor` = 0.25, direct answer ? 0.85 : candidate confidence); the chain's conclusion and the response are set.
10. **After** — 35% chance per cycle to coin one fresh topic-shaped saying from the Lexicon into `Mind.Phrases` ([12 — Lexicon](12-lexicon.md)).

Anti-repetition state (`_recentStyles`, `_lastReplyKey`, `_recentBodyTemplates`) makes the mind refuse to reuse the last three styles, repeat the last reply verbatim, or reuse the last three sentence templates.

## Budgets, levels, tones

Budgets convert to thought rounds as `budget/50` clamped 1..10 (defaults 50/100/200/300/400 per level; see [02 — Builder](02-builder-and-config.md)). Tones (`balanced`/`focused`/`playful`/`poetic`/`plain`) only change the generator's lead-in flavor. `ThinkingOptions.Steps(int)` caps generator thoughts.

## Conversational rate

`ConversationalOptions.Rate` (0.5–3.0, default 1.0) extends replies: at ≥1.5 one extra sentence drawn from knowledge/memory/sayings, at ≥2.0 two. The composer de-prioritizes the Concise style at high rates.

## Examples

```csharp
var mind = MindBuilder.Create("Aria")
    .WithThinking(t => t.At(ThinkingLevel.VeryHigh).UpTo(ThinkingCeiling.Only5)
                        .WithTone("focused").Auto(true))
    .WithReasoning().WithMemory().WithSelfLearning(l => l.Rate(0.1))
    .Build();
var reply = mind.Ask("why does the moon have phases?");
Console.WriteLine(reply.Content);
foreach (var step in reply.Chain!.Steps) Console.WriteLine($"  {step.Phase}: {step.Text}");
```

```python
mind.set_thinking_budget("very_high", 300)   # convenience on the Python mind
print(mind.ask("why does the moon have phases?"))
```

## Options & defaults

`ThinkingOptions`: `MaxThoughtSteps = 8`, `DeliberationCandidates = 6`, `ConfidenceFloor = 0.25`, `Level = Medium`, `Ceiling = Only5`, `Tone = "balanced"`, `ThoughtBudget = 0`, `Automatic = false`. Expression side ([02](02-builder-and-config.md)): `ShowThinking`, `ShowResponseMeta`, `AskFollowUpQuestions` — the follow-up questions come from the conversation tracker's open threads.

## Python twin

Same stages, style set, impulse gate, automatic chooser semantics and budget conversion (mirrored by `test_thinking_auto.py`, `test_thinking_budgets.py`, `test_thinking_ceiling.py`, `test_impulse.py`).

## Gotchas

- Another module's answer is final: thinking credits its style and adds a trace instead of re-composing — put custom modules at an Order *below* 50 when they should own replies.
- The impulse gate needs emotions *and* no confident answer; with strong knowledge the mind answers instead of blurting.
- `Automatic = true` ignores fixed budgets for level *selection* (the ceiling still clamps).
