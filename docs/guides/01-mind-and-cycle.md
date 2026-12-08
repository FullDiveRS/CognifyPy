# 01 — Mind & the cognitive cycle

> **C#:** `src/Cognify/Core/` (Mind.cs, MindEvents.cs, Stimulus.cs, CognitiveContext.cs, MindResponse.cs) · **Python:** `cognify/core/mind.py`, `context.py`, `stimulus.py`, `events.py` · **Tests:** `MindBuilderTests`, `LenientModeTests`, `TrainingTests`, `PersistenceTests` (+ `test_core.py`, `test_persistence_integration.py` on the Python side)

## What it is

`Mind` is the kernel: it receives a `Stimulus`, runs one **cognitive cycle**, and returns a `MindResponse`. Everything else — reasoning, emotions, memory, tools, media — is a pluggable module the cycle calls in a fixed order. The mind has an identity (`Id` = `mind-{Guid}`, a `Name`, a self-description), an always-present language layer (`PhrasePool` sayings, the n-gram `LanguageModel`, the `TransformerLM` `NeuralLanguageModel`), and zero hidden I/O: nothing runs in threads you didn't start.

## The cycle, step by step

`mind.Process(stimulus)` (Python: `mind.process(...)`) does, in order:

1. **Cycle counter** increments (1-based, lock-guarded; `mind.CycleCount` / `cycle_count`).
2. **Conversation tracking** (when `Conversational.Understand`): topics observed; a topic shift writes a long-term memory note (source `"conversation"`). Perception kinds (Image/Audio/Video/Feedback) skip this.
3. **Modules run in `Order` ascending** — personality (5) → memory (10) → vision (11) → audio (12) → multilingual (13) → embeddings (14) → emotions (20) → reasoning (30) → goals (40) → tools (45) → code (46) → generation (47) → thinking (50) → learning (60) → self-improvement (65), plus the capability packs (translation 14, coding agent 16, data analytics 17, security 18, music 61). Two contracts rule the sequence:
   - **First module wins:** the first module to set `context.Response` owns the reply — thinking defers to it (it records the module's style and adds a reasoning trace instead of re-composing).
   - **A module exception never kills the cycle:** it fires the `ModuleError` event and processing continues.
4. **Fallback:** if nobody answered, a private fallback composer produces a low-confidence (0.3–0.4) reply from the recalled memories.
5. **Language observation:** both the stimulus and the response feed the n-gram model and the transformer buffer; lazy auto-train fires when 800 new tokens have accumulated (see [13 — TransformerLM](13-transformer.md)).
6. **Events + auto-save:** `CycleCompleted` fires; if `Persistence.AutoSaveEveryCycles > 0` and the cycle is a multiple, the mind saves itself.

## The public API (C# names; Python is snake_case)

**Asking**
| Member | Notes |
|---|---|
| `MindResponse Process(Stimulus)` / `Process(string, double intensity = 0.5)` | the cycle; Python `process(stimulus_or_str)` |
| `Task<MindResponse> ProcessAsync(stimulus, ct = default)` | `Task.Run(Process)` |
| `MindResponse Ask(string question)` | a text stimulus at intensity 0.6; Python `ask(text)` returns the reply text |
| `MindResponse? LastResponse` | last cycle's response |

**Perception conveniences** — `See(description, metadata = null, intensity = 0.6)` and `Hear(content, metadata = null, intensity = 0.6)` throw `MindConfigurationException` when the matching module is absent **unless** lenient mode is on (then the scene registers as plain text). Python exposes the same via `mind.process(Stimulus(...))` with the `Image`/`Audio` modalities.

**Learning** — `int Teach(string sentence)` (plain-English facts; feels Joy 0.12), `TrainingReport Train(string text)` / `TrainAll(IEnumerable<string>)` / `TrainFile(string path, double validationSplit = 0.0, int splitSeed = 42)` (deterministic holdout; report carries `ValidationLoss` in nats/token), `void Reinforce(double reward)` (−1..1; also feels Joy/Sadness ∝ |reward|·0.6), `SelfImprovementReport SelfImprove()`. Python: `teach` (returns facts), `train`/`train_all`/`train_file`, `feedback(reward)`, `self_improve`. There is no `Respond`/`Say`/`Observe` on the C# mind — asking is `Ask`/`Process`; `observe(text)` exists only in Python as a no-reply process call.

**Language & prediction** — `PredictNext(context, count = 5)` (hybrid n-gram + transformer), `ScoreFluency(text)`, `TrainDeepModel(epochs = 12 | TransformerTrainOptions)`, `GenerateChatTemplate(manifestJson = null)`, `ApplyChatTemplate(messages, template = null, tools = null, addGenerationPrompt = false, extraVariables = null)` (Python: `predict_next`, `score_fluency`, `train_deep_model`, `generate_chat_template`, `apply_chat_template`).

**Web** (manual-only) — `ToolResult SearchWeb(query, focus = null)`, `ExploreUrl(url, focus = null)`, `ExploreWeb(url)` (Python: `search_web(query, max_results = 4, ...)`; `explore_url`; `explore_web(url)` — the single-page reader, scheme-less urls accepted).

**Identity** — `SetGender(identity, pronouns = null)`, `SetPronouns(set)`, `GenderIdentity`, `Pronouns`, `GenderClause`, `DescribeSelf()` (Python: `set_gender`, `set_pronouns`, `gender_identity` property, `describe_self`).

**Misc** — `Tick()` (module decay/drive growth without a stimulus), `DetectLanguage(text)`, `SemanticSimilarity(a, b)`, `InvokeTool(name, args)`, `GenerateMedia(prompt, type, seconds, style)`, `Module<T>()`, `HasModule<T>()`, `AttachModule(module)` (rejects duplicate module names), `DetachModule<T>()`, `SetThinkingBudget(level, tokens)`, `Observe(text)` (runs the full cycle on a plain statement — the Python twin's `observe()`), `Stats()` (the mind as a plain dictionary — the Python twin's `stats()`; keys `name/cycles/facts/memories/goals_open/capabilities/personality/emotions/thinking/expression/learning`).

**Persistence** — `Task SaveAsync(path = null)` / `Task LoadFromAsync(path)` (Python: the `SqliteMindStore.save(mind)`/`load(mind)` store plus `mind.to_dict()` / `Mind.from_dict(data)`), and `Dispose()`. See [32 — Persistence](32-persistence.md).

## Stimulus, context, response

- `Stimulus(content, kind, intensity, metadata)` with `StimulusKind { Text, Event, Observation, Feedback, Internal, Image, Audio, Video }` (Python: `Stimulus` + `Modality`). Factories: `Stimulus.Text/Event/Feedback(reward)/Image/Audio/Video`. `Feedback(reward)` carries the reward in metadata and intensity |reward|.
- `CognitiveContext` (one per cycle): `Mind`, `Cycle`, `Stimulus`, `EffectiveContent` (perception modules may substitute a transcript/translation; memory still records the raw text), `Recalled`, `Emotions`, `Reasoning`, `Chain`, `FocusGoal`, `SuggestedAction`, `Response` (settable — the "first module wins" slot), `Features`, and a free-form `Bag` dictionary modules use to talk to each other (`"vision.scene"`, `"emotions.impulse"`, `"reasoning.mathAttempted"`, …).
- `MindResponse`: `CycleNumber`, `Content`, `Confidence` (0..1), `StyleId`/`StyleName`, `Chain`, `Reasoning`, `Emotions`, `RecalledMemories`, `ProcessingTime`, `Timestamp`. `ToString()` is the content. Python returns a `Response` with the same fields.

## Events

Plain C# events on `Mind` (no bus, no replay; Python has an `EventBus` with bounded replay):

| Event | Args (key fields) |
|---|---|
| `CycleCompleted` | the `MindResponse` |
| `EmotionChanged` | emotion, intensity, valence (fires when the dominant emotion changes above a 0.30 threshold) |
| `ThoughtProduced` | one `ThoughtStep` per thinking-stream entry |
| `MemoryRecalled` | the recalled `MemoryRecord` list |
| `GoalUpdated` | goal + change (`added`/`progress`/`achieved`/`abandoned`/`auto-spawned`) |
| `Learned` | reward, average reward, total experiences, detail |
| `ModuleError` | module name + exception |
| `ToolInvoked` | tool name, arguments, `ToolResult` |
| `MediaGenerated` | the `MediaArtifact` |

## Examples

```csharp
using var mind = MindBuilder.Create("Aria").WithThinking().WithReasoning()
    .WithMemory().WithEmotions().Build();
mind.CycleCompleted += (_, e) => Console.WriteLine($"[{e.Response.StyleName}] {e.Response.Content}");
Console.WriteLine(mind.Ask("what is a bird?"));
mind.Teach("birds are animals");
mind.Reinforce(0.9);
```

```python
from cognify.core.builder import MindBuilder
from cognify.core.events import EventBus

with MindBuilder.create("Aria").with_thinking().with_reasoning() \
        .with_memory().with_emotions().build() as mind:
    print(mind.ask("what is a bird?"))
    mind.teach("birds are animals")
    mind.feedback(0.9)
```

## Python twin

Behaviorally identical core: same cycle order, same first-module-wins contract, same option ladders. Both twins now carry the same mind-level surface: `observe`/`Observe`, `stats()`/`Stats()`, the `See`/`Hear` conveniences (Python: `mind.see(description)` / `mind.hear(content)` — pass `data=` PNG/WAV bytes for real pixel/waveform analysis), and `ExploreWeb`/`explore_web`. Remaining differences worth knowing: Python returns reply **strings** from `ask` (C# returns full `MindResponse` objects — use `process` there); Python has an `EventBus` with replay; Python carries `to_dict`/`from_dict` snapshot helpers; C# carries `ProcessAsync`.

## Gotchas

- Modules run **by `Order`** — a custom module at Order 45 competes with tools, one at 100 runs after thinking and only fills gaps.
- `See`/`Hear` without the matching module throws in strict mode by design; catch `MindConfigurationException` or enable lenient mode.
- `Ask` always builds a fresh stimulus; if you need custom kind/metadata, call `Process`.
- Feedback rewards are −1..1; values outside are clamped, not rejected.
