# 02 — MindBuilder & configuration

> **C#:** `src/Cognify/Core/MindBuilder.cs`, `MindConfig.cs` · **Python:** `cognify/core/builder.py`, `options.py` · **Tests:** `MindBuilderTests`, `ThinkingBudgetTests`, `ReasoningBudgetTests`, `ExpressionAndThinkingTests` (+ `test_toggles.py`, `test_thinking_budgets.py`, `test_thinking_ceiling.py`)

## What it is

The builder is the only supported way to construct a mind. It is **opt-in**: the mind has exactly the modules you attach, and `Build()` assembles them, validates the configuration, and hands you a `Mind`. All configuration lives in one `MindConfig` object — the builder methods are fluent setters over its option groups, and the whole config travels inside snapshots (see [32 — Persistence](32-persistence.md)).

## Every With\* method

| C# | Python | What it attaches |
|---|---|---|
| `.Describe(text)` | `.describe(text)` | the mind's self-description |
| `.WithReasoning(cfg?)` | `.with_reasoning()` | facts, rules, inference ([03](03-reasoning.md)) |
| `.WithThinking(cfg?)` | `.with_thinking()` | chain of thought + response composition ([04](04-thinking.md)) |
| `.WithEmotions(cfg?)` | `.with_emotions()` | 37 emotions + mood ([06](06-emotions.md)) |
| `.WithMemory(cfg?)` | `.with_memory()` | the three stores + associations ([05](05-memory.md)) |
| `.WithGoals(cfg?)` | `.with_goals()` | drives + goals ([07](07-goals.md)) |
| `.WithPersonality(cfg?)` | `.with_personality()` | Big Five ([08](08-personality.md)) |
| `.WithGender(cfg?)` | `.with_gender()` | identity + pronouns ([08](08-personality.md)) |
| `.WithVision(cfg?)` | — | scene perception ([17](17-vision.md)) |
| `.WithAudio(cfg?)` | — | hearing ([19](19-audio.md)) |
| `.WithEmbeddings(cfg?)` | `.with_embeddings()` | semantic vectors ([20](20-embeddings.md)) |
| `.WithMultilingual(cfg?)` | `.with_multilingual()` | language detection + phrasebook ([21](21-multilingual.md)) |
| `.WithTools(cfg?)` | `.with_tools()` | tool registry + built-ins ([23](23-tools.md)) |
| `.WithWebSearch(cfg?)` | `.with_web_search()` | registers the manual-only web tools |
| `.WithAutoWebFetch()` | `.with_auto_web_fetch()` | also enables the opt-in knowledge-gap lookup |
| `.WithCode(cfg?)` | `.with_code()` | code generation + analysis ([25](25-code.md)) |
| `.WithMediaGeneration(cfg?)` | — | image/video/audio generation ([30](30-media-generation.md)) |
| `.WithSelfLearning(cfg?)` | `.with_learning()` | the hybrid learner ([09](09-learning-engines.md)) |
| `.WithSelfImprovement()` | `.with_self_improvement()` | implied feedback loop ([10](10-self-improvement.md)) |
| `.WithTransformer(cfg?)` | `.with_transformer()` | the neural LM ([13](13-transformer.md)) |
| `.WithPersistence(path, autoSaveEveryCycles = 0)` | — | SQLite store ([32](32-persistence.md)) |
| `.WithCodingAgent(cfg?)` | `.enable_coding_agent()` | PLAN→DRAFT→AUDIT→REVISE→VERIFY ([26](26-coding-agent.md)) |
| `.WithDataAnalytics(cfg?)` | `.enable_data_analytics()` | CSV insight ([27](27-data-analytics.md)) |
| `.WithMusic(cfg?)` | `.enable_music()` | composition ([28](28-music.md)) |
| `.WithSecurity(cfg?)` | `.enable_security()` | defensive audits ([29](29-security.md)) |
| `.WithTranslation(cfg?)` | `.enable_translation()` | translation pack ([22](22-translation-pack.md)) |
| `.WithModule(module)` | `.with_module(module)` | any custom `ICognitiveModule` |
| `.WithAllModules()` | `.with_preset(...)` | everything except web/persistence (19 capabilities) / Python named presets |
| `.Without("name", …)` | — | bulk-disable by capability name |
| `MindBuilder.Restore(path)` | `MindBuilder.restore(path)` | rebuild a mind from a snapshot (restores with all modules, then applies) |

Unknown capability names passed to `Without`/`WithAllModules` filters throw `MindConfigurationException` listing the known names (19 capabilities in each twin).

## Effort ladders

Both thinking and reasoning are governed by a 5-rung ladder plus a ceiling:

- **`ThinkingLevel`** / **`ReasoningLevel`**: `Low, Medium, High, VeryHigh, Max` — defaults `Medium`, ceiling `Only5`.
- **`ThinkingCeiling`** / **`ReasoningCeiling`**: `Only1..Only5` — a hard clamp no budget can exceed.
- **Token budgets** (0 = inherit): per-level defaults are **50 / 100 / 200 / 300 / 400**. Thinking converts budget to thought rounds as `budget/50` clamped 1..10; reasoning converts to an inference depth — **Low 2, Medium 6, High 8, VeryHigh 10, Max 12** passes (custom `Depth(int)` clamps 1..32 and overrides the level mapping).
- Fluent knobs (C#): `WithThinking(t => t.At(ThinkingLevel.High).UpTo(ThinkingCeiling.Only4).WithTone("playful"))`, `WithReasoning(r => r.Depth(10).InduceAfter(4).Budget(ReasoningLevel.High, 250))`. Python mirrors via options or `mind.set_thinking_budget` / `set_reasoning_budget` / `set_reasoning_level`.

**Thinking tones**: `balanced` (default; accepted: `balanced`, `focused`, `playful`, `poetic`, `plain`) — the tone only steers the thought generator's reply-shape lines, never the answer itself. Unknown tones fall back to balanced.

## The option groups (defaults)

| Group | Notable defaults |
|---|---|
| `ThinkingOptions` | `MaxThoughtSteps = 8`, `DeliberationCandidates = 6`, `ConfidenceFloor = 0.25`, `Tone = "balanced"`, `Automatic = false` |
| `ReasoningOptions` | `InductionThreshold = 5`, `AllowInduction = true`, `AllowAbduction = true`, `MaxInferenceDepth` per level (above) |
| `ExpressionOptions` | `ShowFeelingReads = false`, `AskFollowUpQuestions = true`, `ShowResponseMeta = false`, `ShowThinking = false` (fluent `.Feelings/.FollowUps/.Meta/.Thinking(bool)`) |
| `ConversationalOptions` | `Rate = 1.0` (clamped 0.5–3.0; ≥1.5 appends one extra sentence, ≥2.0 two), `Understand = true` |
| `LearningOptions` | `FeatureDim = 32`, `HiddenUnits = 20`, `LearningRate = 0.08`, `BaseExploration = 0.15`, `ExperienceCapacity = 200`, `Seed = 42` |
| Top level | `Name = "Cognify"`, `Description = ""`, `LenientMode = false` |

## Lenient mode

`LenientMode = true` turns hard failures into graceful degradation: `See`/`Hear`/`SemanticSimilarity`/`DetectLanguage` without their modules register the input as text or return neutral values instead of throwing; `Teach` without reasoning keeps a memory instead of a fact; `Reinforce` without learning is a no-op. Strict mode (default) throws `MindConfigurationException` so wiring mistakes surface immediately.

## Examples

```csharp
using var mind = MindBuilder.Create("Yume")
    .Describe("A gentle study companion")
    .WithThinking(t => t.At(ThinkingLevel.High).UpTo(ThinkingCeiling.Only4).WithTone("poetic"))
    .WithReasoning(r => r.Depth(8).InduceAfter(4))
    .WithEmotions(e => e.IntensityScale(0.8))
    .WithPersonality(p => p.Traits(openness: 0.8, agreeableness: 0.7))
    .WithMemory(m => m.ShortTermCapacity(16))
    .WithPersistence("yume.db", autoSaveEveryCycles: 25)
    .Build();
```

```python
with MindBuilder.create("Yume") \
        .describe("A gentle study companion") \
        .with_thinking() \
        .with_reasoning() \
        .with_memory() \
        .build() as mind:
    ...
```

## Python twin

Same module set and defaults, same ladder semantics. Python adds named **presets** (`with_preset`), the `set_reasoning_level` convenience, and exposes more knob groups as plain attributes. The C#-only packs are documented in their guides.

## Gotchas

- `WithAllModules()` does **not** include web tools or persistence — those stay explicit by design.
- Ceilings are sticky: `UpTo(Only2)` clamps the level *and* future budget writes.
- `TrainFile`'s validation split is a training feature, not a config option — it's a parameter of the call.
