# 06 — Emotions

> **C#:** `src/Cognify/Emotions/` (EmotionalState.cs, MoodEngine.cs, EmotionModule.cs, ImpulseResponses.cs, FeelingSnapshot.cs) · **Python:** `cognify/emotions/` · **Tests:** `EmotionTests`, `DarwinEmotionTests`, `ImpulseTests` (+ `test_emotions.py`, `test_impulse.py`)

## What it is

Thirty-seven emotions (the 8 Plutchik primaries + 29 Darwin additions — Love, Devotion, Tenderness, Suffering, Weeping, HighSpirits, LowSpirits, Anxiety, Grief, Dejection, Despair, Hatred, Disdain, Contempt, Guilt, Pride, Helplessness, Patience, Affirmation, Negation, SelfAttention, Shyness, Modesty, Blushing, Reflection, Meditation, IllTemper, Sulkiness, Determination), an OCC-style **appraisal** engine that turns text into emotion, a slow-moving **mood** (valence −1..1, arousal 0..1), and a dual-process **impulse** path that can make the mind blurt.

## Appraisal — how text becomes feeling

`MoodEngine.Appraise(input, personality)` blends four dimensions:

1. **Keyword desirability** — a per-token emotion lexicon ("wonderful" → Joy, "terrifying" → Fear…) boosted by stimulus intensity (strong emotion words ×1.25);
2. **Social triggers** — `SelfInsult` → Anger 0.62 + Sadness 0.12, `Unfairness` → Anger 0.35, `Dismissal` → IllTemper 0.30 + Sadness 0.15, `SurpriseMarker` → Surprise 0.42, `InterestMarker` → Anticipation 0.30;
3. **Expectation violation** — unexpected events add Surprise 0.35 (Event stimuli get a 20% random unexpected flag);
4. **Reward** — Feedback stimuli: positive → Joy `r·0.5` + Trust `r·0.2`; negative → Sadness + Anger.

Each intensity is then multiplied by the personality's `EmotionFactor(emotion)` ([08 — Personality](08-personality.md)), and the appraisal **blends** into the current state (weight 0.9 — strong input moves the state fast).

## State, mood, derived values

`EmotionalState` holds per-emotion intensities (0..1) and the mood pair. Derived `Valence` is a weighted sum over 33 weighted emotions (Joy +1.0, Love +1.0, Despair −1.0, Sadness −0.9, Trust +0.7, Surprise +0.2…), clamped; `Arousal` likewise (Anger/Surprise/HighSpirits 0.9, Fear 0.85, Patience 0.1…). `Dominant` is the strongest emotion (Joy when everything is ~0). `UpdateMood(inertia = 0.1)` eases the mood toward current valence/arousal — mood is slow, persists in snapshots, and decays per tick at half inertia. Decay of the state itself is multiplicative (`×(1−rate)`).

## The cycle path and downstream effects

`EmotionModule` (Order 20) appraises, blends, startles on contradictions (Surprise 0.45 both states), updates mood, publishes `context.Emotions`, then decides:

- **Impulse**: reflexive triggers (insult, dismissal, contradiction) or a surge ≥ `ImpulseThreshold` (0.55) on an impulse-prone emotion set `Bag["emotions.impulse"]` — thinking's gate can then answer with a reflexive line ([04 — Thinking](04-thinking.md)).
- **Epistemic curiosity**: fresh Surprise or Anticipation > 0.25 sets `Bag["emotions.epistemic"]` — thinking then prefers the Curious style.
- Memory gets emotion tags (≥0.25 tag, ≥0.75 flashbulb, ≥0.45 importance boost) and learning gets `(valence, arousal)` for credit assignment.
- `EmotionChanged` fires when the dominant emotion changes above the 0.30 report threshold.

## API

`mind.Emotions` / `mind.Feeling` (Python: `mind.feeling` property): `Current` state, `Feel(emotion, amount)` (scaled by `IntensityScale`), `Calm()`, `ReportThreshold = 0.30`; `FeelingSnapshot` renders a human readout (`Name` — "steady" below 0.05, `Intensity`, `Valence`, `Arousal`, `Mood` negative/neutral/positive, `CurrentStatus`). `EmotionalState` itself: `Feel/Set/Decay/Blend/Clone`, `Describe()` (top 3 emotions + mood sign), `Humanize(type)` ("HighSpirits" → "high spirits").

```csharp
var reply = mind.Ask("you are the worst assistant ever");
Console.WriteLine(reply.Emotions!.Dominant);           // Anger
Console.WriteLine(mind.Feeling.CurrentStatus);
mind.Emotions!.Feel(EmotionType.Joy, 0.3);
```

```python
print(mind.feeling().mood)          # "negative"
mind.process(Stimulus("that makes me so happy", Modality.TEXT, 0.8))
```

## Options & defaults

`EmotionOptions`: `IntensityScale = 1.0`, `MoodInertia = 0.1`, `DecayRate`, `ImpulseThreshold = 0.55`, `ReportThreshold = 0.30`. All emotion names persist as strings in snapshots (unknown names are skipped on restore).

## Python twin

Same 37 emotions, same appraisal dimensions and trigger values, same impulse gating (mirrored by `test_emotions.py`, `test_impulse.py`).

## Gotchas

- Appraisal is keyword/trigger-based, not a neural classifier — sarcasm reads literally.
- Mood ≠ emotions: mood eases slowly toward the emotional state; a sudden spike does not instantly flip the mood.
- The impulse path returns *before* deliberation — that's the point — so impulse replies are short by design.
