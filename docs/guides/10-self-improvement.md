# 10 — Self-improvement

> **C#:** `src/Cognify/Learning/SelfImprovementModule.cs` · **Python:** `cognify/learning/self_improvement.py` · **Tests:** `SelfImprovementTests` (+ `test_self_improvement.py`)

## What it is

The module that lets the mind grade *itself* between turns. It watches each reply, reads the user's **next** message as implicit feedback, scores wording choices over time, feeds the reward into the learner, and — on demand — prunes sayings that consistently fall flat.

## How it works

1. **Observe the turn**: after each cycle the module records what was said (template key, style, features, mood, cycle).
2. **Classify the next input**: `ClassifyFeedback(text)` matches substring cue lists — `PositiveCues` ("thanks", "great", "perfect", "love it"…) → **+1**, `NegativeCues` ("wrong", "no", "stop", "useless", "shut up"…) → **−1**, anything containing `?` → **0** (a question is not a grade). Unclassified → 0.
3. **Apply the reward**: implied +1 → **+0.65**, −1 → **−0.75**; the wording score for the reply's template updates by EMA (α = 0.35), clamped −1..1. The reward flows into the learner (`ObserveAction` + `Reinforce`), closing the reinforcement loop one turn late.
4. **Steer deliberation**: thinking reads `TemplatePenalty(key)` / `TemplateBoost(key)` — templates with bad track records are scored down before the user ever hears them again.
5. **Explicit grading**: `RecordFeedback(replyText, reward)` lets a host grade specific replies directly.

## Self-review

`SelfImprove()` (also `mind.SelfImprove()` / Python `mind.self_improve()`) audits the trained sayings pool and **retires sayings whose wording score ≤ −0.45**; the report (`SelfImprovementReport`) carries `CyclesObserved`, `PositiveSignals`, `NegativeSignals`, `TemplatesTracked`, `TemplatesDemoted`, `TemplatesPromoted`, `SayingsPruned` and a one-line `Summary`.

## Persistence

The top-300 template scores serialize into the snapshot (`selfimprovement` table) and restore with the mind, so a bad habit learned yesterday stays pruned today.

```csharp
mind.SelfImprovement!.RecordFeedback("Sure — the answer is 42.", 1.0);
var report = mind.SelfImprove();
Console.WriteLine(report);   // cycles observed, signals, promotions/demotions, pruned sayings
```

```python
report = mind.self_improve()
print(report.summary)
```

## Options & defaults

No tunable knobs — the thresholds are constants chosen for stability: reward ±0.65/−0.75, EMA α 0.35, retire threshold −0.45, top-300 ledger. The module runs at Order 65, after learning (60), so a cycle's explicit reward is already applied when it observes.

## Python twin

`cognify/learning/self_improvement.py` mirrors the cue lists, thresholds (`_RETIRE_THRESHOLD = -0.45`), EMA and report fields (`test_self_improvement.py`).

## Gotchas

- One "no" won't retire a saying; scores move by EMA, so trends matter more than single events.
- Questions are never grades — feedback must be a statement.
- The ledger caps at 300 templates; very long-lived minds rotate out the oldest scores.
