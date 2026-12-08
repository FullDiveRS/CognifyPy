# 08 — Personality & gender

> **C#:** `src/Cognify/Personality/PersonalityModule.cs`, `BigFiveTraits.cs`; `src/Cognify/Core/Gender.cs` · **Python:** `cognify/emotions/personality.py`-equivalents, `cognify/core/gender.py` · **Tests:** `PersonalityTests`, `GenderTests` (+ `test_gender.py`)

## What it is

The Big Five traits give the mind a *temperament* that measurably changes exploration, deliberation depth, emotional sensitivity and goal focus. Gender options give the mind an identity with a validated pronoun set. Personality runs **first** in the cycle (Order 5) so every later module can consult it.

## Big Five

Each trait is 0..1, default 0.5: `Openness`, `Conscientiousness`, `Extraversion`, `Agreeableness`, `Neuroticism`.

| Consumer | Effect |
|---|---|
| Emotion appraisal | `EmotionFactor(emotion)` multiplies each appraisal intensity — e.g. Joy scales with Extraversion (`1 + (E−0.5)·0.8`), the sadness/anxiety family with Neuroticism (+0.9/+1.0), anger family with `+ N·0.6 − A·0.5`, surprise family with Openness, Determination with Conscientiousness |
| Thinking exploration | `ExplorationRate(base) = clamp(base + (O−0.5)·0.3, 0.02, 0.5)` — the ε of style choice |
| Thinking depth | `DeliberationDepth(base) = max(1, base + round((C−0.5)·4))` — candidates considered |
| Goal focus | `GoalFocusBias = clamp(C·0.8, 0, 1)` in the Evaluate step |
| Composer | style priors are built per personality |

`PersonalityModule.Process` publishes the three bag keys later modules read: `"exploration.rate"`, `"deliberation.depth"`, `"goal.focus"`. `Nudge(trait, delta)` drifts a trait gradually (clamped) — self-improvement and hosts can reshape temperament over time. `Describe()` renders bands ("curious, warm, organized") from traits above 0.65 / below 0.35.

## Gender & pronouns

`PronounSet` — `Label, Subject, Object, Possessive, PossessivePronoun, Reflexive`. Presets: `PronounSet.Female` (she/her…), `Male` (he/him…), `UnknownPerson` (**they/them — reserved for third parties; a mind's own set cannot use it**), `Unspecified` (empty). `TryParse` accepts "she/her", "her/hers", "female", "f" etc.; reserved non-binary labels are explicitly rejected as *own* identity while `UnknownPerson` is used when the mind talks about others.

`GenderOptions` fluent: `.Is(identity)` (throws on reserved labels), `.Set(identity, pronouns?)` (a pronoun-label identity sets pronouns only), `.With(pronounSet)` (rejects `UnknownPerson` and non-preset sets), `.Female(identity = "girl")`, `.Male(identity = "boy")`. Runtime: `mind.SetGender(identity, pronouns?)`, `mind.SetPronouns(set)`, `mind.GenderClause` ("she/her" wording used in self-descriptions), `mind.DescribeSelf()` — which appends the numeric feeling read only when `Expression.ShowFeelingReads` is on.

## Wiring & API

```csharp
var mind = MindBuilder.Create("Yume")
    .WithPersonality(p => p.Traits(openness: 0.85, conscientiousness: 0.6,
                                   extraversion: 0.55, agreeableness: 0.75, neuroticism: 0.35))
    .WithGender(g => g.Female())
    .Build();
mind.Personality!.Nudge("Openness", 0.02);
Console.WriteLine(mind.DescribeSelf());
```

```python
mind.set_gender("girl")                     # sets the female pronoun set
print(mind.gender_identity, mind.pronouns.subject)
```

## Options & defaults

`PersonalityOptions` fluent `Traits(openness?, conscientiousness?, extraversion?, agreeableness?, neuroticism?)` — anything unset stays 0.5. `GenderOptions` defaults unset (`Identity = ""`, `Pronouns = Unspecified`); restore sanitizes any non-preset pronoun set back to Unspecified ([32 — Persistence](32-persistence.md) `TryRestoreGender`).

## Python twin

Same five traits, same modulation formulas and gender validation rules (mirrored by `test_gender.py` and the personality assertions in the emotion/learning suites).

## Gotchas

- Traits are multipliers, not switches: Neuroticism 0.9 doesn't *cause* sadness, it amplifies it when appraisal produces it.
- `Nudge` is gradual — expect many small steps, not one-shot personality transplants.
- Gender validation is deliberately strict about *self* identity; `they/them` remains available for referring to others.
