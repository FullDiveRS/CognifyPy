# 12 — Vocabulary growth (Lexicon)

> **C#:** `src/Cognify/Learning/Lexicon.cs` · **Python:** `cognify/learning/lexicon.py` · **Tests:** `VocabularyTests` (+ `test_vocabulary.py`)

## What it is

A growing word book: every conversation introduces new words, the Lexicon records when each was first and last seen, and thinking weaves the freshest unspoken ones back into new sayings — the mechanism behind the mind's visibly growing vocabulary.

## What counts as a word

`Observe(text, cycle)` (called every cycle) admits a token only if it is ≥ 3 letters, all letters, not a stopword and not in the `FillerWords` blocklist. New words become `Lexeme{Word, Count, FirstCycle, LastCycle}`; known words just bump counts. A 16-word recent ring tracks the newest finds.

## Weaving words back

Thinking's post-reply step asks the Lexicon for a fresh word (`FreshWord()` peeks, `MarkSpoken(word)` consumes) and, 35% of the time, coins one topic-shaped saying around it into `Mind.Phrases` ([04 — Thinking](04-thinking.md)). The word is then marked spoken so it isn't reused. `RecentNewWords(max = 8)` reports recent finds; `Knows(word)` checks membership.

## API & persistence

```csharp
var lex = mind.Lexicon!;
lex.Observe("The myrmecology lecture was fascinating", mind.CycleCount);
Console.WriteLine(string.Join(", ", lex.RecentNewWords()));
Console.WriteLine(string.Join(", ", mind.Phrases.All().TakeLast(3)));
```

```python
mind.lexicon.observe("The myrmecology lecture was fascinating", mind.cycle_count)
print(mind.lexicon.recent_new_words())
```

Snapshots persist `lexicon(word, count, first_cycle, last_cycle)` + `lexicon_spoken(word)`; restore brings back both, so a word found yesterday stays "spoken" today.

## Python twin

Same admission rules, ring size and weave-into-sayings behavior (`test_vocabulary.py` mirrors the stopword/filler lists).

## Gotchas

- Proper nouns, hyphenations and non-letter tokens are ignored — the Lexicon is deliberately conservative.
- Marked-spoken is permanent (persisted); a word won't be woven twice.
- The Lexicon is *vocabulary*, not knowledge: it never adds facts.
