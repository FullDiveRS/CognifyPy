# 21 — Multilingual

> **C#:** `src/Cognify/Multilingual/` (LanguageDetector.cs, Phrasebook.cs, MultilingualModule.cs) · **Python:** `cognify/capabilities/multilingual.py` · **Tests:** `MultilingualTests` (+ `test_capabilities.py`)

## What it is

Language detection over **fourteen languages** and an honest little phrasebook translator. The module tags what language the mind is reading, can auto-translate input into the preferred language, and answers known phrases directly.

## Detection

`LanguageDetector.Detect(text)` (never throws; empty → Unknown/0):

1. **Script counting** by Unicode block: Han, Kana, Hangul, Cyrillic, Arabic, Devanagari, Latin. Verdicts: Hangul → Korean 0.95; Kana → Japanese 0.95; Han → Chinese 0.93; Arabic → Arabic 0.93; Devanagari → Hindi 0.93; Cyrillic → **Ukrainian** if і/ї/є/ґ appear, else Russian 0.9 (ы/э/ъ) or Russian 0.7.
2. **Latin profiling**: stopword lists for en/es/fr/de/pt/it/nl plus weighted signature words for 12 languages (×1.5); score = hits/words; confidence `clamp(0.4 + best·1.2, 0, 0.95)`; no hits → Unknown 0.15.

Languages: `Unknown, English, Spanish, French, German, Portuguese, Italian, Dutch, Chinese, Japanese, Korean, Russian, Ukrainian, Arabic, Hindi` (ISO codes en/es/fr/de/pt/it/nl/zh/ja/ko/ru/uk/ar/hi). Result: `LanguageGuess(Language, Code, Confidence, Script)`; helpers `IsSupported`/`FromCode`/`ToCode`.

## The phrasebook

`Phrasebook` implements `ITranslationBackend.Translate(text, fromCode, toCode)`: **10 phrases × 14 languages** (hello, thank you, yes, no, goodbye, good morning, how are you, please, sorry, i love you). Resolution: custom override → exact English-key lookup → reverse lookup → word-by-word fallback for 2–4 known words → returns the input untranslated (it never pretends). `AddPhrase(phrase, languageCode, translation)` extends it; `Knows(text)` checks. A pluggable `ITranslationBackend? Translator` is consulted before the built-in table.

## In the cycle

`MultilingualModule` (Order 13, Text/Event/Observation/Internal stimuli only — audio transcripts excluded): publishes `Bag["language.detected" | "language.confidence" | "language.script" | "language.original" | "language.translated"]`; `AutoTranslate = true` rewrites `context.EffectiveContent` with the translation (memory still records the original); known phrases get a direct reply (styleId 820 `"multilingual"`, confidence `0.6 + guess.confidence·0.3`). `LanguageCounts` tracks what the mind has read in which language; `LastLanguage` defaults `"??"`.

```csharp
var mind = MindBuilder.Create("Aria").WithMultilingual(m => m.Prefer("en")).Build();
var guess = mind.DetectLanguage("bonjour, comment ça va?");
Console.WriteLine($"{guess.Code} {guess.Confidence:0.00} ({guess.Script})");
Console.WriteLine(mind.Ask("bonjour"));   // answered in the phrasebook
```

```python
print(mind.detect_language("bonjour, comment ça va?"))
```

## Options & defaults

`MultilingualOptions`: `PreferredLanguage = "en"`, `AutoTranslate = true`, `CustomPhrases` (seeded into the phrasebook at attach), fluent `.Prefer(code)`. Validation rejects an empty preferred language. `DetectLanguage` on the mind throws when disabled (strict mode) / returns null (lenient).

## Python twin

Same detection stack; the phrasebook covers **11 languages** with a mini dictionary and script detection is identical (mirrored by `test_capabilities.py`). The full EN↔ES/FR/DE/ZH translator, stream translator and speech commands are the C#-only pack — see [22 — Translation pack](22-translation-pack.md).

## Gotchas

- Short strings detect weakly (confidence floors at 0.15 for no-hit Latin text) — check `Confidence` before acting.
- Auto-translation rewrites `EffectiveContent`, not `Stimulus.Content`; the raw text stays in memory.
- The phrasebook is honest by design: unknown text comes back unchanged.
