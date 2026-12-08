# 22 — Translation pack

> **C#:** `src/Cognify/Translation/TranslationModule.cs` · **Python:** `cognify/capabilities/translation.py` · **Tests:** `CapabilityPackTests` (C#) · `test_capability_packs.py` (Python)

## What it is

An offline translator with a phrase-first design plus a small-vocabulary **speech-command recognizer**: English ↔ Spanish / French / German / Chinese, sentence-at-a-time streaming, and DTW-based command recognition over raw PCM. Part of the capability packs — available in **both twins** since the parity round (Python: `cognify/capabilities/translation.py`; the broader-but-shallower 11-language phrasebook also still lives in [21 — Multilingual](21-multilingual.md)).

## Targets and parsing

Targets are `en`, `es`, `fr`, `de`, `zh` and the reverse directions. `ParseTarget` understands "translate X to German" with aliases (`spanish`/`español`/`es`, `french`/`français`/`fr`, `german`/`deutsch`/`de`, `chinese`/`mandarin`/`zh`, `english`/`en`). Unknown targets **throw** instead of guessing.

## Phrasebook translation

`Phrasebook.TranslateText(text, target)` matches 16 stored phrases longest-first (greetings, thanks, courtesy), falls back to a 20-entry word dictionary word-by-word with `[unknown]` markers, and reports honest **coverage**: `TranslationResult(Translation, Coverage, SourceText)`. A 40%-covered translation never pretends to be complete. The module speaks the translation and states the coverage; source tag `"translation"`.

## StreamTranslator

`new StreamTranslator(target)` — feed chunks with `Feed(chunk)`; each **completed sentence** (terminator arrives) is translated the moment it completes, so chat overlays and captions stay live; `Flush()` drains the tail. Buffering is per sentence, never per session.

## Speech commands

`SpeechRecognizer` turns raw mono PCM into labels:

- **Frames**: 25 ms with 10 ms hop; features per frame = energy, zero-crossing rate, 8 log-spaced **Goertzel** tone bins.
- **Segmentation**: energy-VAD.
- **Matching**: band-constrained **DTW** against enrolled templates; distance above `Threshold` (default 0.55, `TranslationOptions.RecognitionThreshold`) counts as unknown.
- **API**: `Enroll(label, samples, rate)` registers spoken examples per command ("lights on"); `Transcribe(samples, rate)` → `List<Utterance(Start, End, Label, Distance)>`; `Transcript` renders them (unknown spans as `[?]`); `Labels()` lists enrolled labels. Wire a recognizer with `TranslationOptions`' `t.Recognizer` assignment.

## Wiring & example

```csharp
var poly = MindBuilder.Create("Vera")
    .WithTranslation(t => { t.RecognitionThreshold = 0.5; })
    .Build();
var reply = poly.Ask("translate good morning to spanish");  // "buenos días" (coverage stated)

var stream = new Cognify.Translation.StreamTranslator("fr");
foreach (var line in stream.Feed("Hello there. How are you?")) Console.WriteLine(line);
stream.Flush();
```

## Options & defaults

`TranslationOptions`: `Enabled = true`, `RecognitionThreshold = 0.55`, fluent `.Enable(bool)` — plus the recognizer assignment for hosts that enroll their own commands.

## Python twin

Fully ported: `cognify.capabilities.translation` mirrors the phrasebook (16 phrases × ES/FR/DE/ZH), the 20-entry word dictionary, coverage reporting, `StreamTranslator` and the DTW `SpeechRecognizer` (energy + ZCR + 8 log-spaced Goertzel bins, energy-VAD, band-constrained DTW, same 0.55 threshold). Attach with `MindBuilder("Vera").enable_translation()`. The media capability still *generates* spoken WAV from speech intents as before.

## Gotchas

- The phrasebook is deliberately small and honest — this is an offline fallback, not a translation service.
- `StreamTranslator` translates on sentence terminators; unterminated text waits in the buffer until `Flush`.
- DTW recognition is template-based: enrollment quality (clean, consistent samples at one sample rate) is everything.
