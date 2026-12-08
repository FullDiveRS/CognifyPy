# 28 — Music

> **C#:** `src/Cognify/Music/MusicModule.cs` · **Python:** `cognify/capabilities/music.py` · **Tests:** `CapabilityPackTests` (C#) · `test_capability_packs.py` (Python)

## What it is

A composer: five moods, a song structure, layered voices, and **real playable output** — 16-bit WAV and a Type-1 Standard MIDI File that loads into any DAW. Deterministic per seed. Available in **both twins** since the parity round (Python: `cognify/capabilities/music.py`, enabled with `MindBuilder("Melody").enable_music()`); the media capability's prompt-driven WAV melodies remain as before.

## Composition

Moods — `happy`, `sad`, `epic`, `calm`, `energetic` — each carry scale, chord quality, progression and tempo. `Compose(prompt, seed)`:

- the prompt can refine the mood ("a sad slow song in D minor, 70 bpm" parses key and tempo) or extra words map onto a mood;
- the seed comes from `Stimulus.Metadata["seed"]` or `MusicOptions.Seed` (default 7) — same seed, same piece;
- sections are built from the mood's progression: **intro / verse / chorus / outro**;
- the melody walks **chord tones**, with **bass** and **arpeggio** voices layered underneath;
- `Composition.Describe()` renders a human-readable program note.

## Rendering

`RenderWav` writes real 16-bit mono PCM at `MusicOptions.SampleRate` (22050) through per-voice additive synthesis with envelopes — playable anywhere. `RenderMidi` writes a **Type-1 Standard MIDI File** (480 ticks/beat, tempo meta, one track per voice group). The WAV/MIDI bytes ride on the response like the other media artifacts (`music.composition` / `music.wav` / `music.midi` bag keys).

```csharp
using var composer = MindBuilder.Create("Melody").WithMusic(o => o.Seed = 7).Build();
var reply = composer.Ask("compose something epic");
Console.WriteLine(reply.Content);
```

## Options & defaults

`MusicOptions`: `Enabled = true`, `Seed = 7`, `SampleRate = 22050`, fluent `.Enable(bool)`.

## Python twin

Fully ported: `cognify.capabilities.music` mirrors the five moods (same scale/chord/progression/tempo tables), the intro/verse/chorus/outro structure, chord-tone melody + bass + arpeggio voices, 16-bit 22050 Hz WAV rendering and the Type-1 MIDI export (chunk headers little-endian byte-for-byte like the C# build — the twins' tests walk them the same way). Same seed, same song, on both sides.

## Gotchas

- Determinism is per *seed*, not per prompt: the same prompt with a different seed is a different piece by design.
- MIDI is Type-1 with tempo meta — some minimal players expect the tempo event before any notes (it's written first).
- The music module runs in the action band (61): it doesn't answer questions, it produces assets when asked.
