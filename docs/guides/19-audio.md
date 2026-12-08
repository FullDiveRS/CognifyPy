# 19 — Audio

> **C#:** `src/Cognify/Audio/` (AudioModule.cs, AudioFeatures.cs); real DSP in `src/Cognify/Generation/` (Dsp.cs, Transcriber.cs, VoiceProfile.cs) · **Python:** `cognify/capabilities/audio.py`; DSP in `cognify/capabilities/media.py` · **Tests:** `AudioTests` (+ `test_vision_audio.py`, `test_media.py`)

## What it is

The ears. `mind.Hear(content, ...)` (or an Audio/Video stimulus) runs a pluggable `IAudioBackend` producing `AudioFeatures` — category (speech/music/noise/tone), optional transcription, duration, loudness, tempo. Speech transcription **rewrites what the mind is effectively thinking about**; loud sounds startle it.

## The built-in backend (C#)

`SimulatedAudioBackend` is deterministic and text-heuristic: metadata (`kind`, `duration`, `loudness`) wins, then 37 sound keywords and 17 music keywords, then a speech heuristic (≥3 chars, ≥2 words, contains a function word or `?`). Tempo guesses: waltz 120, lullaby 70, drums 140, else 100 BPM. `AudioFeatures`: `Description`, `Transcription` (null when non-speech; `IsSpeech`), `DurationSeconds`, `Loudness` (0.5 default), `TempoBpm`, `Category`, `Summarize()`.

## What hearing does to the mind

`AudioModule` (Order 12, fires on Audio **and** Video): publishes `Bag["audio.features"|"audio.category"|"audio.transcription"]`; startles (`Surprise min(0.5, 0.1 + loudness·0.4)` when loudness ≥ `SalienceThreshold` = 0.45); always remembers `"[heard] …"` episodically (source `"audio"`); when `UseTranscription = true` and the clip is speech, **`context.EffectiveContent` becomes the transcription** so reasoning and thinking work over the words; the acknowledgment reply (styleId 810 `"audio-transcription"`, conf 0.55) is suppressed when the transcript is itself a question that reasoning will answer. Non-speech clips get styleId 811 `"audio-description"` (conf 0.4).

## The real DSP suite

The module itself never touches waveforms — the *real* signal work lives in the Generation stack and is reachable from the mind:

- **`Dsp`** — `Trim`, `Gain`, `Fade`, `Normalize(peak = 0.95)`, `Reverse`, `Concat`, linear `Resample`, RBJ-biquad `Filter` (`LowPass`/`HighPass`/`BandPass`, cutoff, q = 0.707), `Separate` (3-band stems at 300/3000 Hz as named `Stem`s), `Loudness` (RMS).
- **`Transcriber` / envelope fingerprints** — speech-vs-noise on real clips; generated speech registers itself in the phrasebook so the mind can transcribe its own voice.
- **`VoiceCloneEngine.CloneFrom(clip)`** — needs ≥ 0.5 s; 1024-sample frames hopping 512; autocorrelation pitch tracking (60–400 Hz); brightness from zero-crossings; pace from energy peaks → a `VoiceProfile(BasePitchHz = 165, PitchRangeSemitones = 4, Brightness = 0.4, WordsPerMinute = 150, Source)` that speech synthesis then respects.
- Mind-level entry points: `TranscribeAudio`, `ConvertAudio`, `SeparateAudio`, `EditAudio` (C#; the Yume demo exposes `/transcribe`, `/convert`, `/separate`, `/edit`, `/clone`, `/voice`).

```csharp
var reply = mind.Hear("a soft piano melody in a quiet room");
Console.WriteLine(reply.Content);
var clip = WavCodec.Decode(File.ReadAllBytes("clip.wav"));
var stems = Dsp.Separate(clip);
```

## Options & defaults

`AudioOptions`: `UseTranscription = true`, `SalienceThreshold = 0.45`, `Backend` (pluggable), fluent `.Salience(v)`. WAV I/O itself: `WavCodec` reads PCM 8/16/24/32-bit, 32/64-bit float, G.711 A-law/µ-law, `WAVE_FORMAT_EXTENSIBLE`, mono/stereo downmix (rate sanity 1000–384000, ≤64 channels); encodes 16-bit PCM.

## Python twin

`AudioCapability` analyzes **real WAV bytes** — RMS loudness, Goertzel pitch detection, speech-vs-noise — with the same cycle effects; media-side DSP mirrors the filter/stem set. The DTW speech-*command* recognizer lives in the translation pack ([22](22-translation-pack.md)) and is C#-only.

## Gotchas

- The simulated backend hears the *description*; feed measured values via metadata (`loudness`, `duration`, `kind`).
- Transcription replaces `EffectiveContent` for the cycle — memory still stores the raw stimulus content.
- Voice cloning needs at least half a second of speech.
