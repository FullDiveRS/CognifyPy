# 30 — Media generation

> **C#:** `src/Cognify/Generation/` (MediaGenerationModule.cs, RenderingMediaBackend.cs, SceneRenderer.cs, SpeechSynthesizer.cs, VoiceProfile.cs, MediaFileStore.cs, WavCodec.cs, AviWriter.cs, Dsp.cs, MusicSynthesizer.cs, Transcriber.cs, VideoStats.cs, AviReader.cs, RenderSettings.cs, MediaModel.cs) · **Python:** `cognify/capabilities/media.py` · **Tests:** `GenerationTests`, `MediaCompatibilityTests` (+ `test_media.py`, `test_media_compat.py`)

## What it is

A studio: prompt-classified generation of **images (PNG), animations (GIF), videos (AVI) and audio (WAV speech + synthesized soundscapes)** with real bytes on disk — plus the codec layer that makes the files genuinely playable.

## Intent classification

`MediaGenerationModule.MatchIntent(text, mindName?, defaultSeconds = 0)` (public static) classifies with ordered regexes: image ("draw/paint/render … picture/poster/logo…"), GIF ("animate …"), video (with optional "for N seconds"), music/sing, **speech** (strict: an imperative must *start* the message — say/speak/read aloud/voice/pronounce/repeat; conditional "if" sentences rejected; quoted speech matches anywhere), audio (sound/sfx/beep/ringtone), bare draw. Address prefixes ("Yume, …", "please …") are stripped; size hints ("800x600", "1920 × 1080", "640 by 480") parse within 16..8192. `MediaGenerationModule` (Order 47) answers with styleId 870 `"media-generation"` conf 0.6 and raises `Mind.MediaGenerated`.

## Backends

`IMediaBackend.Generate(GenerationRequest)` — plug your own diffusion/API backend here. The default `RenderingMediaBackend(mediaDirectory = "cognify_media", audioRate = 16000, saveFiles = true, settings?)` renders real bytes:

- **Image** → `SceneRenderer.RenderStill` (320×240 default, prompt stamped via `GlyphAtlas` so the mind's OCR can re-read it) + `PngCodec.Encode` → `.png`;
- **GIF** → per-frame `RenderFrame` (160×120) + `GifCodec.EncodeAnimation` (default 2.4 s, delay per frame) → `.gif`;
- **Video** → `AviWriter.Encode(frames, fps clamp 1..60)` — uncompressed 24-bit DIB frames in a RIFF AVI with `idx1` index and exact byte accounting (default 4 s; `MaxVideoFrames = 1440`) → `.avi`; `VideoStats.Measure` reports width/height/fps/duration/mean brightness/motion/dominant colors/`IsStatic`;
- **Speech** → the source–filter synthesizer (below) → `.wav`;
- **Audio** → `MusicSynthesizer.Compose` when music words are present, else a procedural soundscape → `.wav`.

Determinism: seeds derive from `MD5(lower(prompt))`; motion picks bounce/wave/spiral/pulse/stars by keyword (else drift); palettes follow the mood.

## Speech synthesis

`SpeechSynthesizer(sampleRate = 16000)` → `Synthesize(text, profile?)`: a **source–filter engine** — vowel formant table (F1/F2/F3 for a/e/i/o/u), letter-to-sound digraph rules (oo, ee/ea, ou/ow, th, sh, ch, ph, ck, qu, ai/ay), voiced = glottal pulse train, unvoiced = shaped noise, three cascaded resonators (bandwidths 80/90/120 Hz), 20 ms formant glide, pitch declination with question-final rise, normalized to 0.85 with fades. Deterministic per text+profile (MD5 seed). `VoiceProfile(BasePitchHz = 165, PitchRangeSemitones = 4, Brightness = 0.4, WordsPerMinute = 150)` — clone one from a real clip with `VoiceCloneEngine.CloneFrom` (≥ 0.5 s; autocorrelation pitch 60–400 Hz; see [19 — Audio](19-audio.md)). Generated speech registers in the Transcriber phrasebook so the mind can transcribe its own voice.

## The media store

`MediaFileStore(directory)` — falls back to `"cognify_media"`; `Save(kind, extension, data)` writes `"{kind}-{counter:D4}{ext}"`, continuing numbering from the highest existing file (restarts never overwrite). `List()` (newest first), `TotalBytes()`, `Resolve(nameOrPath)` with a path-traversal guard. Formats: `.png/.gif/.avi/.wav` (+ `.ppm`), kind prefixes `image/animation/video/speech/sound/melody`.

## WAV I/O

`WavCodec.Decode` reads PCM 8/16/24/32-bit, 32/64-bit float, G.711 A-law/µ-law, `WAVE_FORMAT_EXTENSIBLE`, mono/stereo downmix (rate sanity 1000–384000, ≤ 64 channels); `Encode` writes 16-bit PCM. `Dsp` (see [19 — Audio](19-audio.md)) adds filters/stems/resampling on decoded clips.

```csharp
var reply = mind.Ask("generate an image of a lighthouse at dusk");
var artifact = mind.MediaGeneration!.Gallery[0];
File.WriteAllBytes(artifact.FileName!, artifact.Data!);
var speech = mind.GenerateMedia("say hello to the crew", MediaType.Speech);
```

## Options & defaults

`GenerationOptions`: `DefaultVideoSeconds = 5`, `FramesPerSecond = 24`, `SampleRate = 8000`, `EmitRealWav = true`, `GalleryCapacity = 20`, `MediaDirectory = "cognify_media"`, `EnableFileOutput = true`, `ImageWidth/Height = 0` (0 = backend default 320×240), `AnimationWidth/Height = 0` (0 = 160×120), `MaxVideoFrames = 1440`; fluent `VideoSeconds/MediaDir/ImageSize/AnimationSize/Fps`. `RenderSettings` clamps dimensions 16..4096, seconds 0.2..60.

## Python twin

Full media parity: WAV synthesis (music + speech intents), AVI/APNG video, the same store layout and compatibility corpora (`test_media.py`, `test_media_compat.py`). MIDI export and the structured music composition are C#-only ([28 — Music](28-music.md)); the DTW speech-command recognizer is C#-only ([22](22-translation-pack.md)).

## Gotchas

- Speech intents are strict about imperatives ("say hello" works; "if you could say hello…" deliberately doesn't).
- Generated stills stamp the prompt so OCR can verify them — that's a feature, not a watermark bug.
- AVI is uncompressed by design (decoder-simple); wrap in MP4 yourself if size matters.
