# 17 — Vision

> **C#:** `src/Cognify/Perception/` (VisionModule.cs, VisualScene.cs) · **Python:** `cognify/capabilities/vision.py` (+ real pixels via `imaging.py`) · **Tests:** `VisionTests` (+ `test_vision_audio.py`)

## What it is

The eyes. `mind.See(description, ...)` (or any Image/Video stimulus) runs a pluggable `IVisionBackend` and produces a `VisualScene` — objects with confidences and frame positions, dominant colors, brightness, scene type and a caption. What the mind sees is remembered, felt, and (when no other module answers) spoken as a visual description.

## The built-in backend (C#)

`SimulatedVisionBackend` is deterministic and **text-based**: a `KnownObjects` dictionary of 55 nouns with base confidences (person 0.92, car 0.93, apple 0.91, key 0.72…) is matched against the description; 24 color words fold onto 11 canonical colors ("orange" counts as a color only when no fruit-object reading wins); per-clause spatial hints (`left/top` → 0.15, `right/bottom` → 0.85) place objects; size hints (`huge` → 0.9, `tiny` → 0.25); brightness from metadata or dark/bright word bands; scene type from indoor/outdoor word sets (`portrait`, `document`, `indoor`, `outdoor`, `mixed`, `unknown`). Max 12 objects, confidence cap 0.99 (+0.02 when metadata carries a `format`). `Richness = clamp(objects/8·0.6 + colors/4·0.4)`. `Summarize()` renders the caption + first five objects + colors + scene type.

`VisualScene`: `Caption`, `Objects` (`DetectedObject(Label, Confidence, X, Y, Size)` — all clamped 0..1, `ToString()` = `"apple (91%)"`), `Colors`, `Brightness` (default 0.5), `SceneType`, `Width/Height` (640×480 unless metadata says otherwise), `Richness`.

## The Python twin's eyes are different — and real

CognifyPy's `VisionCapability` analyzes **actual PNG bytes**: brightness, palette extraction, edge density and blob detection run on the decoded pixels (via the Python imaging codecs). Same `VisualScene`-shaped output, same cycle effects. The C# side keeps its codecs ([18 — Imaging](18-imaging.md)) for generated media and tests, while its simulated backend parses descriptions; plug a real model in via `WithVision(v => v.Backend = myBackend)` on either side.

## What a scene does to the mind

`VisionModule` (Order 11, fires on Image/Video): publishes `Bag["vision.scene"|"vision.caption"|"vision.summary"]`, adds a `"vision"` thought-stream entry, remembers `"[saw] …"` episodically (importance `0.35 + richness·0.4 + intensity·0.2`, source `"vision"`, when `RememberScenes = true`), feels Joy `0.05 + richness·0.1` for rich/bright scenes and Fear 0.08 in the dark, and answers with a visual description (styleId 800 `"visual-description"`, confidence `0.45 + richness·0.3`) when nothing else did.

```csharp
var reply = mind.See("a red apple on a wooden table, bright daylight");
Console.WriteLine(reply.Content);
Console.WriteLine(mind.Vision!.LastScene!.Summarize());
```

```python
reply = mind.process(Stimulus("a red apple on a wooden table", Modality.IMAGE, 0.6))
```

## Options & defaults

`VisionOptions`: `DetectionThreshold = 0.25`, `MaxObjects = 8`, `RememberScenes = true`, `Backend` (pluggable), fluent `.Threshold(v)`. Note: the built-in backend hard-caps at 12 objects and does not consume `DetectionThreshold`/`MaxObjects` — those exist for third-party backends. Without the module, `See` throws unless lenient.

## Gotchas

- The simulated backend sees the *description*, not pixels — metadata (`width`, `height`, `brightness`, `format`) is how you feed it measured facts.
- Pluggable contract: implement `IVisionBackend.Analyze(VisualInput)` and inject it.
- Scenes are felt as well as remembered; a very dark scene raises Fear 0.08 by design.
