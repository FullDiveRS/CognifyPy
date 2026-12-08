"""MediaGeneration: synthesizes real WAV audio and animated PNG video, and
the media stack parity pieces: AVI writer/reader (exact chunk accounting),
the RIFF/WAVE reader (PCM 8/16/24/32-bit, float 32/64, G.711 A-law/µ-law,
WAVE_FORMAT_EXTENSIBLE), the on-disk media store and the generation-intent
parser (casing kept, size hints honored)."""
from __future__ import annotations

import array
import io
import math
import os
import random
import re
import struct
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..core.stimulus import Stimulus
from ..util import clamp
from .base import Capability, MediaPercept
from .imaging import encode_apng, encode_png

RATE = 22050

NOTE_INDEX = {"c": 0, "c#": 1, "db": 1, "d": 2, "d#": 3, "eb": 3, "e": 4, "f": 5,
              "f#": 6, "gb": 6, "g": 7, "g#": 8, "ab": 8, "a": 9, "a#": 10,
              "bb": 10, "b": 11}
SCALES = {
    "major": [0, 2, 4, 5, 7, 9, 11, 12],
    "minor": [0, 2, 3, 5, 7, 8, 10, 12],
    "pentatonic": [0, 2, 4, 7, 9, 12, 14, 16],
}
MOODS: Dict[str, Dict[str, Any]] = {
    "happy": {"scale": "major", "bpm": 132, "wave": "triangle", "octave": 4,
              "colors": [(255, 200, 60), (90, 200, 250), (255, 240, 200), (30, 144, 255)], "bg": (30, 60, 120)},
    "sad": {"scale": "minor", "bpm": 66, "wave": "sine", "octave": 3,
            "colors": [(70, 90, 160), (50, 60, 110), (120, 130, 180), (30, 40, 80)], "bg": (12, 14, 30)},
    "calm": {"scale": "pentatonic", "bpm": 84, "wave": "sine", "octave": 4,
             "colors": [(120, 220, 180), (80, 160, 200), (200, 240, 220), (40, 100, 140)], "bg": (16, 40, 52)},
    "energetic": {"scale": "major", "bpm": 160, "wave": "square", "octave": 4,
                  "colors": [(255, 90, 60), (255, 200, 40), (240, 60, 120), (60, 40, 160)], "bg": (40, 10, 40)},
    "dark": {"scale": "minor", "bpm": 100, "wave": "triangle", "octave": 3,
             "colors": [(150, 60, 60), (90, 40, 90), (60, 60, 70), (200, 80, 40)], "bg": (10, 8, 14)},
}
MOOD_WORDS = {
    "happy": ["happy", "joyful", "cheerful", "bright", "sunny", "fun", "playful"],
    "sad": ["sad", "melancholy", "gloomy", "blue", "somber", "rain"],
    "calm": ["calm", "peaceful", "gentle", "soft", "serene", "quiet", "zen"],
    "energetic": ["energetic", "fast", "exciting", "intense", "dance", "rock", "hyper"],
    "dark": ["dark", "scary", "eerie", "mysterious", "spooky", "night"],
}


def note_freq(note: str) -> float:
    """'A4' -> 440.0, 'C4' -> 261.63 (equal temperament, A4 = 440)."""
    m = re.fullmatch(r"([a-g][#b]?)(\d)", note.strip().lower())
    if not m:
        raise ValueError(f"invalid note {note!r}")
    semitones = NOTE_INDEX[m.group(1)] + 12 * (int(m.group(2)) + 1) - 69
    return 440.0 * (2.0 ** (semitones / 12.0))


def parse_mood(prompt: str) -> str:
    p = prompt.lower()
    for mood, words in MOOD_WORDS.items():
        if any(w in p for w in words):
            return mood
    return "happy"


@dataclass
class MediaAsset:
    kind: str                      # "audio" | "video"
    data: bytes
    description: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def save(self, path: str) -> str:
        with open(path, "wb") as fh:
            fh.write(self.data)
        return path

    def __str__(self) -> str:
        return f"MediaAsset({self.kind}, {len(self.data)} bytes, {self.description})"


# ------------------------------------------------------------------ audio synth
def _waveform(kind: str, phase: float) -> float:
    if kind == "sine":
        return math.sin(phase)
    if kind == "square":
        return 0.6 if math.sin(phase) >= 0 else -0.6
    if kind == "triangle":
        return 2.0 / math.pi * math.asin(math.sin(phase))
    return math.sin(phase)


def synth_tone(freq: float, seconds: float, wave_kind: str = "sine",
               volume: float = 0.5, attack: float = 0.01,
               release: float = 0.08, rate: int = RATE,
               harmonic: float = 0.25) -> List[float]:
    """One note with ADSR-ish envelope and a soft second harmonic."""
    n = int(seconds * rate)
    out: List[float] = []
    for i in range(n):
        t = i / rate
        phase = 2.0 * math.pi * freq * t
        value = _waveform(wave_kind, phase) + harmonic * _waveform(wave_kind, phase * 2)
        env = 1.0
        if t < attack:
            env = t / attack
        elif t > seconds - release:
            env = max(0.0, (seconds - t) / release)
        out.append(clamp(value * env * volume, -1.0, 1.0))
    return out


def synth_melody(notes: List[Tuple[float, float]], wave_kind: str = "sine",
                 volume: float = 0.5, rate: int = RATE) -> List[float]:
    samples: List[float] = []
    for freq, seconds in notes:
        samples += synth_tone(freq, seconds, wave_kind, volume, rate=rate)
    return samples


def wav_bytes(samples: List[float], rate: int = RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        frames = array.array("h", [max(-32768, min(32767, int(s * 32767))) for s in samples])
        wf.writeframes(frames.tobytes())
    return buf.getvalue()


def melody_from_prompt(prompt: str, seed: int = 7) -> MediaAsset:
    """Turn a text prompt into a short synthesized melody (real WAV bytes)."""
    mood = parse_mood(prompt)
    cfg = MOODS[mood]
    rng = random.Random(seed + len(prompt))
    explicit = re.findall(r"\b([A-G][#b]?\d)\b", prompt)
    if explicit:
        notes = [(note_freq(n), 0.3) for n in explicit]
        scale_name = cfg["scale"]
    else:
        scale_name = cfg["scale"]
        scale = SCALES[scale_name]
        beat = 60.0 / cfg["bpm"]
        degree = 0
        notes = []
        for _ in range(8):
            step = rng.choice((-2, -1, -1, 0, 1, 1, 2))
            degree = max(0, min(len(scale) - 1, degree + step))
            midi = 12 * (cfg["octave"] + 1) + scale[degree]
            freq = 440.0 * (2.0 ** ((midi - 69) / 12))
            notes.append((freq, beat * rng.choice((0.5, 0.5, 1.0))))
    samples = synth_melody(notes, cfg["wave"], volume=0.45)
    duration = len(samples) / RATE
    note_names = ", ".join(_freq_to_note(f) for f, _ in notes[:4])
    desc = (f"A {mood} {len(notes)}-note melody in {scale_name} "
            f"({note_names}...), {duration:.1f}s WAV")
    return MediaAsset("audio", wav_bytes(samples), desc,
                      {"mood": mood, "scale": scale_name, "notes": len(notes),
                       "duration": round(duration, 2)})


def _freq_to_note(freq: float) -> str:
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    n = round(12 * math.log2(freq / 440.0)) + 69
    return f"{names[n % 12]}{n // 12 - 1}"


# ------------------------------------------------------------------ video synth
class SceneRenderer:
    """Procedurally renders tiny animated scenes from a mood + motion type."""

    def __init__(self, prompt: str, seed: int = 7) -> None:
        p = prompt.lower()
        self.mood = parse_mood(p)
        self.motion = ("bounce" if re.search(r"bounc|ball|jump", p) else
                       "wave" if re.search(r"wave|ocean|sea|water", p) else
                       "spiral" if re.search(r"spiral|galaxy|vortex", p) else
                       "pulse" if re.search(r"pulse|heartbeat|breath|ring", p) else
                       "stars" if re.search(r"star|night|space|sky", p) else "drift")
        self.cfg = MOODS[self.mood]
        self.rng = random.Random(seed + len(prompt))
        self.orbs = [(self.rng.uniform(0.2, 0.8), self.rng.uniform(0.2, 0.8),
                      self.rng.uniform(0.08, 0.18), i % len(self.cfg["colors"]))
                     for i in range(3)]

    def render_frame(self, t: float, width: int = 96, height: int = 72) -> List[List[Tuple[int, int, int]]]:
        rows: List[List[Tuple[int, int, int]]] = []
        br, bg_, bb = self.cfg["bg"]
        colors = self.cfg["colors"]
        for y in range(height):
            row: List[Tuple[int, int, int]] = []
            vy = y / height
            for x in range(width):
                vx = x / width
                r, g, b = self._pixel(vx, vy, t, br, bg_, bb, colors)
                row.append((r, g, b))
            rows.append(row)
        return rows

    def _pixel(self, vx: float, vy: float, t: float, br: int, bg_: int, bb: int,
               colors) -> Tuple[int, int, int]:
        r, g, b = br, bg_, bb
        if self.motion == "bounce":
            bx = 0.15 + 0.7 * (0.5 + 0.5 * math.sin(2 * math.pi * t))
            by = 0.75 - 0.55 * abs(math.sin(2 * math.pi * t * 2))
            d = math.hypot(vx - bx, (vy - by) * 0.75)
            if d < 0.14:
                r, g, b = colors[0]
            elif d < 0.16:
                r, g, b = tuple(min(255, c + 40) for c in (br, bg_, bb))
        elif self.motion == "wave":
            phase = math.sin(6 * math.pi * vx + 2 * math.pi * t)
            surface = 0.5 + 0.12 * phase
            if vy > surface:
                depth = (vy - surface) * 2
                r, g, b = colors[1 if depth < 0.5 else 2]
                r = int(r * (1 - 0.4 * depth))
                g = int(g * (1 - 0.4 * depth))
                b = min(255, int(b * (1 - 0.2 * depth)))
        elif self.motion == "spiral":
            dx, dy = vx - 0.5, vy - 0.5
            ang = math.atan2(dy, dx)
            dist = math.hypot(dx, dy)
            arm = math.sin(6 * ang + 10 * dist - 4 * math.pi * t)
            if arm > 0.4 and dist < 0.48:
                r, g, b = colors[0] if arm > 0.75 else colors[1]
        elif self.motion == "pulse":
            d = math.hypot(vx - 0.5, vy - 0.5)
            ring = (d - (t % 1.0) * 0.5) % 0.25
            if ring < 0.03:
                r, g, b = colors[0]
            elif d < 0.08:
                r, g, b = colors[2]
        elif self.motion == "stars":
            h = hash((int(vx * 24), int(vy * 18))) & 0xFF
            if h > 244:
                tw = 0.5 + 0.5 * math.sin(4 * math.pi * t + h)
                r = g = b = int(120 + 135 * tw)
            elif vy < 0.22:
                r, g, b = colors[1]
        else:  # drift
            for ox, oy, orb_r, ci in self.orbs:
                px = ox + 0.06 * math.sin(2 * math.pi * t + ox * 6)
                py = oy + 0.05 * math.cos(2 * math.pi * t + oy * 6)
                if math.hypot(vx - px, (vy - py) * 0.8) < orb_r:
                    r, g, b = colors[ci]
        return (int(clamp(r, 0, 255)), int(clamp(g, 0, 255)), int(clamp(b, 0, 255)))


def video_from_prompt(prompt: str, frames: int = 16, width: int = 96,
                      height: int = 72, seed: int = 7) -> MediaAsset:
    """Generate an animated PNG 'video' driven by the prompt's mood/motion."""
    renderer = SceneRenderer(prompt, seed)
    encoded: List[Tuple[int, int, List[List[Tuple[int, int, int]]]]] = []
    for i in range(max(2, frames)):
        t = i / max(2, frames)
        encoded.append((width, height, renderer.render_frame(t, width, height)))
    apng = encode_apng(encoded, delay_ms=50)
    desc = (f"A {frames}-frame {renderer.mood} '{renderer.motion}' animation "
            f"({width}x{height} APNG)")
    return MediaAsset("video", apng, desc,
                      {"mood": renderer.mood, "motion": renderer.motion,
                       "frames": len(encoded), "width": width, "height": height})


class MediaGenerationCapability(Capability):
    """Generates audio (WAV) and video (APNG) from text prompts."""

    name = "media_generation"
    description = "Creates melodies (WAV) and tiny animations (APNG) from text."
    phase = "perceive"

    def can_handle(self, stimulus: Stimulus, ctx=None) -> bool:
        p = stimulus.text.lower()
        audio_want = re.search(r"\b(play|generate|make|create|compose|sing|hum)\b", p) and \
            re.search(r"\b(song|melody|tone|music|audio|sound|note)s?\b", p)
        video_want = re.search(r"\b(generate|make|create|render|animate|draw)\b", p) and \
            re.search(r"\b(video|animation|animated|clip|movie|gif|scene)s?\b", p)
        return bool(audio_want or video_want)

    def handle(self, stimulus: Stimulus, ctx=None) -> Optional[MediaPercept]:
        p = stimulus.text
        assets: List[MediaAsset] = []
        video_want = re.search(r"\b(video|animation|animated|clip|movie|gif|scene)s?\b", p, re.I)
        audio_want = re.search(r"\b(song|melody|tone|music|audio|sound|note)s?\b", p, re.I)
        if video_want:
            assets.append(video_from_prompt(p))
        elif audio_want:
            assets.append(melody_from_prompt(p))
        if not assets:
            return None
        if ctx is not None:
            ctx.assets.extend(assets)
        return MediaPercept(
            description=f"I created media: " + "; ".join(a.description for a in assets) + ".",
            confidence=0.85, assets=assets,
            attributes={"assets": len(assets)},
        )


# ====================================================================== AVI
AVI_STREAM_HEADER_SIZE = 56   # AVISTREAMHEADER body ('strh' chunk)
AVI_BITMAP_INFO_HEADER_SIZE = 40   # BITMAPINFOHEADER body ('strf' chunk)
AVI_MAIN_HEADER_SIZE = 56     # AVIMAINHEADER body ('avih' chunk)


def _avi_dib_stride(width: int) -> int:
    """Bytes in one 24-bit DIB row of the given width (4-byte aligned)."""
    return (width * 3 + 3) & ~3


def encode_avi(frames: List[List[Tuple[int, int, int]]], frames_per_second: int = 10) -> bytes:
    """Encodes same-size RGB rows into an AVI byte stream (uncompressed DIB).

    Every declared size must match the bytes actually written, otherwise
    decoders lose sync in the header (ffprobe: "tag [0][0][0][0] has size
    ..." and no video stream) — so the accounting is checked before returning.
    """
    if not frames:
        raise ValueError("need at least one frame")
    width, height = len(frames[0][0]), len(frames[0])
    if any(len(f[0]) != width or len(f) != height for f in frames):
        raise ValueError("all frames must share the same size")
    fps = max(1, min(60, frames_per_second))

    frame_bytes = [_avi_frame_data(f) for f in frames]
    frame_size = len(frame_bytes[0])
    movi_size = sum(len(f) + 8 for f in frame_bytes)
    usec_per_frame = 1_000_000 // fps

    # Exact byte accounting: RIFF size = everything after the size field.
    strl_size = (4                                    # "strl"
                 + 8 + AVI_STREAM_HEADER_SIZE         # strh
                 + 8 + AVI_BITMAP_INFO_HEADER_SIZE)   # strf
    hdrl_size = (4                                    # "hdrl"
                 + 8 + AVI_MAIN_HEADER_SIZE           # avih
                 + 8 + strl_size)                     # strl LIST
    idx_size = 8 + len(frame_bytes) * 16
    riff_size = (4                                    # "AVI "
                 + 8 + hdrl_size                      # hdrl LIST
                 + 8 + movi_size + 4                  # movi LIST ("movi" + frames)
                 + idx_size)

    avi = bytearray()
    _ascii(avi, "RIFF")
    avi += struct.pack("<I", riff_size)
    _ascii(avi, "AVI ")

    # hdrl: main header + stream header + format
    _ascii(avi, "LIST")
    avi += struct.pack("<I", hdrl_size)
    _ascii(avi, "hdrl")
    _ascii(avi, "avih")
    avi += struct.pack("<I", AVI_MAIN_HEADER_SIZE)
    avi += struct.pack("<I", usec_per_frame)          # dwMicroSecPerFrame
    avi += struct.pack("<I", frame_size * fps)        # dwMaxBytesPerSec
    avi += struct.pack("<I", 0)                       # dwPaddingGranularity
    avi += struct.pack("<I", 0x10)                    # dwFlags (AVIF_HASINDEX)
    avi += struct.pack("<I", len(frame_bytes))        # dwTotalFrames
    avi += struct.pack("<I", 0)                       # dwInitialFrames
    avi += struct.pack("<I", 1)                       # dwStreams
    avi += struct.pack("<I", frame_size)              # dwSuggestedBufferSize
    avi += struct.pack("<i", width)                   # dwWidth
    avi += struct.pack("<i", height)                  # dwHeight
    avi += struct.pack("<IIII", 0, 0, 0, 0)           # dwReserved

    # strl: stream header + format
    _ascii(avi, "LIST")
    avi += struct.pack("<I", strl_size)
    _ascii(avi, "strl")
    _ascii(avi, "strh")
    avi += struct.pack("<I", AVI_STREAM_HEADER_SIZE)
    _ascii(avi, "vids")
    _ascii(avi, "DIB ")
    avi += struct.pack("<I", 0)                       # dwFlags
    avi += struct.pack("<HH", 0, 0)                   # wPriority, wLanguage
    avi += struct.pack("<I", 0)                       # dwInitialFrames
    avi += struct.pack("<I", 1)                       # dwScale
    avi += struct.pack("<I", fps)                     # dwRate
    avi += struct.pack("<I", 0)                       # dwStart
    avi += struct.pack("<I", len(frame_bytes))        # dwLength
    avi += struct.pack("<I", frame_size)              # dwSuggestedBufferSize
    avi += struct.pack("<i", -1)                      # dwQuality
    avi += struct.pack("<I", 0)                       # dwSampleSize
    avi += struct.pack("<HH", 0, 0)                   # rcFrame (left, top)
    avi += struct.pack("<HH", width, height)          # (right, bottom)

    _ascii(avi, "strf")
    avi += struct.pack("<I", AVI_BITMAP_INFO_HEADER_SIZE)
    avi += struct.pack("<I", AVI_BITMAP_INFO_HEADER_SIZE)  # biSize
    avi += struct.pack("<i", width)                   # biWidth
    avi += struct.pack("<i", height)                  # biHeight (positive: bottom-up rows)
    avi += struct.pack("<HH", 1, 24)                  # biPlanes, biBitCount
    avi += struct.pack("<I", 0)                       # biCompression = BI_RGB
    avi += struct.pack("<I", frame_size)              # biSizeImage
    avi += struct.pack("<III", 0, 0, 0)               # pels per meter + colors
    avi += struct.pack("<I", 0)                       # biClrImportant

    # movi
    _ascii(avi, "LIST")
    avi += struct.pack("<I", movi_size + 4)
    _ascii(avi, "movi")
    for frame in frame_bytes:
        _ascii(avi, "00db")
        avi += struct.pack("<I", len(frame))
        avi += frame

    # idx1 — offsets are relative to the start of the "movi" fourcc.
    _ascii(avi, "idx1")
    avi += struct.pack("<I", len(frame_bytes) * 16)
    offset = 4
    for frame in frame_bytes:
        _ascii(avi, "00db")
        avi += struct.pack("<III", 0x10, offset, len(frame))
        offset += len(frame) + 8

    # Odd-sized frames would need a pad byte; every DIB frame here is a
    # multiple of 4 bytes (rows are padded), so the accounting holds.
    if len(avi) - 8 != riff_size:
        raise RuntimeError(f"AVI size accounting failed: wrote {len(avi) - 8}, declared {riff_size}")
    return bytes(avi)


def _avi_frame_data(frame: List[Tuple[int, int, int]]) -> bytes:
    """One frame as a bottom-up BGR DIB (rows padded to 4 bytes)."""
    width, height = len(frame[0]), len(frame)
    stride = _avi_dib_stride(width)
    data = bytearray(stride * height)
    for y in range(height):
        src = frame[height - 1 - y]  # bottom-up
        for x in range(width):
            r, g, b = src[x]
            o = y * stride + 3 * x
            data[o] = b
            data[o + 1] = g
            data[o + 2] = r
    return bytes(data)


def _ascii(buf: bytearray, text: str) -> None:
    buf += text.encode("ascii")


@dataclass
class AviVideo:
    """A decoded AVI clip: its frames plus the timing they were written with."""

    frames: List[List[Tuple[int, int, int]]]
    frames_per_second: float

    @property
    def width(self) -> int:
        return len(self.frames[0][0]) if self.frames else 0

    @property
    def height(self) -> int:
        return len(self.frames[0]) if self.frames else 0

    @property
    def duration_seconds(self) -> float:
        return len(self.frames) / self.frames_per_second if self.frames_per_second > 0 else 0


def looks_like_avi(data: bytes) -> bool:
    """True when the bytes carry the RIFF/AVI signature."""
    return (len(data) >= 12 and data[0:4] == b"RIFF"
            and data[8:12] == b"AVI ")


class AviDecodeError(ValueError):
    """Raised for non-AVI or unsupported AVI bytes."""


def decode_avi(data: bytes) -> AviVideo:
    """Pure-Python reader for uncompressed AVI files ('00db' DIB frames, 24- or
    32-bit, bottom-up or top-down) — the profile encode_avi writes, so every
    video the mind renders can be read back frame by frame. Compressed codecs
    are refused by name instead of decoded into garbage."""
    if not looks_like_avi(data):
        raise AviDecodeError("not a RIFF/AVI stream")
    state = _AviParseState()
    _avi_walk(data, 12, len(data), state)
    if state.compression != 0:
        raise AviDecodeError(
            f"compressed AVI (codec '{_fourcc(state.compression)}') cannot be read; "
            "only uncompressed DIB video is supported")
    if not state.frames:
        raise AviDecodeError("AVI contains no uncompressed DIB frames")
    if state.rate > 0 and state.scale > 0:
        fps = state.rate / state.scale
    elif state.usec_per_frame > 0:
        fps = 1_000_000.0 / state.usec_per_frame
    else:
        fps = 10
    return AviVideo(state.frames, fps)


class _AviParseState:
    def __init__(self) -> None:
        self.frames: List[List[Tuple[int, int, int]]] = []
        self.width = self.image_height = self.bit_count = self.compression = 0
        self.scale = self.rate = self.usec_per_frame = 0
        self.video_stream = -1
        self.stream_index = -1
        self.format_seen = False

    def on_chunk(self, chunk_id: str, body: bytes) -> None:
        if chunk_id == "avih" and len(body) >= 20:
            self.usec_per_frame = int.from_bytes(body[0:4], "little")
        elif chunk_id == "strh" and len(body) >= 28:
            self.stream_index += 1
            if body[0:4] == b"vids":
                self.video_stream = self.stream_index
                self.scale = int.from_bytes(body[20:24], "little")
                self.rate = int.from_bytes(body[24:28], "little")
        elif (chunk_id == "strf" and len(body) >= 40
              and self.video_stream >= 0 and self.video_stream == self.stream_index):
            self.width = int.from_bytes(body[4:8], "little", signed=True)
            self.image_height = int.from_bytes(body[8:12], "little", signed=True)
            self.bit_count = body[14] | (body[15] << 8)
            self.compression = int.from_bytes(body[16:20], "little")
            self.format_seen = True

    def on_frame(self, body: bytes) -> None:
        if not self.format_seen:
            raise AviDecodeError("AVI frame appeared before the video stream format")
        if self.compression != 0:
            raise AviDecodeError(
                f"compressed AVI (codec '{_fourcc(self.compression)}') cannot be read; "
                "only uncompressed DIB video is supported")
        height = abs(self.image_height)
        if self.width <= 0 or height <= 0:
            raise AviDecodeError("AVI stream format has no frame size")
        self.frames.append(_avi_decode_dib(body, self.width, height,
                                           self.bit_count, self.image_height > 0))


def _avi_walk(data: bytes, start: int, end: int, state: _AviParseState) -> None:
    pos = start
    while pos + 8 <= end:
        chunk_id = data[pos:pos + 4].decode("ascii", errors="replace")
        size = int.from_bytes(data[pos + 4:pos + 8], "little", signed=True)
        if size < 0 or pos + 8 + size > end:
            break  # truncated or corrupt tail: keep what was read so far
        body = pos + 8
        if chunk_id in ("RIFF", "LIST"):
            _avi_walk(data, body + 4, body + size, state)
        elif (len(chunk_id) == 4 and chunk_id[2] == "d"
              and chunk_id[3] in ("b", "c")
              and chunk_id[0].isdigit() and chunk_id[1].isdigit()):
            state.on_frame(data[body:body + size])
        else:
            state.on_chunk(chunk_id, data[body:body + size])
        pos = body + size + (size & 1)


def _avi_decode_dib(dib: bytes, width: int, height: int, bit_count: int,
                    bottom_up: bool) -> List[List[Tuple[int, int, int]]]:
    bytes_per_pixel = {24: 3, 32: 4}.get(bit_count)
    if bytes_per_pixel is None:
        raise AviDecodeError(f"unsupported AVI DIB bit depth {bit_count} (only 24/32-bit)")
    stride = (width * bytes_per_pixel + 3) & ~3
    if len(dib) < stride * height:
        raise AviDecodeError("truncated AVI frame")
    rows: List[List[Tuple[int, int, int]]] = []
    for y in range(height):
        s = (height - 1 - y if bottom_up else y) * stride
        row: List[Tuple[int, int, int]] = []
        for _x in range(width):
            row.append((dib[s + 2], dib[s + 1], dib[s]))
            s += bytes_per_pixel
        rows.append(row)
    return rows


def _fourcc(value: int) -> str:
    return bytes((value & 0xFF, (value >> 8) & 0xFF, (value >> 16) & 0xFF,
                  (value >> 24) & 0xFF)).decode("ascii", errors="replace")


# ====================================================================== WAV
_WAV_FORMAT_PCM = 1
_WAV_FORMAT_FLOAT = 3
_WAV_FORMAT_ALAW = 6
_WAV_FORMAT_MULAW = 7
_WAV_FORMAT_EXTENSIBLE = 0xFFFE


@dataclass
class AudioClip:
    """Decoded WAV: mono samples in [-1, 1] plus the sample rate."""

    samples: List[float]
    sample_rate: int


def decode_wav(data: bytes) -> AudioClip:
    """Reads 8/16/24/32-bit PCM, 32/64-bit float and G.711 A-law / µ-law WAVs
    (mono or stereo and more, downmixed to mono for analysis), including the
    WAVE_FORMAT_EXTENSIBLE headers most modern recorders write."""
    if len(data) < 12 or data[0:4] != b"RIFF":
        raise ValueError("not a RIFF/WAVE stream")
    if data[8:12] != b"WAVE":
        raise ValueError("RIFF file is not a WAVE file")
    pos = 12
    sample_rate = 0
    channels = 1
    bits = 0
    fmt = _WAV_FORMAT_PCM
    samples_chunk: Optional[bytes] = None

    while pos + 8 <= len(data):
        chunk_id = data[pos:pos + 4].decode("ascii", errors="replace")
        # A size with the top bit set is a streaming writer's "until end of
        # file" marker; treat it as running to the end.
        size = int.from_bytes(data[pos + 4:pos + 8], "little", signed=False)
        body = pos + 8
        if chunk_id == "fmt " and size >= 16 and body + 16 <= len(data):
            fmt = int.from_bytes(data[body:body + 2], "little")
            channels = data[body + 2] | (data[body + 3] << 8)
            sample_rate = int.from_bytes(data[body + 4:body + 8], "little")
            bits = data[body + 14] | (data[body + 15] << 8)
            # Extensible: the real format tag is the first two bytes of the SubFormat GUID.
            if fmt == _WAV_FORMAT_EXTENSIBLE and size >= 40 and body + 26 <= len(data):
                fmt = int.from_bytes(data[body + 24:body + 26], "little")
        elif chunk_id == "data":
            samples_chunk = data[body:min(body + size, len(data))]
        # Chunks are word-aligned; a bogus size parks the cursor past the end.
        pos = body + size + (size & 1)

    if samples_chunk is None:
        raise ValueError("WAV has no data chunk")
    if not (1000 <= sample_rate <= 384000):
        raise ValueError(f"implausible WAV sample rate {sample_rate}")
    if not (1 <= channels <= 64):
        raise ValueError(f"implausible WAV channel count {channels}")
    companded = fmt in (_WAV_FORMAT_ALAW, _WAV_FORMAT_MULAW)
    if bits % 8 != 0 or bits < 8 or bits > 64 or (companded and bits != 8):
        raise ValueError(f"unsupported WAV sample size {bits} bits")
    if fmt not in (_WAV_FORMAT_PCM, _WAV_FORMAT_FLOAT, _WAV_FORMAT_ALAW, _WAV_FORMAT_MULAW):
        raise ValueError(f"unsupported WAV format tag {fmt} (only PCM, float and G.711)")

    bytes_per = bits // 8
    frame_count = len(samples_chunk) // (bytes_per * channels)
    samples: List[float] = []
    for frame in range(frame_count):
        total = 0.0
        for ch in range(channels):
            o = (frame * channels + ch) * bytes_per
            total += _wav_read_sample(samples_chunk, o, bits, fmt)
        samples.append(_wav_clamp(total / channels))
    return AudioClip(samples, sample_rate)


def encode_wav(samples: List[float], sample_rate: int, channels: int = 1) -> bytes:
    """Encodes samples as a 16-bit PCM WAV (mono or stereo only)."""
    if channels not in (1, 2):
        raise ValueError("only mono or stereo can be written")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = array.array("h", [max(-32768, min(32767, int(s * 32767))) for s in samples])
        wf.writeframes(frames.tobytes())
    return buf.getvalue()


def _wav_read_sample(data: bytes, offset: int, bits: int, fmt: int) -> float:
    if fmt == _WAV_FORMAT_ALAW:
        return _wav_alaw(data[offset])
    if fmt == _WAV_FORMAT_MULAW:
        return _wav_mulaw(data[offset])
    if fmt == _WAV_FORMAT_FLOAT and bits == 32 and offset + 4 <= len(data):
        return _wav_clamp(struct.unpack_from("<f", data, offset)[0])
    if fmt == _WAV_FORMAT_FLOAT and bits == 64 and offset + 8 <= len(data):
        return _wav_clamp(struct.unpack_from("<d", data, offset)[0])
    if bits == 8:
        return (data[offset] - 128) / 128.0
    if bits == 16 and offset + 2 <= len(data):
        return struct.unpack_from("<h", data, offset)[0] / 32768.0
    if bits == 24 and offset + 3 <= len(data):
        value = data[offset] | (data[offset + 1] << 8) | (data[offset + 2] << 16)
        if value & 0x800000:
            value -= 0x1000000
        return value / 8388608.0
    if bits == 32 and offset + 4 <= len(data):
        return struct.unpack_from("<i", data, offset)[0] / 2147483648.0
    return 0.0


def _wav_alaw(value: int) -> float:
    # G.711 A-law (the classic Sun conversion), scaled to [-1, 1].
    a = value ^ 0x55
    t = (a & 0x0F) << 4
    seg = (a & 0x70) >> 4
    if seg == 0:
        t += 8
    elif seg == 1:
        t += 0x108
    else:
        t += 0x108
        t <<= seg - 1
    return (t if a & 0x80 else -t) / 32768.0


def _wav_mulaw(value: int) -> float:
    # G.711 µ-law (the classic Sun conversion), scaled to [-1, 1].
    u = ~value & 0xFF
    t = ((u & 0x0F) << 3) + 0x84
    t <<= (u & 0x70) >> 4
    return ((0x84 - t) if u & 0x80 else (t - 0x84)) / 32768.0


def _wav_clamp(value: float) -> float:
    return max(-1.0, min(1.0, value)) if math.isfinite(value) else 0.0


# ====================================================================== store
@dataclass
class MediaFileInfo:
    """One file in the media store."""

    name: str
    path: str
    size_bytes: int
    modified_utc: float


_NUMBERED_NAME = re.compile(r"^(.+)-(\d{4,})(\.[^.]*)?$")


class MediaFileStore:
    """The mind's gallery on disk: saves media artifacts under a media
    directory (default ``cognify_media``) with human-friendly names
    (``image-0007-sunset.png``), and lists what is there so she can talk
    about her own creations. Numbering continues from what is already on
    disk, so restarting the mind never overwrites an earlier creation."""

    def __init__(self, directory: str) -> None:
        self._directory = directory if directory and directory.strip() else "cognify_media"
        self._counter = self._highest_existing_number()

    @property
    def directory(self) -> str:
        """The root directory of the store."""
        return self._directory

    @property
    def next_number(self) -> int:
        """The next number a saved file will receive."""
        return self._counter + 1

    def save(self, kind: str, extension: str, data: bytes) -> str:
        """Saves artifact bytes with the right extension; returns the full path."""
        if not data:
            raise ValueError("no bytes to save")
        safe_kind = "".join(ch for ch in (kind or "media")
                            if ch.isalnum() or ch in "-_") or "media"
        extension = extension if extension and extension.strip() else ".bin"
        if not extension.startswith("."):
            extension = "." + extension
        self._counter += 1
        Path(self._directory).mkdir(parents=True, exist_ok=True)
        file_name = f"{safe_kind}-{self._counter:04d}{extension}"
        path = os.path.join(self._directory, file_name)
        with open(path, "wb") as fh:
            fh.write(data)
        return path

    def save_image(self, kind: str, width: int, height: int,
                   rows: List[List[Tuple[int, int, int]]], fmt: str = "png") -> str:
        """Writes an image buffer in the given format (same counter as save)."""
        from .imaging import decode_image, encode_image, extension_of
        data = encode_image(width, height, rows, fmt)
        path = self.save(kind, extension_of(fmt), data)
        # Load it back once: the file must decode.
        decode_image(Path(path).read_bytes())
        return path

    def list_files(self) -> List[str]:
        """Lists saved media files (name + size), newest first."""
        return [f"{f.name} ({f.size_bytes / 1024.0:.0f} KB)" for f in self.list()]

    def list(self) -> List[MediaFileInfo]:
        """Lists saved media files with full details, newest first."""
        root = Path(self._directory)
        if not root.exists():
            return []
        infos = []
        for f in sorted(root.iterdir()):
            if f.is_file():
                stat = f.stat()
                infos.append(MediaFileInfo(f.name, str(f.resolve()), stat.st_size,
                                           stat.st_mtime))
        infos.sort(key=lambda f: (-f.modified_utc, -_media_number(f.name), f.name))
        return infos

    def total_bytes(self) -> int:
        """Bytes used by the files in the store."""
        return sum(f.size_bytes for f in self.list())

    def resolve(self, name_or_path: str) -> str:
        """Resolves a file name (or a path inside the store) to its full path."""
        if not name_or_path or not name_or_path.strip():
            raise FileNotFoundError("no media file name given")
        root = os.path.abspath(self._directory).rstrip(os.sep)
        candidate = (os.path.abspath(name_or_path) if os.path.isabs(name_or_path)
                     else os.path.abspath(os.path.join(root, name_or_path)))
        if not (len(candidate) > len(root)
                and candidate.startswith(root + os.sep)):
            raise FileNotFoundError(
                f"media file '{name_or_path}' is outside the store '{root}'")
        if os.path.isfile(candidate):
            return candidate
        raise FileNotFoundError(f"no media file named '{name_or_path}' in '{root}'")

    def _highest_existing_number(self) -> int:
        root = Path(self._directory)
        if not root.exists():
            return 0
        highest = 0
        for f in root.iterdir():
            if f.is_file():
                number = _media_number(f.name)
                if number > highest:
                    highest = number
        return highest


def _media_number(name: str) -> int:
    match = _NUMBERED_NAME.match(name)
    if not match:
        return -1
    try:
        return int(match.group(2))
    except ValueError:
        return -1


# ====================================================================== intents
_INTENT_FLAGS = re.IGNORECASE

# "generate/create/make/draw/paint an image/picture/photo of X"
_IMAGE_INTENT = re.compile(
    r"\b(?:generate|create|make|draw|paint|render)\s+(?:me\s+)?(?:an?\s+)?"
    r"(?:image|picture|photo|drawing|illustration|portrait|poster|logo|painting|artwork|wallpaper)s?"
    r"\s*(?:of\s+|showing\s+|depicting\s+)?(?P<what>.*)$", _INTENT_FLAGS)

# "draw a cat" (no medium word at all)
_DRAW_INTENT = re.compile(
    r"^\s*(?:please\s+)?(?:can\s+you\s+|could\s+you\s+|would\s+you\s+)?draw\s+(?:me\s+)?"
    r"(?:an?\s+)?(?P<what>.+)$", _INTENT_FLAGS)

# "make a gif of X" / "animate X"
_GIF_INTENT = re.compile(
    r"\b(?:(?:generate|create|make)\s+(?:an?\s+)?"
    r"(?:gif|animated\s+(?:gif|image|picture|sticker)|animation)|animate)"
    r"\s*(?:of\s+|showing\s+)?(?P<what>.*?)(?:\s+for\s+(?P<secs>\d+(?:\.\d+)?)\s*seconds?)?\s*$",
    _INTENT_FLAGS)

# "generate/create/make a video/clip of X (for N seconds)"
_VIDEO_INTENT = re.compile(
    r"\b(?:generate|create|make|render|record)\s+(?:an?\s+)?"
    r"(?:video|clip|movie|film|footage)\s*(?:of\s+|showing\s+)?(?P<what>.*?)"
    r"(?:\s+for\s+(?P<secs>\d+(?:\.\d+)?)\s*seconds?)?\s*$", _INTENT_FLAGS)

# "compose music about X" / "make a song about X"
_MUSIC_INTENT = re.compile(
    r"\b(?:compose|write|make|create|play|sing|perform)\s+(?:me\s+|us\s+)?(?:an?\s+)?"
    r"(?:music|song|melody|tune|lullaby|anthem|track|beat|piece|rhythm|chord\s+progression)\b"
    r"\s*(?:about|of|for|called|named|like|that\s+sounds\s+like)?\s*(?P<what>.*)$", _INTENT_FLAGS)

# "sing happy birthday" — the song is whatever follows the verb.
_SING_INTENT = re.compile(
    r"^\s*(?:please\s+)?(?:can\s+you\s+|could\s+you\s+|would\s+you\s+)?"
    r"sing\s+(?:me\s+|us\s+|something\s+)?(?P<what>.+)$", _INTENT_FLAGS)

# "sing for me" / "play some music" — no subject at all.
_BARE_MUSIC_INTENT = re.compile(
    r"^\s*(?:please\s+)?(?:can\s+you\s+|could\s+you\s+)?"
    r"(?:sing|hum|play\s+(?:some\s+)?music|make\s+music)\s*(?:for\s+me|to\s+me|please|[.!])*\s*$",
    _INTENT_FLAGS)

# "say X" / "speak X" / "read X aloud" — SPEECH GENERATION intent.
# Deliberately strict: the imperative must START the message, so a sentence
# that merely CONTAINS "say" ("... if so say yes and if not say no") stays a
# normal conversational turn instead of hijacking the speech path.
_SPEECH_INTENT = re.compile(
    r"^\s*(?:please\s+)?(?:can\s+you\s+|could\s+you\s+|would\s+you\s+)?"
    r"(?:say|speak|read\s+aloud|read\s+out(?:\s+loud)?|voice|pronounce|repeat)\s+"
    r"(?:the\s+words\s+|this\s*:?\s*|the\s+following\s+|after\s+me\s*:?\s*)?"
    r"(?P<what>.+?)\s*[.!]?\s*$", _INTENT_FLAGS)

# Quoted speech anywhere: 'say "good morning"' mid-sentence.
_QUOTED_SPEECH_INTENT = re.compile(
    r"\b(?:say|speak|repeat|read)\s+(?:the\s+words\s+|this\s*:?\s*)?"
    "[\"\u201c](?P<what>[^\"\u201d]+)[\"\u201d]", _INTENT_FLAGS)

# "make a sound of X" / "generate audio of X" / "synthesize X"
_AUDIO_INTENT = re.compile(
    r"\b(?:make|generate|create|synthesize|produce|play)\s+(?:an?\s+)?"
    r"(?:sound|audio|noise|tone|sfx|sound\s+effects?|beep|ringtone)\b"
    r"\s*(?:of|like|for|about)?\s*(?P<what>.*)$", _INTENT_FLAGS)
_SYNTHESIZE_INTENT = re.compile(
    r"^\s*(?:please\s+)?synthesize\s+(?:an?\s+)?(?P<what>.+)$", _INTENT_FLAGS)

# A size written in the request: "800x600", "1920 × 1080", "640 by 480".
_SIZE_HINT = re.compile(
    r"(?:\b(?:at|in|with|sized?)\s+)?\b(?P<w>\d{2,5})\s*(?:x|\u00d7|\*|by)\s*(?P<h>\d{2,5})\b"
    r"\s*(?:pixels?|px)?", _INTENT_FLAGS)

# Conditional sentences are conversation, not dictation ("... if so say yes").
_CONDITIONAL = re.compile(r"\bif\b", _INTENT_FLAGS)


def _intent_clean(prompt: str) -> str:
    return re.sub(r"^(an?|the)\s+", "", prompt.strip().rstrip(".!?").strip(),
                  flags=_INTENT_FLAGS).strip()


def _strip_address(text: str, mind_name: Optional[str]) -> str:
    body = text
    if mind_name:
        name = mind_name.strip()
        if (len(body) > len(name) + 1 and body.lower().startswith(name.lower())
                and _is_punctuation(body[len(name)])):
            body = body[len(name) + 1:].lstrip()
    if body.lower().startswith("please "):
        body = body[7:]
    return body


def _is_punctuation(ch: str) -> bool:
    return bool(ch) and not ch.isalnum() and not ch.isspace()


def _quoted_speech(text: str) -> Optional[str]:
    match = _QUOTED_SPEECH_INTENT.match("say " + text)
    return match.group("what") if match else None


def _intent_finish(match: "re.Match", media_type: str, style: str, seconds: float,
                   fallback_to_whole_text: bool = False,
                   fallback_prompt: Optional[str] = None) -> Optional[Dict[str, Any]]:
    what = match.group("what") or ""
    if not what.strip():
        if fallback_to_whole_text:
            return {"prompt": _intent_clean(match.group(0)), "type": media_type,
                    "seconds": seconds, "style": style}
        if fallback_prompt is None:
            return None
        return {"prompt": fallback_prompt, "type": media_type,
                "seconds": seconds, "style": style}
    return {"prompt": _intent_clean(what), "type": media_type,
            "seconds": seconds, "style": style}


def _intent_seconds(match: "re.Match", fallback: float) -> float:
    group = match.group("secs")
    if group:
        try:
            return float(group)
        except ValueError:
            return fallback
    return fallback


def match_generation_intent(text: str, mind_name: Optional[str] = None,
                            default_seconds: float = 0.0) -> Optional[Dict[str, Any]]:
    """Classifies a sentence as a media generation intent.

    Returns {'prompt', 'type', 'seconds', 'style'} with the user's casing
    kept, or None for conversation. type is one of image/gif/video/audio/
    speech. Public so hosts and tests can preview what the mind would do
    with a request (mirrors the C# MediaGenerationModule.MatchIntent).
    """
    if not text or not text.strip():
        return None
    body = _strip_address(text.strip(), mind_name)
    if not body:
        return None

    image = _IMAGE_INTENT.search(body)
    if image:
        return _intent_finish(image, "image", "", 0.0, fallback_prompt="an abstract scene")

    gif = _GIF_INTENT.search(body)
    if gif:
        return _intent_finish(gif, "gif", "", _intent_seconds(gif, default_seconds),
                              fallback_prompt="a gentle animation")

    video = _VIDEO_INTENT.search(body)
    if video:
        return _intent_finish(video, "video", "", _intent_seconds(video, default_seconds),
                              fallback_prompt="a gentle animation")

    if _BARE_MUSIC_INTENT.match(body):
        return {"prompt": _intent_clean(body), "type": "audio", "seconds": 0.0,
                "style": "music"}

    music = _MUSIC_INTENT.search(body)
    if music:
        return _intent_finish(music, "audio", "music", 0.0, fallback_to_whole_text=True)

    sing = _SING_INTENT.match(body)
    if sing:
        return _intent_finish(sing, "audio", "music", 0.0)

    if not _CONDITIONAL.search(body):
        speech = _SPEECH_INTENT.match(body)
        if speech:
            what = speech.group("what")
            quoted = _quoted_speech(what)
            return {"prompt": _intent_clean(quoted or what), "type": "speech",
                    "seconds": 0.0, "style": ""}

    quoted_speech = _QUOTED_SPEECH_INTENT.search(body)
    if quoted_speech:
        return {"prompt": _intent_clean(quoted_speech.group("what")), "type": "speech",
                "seconds": 0.0, "style": ""}

    audio = _AUDIO_INTENT.search(body)
    if audio:
        return _intent_finish(audio, "audio", "", 0.0, fallback_to_whole_text=True)

    synthesize = _SYNTHESIZE_INTENT.match(body)
    if synthesize:
        return _intent_finish(synthesize, "audio", "", 0.0)

    draw = _DRAW_INTENT.match(body)
    if draw:
        return _intent_finish(draw, "image", "", 0.0)

    return None


def parse_size_hint(prompt: str) -> Optional[Tuple[int, int]]:
    """Parses a size written in the prompt ("800x600"); None when absent or
    implausible."""
    if not prompt or not prompt.strip():
        return None
    match = _SIZE_HINT.search(prompt)
    if not match:
        return None
    width = int(match.group("w"))
    height = int(match.group("h"))
    if width < 16 or height < 16 or width > 8192 or height > 8192:
        return None
    return (width, height)


def without_size_hint(prompt: str) -> str:
    """Prompt with the size hint removed ("a cat at 800x600" -> "a cat")."""
    return _SIZE_HINT.sub(" ", prompt).replace("  ", " ").strip()
