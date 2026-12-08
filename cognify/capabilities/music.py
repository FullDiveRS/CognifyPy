"""Music generation: structured multi-voice composition, WAV + MIDI rendering.

A faithful port of the C# ``Cognify.Music`` pack: a prompt (mood, tempo, key)
becomes a plan (intro/verse/chorus/outro, a mood chord progression, a melody
walking chord tones with rhythm patterns, bass + arpeggio voices), then a
16-bit PCM WAV through its own synth voices and a Type-1 Standard MIDI File
any player can open. Same seed, same song.
"""
from __future__ import annotations

import math
import random
import re
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..core.stimulus import Stimulus
from .base import Capability, Percept

_TRIGGERS = re.compile(
    r"\b(compose|song|melody|music|tune|jingle|theme|soundtrack|chord|hum|beat)\b", re.I)

# name -> (scale steps, quality, progression degrees, tempo)
_MOODS: Dict[str, tuple] = {
    "happy": ((0, 2, 4, 5, 7, 9, 11), "maj", (0, 4, 5, 3), 118),
    "sad": ((0, 2, 3, 5, 7, 8, 10), "min", (0, 5, 2, 6), 72),
    "epic": ((0, 2, 3, 5, 7, 8, 10), "min", (0, 6, 5, 6), 96),
    "calm": ((0, 2, 4, 5, 7, 9, 11), "maj", (0, 3, 5, 4), 84),
    "energetic": ((0, 2, 4, 5, 7, 9, 11), "maj", (0, 4, 3, 4), 132),
}

_RHYTHMS = (
    (0, 0, 1, 1, 2, 0, 3, 0, 3, 1),      # (start, length) pairs flattened
    (0, 1, 1, 0, 2, 1, 3, 1, 4, 0),
    (0, 0, 1, 0, 2, 1, 3, 0, 3, 1),
)

_PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


@dataclass
class NoteEvent:
    """One note: start/duration in beats from the piece start, MIDI pitch, voice."""

    start: float
    duration: float
    pitch: int
    voice: str


@dataclass
class Composition:
    """A full composed piece."""

    key: str
    mood: str
    tempo: int
    sections: List[str]
    chords: List[str]
    notes: List[NoteEvent]
    bars: int
    seed: int

    def describe(self) -> str:
        chords = ", ".join(dict.fromkeys(self.chords[:8]))
        return (f"A {self.mood} piece in {self.key}, {self.tempo} BPM, "
                f"{self.bars} bars across {' → '.join(self.sections)}; "
                f"chords: {chords}.")


def pitch_name_to_semitone(name: str) -> int:
    try:
        return _PITCH_NAMES.index(name)
    except ValueError:
        return 0


def pitch_name(midi: int) -> str:
    return _PITCH_NAMES[midi % 12]


def compose(prompt: str, seed: int = 7) -> Composition:
    """Composes a piece from a text prompt (deterministic for a seed)."""
    rng = random.Random(seed)
    lowered = prompt.lower()
    mood = next((m for m in _MOODS if m in lowered), None)
    if mood is None:
        if any(w in lowered for w in ("rain", "loss", "cry", "melanchol", "slow")):
            mood = "sad"
        elif any(w in lowered for w in ("fast", "dance", "workout", "run")):
            mood = "energetic"
        else:
            mood = "happy"
    steps_scale, quality, progression, tempo = _MOODS[mood]

    tempo_match = re.search(r"(\d{2,3})\s*bpm", lowered)
    if tempo_match:
        tempo = max(40, min(200, int(tempo_match.group(1))))
    key_match = re.search(r"\bin ([a-g])(#?)\s*(maj|min)", lowered)
    minor = quality == "min"
    if key_match:
        key = key_match.group(1).upper() + key_match.group(2)
        minor = key_match.group(3).startswith("min")
    else:
        key = rng.choice(("C", "G", "D", "A", "E", "F"))
    steps = (0, 2, 3, 5, 7, 8, 10) if minor else (0, 2, 4, 5, 7, 9, 11)
    base_note = pitch_name_to_semitone(key)

    sections = (("intro", 2), ("verse", 4), ("chorus", 4), ("outro", 2))
    bars = sum(count for _, count in sections)
    notes: List[NoteEvent] = []
    chords: List[str] = []
    beat = 0.0
    for section, section_bars in sections:
        for bar in range(section_bars):
            degree = progression[bar % len(progression)]
            root_midi = 48 + base_note + steps[degree]
            third = steps[degree] + (3 if minor else 4)
            chords.append(pitch_name(root_midi) + ("min" if minor else "maj"))
            chord_pitches = (root_midi, root_midi + third, steps[degree] + 7 + 48 + base_note)

            notes.append(NoteEvent(beat, 4.0, root_midi - 12, "chords"))
            notes.append(NoteEvent(beat, 2.0, root_midi - 12, "bass"))
            notes.append(NoteEvent(beat + 2.0, 2.0, root_midi - 5, "bass"))
            if section == "chorus":
                for k in range(8):
                    notes.append(NoteEvent(beat + k * 0.5, 0.45,
                                           chord_pitches[k % 3] + 12, "arp"))
            rhythm = rng.choice(_RHYTHMS)
            last_pitch: Optional[int] = None
            for r in range(0, len(rhythm) - 1, 2):
                offset = float(rhythm[r])
                length = max(0.5, rhythm[r + 1])
                if section == "intro" and offset > 2.0:
                    continue
                roll = rng.random()
                if roll < 0.55:
                    pitch = chord_pitches[rng.randrange(3)] + 12
                elif last_pitch is not None:
                    pitch = max(48, min(84, last_pitch + rng.choice((-2, -1, 1, 2))))
                else:
                    pitch = 60 + rng.choice(steps) + base_note - 12
                notes.append(NoteEvent(beat + offset, length * 0.9, pitch, "melody"))
                last_pitch = pitch
            beat += 4.0

    return Composition(key + (" min" if minor else " maj"), mood, tempo,
                       [name for name, _ in sections], chords, notes, bars, seed)


def render_wav(piece: Composition, rate: int = 22050) -> bytes:
    """Renders the piece to 16-bit mono PCM WAV with soft synth voices."""
    seconds_per_beat = 60.0 / piece.tempo
    total = max(n.start + n.duration for n in piece.notes) * seconds_per_beat + 1.0
    n_samples = int(total * rate)
    mix = [0.0] * n_samples
    voices = {
        "melody": (0.30, (1.0, 0.25, 0.1), 0.01, 0.05),
        "chords": (0.16, (1.0, 0.3, 0.12), 0.15, 0.3),
        "bass": (0.26, (1.0, 0.2), 0.01, 0.08),
    }
    for note in piece.notes:
        freq = 440.0 * (2.0 ** ((note.pitch - 69) / 12.0))
        start_s = note.start * seconds_per_beat
        dur_s = note.duration * seconds_per_beat
        amp, harmonics, attack, release = voices.get(note.voice, (0.14, (1.0, 0.15), 0.005, 0.03))
        start_i = max(0, int(start_s * rate))
        end_i = min(n_samples, int((start_s + dur_s) * rate))
        span = end_i - start_i
        if span <= 0:
            continue
        attack_n = max(1, int(attack * rate))
        release_n = max(1, int(release * rate))
        for i in range(span):
            t = i / rate
            if i < attack_n:
                env = i / attack_n
            elif i > span - release_n:
                env = max(0.0, (span - i) / release_n)
            else:
                env = 1.0
            value = 0.0
            for k, h in enumerate(harmonics):
                value += h * math.sin(2.0 * math.pi * freq * (k + 1) * t)
            mix[start_i + i] += amp * env * value

    peak = max(1e-6, max(abs(v) for v in mix))
    scale = 0.85 / peak
    frames = bytearray()
    for v in mix:
        scaled = max(-1.0, min(1.0, v * scale))
        frames += struct.pack("<h", int(scaled * 32767))

    header = (
        b"RIFF", struct.pack("<I", 36 + n_samples * 2), b"WAVE", b"fmt ",
        struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16),
        b"data", struct.pack("<I", n_samples * 2),
    )
    out = bytearray()
    for chunk in header:
        out += chunk
    out += frames
    return bytes(out)


def _write_var_len(value: int) -> bytes:
    if value < 0x80:
        return bytes((value,))
    out = bytearray()
    while value > 0:
        out.insert(0, 0x80 | (value & 0x7F))
        value >>= 7
    out[-1] &= 0x7F
    return bytes(out)


def _write_track(events: List[tuple]) -> bytes:
    body = bytearray()
    last = 0
    for tick, data in events:
        body += _write_var_len(max(0, tick - last))
        body += data
        last = tick
    body += _write_var_len(0) + b"\xff\x2f\x00"   # end of track
    return b"MTrk" + struct.pack("<I", len(body)) + bytes(body)


def render_midi(piece: Composition) -> bytes:
    """Renders the piece as a Type-1 Standard MIDI File (480 ticks/beat)."""
    ticks_per_beat = 480
    tracks: List[tuple] = []
    for note in piece.notes:
        track = {"melody": 0, "arp": 1}.get(note.voice, 2)
        tracks.append((track, note.start, note.start + note.duration,
                       max(0, min(127, note.pitch))))
    micros_per_beat = round(60_000_000 / piece.tempo)
    tempo_events = [
        (0, bytes((0xFF, 0x51, 0x03,
                   (micros_per_beat >> 16) & 0xFF,
                   (micros_per_beat >> 8) & 0xFF,
                   micros_per_beat & 0xFF))),
        (0, piece.key[:8].encode("ascii")),
    ]
    out = bytearray(b"MThd" + struct.pack("<IHHH", 6, 1, 4, ticks_per_beat))
    out += _write_track(tempo_events)
    for track in range(3):
        events: List[tuple] = []
        for t_track, start, end, pitch in tracks:
            if t_track != track:
                continue
            events.append((round(start * ticks_per_beat), bytes((0x90, pitch, 80))))
            events.append((round(end * ticks_per_beat), bytes((0x80, pitch, 0))))
        events.sort(key=lambda e: e[0])
        out += _write_track(events)
    return bytes(out)


class MusicCapability(Capability):
    """Composes structured multi-voice pieces and renders WAV + MIDI assets."""

    name = "music"
    description = "Composes a piece (mood → structure → voices) and renders WAV + MIDI."
    phase = "perceive"

    def can_handle(self, stimulus: Stimulus, ctx: Any = None) -> bool:
        text = stimulus.text or ""
        if not text or not _TRIGGERS.search(text):
            return False
        lowered = text.lower()
        return not any(w in lowered for w in ("stop", "silence", "mute"))

    def handle(self, stimulus: Stimulus, ctx: Any = None) -> Optional[Percept]:
        text = stimulus.text or ""
        if not text or not _TRIGGERS.search(text):
            return None
        seed = stimulus.meta.get("seed", 7)
        try:
            seed = int(seed)
        except (TypeError, ValueError):
            seed = 7
        piece = compose(text, seed)
        wav = render_wav(piece)
        midi = render_midi(piece)
        if ctx is not None:
            ctx.scratch["music.composition"] = piece
            ctx.scratch["music.wav"] = wav
            ctx.scratch["music.midi"] = midi
        return Percept(
            modality="music",
            description=(piece.describe()
                         + f" I rendered it as {len(wav)} bytes of 16-bit WAV and a "
                           f"{len(midi)}-byte MIDI file (seed {piece.seed})."),
            confidence=0.7,
            attributes={"composition": piece, "wav": wav, "midi": midi},
        )
