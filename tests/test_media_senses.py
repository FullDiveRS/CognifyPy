"""Round 9 — native media senses (python mirror).

The mind hears real waveforms (WAV parsed directly, spectral tokens, never
transcribed) and watches real videos (frames streamed in memory via
.rawvid — never cut into frame files), binding both to captions through
trained MediaSenseBook entries.
"""

from __future__ import annotations

import math

import pytest

from cognify import MindBuilder
from cognify.senses import MediaSenseBook
from cognify.senses import audio_signal, visual_signal
from cognify.senses import wav_reader, video_sources


def small_mind():
    return (MindBuilder("Senses")
            .with_memory()
            .with_reasoning()
            .with_emotions()
            .build())


def write_sine_wav(path: Path, hz: float, seconds: float = 1.0) -> str:
    rate = 8000
    n = int(rate * seconds)
    samples = [0.5 * math.sin(2 * math.pi * hz * i / rate) for i in range(n)]
    path.write_bytes(wav_reader.write_wav(samples, rate))
    return str(path)


def write_noise_wav(path: Path, seed: int, seconds: float = 1.0) -> str:
    import random
    rate = 8000
    n = int(rate * seconds)
    rng = random.Random(seed)
    samples = [rng.random() * 1.6 - 0.8 for _ in range(n)]
    path.write_bytes(wav_reader.write_wav(samples, rate))
    return str(path)


def write_raw_vid(path: Path, width: int, height: int, fps: float,
                  moving_bar: bool, frames: int = 8) -> str:
    fs = []
    for f in range(frames):
        frame = bytearray(width * height)
        for y in range(height):
            for x in range(width):
                if moving_bar:
                    bar_x = (f * 4) % (width + 8) - 4
                    frame[y * width + x] = 240 if bar_x <= x < bar_x + 4 else 20
                else:
                    frame[y * width + x] = 220 if (x // 4 + y // 4) % 2 == 0 else 40
        fs.append(bytes(frame))
    path.write_bytes(video_sources.write_raw_vid(fs, width, height, fps))
    return str(path)


def test_wav_reader_round_trips_synthetic_pcm(tmp_path):
    path = write_sine_wav(tmp_path / "sine.wav", 440, 0.5)
    sig = wav_reader.read_wav(open(path, "rb").read())
    assert sig.sample_rate == 8000
    assert len(sig.samples) == 4000
    assert 0.4 < max(sig.samples) < 0.6
    assert abs(sig.duration_seconds - 0.5) < 1e-9


def test_wav_reader_rejects_garbage():
    with pytest.raises(ValueError):
        wav_reader.read_wav(b"\x01\x02\x03")


def test_mind_learns_a_sound_and_recognizes_it_natively(tmp_path):
    beep = write_sine_wav(tmp_path / "beep.wav", 440)
    noise = write_noise_wav(tmp_path / "static.wav", 7)

    mind = small_mind()
    mind.media_directory = str(tmp_path)
    mind.train_all([
        "#sound beep.wav = a clear repeating beep tone",
        "#sound static.wav = harsh white noise static",
    ])
    assert mind.senses.count == 2

    heard = mind.hear_file(beep)
    assert heard is not None and "beep" in heard and "knows" in heard
    heard_noise = mind.hear_file(noise)
    assert heard_noise is not None and "static" in heard_noise

    chirp = write_sine_wav(tmp_path / "chirp.wav", 2500)
    heard_chirp = mind.hear_file(chirp)
    assert heard_chirp is not None and "unfamiliar" in heard_chirp


def test_native_audio_signature_separates_tone_from_noise(tmp_path):
    """The direct tokenizer check behind the recognition test."""
    tone = audio_signal.tokenize(
        wav_reader.read_wav(open(write_sine_wav(tmp_path / "t.wav", 440), "rb").read()))
    noise = audio_signal.tokenize(
        wav_reader.read_wav(open(write_noise_wav(tmp_path / "n.wav", 3), "rb").read()))
    assert audio_signal.cosine(tone.vector, noise.vector) < 0.72
    same = audio_signal.tokenize(
        wav_reader.read_wav(open(write_sine_wav(tmp_path / "t2.wav", 440), "rb").read()))
    assert audio_signal.cosine(tone.vector, same.vector) > 0.72


def test_native_audio_never_produces_a_transcription(tmp_path):
    """Hearing is signature matching — the mind never converts sound to text."""
    beep = write_sine_wav(tmp_path / "beep2.wav", 600)
    mind = small_mind()
    mind.media_directory = str(tmp_path)
    mind.train_all(["#sound beep2.wav = a soft tone"])
    heard = mind.hear_file(beep)
    assert heard is not None
    assert "tone" in heard
    # The binding itself carries no words-from-sound — only trained captions.
    assert mind.senses.recognize("sound", [0.0]) is None


def test_mind_learns_a_video_and_recognizes_it_natively(tmp_path):
    walk = write_raw_vid(tmp_path / "walk.rawvid", 32, 24, 2, moving_bar=True)
    still = write_raw_vid(tmp_path / "still.rawvid", 32, 24, 2, moving_bar=False)

    mind = small_mind()
    mind.media_directory = str(tmp_path)
    mind.train_all([
        "#video walk.rawvid = a bright bar walking across the frame",
        "#video still.rawvid = a motionless checkerboard wall",
    ])
    assert mind.senses.count == 2

    saw = mind.watch_file(walk)
    assert saw is not None and "walking" in saw
    saw_still = mind.watch_file(still)
    assert saw_still is not None and "checkerboard" in saw_still


def test_unfamiliar_video_is_reported_as_unfamiliar(tmp_path):
    flicker = write_raw_vid(tmp_path / "flicker.rawvid", 32, 24, 2, moving_bar=True)
    mind = small_mind()
    mind.media_directory = str(tmp_path)
    mind.train_all(["#video other.rawvid = a motionless checkerboard wall"])
    saw = mind.watch_file(flicker)
    assert saw is not None and "unfamiliar" in saw


def test_sense_book_snapshot_round_trips():
    book = MediaSenseBook()
    assert book.add("sound", "a chime", [0.1, 0.9, 0.5, 0.2, 0.3])
    lines = book.snapshot()
    restored = MediaSenseBook()
    restored.restore(lines)
    assert restored.count == 1
    hit = restored.recognize("sound", [0.1, 0.9, 0.5, 0.2, 0.31])
    assert hit is not None and hit[0] == "a chime"
    assert restored.recognize("sound", [0.0]) is None
