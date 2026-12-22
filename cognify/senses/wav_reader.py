"""Native hearing, step 1 — a dependency-free RIFF/WAVE reader.

Parses real PCM audio (8/16/24/32-bit integer and 32-bit IEEE float, any
channel count) into a mono sample stream: channels are averaged. The
"listen without converting to text" contract: bytes in, samples out — no
speech recognition ever runs. Mirrors the C# WavReader.
"""

import struct

_MAGIC_RIFF = b"RIFF"


class MonoSignal:
    """One parsed clip: mono samples in -1..1 and its sample rate."""

    def __init__(self, samples, sample_rate):
        self.samples = samples
        self.sample_rate = sample_rate

    @property
    def duration_seconds(self) -> float:
        return len(self.samples) / self.sample_rate if self.sample_rate else 0.0


def read_wav(data: bytes) -> MonoSignal:
    """Parses WAV bytes into a mono signal; raises ValueError for anything
    that is not a supported PCM/float WAV."""
    if data is None or len(data) < 44:
        raise ValueError("not a WAV file: too short")
    if data[:4] != _MAGIC_RIFF:
        raise ValueError("not a WAV file: missing RIFF header")

    pos, fmt, channels, bits, sample_rate, payload = 12, None, 0, 0, 0, None
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        size = struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = pos + 8
        size = min(size, len(data) - body)
        if cid == b"fmt ":
            fmt, channels = struct.unpack("<HH", data[body:body + 4])
            sample_rate = struct.unpack("<I", data[body + 4:body + 8])[0]
            bits = struct.unpack("<H", data[body + 14:body + 16])[0]
        elif cid == b"data":
            payload = data[body:body + size]
        pos = body + size + (size & 1)

    if payload is None or channels == 0 or sample_rate == 0 or bits == 0:
        raise ValueError("not a WAV file: missing fmt or data chunk")
    is_float = fmt in (3, 0xFFFE)
    if fmt != 1 and not (is_float and bits == 32):
        raise ValueError(f"unsupported WAV format tag {fmt} (need PCM or IEEE float)")

    frame_bytes = bits // 8 * channels
    if frame_bytes == 0 or len(payload) < frame_bytes:
        raise ValueError("WAV data chunk too small for its format")

    frames = len(payload) // frame_bytes
    samples = []
    for f in range(frames):
        acc = 0.0
        for ch in range(channels):
            o = f * frame_bytes + ch * (bits // 8)
            chunk = payload[o:o + bits // 8]
            if bits == 8:
                v = (chunk[0] - 128) / 127.0
            elif bits == 16:
                v = struct.unpack("<h", chunk)[0] / 32768.0
            elif bits == 24:
                raw = (chunk[2] << 24) | (chunk[1] << 16) | (chunk[0] << 8)
                v = (raw >> 8) / 8388608.0
                if v > 1.0:
                    v -= 2.0
            else:
                if is_float:
                    v = struct.unpack("<f", chunk)[0]
                else:
                    v = struct.unpack("<i", chunk)[0] / 2147483648.0
            acc += v
        samples.append(acc / channels)
    return MonoSignal(samples, sample_rate)


def write_wav(samples, sample_rate: int = 16000) -> bytes:
    """Builds a 16-bit mono WAV byte array (test generator + round trip)."""
    out = bytearray()
    out += b"RIFF"
    data_bytes = len(samples) * 2
    out += struct.pack("<I", 36 + data_bytes)
    out += b"WAVEfmt "
    out += struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16)
    out += b"data"
    out += struct.pack("<I", data_bytes)
    for s in samples:
        v = max(-32768, min(32767, int(round(s * 32767))))
        out += struct.pack("<h", v)
    return bytes(out)
