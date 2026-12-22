"""Native watching, step 1 — getting the pixels (never frame files).

Mirrors the C# VideoSources: ``.rawvid`` is the toolkit's own minimal
container (header line "COGNIFY-RAWVID width height fps" + raw gray bytes,
width×height per frame). For any ffmpeg-readable container the module pipes
the file through a stock ffmpeg process that emits raw gray pixels on
stdout — Cognify reads the stream directly; ffmpeg only DEMUXES/decodes and
no frame is ever written to disk.
"""

import shutil
import subprocess
from typing import List, Optional

_MAGIC = "COGNIFY-RAWVID"


class GrayVideo:
    """A decoded video: gray frames (row-major 0..255) at fixed size."""

    def __init__(self, frames: List[bytes], width: int, height: int, fps: float):
        self.frames = frames
        self.width = width
        self.height = height
        self.fps = fps

    @property
    def duration_seconds(self) -> float:
        return len(self.frames) / self.fps if self.fps else 0.0


def read_raw_vid(data: bytes) -> GrayVideo:
    nl = data.find(b"\n")
    if nl <= 0:
        raise ValueError("not a .rawvid: missing header line")
    header = data[:nl].decode("ascii", errors="strict").strip()
    parts = header.split()
    if len(parts) != 4 or parts[0] != _MAGIC:
        raise ValueError(f"not a .rawvid: header must be '{_MAGIC} width height fps'")
    try:
        w, h = int(parts[1]), int(parts[2])
        fps = float(parts[3])
    except ValueError as exc:
        raise ValueError("not a .rawvid: bad width/height/fps") from exc
    if w <= 0 or h <= 0:
        raise ValueError("not a .rawvid: bad width/height/fps")

    frame_bytes = w * h
    body = data[nl + 1:]
    count = len(body) // frame_bytes
    if count <= 0:
        raise ValueError("not a .rawvid: no complete frames")
    frames = [body[f * frame_bytes:(f + 1) * frame_bytes] for f in range(count)]
    return GrayVideo(frames, w, h, fps)


def write_raw_vid(frames: List[bytes], width: int, height: int, fps: float) -> bytes:
    out = bytearray()
    out += f"{_MAGIC} {width} {height} {fps:.6g}\n".encode("ascii")
    for f in frames:
        if len(f) != width * height:
            raise ValueError("every frame must be width×height gray bytes")
        out += f
    return bytes(out)


def open_video(path: str) -> GrayVideo:
    """Reads a .rawvid container (or falls back to the ffmpeg pipe)."""
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"no such media file: {path}") from exc
    if path.lower().endswith(".rawvid"):
        return read_raw_vid(data)
    video = _ffmpeg_decode(path)
    if video is None:
        raise ValueError(
            f"cannot decode '{path}': ffmpeg not found and not a .rawvid")
    return video


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _ffmpeg_decode(path: str, width: int = 32, height: int = 32,
                   fps: float = 2.0, max_frames: int = 128) -> Optional[GrayVideo]:
    """Any container → gray frames via the ffmpeg pipe (None if absent)."""
    if not ffmpeg_available():
        return None
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", path,
             "-vf", f"scale={width}:{height},format=gray,fps={fps}",
             "-frames:v", str(max_frames), "-f", "rawvideo", "-"],
            capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    data = proc.stdout
    frame_bytes = width * height
    if len(data) < frame_bytes:
        return None
    count = len(data) // frame_bytes
    return GrayVideo([data[f * frame_bytes:(f + 1) * frame_bytes]
                      for f in range(count)], width, height, fps)


def ffmpeg_decode_audio(path: str, rate: int = 16000):
    """Any container's audio → PCM MonoSignal via the ffmpeg pipe."""
    if not ffmpeg_available():
        return None
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", path,
             "-vn", "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1",
             "-ar", str(rate), "-"],
            capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    data = proc.stdout
    if len(data) < 4:
        return None
    import struct
    samples = [struct.unpack("<h", data[i:i + 2])[0] / 32768.0
               for i in range(0, len(data) - 1, 2)]
    from cognify.senses.wav_reader import MonoSignal
    return MonoSignal(samples, rate)
