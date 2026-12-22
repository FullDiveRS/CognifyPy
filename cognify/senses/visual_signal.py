"""Native watching, step 2 — frame stream → recognition signature.

Mirrors the C# VisualSignalTokenizer: per-frame block means (8×8) + motion
energy vs the previous frame, pooled per second; a SHARED deterministic
scene codebook (fit on synthetic reference seconds: flat levels,
checkerboards, moving bars, flicker, gradient) quantizes the per-second
vectors; the signature is the scene-word histogram plus mean motion, its
spread and mean brightness.
"""

import math
from typing import List, Optional

from cognify.senses.audio_signal import _kmeans, cosine  # shared helpers

CODEBOOK_SIZE = 16
BLOCKS = 64
SIGNATURE_LENGTH = CODEBOOK_SIZE + 3


class ClipSignature:
    """The tokenized clip: signature vector + second count + duration."""

    def __init__(self, vector: List[float], second_count: int, duration_seconds: float):
        self.vector = vector
        self.second_count = second_count
        self.duration_seconds = duration_seconds


def frame_vectors(video) -> List[List[float]]:
    """Per-frame summaries: [64 block means, motion, brightness]."""
    w, h = video.width, video.height
    out: List[List[float]] = []
    prev: Optional[List[float]] = None
    for frame in video.frames:
        blocks = [0.0] * BLOCKS
        for by in range(8):
            for bx in range(8):
                x0, x1 = bx * w // 8, (bx + 1) * w // 8
                y0, y1 = by * h // 8, (by + 1) * h // 8
                acc = count = 0
                for y in range(y0, max(y1, y0 + 1)):
                    row = y * w
                    for x in range(x0, max(x1, x0 + 1)):
                        acc += frame[row + x]
                        count += 1
                blocks[by * 8 + bx] = acc / count / 255.0 if count else 0.0

        brightness = sum(blocks) / BLOCKS
        motion = 0.0
        if prev is not None:
            motion = sum(abs(blocks[i] - prev[i]) for i in range(BLOCKS)) / BLOCKS

        out.append(blocks + [motion, brightness])
        prev = blocks
    return out


def per_second_vectors(video) -> List[List[float]]:
    """Per-second pooled vectors (mirror of the C# pooling)."""
    fvs = frame_vectors(video)
    fps = max(1, round(video.fps)) if video.fps else 1
    seconds: List[List[float]] = []
    for start in range(0, len(fvs), fps):
        chunk = fvs[start:start + fps]
        acc = [0.0] * (BLOCKS + 2)
        for v in chunk:
            for i in range(len(acc)):
                acc[i] += v[i]
        seconds.append([a / len(chunk) for a in acc])
    return seconds


def _make_second(blocks: List[float], motion: float, brightness: float) -> List[float]:
    return list(blocks) + [motion, brightness]


def _reference_seconds() -> List[List[float]]:
    refs: List[List[float]] = []
    for level in (0.05, 0.3, 0.6, 0.95):
        refs.append(_make_second([level] * BLOCKS, 0.0, level))
    for phase in (0, 1):
        checker = [0.85 if (bx + by + phase) % 2 == 0 else 0.15
                   for by in range(8) for bx in range(8)]
        refs.append(_make_second(checker, 0.0, sum(checker) / BLOCKS))
    for pos in range(4):
        frame = [0.0] * BLOCKS
        for by in range(8):
            for bx in range(pos, pos + 2):
                frame[by * 8 + min(bx, 7)] = 0.95
        refs.append(_make_second(frame, 0.12 + 0.08 * pos, 0.1))
    refs.append(_make_second([0.5] * BLOCKS, 0.25, 0.5))
    refs.append(_make_second([0.35] * BLOCKS, 0.05, 0.35))
    grad = [(bx + 1) / 8.0 for by in range(8) for bx in range(8)]
    refs.append(_make_second(grad, 0.0, sum(grad) / BLOCKS))
    return refs


_SHARED_CENTROIDS: Optional[List[List[float]]] = None


def _shared_centroids() -> List[List[float]]:
    global _SHARED_CENTROIDS
    if _SHARED_CENTROIDS is None:
        _, cents = _kmeans(_reference_seconds(), CODEBOOK_SIZE)
        _SHARED_CENTROIDS = cents
    return _SHARED_CENTROIDS


def _assign(points, centroids) -> List[int]:
    out = []
    for pt in points:
        best, best_d = 0, float("inf")
        for c, cen in enumerate(centroids):
            d = sum((pt[i] - cen[i]) ** 2 for i in range(len(pt)))
            if d < best_d:
                best_d, best = d, c
        out.append(best)
    return out


def tokenize(video) -> ClipSignature:
    """Gray frame stream → recognition signature."""
    seconds = per_second_vectors(video)
    assignments = _assign(seconds, _shared_centroids())

    hist = [0.0] * CODEBOOK_SIZE
    for a in assignments:
        hist[a] += 1.0
    norm = max(1, len(assignments))
    hist = [h / norm for h in hist]

    n = max(1, len(seconds))
    mean_motion = sum(v[BLOCKS] for v in seconds) / n
    mean_motion2 = sum(v[BLOCKS] * v[BLOCKS] for v in seconds) / n
    mean_bright = sum(v[BLOCKS + 1] for v in seconds) / n
    motion_var = max(0.0, mean_motion2 - mean_motion * mean_motion)

    vector = hist + [mean_motion, math.sqrt(motion_var), mean_bright]
    return ClipSignature(vector, len(assignments), video.duration_seconds)
