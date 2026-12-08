"""Media-stack compatibility tests: the bytes the library writes must be
structurally exact (a strict RIFF walker plus the library's own decoders),
the intent parser must keep the user's casing, and the file store must
survive restarts — the Python mirror of the C# ``MediaCompatibilityTests``
(the mind-level media-builder tests map to the module-level APIs)."""
import os
import struct

import pytest

from cognify.capabilities.gif_codec import (decode_gif_first_frame,
                                            decode_gif_frames, encode_gif,
                                            encode_gif_animation)
from cognify.capabilities.media import (AviDecodeError, MediaFileStore,
                                        decode_avi, decode_wav, encode_avi,
                                        encode_wav, match_generation_intent,
                                        parse_size_hint, wav_bytes,
                                        without_size_hint)


def solid(width, height, r, g, b):
    return [[(r, g, b)] * width for _ in range(height)]


def flat(width, height, frame):
    return [[(((x // 10 + y // 10 * 4 + frame) % 16) % 4 * 60 + 10,
              ((x // 10 + y // 10 * 4 + frame) % 16) // 4 * 60 + 10,
              frame * 60 + 10) for x in range(width)] for y in range(height)]


def gradient(width, height, frame):
    return [[((x * 7 + frame * 3) & 0xFF, (y * 5) & 0xFF, (x + y + frame) & 0xFF)
             for x in range(width)] for y in range(height)]


def walk(data, start, end, problems):
    """Strict RIFF walker: every chunk must land exactly inside its parent."""
    pos = start
    while pos + 8 <= end:
        cid = data[pos:pos + 4].decode("ascii", "replace")
        size = struct.unpack("<i", data[pos + 4:pos + 8])[0]
        body_end = pos + 8 + size + (size & 1)
        if body_end > end:
            problems.append(f"{cid} overruns its parent")
            return
        if cid in ("RIFF", "LIST"):
            walk(data, pos + 12, pos + 8 + size, problems)
            if pos + 12 > end:
                problems.append(f"{cid} too small")
        pos = body_end
    if pos != end:
        problems.append(f"{end - pos} unparsed bytes")


# ---- AVI -------------------------------------------------------------------

def test_avi_chunk_sizes_match_what_is_written():
    frames = [gradient(101, 70, i) for i in range(5)]
    avi = encode_avi(frames, frames_per_second=12)

    assert avi[:4] == b"RIFF" and avi[8:12] == b"AVI "
    riff_size = struct.unpack("<i", avi[4:8])[0]
    assert riff_size == len(avi) - 8  # the declared size covers the whole file

    problems: list = []
    walk(avi, 12, 8 + riff_size, problems)
    assert problems == []

    strh = avi.find(b"strh")
    strf = avi.find(b"strf")
    assert struct.unpack("<i", avi[strh + 4:strh + 8])[0] == 56    # AVISTREAMHEADER
    assert strf == strh + 8 + 56                                   # strf follows immediately
    assert struct.unpack("<i", avi[strf + 4:strf + 8])[0] == 40    # BITMAPINFOHEADER
    assert struct.unpack("<i", avi[strf + 8:strf + 12])[0] == 40   # biSize
    assert struct.unpack("<i", avi[strf + 12:strf + 16])[0] == 101
    assert struct.unpack("<i", avi[strf + 16:strf + 20])[0] == 70
    assert struct.unpack("<i", avi[strh + 8 + 24:strh + 8 + 28])[0] == 12  # dwRate


def test_avi_round_trips_pixels_through_the_reader():
    frames = [gradient(101, 70, i) for i in range(4)]
    video = decode_avi(encode_avi(frames, frames_per_second=15))

    assert video.frames == frames  # every pixel, every frame
    assert video.frames_per_second == 15
    assert video.width == 101 and video.height == 70
    assert video.duration_seconds == pytest.approx(4 / 15.0, abs=1e-9)


def test_avi_reader_rejects_compressed_and_garbage():
    with pytest.raises(AviDecodeError):
        decode_avi(b"hello world, not a video")
    # A 'vids' stream whose format says MJPEG must be refused by name.
    avi = bytearray(encode_avi([solid(64, 64, 1, 2, 3)], 10))
    strf = avi.find(b"strf")
    avi[strf + 8 + 16:strf + 8 + 20] = b"MJPG"
    with pytest.raises(AviDecodeError) as excinfo:
        decode_avi(bytes(avi))
    assert "MJPG" in str(excinfo.value)


def test_avi_frame_rows_are_padded_to_four_bytes():
    # Width 97 keeps 3-byte rows unaligned; the DIB stride must pad them.
    frames = [gradient(97, 33, 0)]
    avi = encode_avi(frames, 10)
    video = decode_avi(avi)
    assert video.frames == frames


# ---- GIF -------------------------------------------------------------------

class GifBuilder:
    """Hand-builds GIF bytes so decoder features can be exercised precisely."""

    def __init__(self, width, height, *colors):
        bits = 2
        while (1 << bits) < len(colors) and bits < 8:
            bits += 1
        self._bits = bits
        self._s = bytearray(b"GIF89a")
        self._short(width)
        self._short(height)
        self._s.append(0x80 | 0x70 | (bits - 1))  # global table, color resolution 8
        self._s.append(2)                          # background = color 2
        self._s.append(0)
        palette_start = len(self._s)
        self._s += bytes((1 << bits) * 3)
        for i, color in enumerate(colors):
            self._s[palette_start + i * 3] = color[0]
            self._s[palette_start + i * 3 + 1] = color[1]
            self._s[palette_start + i * 3 + 2] = color[2]

    def _short(self, value):
        self._s.append(value & 0xFF)
        self._s.append((value >> 8) & 0xFF)

    def frame(self, left, top, width, height, indices, delay_centiseconds,
              transparent_index=-1, disposal=0, interlaced=False):
        self._s += b"\x21\xF9\x04"
        self._s.append((disposal << 2) | (1 if transparent_index >= 0 else 0))
        self._short(delay_centiseconds)
        self._s.append(max(0, transparent_index))
        self._s.append(0x00)
        self._s.append(0x2C)
        self._short(left)
        self._short(top)
        self._short(width)
        self._short(height)
        self._s.append(0x40 if interlaced else 0x00)
        self._s.append(self._bits)
        lzw = self._uncompressed_lzw(indices, self._bits)
        for offset in range(0, len(lzw), 255):
            block = lzw[offset:offset + 255]
            self._s.append(len(block))
            self._s += block
        self._s.append(0x00)

    def to_array(self):
        self._s.append(0x3B)
        return bytes(self._s)

    @staticmethod
    def _uncompressed_lzw(indices, bits):
        """Literal codes separated by CLEAR codes: valid LZW that never grows the table."""
        code_size = bits + 1
        clear = 1 << bits
        end = clear + 1
        codes = [clear]
        for index in indices:
            codes.append(index)
            codes.append(clear)
        codes.append(end)
        output = bytearray()
        buffer = 0
        count = 0
        for code in codes:
            buffer |= code << count
            count += code_size
            while count >= 8:
                output.append(buffer & 0xFF)
                buffer >>= 8
                count -= 8
        if count > 0:
            output.append(buffer & 0xFF)
        return bytes(output)


def test_gif_decode_honours_frame_offset_transparency_and_delay():
    # Logical screen 20x20; a 4x3 image at (5,7), index 1 transparent, delay 7.
    gif = GifBuilder(20, 20, (10, 20, 30), (99, 99, 99), (200, 0, 0), (0, 200, 0))
    indices = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]
    gif.frame(5, 7, 4, 3, indices, 7, transparent_index=1)

    _, _, rows = decode_gif_first_frame(gif.to_array())

    assert len(rows) == 20 and len(rows[0]) == 20  # the canvas, not the sub-rectangle
    assert rows[7][5] == (10, 20, 30)
    assert rows[7][6] == (0, 0, 0)     # transparent: untouched canvas
    assert rows[7][7] == (200, 0, 0)
    assert rows[7][8] == (0, 200, 0)
    assert rows[8][5] == (10, 20, 30)  # next row starts over
    assert rows[7][9] == (0, 0, 0)     # just past the image
    assert rows[6][5] == (0, 0, 0)     # just above the image


def test_gif_decode_frames_applies_disposal_methods():
    # Frame 1: all red. Frame 2: 2x2 blue at (0,0) with disposal 2 (restore to
    # background = green). Frame 3: single white pixel at (7,7).
    gif = GifBuilder(8, 8, (200, 0, 0), (0, 0, 255), (0, 200, 0), (255, 255, 255))
    gif.frame(0, 0, 8, 8, [0] * 64, 5)
    gif.frame(0, 0, 2, 2, [1] * 4, 5, disposal=2)
    gif.frame(7, 7, 1, 1, [3], 5)
    frames = decode_gif_frames(gif.to_array())

    assert len(frames) == 3
    assert frames[1].rows[0][0] == (0, 0, 255)
    assert frames[2].rows[1][1] == (0, 200, 0)     # background restored
    assert frames[2].rows[2][2] == (200, 0, 0)     # rest untouched
    assert frames[2].rows[7][7] == (255, 255, 255)

    # Disposal 3 (restore to previous): the blue patch vanishes again.
    restore = GifBuilder(8, 8, (200, 0, 0), (0, 0, 255), (0, 200, 0), (255, 255, 255))
    restore.frame(0, 0, 8, 8, [0] * 64, 5)
    restore.frame(0, 0, 2, 2, [1] * 4, 5, disposal=3)
    restore.frame(7, 7, 1, 1, [3], 5)
    restored = decode_gif_frames(restore.to_array())
    assert restored[2].rows[0][0] == (200, 0, 0)


def test_gif_decode_deinterlaces():
    # One column, eight rows, gray level = row number; rows arrive in pass order.
    colors = [((i * 30), (i * 30), (i * 30)) for i in range(8)]
    gif = GifBuilder(1, 8, *colors)
    gif.frame(0, 0, 1, 8, [0, 4, 2, 6, 1, 3, 5, 7], 3, interlaced=True)

    _, _, rows = decode_gif_first_frame(gif.to_array())
    for y in range(8):
        assert rows[y][0][0] == y * 30


def test_gif_encode_adaptive_palette_is_lossless_for_flat_colors_and_reads_back():
    # Sixteen well-separated colors per frame: the fitted palette holds every one.
    frames = [flat(40, 30, i) for i in range(3)]
    data = encode_gif_animation([(40, 30, f) for f in frames], delay_centiseconds=4)

    # The palette is exact, so the round trip is pixel-perfect.
    decoded = decode_gif_frames(data)
    assert len(decoded) == 3
    assert decoded[0].delay_centiseconds == 4
    for i, frame in enumerate(frames):
        assert decoded[i].rows == frame


def test_gif_encode_many_colors_stays_close_to_the_original():
    # 64x64 with three channels varying independently: > 256 colors, so the
    # palette is a median-cut approximation.
    image = [[(x * 4, y * 4, (x + y) * 2) for x in range(64)] for y in range(64)]
    data = encode_gif(64, 64, image)
    decoded = decode_gif_first_frame(data)[2]

    error = sum(abs(decoded[y][x][c] - image[y][x][c])
                for y in range(64) for x in range(64) for c in range(3))
    mean_error = error / (64 * 64 * 3)
    assert mean_error < 12, f"mean channel error {mean_error:.2f} is too high for a 256-color palette"


# ---- WAV -------------------------------------------------------------------

def build_wav(format_tag, channels, rate, bits, data, extensible=False):
    block_align = channels * bits // 8
    fmt_size = 40 if extensible else 16
    out = b"RIFF" + struct.pack("<I", 4 + (8 + fmt_size) + (8 + len(data))) + b"WAVEfmt "
    out += struct.pack("<IHHIIHH", fmt_size, format_tag, channels, rate,
                       rate * block_align, block_align, bits)
    if extensible:
        out += struct.pack("<HHI", 22, bits, 4)
        out += bytes([1, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71])
    out += b"data" + struct.pack("<I", len(data)) + data
    return out


def test_wav_decodes_extensible_pcm_header():
    # WAVE_FORMAT_EXTENSIBLE (40-byte fmt), PCM sub-format, 8000 Hz mono 16-bit.
    data = struct.pack("<hhh", 1, 32767, -32768)
    clip = decode_wav(build_wav(0xFFFE, 1, 8000, 16, data, extensible=True))

    assert clip.sample_rate == 8000
    assert len(clip.samples) == 3
    assert clip.samples[0] == pytest.approx(1 / 32768.0, abs=1e-9)
    assert clip.samples[1] == pytest.approx(32767 / 32768.0, abs=1e-9)
    assert clip.samples[2] == pytest.approx(-1.0, abs=1e-9)


def test_wav_decodes_g711():
    alaw = decode_wav(build_wav(6, 1, 8000, 8, bytes([0xD5, 0x55, 0xAA])))
    assert alaw.samples[0] == pytest.approx(0, abs=1e-3)
    assert alaw.samples[1] == pytest.approx(0, abs=1e-3)
    assert 0.97 < alaw.samples[2] <= 1.0

    mulaw = decode_wav(build_wav(7, 1, 8000, 8, bytes([0xFF, 0x00, 0x80])))
    assert mulaw.samples[0] == pytest.approx(0, abs=1e-3)
    assert mulaw.samples[1] < -0.97
    assert mulaw.samples[2] > 0.97


def test_wav_rejects_corrupt_headers_quickly():
    # fmt chunk with an insane size must not loop forever or index out of range.
    wav = bytearray(build_wav(1, 1, 8000, 16, b"\x00\x00"))
    wav[16:20] = struct.pack("<I", 0x7FFFFFFF)
    with pytest.raises(ValueError):
        decode_wav(bytes(wav))

    with pytest.raises(ValueError):
        decode_wav(b"RIFFxxxxWAVEjunk")


def test_wav_round_trips():
    samples = [0, 0.25, -0.5, 0.99, -1]
    clip = decode_wav(encode_wav(samples, 16000))
    assert clip.sample_rate == 16000
    for expected, actual in zip(samples, clip.samples):
        assert actual == pytest.approx(expected, abs=1e-3)


def test_wav_bytes_written_by_the_synth_decode_back():
    clip = decode_wav(wav_bytes([0.1, -0.2, 0.9], rate=22050))
    assert clip.sample_rate == 22050 and len(clip.samples) == 3


# ---- Intent parser and file store -------------------------------------------

def test_intent_parser_keeps_casing_and_understands_more_requests():
    image = match_generation_intent("Generate an Image of a Red Sports Car")
    assert image["prompt"] == "Red Sports Car"

    assert match_generation_intent("sing happy birthday")["type"] == "audio"
    assert match_generation_intent("sing happy birthday")["style"] == "music"
    assert match_generation_intent("make a sound")["type"] == "audio"
    assert match_generation_intent("synthesize rain on a tin roof")["type"] == "audio"
    animated = match_generation_intent("animate a bouncing ball for 2 seconds")
    assert animated["type"] == "gif" and animated["seconds"] == 2
    clip = match_generation_intent("make a clip of waves for 3.5 seconds")
    assert clip["type"] == "video" and clip["seconds"] == 3.5
    drawn = match_generation_intent("draw a cat")
    assert drawn["type"] == "image" and drawn["prompt"] == "cat"

    speech = match_generation_intent("Yume, say Hello There My Friend", "Yume")
    assert speech["type"] == "speech"
    assert speech["prompt"] == "Hello There My Friend"

    quoted = match_generation_intent('say "Good Morning" warmly')
    assert quoted["prompt"] == "Good Morning"

    assert match_generation_intent('say "good morning" warmly')["type"] == "speech"
    assert match_generation_intent(
        "do you know what memories are, if so say yes and if not say no") is None
    assert match_generation_intent("where would you say the line is") is None
    assert match_generation_intent("what is the weather like?") is None


def test_size_hint_is_parsed_and_removed():
    intent = match_generation_intent("Generate an image of a lighthouse at 800x600 please")
    assert intent is not None and intent["type"] == "image"
    assert intent["prompt"] == "lighthouse at 800x600 please"

    assert parse_size_hint(intent["prompt"]) == (800, 600)
    assert without_size_hint(intent["prompt"]) == "lighthouse please"
    assert parse_size_hint("a very tall tower 99999x10") is None


def test_file_store_resumes_numbering_after_restart(tmp_path):
    first = MediaFileStore(str(tmp_path))
    one = first.save("image", ".png", b"\x01\x02\x03")

    second = MediaFileStore(str(tmp_path))  # a new mind over the same directory
    two = second.save("image", ".png", b"\x04\x05\x06")

    assert os.path.basename(one) == "image-0001.png"
    assert os.path.basename(two) == "image-0002.png"
    assert open(one, "rb").read() == b"\x01\x02\x03"  # never overwritten
    assert second.list_files() == ["image-0002.png (0 KB)", "image-0001.png (0 KB)"]
    assert second.total_bytes() == 6
    assert second.resolve("image-0001.png") == one
    with pytest.raises(FileNotFoundError):
        second.resolve("../" + os.path.basename(str(tmp_path)))
    with pytest.raises(FileNotFoundError):
        second.resolve("missing.png")


def test_file_store_lists_and_totals(tmp_path):
    store = MediaFileStore(str(tmp_path))
    store.save("audio", ".wav", bytes(2048))
    store.save("image", ".png", bytes(1024))
    names = [f.name for f in store.list()]
    assert names == ["image-0002.png", "audio-0001.wav"]  # newest first
    assert store.total_bytes() == 3072
