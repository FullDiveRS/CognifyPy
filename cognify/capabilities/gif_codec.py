"""Pure-stdlib GIF codec.

Encoding: animated GIF89a over a palette fitted to the actual colors of the
frames (exact when they need 256 colors or fewer, median-cut otherwise) with
the NETSCAPE looping extension — plays everywhere without external
libraries. Decoding: every frame of any standard GIF (global or local color
tables, sub-rectangle frames, interlacing, transparency and all three
disposal methods), composited the way a browser would show it.

Mirrors the C# ``Cognify.Imaging.GifCodec``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .jpeg_codec import ImageDecodeError

Rows = List[List[Tuple[int, int, int]]]

_MAX_CODES = 4096


@dataclass
class GifFrame:
    """One decoded frame: the full logical screen, already composited."""

    rows: Rows
    delay_centiseconds: int


def looks_like_gif(data: bytes) -> bool:
    """True when the bytes carry the GIF signature."""
    return len(data) >= 6 and (data[0:6] == b"GIF87a" or data[0:6] == b"GIF89a")


# ------------------------------------------------------------------ encoding
_BINS = 32768  # 5 bits per channel


def _bit_width(count: int) -> int:
    """Smallest power-of-two width (2..8) that holds count entries."""
    bits = 1
    while (1 << bits) < count and bits < 8:
        bits += 1
    return bits


def _build_palette(frames: Sequence[Rows]) -> Tuple[List[Tuple[float, float, float]], Dict[int, int], int]:
    """Builds a GIF color table that fits the frames' actual colors.

    Returns (palette colors, lookup of 15-bit color -> index, bits 2..8)."""
    counts = [0] * _BINS
    sums = [0] * (_BINS * 3)
    used = set()
    for rows in frames:
        for row in rows:
            for (r, g, b) in row:
                key = ((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3)
                counts[key] += 1
                sums[key * 3] += r
                sums[key * 3 + 1] += g
                sums[key * 3 + 2] += b
                used.add(key)

    colors = []
    for key in sorted(used):
        if counts[key]:
            colors.append((key, counts[key],
                           sums[key * 3] / counts[key],
                           sums[key * 3 + 1] / counts[key],
                           sums[key * 3 + 2] / counts[key]))
    # Most frequent first, ties by color: deterministic for a given animation.
    colors.sort(key=lambda c: (-c[1], c[0]))

    if len(colors) <= 256:
        palette = [(c[2], c[3], c[4]) for c in colors]
    else:
        palette = _median_cut(colors, 256)

    bits = max(2, _bit_width(len(palette)))
    lookup = _build_lookup(palette, used)
    return palette, lookup, bits


def _median_cut(colors, target: int) -> List[Tuple[float, float, float]]:
    """Splits the color population until target boxes exist."""
    def axis_of(c, axis):
        return c[axis + 2]

    def widest_axis(box):
        rr = max(c[2] for c in box) - min(c[2] for c in box)
        rg = max(c[3] for c in box) - min(c[3] for c in box)
        rb = max(c[4] for c in box) - min(c[4] for c in box)
        return 0 if rr >= rg and rr >= rb else (1 if rg >= rb else 2)

    boxes = [list(colors)]
    while len(boxes) < target:
        pick, best_score = -1, 0.0
        for i, box in enumerate(boxes):
            if len(box) < 2:
                continue
            score = sum(c[1] for c in box) * (max(axis_of(c, widest_axis(box)) for c in box)
                                              - min(axis_of(c, widest_axis(box)) for c in box))
            if score > best_score:
                best_score, pick = score, i
        if pick < 0:
            break  # every box is a single color already
        box = boxes[pick]
        axis = widest_axis(box)
        box.sort(key=lambda c: (axis_of(c, axis), c[0]))
        total = sum(c[1] for c in box)
        running = 0
        split = 0
        for i in range(len(box) - 1):
            running += box[i][1]
            split = i + 1
            if running * 2 >= total:
                break
        boxes = boxes[:pick] + boxes[pick + 1:] + [box[:split], box[split:]]

    result = []
    for box in boxes:
        weight = sum(c[1] for c in box) or 1
        result.append((sum(c[2] * c[1] for c in box) / weight,
                       sum(c[3] * c[1] for c in box) / weight,
                       sum(c[4] * c[1] for c in box) / weight))
    return result


def _build_lookup(palette, used: set) -> Dict[int, int]:
    """Maps every used quantized color to the nearest palette entry (squared distance)."""
    lookup: Dict[int, int] = {}
    for key in used:
        r = (((key >> 10) & 31) << 3) | 4
        g = (((key >> 5) & 31) << 3) | 4
        b = ((key & 31) << 3) | 4
        best, best_distance = 0, None
        for i, (pr, pg, pb) in enumerate(palette):
            dr = r - round(pr)
            dg = g - round(pg)
            db = b - round(pb)
            distance = dr * dr + dg * dg + db * db
            if best_distance is None or distance < best_distance:
                best_distance, best = distance, i
                if distance == 0:
                    break
        lookup[key] = best
    return lookup


def _lzw_compress(indices: bytes, lookup: Dict[int, int], min_code_size: int) -> bytes:
    """LZW-compresses an index stream (GIF variant, LSB-first)."""
    clear_code = 1 << min_code_size
    end_code = clear_code + 1
    bits = bytearray()
    bit_buffer = 0
    bit_count = 0

    dictionary: Dict[int, int] = {}
    prefix = indices[0]
    code_size = min_code_size + 1
    nxt = end_code + 1

    def emit(code: int) -> None:
        nonlocal bit_buffer, bit_count, code_size
        bit_buffer |= code << bit_count
        bit_count += code_size
        while bit_count >= 8:
            bits.append(bit_buffer & 0xFF)
            bit_buffer >>= 8
            bit_count -= 8

    emit(clear_code)
    for i in range(1, len(indices)):
        b = indices[i]
        key = (prefix << 8) | b
        existing = dictionary.get(key)
        if existing is not None:
            prefix = existing
            continue
        emit(prefix)
        if nxt < _MAX_CODES:
            dictionary[key] = nxt
            nxt += 1
            if nxt - 1 == (1 << code_size) and code_size < 12:
                code_size += 1
        if nxt >= _MAX_CODES:
            emit(clear_code)
            dictionary.clear()
            code_size = min_code_size + 1
            nxt = end_code + 1
        prefix = b
    emit(prefix)
    emit(end_code)
    if bit_count > 0:
        bits.append(bit_buffer & 0xFF)
    return bytes(bits)


def _write_short(out: bytearray, value: int) -> None:
    out.append(value & 0xFF)
    out.append((value >> 8) & 0xFF)


def encode_gif(width: int, height: int, rows: Rows) -> bytes:
    """Encodes a single still image as a one-frame GIF."""
    return encode_gif_animation([(width, height, rows)], delay_centiseconds=0)


def encode_gif_animation(frames: Sequence[Tuple[int, int, Rows]],
                         delay_centiseconds: int = 5) -> bytes:
    """Encodes same-size RGB frames into an animated GIF89a byte stream."""
    if not frames:
        raise ValueError("need at least one frame")
    width, height = frames[0][0], frames[0][1]
    if any(f[0] != width or f[1] != height for f in frames):
        raise ValueError("all frames must share the same size")

    # One palette for the whole animation, sized to the colors actually used.
    palette, lookup, min_code_size = _build_palette([f[2] for f in frames])
    table = bytearray((1 << min_code_size) * 3)
    for i, (r, g, b) in enumerate(palette):
        table[i * 3] = max(0, min(255, round(r)))
        table[i * 3 + 1] = max(0, min(255, round(g)))
        table[i * 3 + 2] = max(0, min(255, round(b)))

    gif = bytearray(b"GIF89a")
    _write_short(gif, width)
    _write_short(gif, height)
    gif.append(0x80 | 0x70 | (min_code_size - 1))  # GCT present, 8-bit color resolution
    gif.append(0)      # background color index
    gif.append(0)      # aspect
    gif += table
    # NETSCAPE looping extension (loop forever)
    gif += b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00"

    for _, _, frame_rows in frames:
        indices = bytearray(width * height)
        i = 0
        for row in frame_rows:
            for (r, g, b) in row:
                indices[i] = lookup[((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3)]
                i += 1
        # Graphic control extension: delay + no transparency
        gif += b"\x21\xF9\x04"
        gif.append(0x00)
        _write_short(gif, max(0, delay_centiseconds))
        gif.append(0x00)
        gif.append(0x00)
        # Image descriptor
        gif.append(0x2C)
        _write_short(gif, 0)
        _write_short(gif, 0)
        _write_short(gif, width)
        _write_short(gif, height)
        gif.append(0x00)  # no local color table, no interlace
        lzw = _lzw_compress(bytes(indices), lookup, min_code_size)
        gif.append(min_code_size)
        for offset in range(0, len(lzw), 255):
            block = lzw[offset:offset + 255]
            gif.append(len(block))
            gif += block
        gif.append(0x00)
    gif.append(0x3B)   # trailer
    return bytes(gif)


# ------------------------------------------------------------------ decoding
def _interlaced_row(row: int, rows: int) -> int:
    """Row of the interlaced image that holds logical row `row`."""
    starts = [0, 4, 2, 1]
    steps = [8, 8, 4, 2]
    for pass_index in range(4):
        pass_rows = (rows - starts[pass_index] + steps[pass_index] - 1) // steps[pass_index]
        if pass_rows <= 0:
            continue
        if row < pass_rows:
            return starts[pass_index] + row * steps[pass_index]
        row -= pass_rows
    return rows - 1  # beyond the last pass (malformed); clamp


def _read_data_blocks(data: bytes, pos: int) -> Tuple[bytes, int]:
    """Reads a chain of data sub-blocks up to the 0 terminator."""
    buffer = bytearray()
    while True:
        if pos >= len(data):
            raise ImageDecodeError("truncated GIF data block")
        length = data[pos]
        pos += 1
        if length == 0:
            break
        if pos + length > len(data):
            raise ImageDecodeError("truncated GIF sub-block")
        buffer += data[pos:pos + length]
        pos += length
    return bytes(buffer), pos


def _lzw_decompress(lzw: bytes, pixel_count: int, min_code_size: int) -> bytes:
    """Decodes a GIF LZW stream (the concatenated sub-blocks) into palette indices."""
    if not (2 <= min_code_size <= 11):
        raise ImageDecodeError(f"invalid GIF LZW minimum code size {min_code_size}")
    clear_code = 1 << min_code_size
    end_code = clear_code + 1
    prefix = [0] * _MAX_CODES
    suffix = bytearray(_MAX_CODES)
    length = [0] * _MAX_CODES
    next_code = 0
    code_size = 0

    def reset_table() -> None:
        nonlocal next_code, code_size
        for i in range(clear_code):
            prefix[i] = -1
            suffix[i] = i
            length[i] = 1
        next_code = end_code + 1
        code_size = min_code_size + 1

    reset_table()

    def first_char(code: int) -> int:
        while prefix[code] >= 0:
            code = prefix[code]
        return suffix[code]

    output = bytearray(pixel_count)
    written = 0
    bit_pos = 0
    total_bits = len(lzw) * 8
    prev = -1
    stack = bytearray(_MAX_CODES)
    while written < pixel_count:
        if bit_pos + code_size > total_bits:
            raise ImageDecodeError("truncated GIF LZW data")
        byte_pos = bit_pos >> 3
        shift = bit_pos & 7
        chunk = (lzw[byte_pos]
                 | (lzw[byte_pos + 1] << 8 if byte_pos + 1 < len(lzw) else 0)
                 | (lzw[byte_pos + 2] << 16 if byte_pos + 2 < len(lzw) else 0))
        code = (chunk >> shift) & ((1 << code_size) - 1)
        bit_pos += code_size

        if code == clear_code:
            reset_table()
            prev = -1
            continue
        if code == end_code:
            break

        entry = -1
        kwkwk = code == next_code and prev >= 0
        if code < clear_code or (end_code < code < next_code):
            entry = code
        elif kwkwk:
            entry = -1  # the code names the entry we are about to add
        else:
            raise ImageDecodeError(f"corrupt GIF LZW code {code}")

        if prev >= 0 and next_code < _MAX_CODES:
            # The decoder's dictionary is one code behind the encoder's.
            first = first_char(entry if entry >= 0 else prev)
            prefix[next_code] = prev
            suffix[next_code] = first
            length[next_code] = length[prev] + 1
            if kwkwk:
                entry = next_code
            next_code += 1
            if next_code == (1 << code_size) and code_size < 12:
                code_size += 1
        elif kwkwk:
            raise ImageDecodeError(f"corrupt GIF LZW code {code}")

        # Emit the entry's characters: walk to the root, then unwind.
        depth = 0
        c = entry
        while c >= 0:
            stack[depth] = suffix[c]
            depth += 1
            c = prefix[c]
        while depth > 0 and written < pixel_count:
            depth -= 1
            output[written] = stack[depth]
            written += 1
        prev = entry
    return bytes(output)


def _slice(data: bytes, start: int, length: int, what: str) -> bytes:
    if start + length > len(data):
        raise ImageDecodeError(f"truncated GIF {what}")
    return data[start:start + length]


def decode_gif_frames(data: bytes) -> List[GifFrame]:
    """Decodes every frame of a GIF in playback order. Each frame is the
    complete logical screen after compositing (frame placement, transparency,
    disposal), so callers never see GIF internals."""
    if not looks_like_gif(data):
        raise ImageDecodeError("not a GIF stream")
    pos = 6
    width = data[pos] | (data[pos + 1] << 8)
    height = data[pos + 2] | (data[pos + 3] << 8)
    packed = data[pos + 4]
    background_index = data[pos + 5]
    pos += 7
    if width < 1 or height < 1 or width * height > 100_000_000:
        raise ImageDecodeError(f"GIF logical screen {width}x{height} is out of range")
    global_table: Optional[bytes] = None
    if packed & 0x80:
        table_size = 2 << (packed & 0x07)
        global_table = _slice(data, pos, table_size * 3, "color table")
        pos += table_size * 3

    canvas: Rows = [[(0, 0, 0)] * width for _ in range(height)]
    frames: List[GifFrame] = []
    delay = 0
    transparent_index = -1
    disposal = 0

    while pos < len(data):
        block = data[pos]
        pos += 1
        if block == 0x3B:
            break  # trailer
        if block == 0x21:  # extension
            label = data[pos]
            pos += 1
            body, pos = _read_data_blocks(data, pos)
            if label == 0xF9 and len(body) >= 4:
                disposal = (body[0] >> 2) & 0x07
                transparent_index = body[3] if body[0] & 1 else -1
                delay = body[1] | (body[2] << 8)
            continue
        if block == 0x2C:  # image descriptor
            if pos + 9 > len(data):
                raise ImageDecodeError("truncated GIF image descriptor")
            left = data[pos] | (data[pos + 1] << 8)
            top = data[pos + 2] | (data[pos + 3] << 8)
            fw = data[pos + 4] | (data[pos + 5] << 8)
            fh = data[pos + 6] | (data[pos + 7] << 8)
            fp = data[pos + 8]
            pos += 9
            local_table: Optional[bytes] = None
            if fp & 0x80:
                table_size = 2 << (fp & 0x07)
                local_table = _slice(data, pos, table_size * 3, "color table")
                pos += table_size * 3
            if pos >= len(data):
                raise ImageDecodeError("truncated GIF image data")
            min_code_size = data[pos]
            pos += 1
            lzw, pos = _read_data_blocks(data, pos)
            indices = _lzw_decompress(lzw, fw * fh, min_code_size)
            table = local_table if local_table is not None else global_table
            if table is None:
                raise ImageDecodeError("GIF has no color table")

            # "Restore to previous" needs the canvas from before this frame was drawn.
            saved = [row[:] for row in canvas] if disposal == 3 else None

            interlaced = bool(fp & 0x40)
            for row_index in range(fh):
                y = top + (_interlaced_row(row_index, fh) if interlaced else row_index)
                if not (0 <= y < height):
                    continue
                for col in range(fw):
                    x = left + col
                    if not (0 <= x < width):
                        continue
                    index = indices[row_index * fw + col]
                    if index == transparent_index:
                        continue
                    p = index * 3
                    if p + 2 >= len(table):
                        continue
                    canvas[y][x] = (table[p], table[p + 1], table[p + 2])
            frames.append(GifFrame([row[:] for row in canvas], delay))

            if disposal == 2:
                # restore to background: clear the frame's rectangle
                bg = _background(global_table, background_index)
                for y in range(max(0, top), min(height, top + fh)):
                    for x in range(max(0, left), min(width, left + fw)):
                        canvas[y][x] = bg
            elif disposal == 3 and saved is not None:
                canvas = saved
            delay = 0
            transparent_index = -1
            disposal = 0
            continue
        raise ImageDecodeError(f"unknown GIF block 0x{block:02X}")

    if not frames:
        raise ImageDecodeError("GIF ended before any image data")
    return frames


def decode_gif_first_frame(data: bytes) -> Tuple[int, int, Rows]:
    """Decodes the first frame of a GIF (the composited logical screen)."""
    frames = decode_gif_frames(data)
    if not frames:
        raise ImageDecodeError("GIF ended before any image data")
    rows = frames[0].rows
    return len(rows[0]), len(rows), rows


def _background(table: Optional[bytes], index: int) -> Tuple[int, int, int]:
    if table is None or index * 3 + 2 >= len(table):
        return (0, 0, 0)
    return (table[index * 3], table[index * 3 + 1], table[index * 3 + 2])
