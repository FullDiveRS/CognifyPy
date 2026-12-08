"""Pure-stdlib image codecs and the one-stop loader (the C# ImageIO).

PNG: encodes 8-bit RGB with per-scanline adaptive filtering (smaller files
than filter None); decodes every common PNG — bit depths 1/2/4/8/16, gray,
RGB, palette, gray+alpha and RGBA, progressive (Adam7) and non-interlaced.
BMP: decodes uncompressed 1/4/8-bit palette and 24/32-bit files
(BITMAPCOREHEADER and BITMAPINFOHEADER and later), encodes 24-bit.
PNM: decodes P1-P6 (PBM, PGM, PPM; ASCII and binary, maxval up to 65535),
encodes binary PPM. JPEG dispatches to :mod:`.jpeg_codec`, GIF to
:mod:`.gif_codec`. Mirrors the C# ``Cognify.Imaging`` codecs.
"""
from __future__ import annotations

import struct
import zlib
from typing import List, Optional, Sequence, Tuple

from .jpeg_codec import ImageDecodeError, encode_jpeg, looks_like_jpeg  # noqa: F401

PNG_SIG = b"\x89PNG\r\n\x1a\n"
Pixel = Tuple[int, int, int]
Rows = List[List[Pixel]]

# Adam7 passes: (x start, y start, x step, y step)
_ADAM7 = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4),
          (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]


def _chunk(ctype: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + ctype + data +
            struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF))


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


# --------------------------------------------------------------------- PNG encode
def _scanlines(rows: Rows, width: int, height: int, adaptive: bool) -> bytes:
    """Filtered scanlines: filter byte + pixels for every row. With adaptive,
    try every scanline filter and keep the one that compresses best."""
    bpp = 3
    row_bytes = width * bpp
    raw = bytearray((row_bytes + 1) * height)
    prev = bytes(row_bytes)

    o = 0
    for y in range(height):
        cur = bytearray()
        for px in rows[y]:
            cur += bytes((px[0], px[1], px[2]))

        best = 0
        filtered_row = cur
        if adaptive:
            # Minimum sum of absolute differences (treated as signed bytes)
            # is the standard heuristic for the filter that compresses best.
            best_score = None
            best_filtered = None
            for f in range(5):
                filtered = bytearray(row_bytes)
                score = 0
                for x in range(row_bytes):
                    a = cur[x - bpp] if x >= bpp else 0
                    b = prev[x]
                    c = prev[x - bpp] if x >= bpp else 0
                    predictor = (a if f == 1 else b if f == 2
                                 else (a + b) >> 1 if f == 3
                                 else _paeth(a, b, c) if f == 4 else 0)
                    value = cur[x] - predictor
                    filtered[x] = value & 0xFF
                    magnitude = value & 0xFF
                    score += magnitude if magnitude < 128 else 256 - magnitude
                    if best_score is not None and score >= best_score:
                        break
                if best_score is None or score < best_score:
                    best_score, best_filtered, best = score, bytes(filtered), f
            filtered_row = best_filtered
        raw[o] = best
        o += 1
        raw[o:o + row_bytes] = filtered_row
        o += row_bytes
        prev = bytes(cur)  # predictors always see the unfiltered row
    return bytes(raw)


def encode_png(width: int, height: int, rows: Rows, adaptive: bool = True) -> bytes:
    """Encode RGB rows (each pixel a 3-tuple 0..255) into a PNG byte string.

    With ``adaptive`` (the default) every scanline filter is tried and the
    one that compresses best is kept — slower, far smaller files."""
    if len(rows) != height or any(len(r) != width for r in rows):
        raise ValueError("rows must match width x height")
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    comp = zlib.compress(_scanlines(rows, width, height, adaptive), 9)
    return (PNG_SIG + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", comp)
            + _chunk(b"IEND", b""))


def encode_apng(frames: Sequence[Tuple[int, int, Rows]], delay_ms: int = 50) -> bytes:
    """Encode multiple same-size RGB frames into an animated PNG (APNG).

    ``frames`` is a sequence of (width, height, rows). Plays in a loop in
    every modern browser. delay_ms is the per-frame delay.
    """
    if not frames:
        raise ValueError("need at least one frame")
    width, height = frames[0][0], frames[0][1]
    if any(f[0] != width or f[1] != height for f in frames):
        raise ValueError("all frames must share the same size")
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    out = bytearray(PNG_SIG + _chunk(b"IHDR", ihdr))
    out += _chunk(b"acTL", struct.pack(">II", len(frames), 0))  # loop forever
    seq = 0
    delay = (max(1, delay_ms), 1000)            # numerator, denominator
    for i, (_, _, rows) in enumerate(frames):
        fctl = struct.pack(">IIIIIIIII", seq, width, height, 0, 0,
                           delay[0], delay[1], 0, 0)
        seq += 1
        comp = zlib.compress(_scanlines(rows, width, height, adaptive=True), 9)
        if i == 0:
            out += _chunk(b"fcTL", fctl) + _chunk(b"IDAT", comp)
        else:
            out += _chunk(b"fcTL", fctl) + _chunk(b"fdAT", struct.pack(">I", seq) + comp)
            seq += 1
    out += _chunk(b"IEND", b"")
    return bytes(out)


# --------------------------------------------------------------------- PNG decode
def _raw_sample(line: bytes, x: int, channel: int, bits_per_pixel: int,
                bit_depth: int, mask: int) -> int:
    """The raw sample (high byte for 16-bit, unpacked bits below 8)."""
    if bit_depth == 8:
        return line[x * bits_per_pixel // 8 + channel]
    if bit_depth == 16:
        return line[(x * bits_per_pixel) // 8 + channel * 2]
    bit_pos = x * bits_per_pixel + channel * bit_depth
    return (line[bit_pos >> 3] >> (8 - bit_depth - (bit_pos & 7))) & mask


def _png_sample(line: bytes, x: int, channel: int, bits_per_pixel: int,
                bit_depth: int, mask: int) -> int:
    """Channel of pixel x, scaled to 0..255 (sub-byte grayscale is scaled)."""
    value = _raw_sample(line, x, channel, bits_per_pixel, bit_depth, mask)
    return value * 255 // mask if bit_depth < 8 else value


def _decode_png_pass(raw: bytes, cursor: int, width: int, height: int,
                     channels: int, bit_depth: int, color_type: int,
                     palette: Optional[List[Pixel]],
                     emit) -> int:
    """Reads one pass (or the whole image) of filtered scanlines and hands
    each pixel to emit(x, y, r, g, b). Returns the new cursor."""
    bits_per_pixel = channels * bit_depth
    stride = (width * bits_per_pixel + 7) // 8
    filter_step = max(1, bits_per_pixel // 8)
    if len(raw) < cursor + height * (stride + 1):
        raise ImageDecodeError("truncated PNG pixel data")

    line = bytearray(stride)
    prev = bytearray(stride)
    mask = (1 << bit_depth) - 1
    for y in range(height):
        ftype = raw[cursor]
        cursor += 1
        line[:] = raw[cursor:cursor + stride]
        cursor += stride
        if ftype == 1:                                  # Sub
            for x in range(filter_step, stride):
                line[x] = (line[x] + line[x - filter_step]) & 0xFF
        elif ftype == 2:                                # Up
            for x in range(stride):
                line[x] = (line[x] + prev[x]) & 0xFF
        elif ftype == 3:                                # Average
            for x in range(stride):
                left = line[x - filter_step] if x >= filter_step else 0
                line[x] = (line[x] + ((left + prev[x]) >> 1)) & 0xFF
        elif ftype == 4:                                # Paeth
            for x in range(stride):
                a = line[x - filter_step] if x >= filter_step else 0
                b = prev[x]
                c = prev[x - filter_step] if x >= filter_step else 0
                line[x] = (line[x] + _paeth(a, b, c)) & 0xFF
        elif ftype != 0:
            raise ImageDecodeError(f"unknown PNG filter {ftype}")

        for x in range(width):
            if color_type == 2:
                r = _png_sample(line, x, 0, bits_per_pixel, bit_depth, mask)
                g = _png_sample(line, x, 1, bits_per_pixel, bit_depth, mask)
                b = _png_sample(line, x, 2, bits_per_pixel, bit_depth, mask)
            elif color_type == 6:
                r = _png_sample(line, x, 0, bits_per_pixel, bit_depth, mask)
                g = _png_sample(line, x, 1, bits_per_pixel, bit_depth, mask)
                b = _png_sample(line, x, 2, bits_per_pixel, bit_depth, mask)
            elif color_type == 0:
                r = g = b = _png_sample(line, x, 0, bits_per_pixel, bit_depth, mask)
            elif color_type == 4:
                r = g = b = _png_sample(line, x, 0, bits_per_pixel, bit_depth, mask)
            else:  # palette: the sample is an index, never scaled
                index = _raw_sample(line, x, 0, bits_per_pixel, bit_depth, mask)
                if palette is None or (index + 1) * 3 > len(palette) * 3:
                    r = g = b = 0
                elif index >= len(palette):
                    r = g = b = 0
                else:
                    r, g, b = palette[index]
            emit(x, y, r, g, b)
        line, prev = prev, line
    return cursor


def decode_png(data: bytes) -> Tuple[int, int, Rows]:
    """Decode a PNG (or the first frame of an APNG) into RGB rows — every
    common bit depth, palette and interlace method."""
    if data[:8] != PNG_SIG:
        raise ImageDecodeError("not a PNG stream")
    pos, idat, ihdr, palette = 8, bytearray(), None, None
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        if length < 0 or pos + 12 + length > len(data):
            raise ImageDecodeError("truncated PNG chunk")
        body = data[pos + 8:pos + 8 + length]
        if ctype == b"IHDR":
            if length < 13:
                raise ImageDecodeError("short IHDR chunk")
            ihdr = struct.unpack(">IIBBBBB", body)
        elif ctype == b"IDAT":
            idat += body
        elif ctype == b"PLTE":
            palette = [tuple(body[i:i + 3]) for i in range(0, len(body), 3)]
        elif ctype == b"IEND":
            break
        pos += 12 + length
    if ihdr is None:
        raise ImageDecodeError("missing IHDR chunk")
    width, height, depth, color, _, _, interlace = ihdr
    if width <= 0 or height <= 0:
        raise ImageDecodeError("PNG without dimensions")
    if width > (1 << 20) or height > (1 << 20) or width * height > 100_000_000:
        raise ImageDecodeError(f"PNG too large ({width}x{height})")
    if depth not in (1, 2, 4, 8, 16):
        raise ImageDecodeError(f"unsupported PNG bit depth {depth}")
    if interlace not in (0, 1):
        raise ImageDecodeError(f"unsupported PNG interlace method {interlace}")
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color)
    if channels is None:
        raise ImageDecodeError(f"unsupported color type {color}")
    if color == 3 and depth > 8:
        raise ImageDecodeError("palette PNGs cannot have a bit depth above 8")
    if color not in (0, 3) and depth < 8:
        raise ImageDecodeError(f"bit depth {depth} is only valid for palette and grayscale PNGs")
    if color == 3 and palette is None:
        raise ImageDecodeError("palette PNG without PLTE chunk")

    try:
        raw = zlib.decompress(bytes(idat))
    except zlib.error as exc:
        raise ImageDecodeError(f"corrupt PNG pixel data ({exc})") from exc

    image: Rows = [[(0, 0, 0)] * width for _ in range(height)]
    if interlace == 1:
        # Adam7: seven passes covering the image in growing strides.
        cursor = 0
        for x_start, y_start, x_step, y_step in _ADAM7:
            pass_width = (width - x_start + x_step - 1) // x_step
            pass_height = (height - y_start + y_step - 1) // y_step
            if pass_width <= 0 or pass_height <= 0:
                continue
            cursor = _decode_png_pass(
                raw, cursor, pass_width, pass_height, channels, depth, color,
                palette,
                lambda x, y, r, g, b, _xs=x_start, _ys=y_start, _dx=x_step, _dy=y_step:
                image[_ys + y * _dy].__setitem__(x * _dx, (r, g, b)))
        return width, height, image

    _decode_png_pass(raw, 0, width, height, channels, depth, color, palette,
                     lambda x, y, r, g, b: image[y].__setitem__(x, (r, g, b)))
    return width, height, image


# --------------------------------------------------------------------- BMP
def decode_bmp(data: bytes) -> Tuple[int, int, Rows]:
    """Decodes an uncompressed BMP (1/4/8-bit palette, 24 or 32-bit;
    BITMAPCOREHEADER or BITMAPINFOHEADER and later) into RGB rows."""
    if len(data) < 26 or data[0:2] != b"BM":
        raise ImageDecodeError("not a BMP stream")

    def read_int(offset: int) -> int:
        return int.from_bytes(data[offset:offset + 4], "little", signed=True)

    def read_u16(offset: int) -> int:
        return data[offset] | (data[offset + 1] << 8)

    pixel_offset = read_int(10)
    header_size = read_int(14)
    core = header_size == 12
    if core:
        width, raw_height = read_u16(18), read_u16(20)
        bpp = read_u16(24)
        compression, colors_used, palette_offset = 0, 0, 26
    else:
        if header_size < 40:
            raise ImageDecodeError(f"unsupported BMP header size {header_size}")
        width, raw_height = read_int(18), read_int(22)
        bpp = read_u16(28)
        compression = read_int(30)
        colors_used = read_int(46)
        palette_offset = 14 + header_size
    top_down = not core and raw_height < 0
    height = abs(raw_height)
    if width < 1 or height < 1:
        raise ImageDecodeError("empty BMP")
    if bpp not in (1, 4, 8, 24, 32):
        raise ImageDecodeError(f"unsupported BMP bit depth {bpp}")
    if compression != 0:
        raise ImageDecodeError(
            f"unsupported BMP compression {compression} — only uncompressed (BI_RGB)")
    if bpp < 24 and pixel_offset < palette_offset:
        raise ImageDecodeError("BMP palette overlaps its pixel data")

    # Colour table: BGRA quads (BITMAPINFOHEADER) or BGR triples (BITMAPCOREHEADER).
    palette: Optional[List[Pixel]] = None
    if bpp < 24:
        entry_size = 3 if core else 4
        entries = colors_used if colors_used > 0 else (1 << bpp)
        if palette_offset + entries * entry_size > len(data):
            raise ImageDecodeError("truncated BMP colour table")
        palette = []
        for i in range(entries):
            p = palette_offset + i * entry_size
            palette.append((data[p + 2], data[p + 1], data[p]))

    stride = ((width * bpp + 31) // 32) * 4
    image: Rows = []
    for y in range(height):
        src_row = pixel_offset + y * stride
        if src_row + stride > len(data):
            raise ImageDecodeError("truncated BMP pixel data")
        dst_y = y if top_down else height - 1 - y
        while len(image) <= dst_y:
            image.append([(0, 0, 0)] * width)
        row: List[Pixel] = [(0, 0, 0)] * width
        for x in range(width):
            if bpp >= 24:
                s = src_row + x * (bpp // 8)
                r, g, b = data[s + 2], data[s + 1], data[s]
            else:
                if bpp == 8:
                    index = data[src_row + x]
                else:
                    index = ((data[src_row + x * bpp // 8]
                              >> (8 - bpp - (x * bpp & 7))) & ((1 << bpp) - 1))
                if palette is None or index * 3 + 3 > len(palette) * 3 or index >= len(palette):
                    raise ImageDecodeError("BMP pixel outside its colour table")
                r, g, b = palette[index]
            row[x] = (r, g, b)
        image[dst_y] = row
    return width, height, image


def encode_bmp(width: int, height: int, rows: Rows) -> bytes:
    """Encodes RGB rows as a 24-bit bottom-up BMP (rows padded to 4 bytes)."""
    stride = (width * 3 + 3) & ~3
    pixel_bytes = bytearray()
    for y in range(height - 1, -1, -1):
        row = bytearray(stride)
        for x in range(width):
            r, g, b = rows[y][x]
            row[3 * x] = b
            row[3 * x + 1] = g
            row[3 * x + 2] = r
        pixel_bytes += row
    file_size = 14 + 40 + len(pixel_bytes)
    header = (b"BM" + file_size.to_bytes(4, "little") + b"\x00\x00\x00\x00"
              + (14 + 40).to_bytes(4, "little")
              + (40).to_bytes(4, "little") + width.to_bytes(4, "little")
              + height.to_bytes(4, "little") + (1).to_bytes(2, "little")
              + (24).to_bytes(2, "little") + (0).to_bytes(4, "little")
              + len(pixel_bytes).to_bytes(4, "little") + (0).to_bytes(16, "little"))
    return header + bytes(pixel_bytes)


# --------------------------------------------------------------------- PNM
def _pnm_is_space(b: int) -> bool:
    return b in (0x20, 0x09, 0x0D, 0x0A, 0x0B, 0x0C)


def _pnm_next_token(data: bytes, pos: int) -> Tuple[int, int]:
    """Next unsigned integer token, skipping whitespace and '#' comments;
    -1 when none is left."""
    while pos < len(data):
        if _pnm_is_space(data[pos]):
            pos += 1
            continue
        if data[pos] == 0x23:  # '#'
            while pos < len(data) and data[pos] != 0x0A:
                pos += 1
            continue
        break
    start = pos
    while pos < len(data) and 0x30 <= data[pos] <= 0x39:
        pos += 1
    if pos == start:
        return -1, pos
    value = 0
    for i in range(start, pos):
        value = value * 10 + (data[i] - 0x30)
    return value, pos


def _pnm_scale(sample: int, maxval: int) -> int:
    return max(0, min(255, sample)) if maxval == 255 else max(0, min(255, sample * 255 // maxval))


def decode_pnm(data: bytes) -> Tuple[int, int, Rows]:
    """Decodes P1-P6 (PBM, PGM, PPM; ASCII and binary) into RGB rows."""
    if len(data) < 3 or data[0] != 0x50 or not (0x31 <= data[1] <= 0x36):
        raise ImageDecodeError("not a PNM stream")
    kind = data[1] - 0x30
    binary = kind >= 4
    channels = 3 if kind in (3, 6) else 1

    pos = 2
    values = [0, 0, 0]
    token_count = 2 if kind in (1, 4) else 3  # PBM has no maxval
    for t in range(token_count):
        value, pos = _pnm_next_token(data, pos)
        if value < 0:
            raise ImageDecodeError("malformed PNM header")
        values[t] = value
    width, height = values[0], values[1]
    maxval = values[2] if token_count == 3 else 1
    if not (1 <= maxval <= 65535):
        raise ImageDecodeError(f"unsupported PNM maxval {maxval}")
    if width < 1 or height < 1:
        raise ImageDecodeError("empty PNM")
    if binary:
        # Exactly one whitespace byte separates the maxval from the raster.
        if pos >= len(data) or not _pnm_is_space(data[pos]):
            raise ImageDecodeError("malformed PNM header")
        pos += 1
    two_bytes = binary and maxval > 255
    if binary:
        samples = width * height * channels
        size = ((width + 7) // 8) * height if kind == 4 else samples * (2 if two_bytes else 1)
        if pos + size > len(data):
            raise ImageDecodeError("truncated PNM pixel data")

    def read_sample(p: int) -> int:
        return _pnm_scale((data[p] << 8) | data[p + 1] if two_bytes else data[p], maxval)

    image: Rows = []
    for y in range(height):
        row: List[Pixel] = []
        for x in range(width):
            if kind == 4:
                # PBM: 1 bit per pixel, 1 = black; rows padded to whole bytes.
                bit = (data[pos + y * ((width + 7) // 8) + (x >> 3)]
                       >> (7 - (x & 7))) & 1
                r = g = b = 0 if bit == 1 else 255
            elif binary:
                if channels == 3:
                    p = pos + (y * width + x) * 3 * (2 if two_bytes else 1)
                    step = 2 if two_bytes else 1
                    r, g, b = read_sample(p), read_sample(p + step), read_sample(p + 2 * step)
                else:
                    p = pos + (y * width + x) * (2 if two_bytes else 1)
                    r = g = b = read_sample(p)
            else:
                sample, pos = _pnm_next_token(data, pos)
                if sample < 0:
                    raise ImageDecodeError("truncated PNM pixel data")
                r = g = b = _pnm_scale(sample, maxval)
                if channels == 3:
                    sample, pos = _pnm_next_token(data, pos)
                    if sample < 0:
                        raise ImageDecodeError("truncated PNM pixel data")
                    g = _pnm_scale(sample, maxval)
                    sample, pos = _pnm_next_token(data, pos)
                    if sample < 0:
                        raise ImageDecodeError("truncated PNM pixel data")
                    b = _pnm_scale(sample, maxval)
            row.append((r, g, b))
        image.append(row)
    return width, height, image


def encode_ppm(width: int, height: int, rows: Rows) -> bytes:
    """Binary PPM (P6), maxval 255."""
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    body = bytearray()
    for row in rows:
        for px in row:
            body += bytes((px[0], px[1], px[2]))
    return header + bytes(body)


# --------------------------------------------------------------------- loader
def decode_image(data: bytes) -> Tuple[int, int, Rows]:
    """One-stop image loading: sniffs the byte stream and dispatches to the
    right codec. Supported: PNG (all depths, interlaced), JPEG (baseline and
    progressive), BMP (1/4/8/24/32-bit), GIF (all frames) and PNM (P1-P6)."""
    if not data or len(data) < 4:
        raise ImageDecodeError(f"unsupported image format (starts {_describe_magic(data)})")
    if data[0] == 0x89 and data[1] == 0x50:
        return decode_png(data)
    if data[0] == 0x42 and data[1] == 0x4D:
        return decode_bmp(data)
    if data[0] == 0x47 and data[1] == 0x49 and data[2] == 0x46:
        from .gif_codec import decode_gif_first_frame
        w, h, rows = decode_gif_first_frame(data)
        return w, h, rows
    if data[0] == 0x50 and 0x31 <= data[1] <= 0x36:
        return decode_pnm(data)
    if looks_like_jpeg(data):
        return decode_jpeg(data)
    raise ImageDecodeError(
        f"unsupported image format (starts {_describe_magic(data)}); "
        "supported: PNG, JPEG, BMP, GIF, PNM. WebP is not built in.")


def encode_image(width: int, height: int, rows: Rows, fmt: str = "png",
                 quality: int = 85) -> bytes:
    """Encodes rows in the given format: 'png', 'jpeg'/'jpg', 'bmp', 'ppm', 'gif'."""
    fmt = (fmt or "png").lower().strip(".")
    if fmt == "png":
        return encode_png(width, height, rows)
    if fmt in ("jpeg", "jpg"):
        return encode_jpeg(width, height, rows, quality)
    if fmt == "bmp":
        return encode_bmp(width, height, rows)
    if fmt == "ppm":
        return encode_ppm(width, height, rows)
    if fmt == "gif":
        from .gif_codec import encode_gif
        return encode_gif(width, height, rows)
    raise ValueError(f"unknown image format {fmt}")


def extension_of(fmt: str) -> str:
    """The canonical file extension for a format (with dot)."""
    return {"png": ".png", "jpeg": ".jpg", "jpg": ".jpg", "bmp": ".bmp",
            "ppm": ".ppm", "gif": ".gif"}.get((fmt or "").lower(), ".bin")


def is_supported(data: bytes) -> bool:
    """True when the bytes look like one of the supported formats."""
    return bool(data) and len(data) >= 8 and (
        (data[0] == 0x89 and data[1] == 0x50)
        or (data[0] == 0x42 and data[1] == 0x4D)
        or (data[0] == 0x47 and data[1] == 0x49 and data[2] == 0x46)
        or (data[0] == 0x50 and 0x31 <= data[1] <= 0x36)
        or looks_like_jpeg(data))


def _describe_magic(data: bytes) -> str:
    if not data:
        return "(empty)"
    return " ".join(f"{b:02X}" for b in data[:4])


def is_png(data: bytes) -> bool:
    return bool(data) and data[:8] == PNG_SIG


def has_actl(data: bytes) -> bool:
    """True if the PNG carries an acTL chunk (i.e. it is animated)."""
    return b"acTL" in data[:200]
