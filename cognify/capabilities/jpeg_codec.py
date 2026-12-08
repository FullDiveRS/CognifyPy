"""Pure-stdlib JPEG codec. Decodes baseline and progressive Huffman-coded
JPEGs (gray, YCbCr with any chroma subsampling, restart markers, EXIF
orientation) and encodes baseline JPEGs with 4:2:0 chroma subsampling and
the standard Huffman tables. No native dependencies.

Mirrors the C# ``Cognify.Imaging.JpegCodec`` line for line.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

Rows = List[List[Tuple[int, int, int]]]


class ImageDecodeError(ValueError):
    """Raised when an image stream cannot be decoded (mirrors C# ImageDecodeException)."""


def looks_like_jpeg(data: bytes) -> bool:
    """True when the bytes start with the JPEG SOI marker."""
    return len(data) >= 4 and data[0] == 0xFF and data[1] == 0xD8


# Zigzag position k -> natural (row-major) position.
ZIGZAG = [
    0, 1, 8, 16, 9, 2, 3, 10,
    17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
]

# C(u)/2 * cos((2x+1)u*pi/16): the IDCT kernel, shared by both passes.
_KERNEL = [[(math.sqrt(0.5) if u == 0 else 1.0) / 2.0
            * math.cos((2 * x + 1) * u * math.pi / 16.0)
            for x in range(8)] for u in range(8)]


def _idct(coefficients: List[float]) -> List[int]:
    """Inverse DCT of 64 dequantized coefficients (natural order) into 8x8
    samples with level shift."""
    rows = [0.0] * 64
    for v in range(8):
        for x in range(8):
            rows[v * 8 + x] = sum(coefficients[v * 8 + u] * _KERNEL[u][x]
                                  for u in range(8))
    out = [0] * 64
    for y in range(8):
        for x in range(8):
            s = sum(rows[v * 8 + x] * _KERNEL[v][y] for v in range(8))
            out[y * 8 + x] = max(0, min(255, int(s + 128.0)))
    return out


def _fdct(samples: List[float]) -> List[float]:
    """Forward DCT of 8x8 level-shifted samples (natural order)."""
    rows = [0.0] * 64
    for y in range(8):
        for u in range(8):
            rows[y * 8 + u] = sum(samples[y * 8 + x] * _KERNEL[u][x]
                                  for x in range(8))
    out = [0.0] * 64
    for v in range(8):
        for u in range(8):
            out[v * 8 + u] = sum(rows[y * 8 + u] * _KERNEL[v][y] for y in range(8))
    return out


class _Huffman:
    """Huffman table in the JPEG Appendix F form: per-length code ranges."""

    def __init__(self, values: bytes) -> None:
        self._values = values
        self._min_code = [0] * 17
        self._max_code = [0] * 17
        self._val_ptr = [0] * 17

    @staticmethod
    def build(counts: bytes, values: bytes) -> "_Huffman":
        table = _Huffman(values)
        code = 0
        k = 0
        for length in range(1, 17):
            count = counts[length - 1]
            table._val_ptr[length] = k
            table._min_code[length] = code
            code += count
            k += count
            table._max_code[length] = code - 1 if count > 0 else -1
            if code > (1 << length):
                raise ImageDecodeError("corrupt JPEG: invalid Huffman table")
            code <<= 1
        if k > len(values):
            raise ImageDecodeError("corrupt JPEG: Huffman table overruns its symbols")
        return table

    def decode(self, bits: "_BitReader") -> int:
        code = bits.read_bit()
        length = 1
        while code > self._max_code[length]:
            code = (code << 1) | bits.read_bit()
            length += 1
            if length > 16:
                raise ImageDecodeError("corrupt JPEG: undecodable Huffman code")
        index = self._val_ptr[length] + code - self._min_code[length]
        if index >= len(self._values):
            raise ImageDecodeError("corrupt JPEG: Huffman symbol out of range")
        return self._values[index]


class _BitReader:
    """MSB-first bit reader over entropy-coded data: unstuffs FF00, stops at
    markers, pads zeros when truncated."""

    def __init__(self, data: bytes, position: int) -> None:
        self._data = data
        self._position = position
        self._buffer = 0
        self._count = 0
        self._out_of_data = False
        self.truncated = False

    def read_bit(self) -> int:
        if self._count == 0:
            self._fill()
        if self._count == 0:
            # Past the end of the data: zeros keep decoding benign, but the caller is told.
            if self._out_of_data:
                self.truncated = True
            return 0
        self._count -= 1
        return (self._buffer >> self._count) & 1

    def receive(self, n: int) -> int:
        value = 0
        for _ in range(n):
            value = (value << 1) | self.read_bit()
        return value

    def _fill(self) -> None:
        while self._count <= 24:
            if self._position >= len(self._data):
                self._out_of_data = True
                return
            b = self._data[self._position]
            if b == 0xFF:
                if self._position + 1 >= len(self._data):
                    self._out_of_data = True
                    return
                nxt = self._data[self._position + 1]
                if nxt == 0x00:
                    self._position += 2
                    b = 0xFF
                else:
                    # A marker (restart or end of scan): leave it for the caller.
                    return
            else:
                self._position += 1
            self._buffer = ((self._buffer << 8) | b) & 0xFFFFFFFF
            self._count += 8

    def reset(self) -> None:
        """Restart interval boundary: drop padding bits and consume the RSTn marker."""
        self._count = 0
        if (self._position + 1 < len(self._data) and self._data[self._position] == 0xFF
                and 0xD0 <= self._data[self._position + 1] <= 0xD7):
            self._position += 2

    @property
    def position(self) -> int:
        """End of a scan: the reader stops at the next marker."""
        return self._position


def _extend(value: int, n: int) -> int:
    """Extend a received value of n bits to a signed coefficient."""
    return value - (1 << n) + 1 if value < (1 << (n - 1)) else value


class _Component:
    __slots__ = ("cid", "h", "v", "quant_id", "dc_table", "ac_table",
                 "blocks_x", "blocks_y", "coefs", "plane", "plane_width",
                 "plane_height", "pred")

    def __init__(self) -> None:
        self.cid = 0
        self.h = 1
        self.v = 1
        self.quant_id = 0
        self.dc_table = 0
        self.ac_table = 0
        self.blocks_x = 0
        self.blocks_y = 0
        self.coefs: List[int] = []
        self.plane = bytearray()
        self.plane_width = 0
        self.plane_height = 0
        self.pred = 0


class _Decoder:
    SOI, EOI, DHT, DQT, DRI, SOS, APP1, APP14 = 0xD8, 0xD9, 0xC4, 0xDB, 0xDD, 0xDA, 0xE1, 0xEE

    def __init__(self, data: bytes) -> None:
        if not looks_like_jpeg(data):
            raise ImageDecodeError("not a JPEG stream")
        self._data = data
        self._position = 0
        self._dc_tables: List[Optional[_Huffman]] = [None] * 4
        self._ac_tables: List[Optional[_Huffman]] = [None] * 4
        self._quant: List[Optional[List[int]]] = [None] * 4
        self._components: List[_Component] = []
        self._width = self._height = 0
        self._h_max = self._v_max = 1
        self._mcus_x = self._mcus_y = 0
        self._restart_interval = 0
        self._progressive = False
        self._scan_seen = False
        self._orientation = 1
        self._adobe = False
        self._adobe_transform = 0
        self._scan_components: List[_Component] = []
        self._spectral_start = self._spectral_end = 0
        self._successive_high = self._successive_low = 0
        self._eob_run = 0
        self._bits: Optional[_BitReader] = None

    def decode(self) -> Tuple[int, int, Rows]:
        self._position = 2
        while self._position + 1 < len(self._data):
            marker = self._read_marker()
            if marker < 0:
                break
            if marker == self.EOI:
                break
            if marker == self.SOI or marker == 0x01 or 0xD0 <= marker <= 0xD7:
                continue

            if self._position + 2 > len(self._data):
                raise ImageDecodeError("truncated JPEG marker")
            length = self._read_u16() - 2
            self._position += 2
            if length < 0 or self._position + length > len(self._data):
                raise ImageDecodeError(
                    f"truncated JPEG segment (marker 0x{marker:02X} at offset "
                    f"{self._position - 2}, length {length + 2}, file size {len(self._data)})")

            consumed = False  # set when a parser already advanced past the segment
            if marker in (0xC0, 0xC1, 0xC2):            # SOF0 baseline, SOF1, SOF2 progressive
                self._parse_frame(length, marker == 0xC2)
            elif marker in (0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                raise ImageDecodeError(
                    f"JPEG SOF marker 0x{marker:02X} (lossless, hierarchical or arithmetic coding) "
                    "is not supported")
            elif marker == self.DHT:
                self._parse_huffman_tables(length)
                consumed = True
            elif marker == self.DQT:
                self._parse_quant_tables(length)
                consumed = True
            elif marker == self.DRI:
                if length >= 2:
                    self._restart_interval = self._read_u16()
            elif marker == self.APP1:
                self._parse_exif(length)
            elif marker == self.APP14:
                d = self._data
                if (length >= 12 and d[self._position:self._position + 5] == b"Adobe"):
                    self._adobe = True
                    self._adobe_transform = d[self._position + 11]
            elif marker == self.SOS:
                self._parse_scan(length)
                self._decode_scan()
                continue  # DecodeScan already positioned us at the next marker
            if not consumed:
                self._position += length

        if not self._scan_seen or not self._components:
            raise ImageDecodeError("JPEG without image data")
        return self._colorize()

    def _read_marker(self) -> int:
        d = self._data
        while self._position < len(d) and d[self._position] != 0xFF:
            self._position += 1
        while self._position + 1 < len(d) and d[self._position + 1] == 0xFF:
            self._position += 1
        if self._position + 1 >= len(d):
            return -1
        marker = d[self._position + 1]
        self._position += 2
        return marker

    def _read_u16(self) -> int:
        return (self._data[self._position] << 8) | self._data[self._position + 1]

    def _parse_frame(self, length: int, progressive: bool) -> None:
        if self._components:
            raise ImageDecodeError("JPEG with several frames is not supported")
        if length < 6:
            raise ImageDecodeError("short SOF segment")
        d = self._data
        p = self._position
        precision = d[p]
        self._height = (d[p + 1] << 8) | d[p + 2]
        self._width = (d[p + 3] << 8) | d[p + 4]
        count = d[p + 5]
        if precision != 8:
            raise ImageDecodeError(f"unsupported JPEG precision {precision} (only 8-bit)")
        if self._width <= 0 or self._height <= 0:
            raise ImageDecodeError("JPEG without dimensions")
        if count not in (1, 3):
            raise ImageDecodeError(f"{count}-component JPEG is not supported (gray and YCbCr only)")
        if self._width * self._height > 100_000_000:
            raise ImageDecodeError(f"JPEG too large ({self._width}x{self._height})")

        self._progressive = progressive
        for i in range(count):
            q = p + 6 + i * 3
            if q + 2 >= len(d):
                raise ImageDecodeError("truncated SOF segment")
            component = _Component()
            component.cid = d[q]
            component.h = d[q + 1] >> 4
            component.v = d[q + 1] & 15
            component.quant_id = d[q + 2]
            if not (1 <= component.h <= 4) or not (1 <= component.v <= 4):
                raise ImageDecodeError("invalid JPEG sampling factors")
            self._components.append(component)
            self._h_max = max(self._h_max, component.h)
            self._v_max = max(self._v_max, component.v)

        self._mcus_x = (self._width + 8 * self._h_max - 1) // (8 * self._h_max)
        self._mcus_y = (self._height + 8 * self._v_max - 1) // (8 * self._v_max)
        for component in self._components:
            component.plane_width = (self._width * component.h + self._h_max - 1) // self._h_max
            component.plane_height = (self._height * component.v + self._v_max - 1) // self._v_max
            # Block grid: whole MCUs when interleaved so every block has a home.
            component.blocks_x = (component.plane_width + 7) // 8 if count == 1 \
                else self._mcus_x * component.h
            component.blocks_y = (component.plane_height + 7) // 8 if count == 1 \
                else self._mcus_y * component.v
            component.coefs = [0] * (component.blocks_x * component.blocks_y * 64)

    def _parse_huffman_tables(self, length: int) -> None:
        end = self._position + length
        d = self._data
        while self._position + 17 <= end and self._position + 17 <= len(d):
            info = d[self._position]
            self._position += 1
            counts = d[self._position:self._position + 16]
            self._position += 16
            total = sum(counts)
            if total > 256 or self._position + total > len(d):
                raise ImageDecodeError("corrupt JPEG: Huffman table too long")
            values = d[self._position:self._position + total]
            self._position += total
            table = _Huffman.build(counts, values)
            index = info & 15
            if index > 3:
                raise ImageDecodeError("corrupt JPEG: Huffman table id")
            if info & 0x10:
                self._ac_tables[index] = table
            else:
                self._dc_tables[index] = table

    def _parse_quant_tables(self, length: int) -> None:
        end = self._position + length
        d = self._data
        while self._position < end and self._position < len(d):
            info = d[self._position]
            self._position += 1
            ident = info & 15
            unit = 2 if info & 0x10 else 1
            if ident > 3 or self._position + 64 * unit > len(d):
                raise ImageDecodeError("corrupt JPEG: quantization table")
            table = [0] * 64
            for i in range(64):
                if unit == 2:
                    table[i] = (d[self._position + 2 * i] << 8) | d[self._position + 2 * i + 1]
                else:
                    table[i] = d[self._position + i]
                if table[i] == 0:
                    table[i] = 1
            self._position += 64 * unit
            self._quant[ident] = table

    def _parse_exif(self, length: int) -> None:
        exif_header = 6
        d = self._data
        if (length < exif_header + 8
                or d[self._position:self._position + 4] != b"Exif"):
            return
        tiff = self._position + exif_header
        little = d[tiff:tiff + 2] == b"II"
        if not little and d[tiff:tiff + 2] != b"MM":
            return

        def u16(p: int) -> int:
            if little:
                return d[p] | (d[p + 1] << 8)
            return (d[p] << 8) | d[p + 1]

        def u32(p: int) -> int:
            if little:
                return d[p] | (d[p + 1] << 8) | (d[p + 2] << 16) | (d[p + 3] << 24)
            return (d[p] << 24) | (d[p + 1] << 16) | (d[p + 2] << 8) | d[p + 3]

        ifd = tiff + u32(tiff + 4)
        if ifd + 2 > len(d):
            return
        entries = u16(ifd)
        for i in range(entries):
            entry = ifd + 2 + i * 12
            if entry + 12 > len(d):
                break
            if u16(entry) == 0x0112 and u16(entry + 2) == 3 and u32(entry + 4) == 1:
                orientation = u16(entry + 8)
                if 1 <= orientation <= 8:
                    self._orientation = orientation

    def _parse_scan(self, length: int) -> None:
        if not self._components:
            raise ImageDecodeError("JPEG scan before frame header")
        if length < 4:
            raise ImageDecodeError("short SOS segment")
        d = self._data
        count = d[self._position]
        if count < 1 or count > len(self._components):
            raise ImageDecodeError("corrupt JPEG: scan component count")
        by_id: Dict[int, _Component] = {c.cid: c for c in self._components}
        self._scan_components = []
        for i in range(count):
            p = self._position + 1 + i * 2
            if p + 1 >= len(d):
                raise ImageDecodeError("truncated SOS segment")
            component = by_id.get(d[p])
            if component is None:
                raise ImageDecodeError("JPEG scan names an unknown component")
            component.dc_table = d[p + 1] >> 4
            component.ac_table = d[p + 1] & 15
            if component.dc_table > 3 or component.ac_table > 3:
                raise ImageDecodeError("corrupt JPEG: table selector")
            self._scan_components.append(component)
        p0 = self._position + 1 + count * 2
        self._spectral_start = d[p0]
        self._spectral_end = d[p0 + 1]
        self._successive_high = d[p0 + 2] >> 4
        self._successive_low = d[p0 + 2] & 15
        if self._progressive and (
                self._spectral_start > self._spectral_end or self._spectral_end > 63
                or self._successive_high > 13 or self._successive_low > 13
                or self._successive_high + self._successive_low > 15):
            raise ImageDecodeError("corrupt JPEG: progressive scan parameters")
        self._position += length
        self._bits = _BitReader(d, self._position)
        self._eob_run = 0
        for component in self._components:
            component.pred = 0

    def _decode_scan(self) -> None:
        for component in self._scan_components:
            if self._quant[component.quant_id] is None:
                raise ImageDecodeError("JPEG scan without a quantization table")
            if self._dc_tables[component.dc_table] is None:
                raise ImageDecodeError("JPEG scan without a DC Huffman table")
            if self._spectral_end > 0 and self._ac_tables[component.ac_table] is None:
                raise ImageDecodeError("JPEG scan without an AC Huffman table")

        bits = self._bits
        if len(self._scan_components) == 1:
            component = self._scan_components[0]
            # A single-component scan covers the component's OWN block grid —
            # ceil(plane size / 8) — not the whole-MCU grid a multi-component
            # frame allocates (libjpeg writes exactly these blocks in its
            # progressive scans; over-reading would hit the padding bits).
            total = (((component.plane_width + 7) // 8)
                     * ((component.plane_height + 7) // 8))
            for i in range(total):
                if self._due_for_restart(i):
                    self._restart()
                self._decode_block(component, i % ((component.plane_width + 7) // 8),
                                   i // ((component.plane_width + 7) // 8))
        else:
            total = self._mcus_x * self._mcus_y
            for i in range(total):
                if self._due_for_restart(i):
                    self._restart()
                mx, my = i % self._mcus_x, i // self._mcus_x
                for component in self._scan_components:
                    for v in range(component.v):
                        for h in range(component.h):
                            self._decode_block(component, mx * component.h + h,
                                               my * component.v + v)
        assert bits is not None
        if bits.truncated:
            raise ImageDecodeError("truncated JPEG: the scan data ends before its last block")
        self._position = bits.position
        self._scan_seen = True

    def _due_for_restart(self, index: int) -> bool:
        return self._restart_interval > 0 and index > 0 and index % self._restart_interval == 0

    def _restart(self) -> None:
        assert self._bits is not None
        self._bits.reset()
        self._eob_run = 0
        for component in self._components:
            component.pred = 0

    def _decode_block(self, component: _Component, block_x: int, block_y: int) -> None:
        base = (block_y * component.blocks_x + block_x) * 64
        block = component.coefs

        # DC part (every scan that starts at Ss = 0). A progressive DC scan
        # stops at Se = 0; a baseline scan continues with the AC coefficients.
        if self._spectral_start == 0:
            if self._successive_high == 0:
                assert self._bits is not None
                n_bits = self._dc_tables[component.dc_table].decode(self._bits)  # type: ignore[index]
                difference = 0 if n_bits == 0 else _extend(self._bits.receive(n_bits), n_bits)
                component.pred += difference
                block[base] = component.pred << self._successive_low
            else:
                assert self._bits is not None
                if self._bits.read_bit() != 0 and (block[base] & (1 << self._successive_low)) == 0:
                    delta = 1 << self._successive_low
                    block[base] += delta if block[base] >= 0 else -delta
            if self._spectral_end == 0:
                return

        if self._successive_high == 0:
            self._decode_ac_first(component, block, base)
        else:
            self._decode_ac_refine(component, block, base)

    def _decode_ac_first(self, component: _Component, block: List[int], base: int) -> None:
        assert self._bits is not None
        if self._eob_run > 0:
            self._eob_run -= 1
            return
        table = self._ac_tables[component.ac_table]  # type: ignore[index]
        k = max(self._spectral_start, 1)  # a baseline scan has Ss = 0 but its AC run starts at 1
        while k <= self._spectral_end:
            rs = table.decode(self._bits)
            run, size = rs >> 4, rs & 15
            if size == 0:
                if run == 15:
                    k += 16  # ZRL: sixteen zeros
                    continue
                extra = self._bits.receive(run) if run > 0 else 0
                self._eob_run = (1 << run) + extra - 1  # this block is done; the run covers the next
                return
            k += run
            if k > 63:
                raise ImageDecodeError("corrupt JPEG: AC coefficient index")
            block[base + ZIGZAG[k]] = _extend(self._bits.receive(size), size) << self._successive_low
            k += 1

    def _decode_ac_refine(self, component: _Component, block: List[int], base: int) -> None:
        assert self._bits is not None
        p1 = 1 << self._successive_low
        m1 = -1 << self._successive_low
        table = self._ac_tables[component.ac_table]  # type: ignore[index]
        k = max(self._spectral_start, 1)

        if self._eob_run == 0:
            while k <= self._spectral_end:
                rs = table.decode(self._bits)
                run, size = rs >> 4, rs & 15
                new_value = 0
                if size != 0:
                    if size != 1:
                        raise ImageDecodeError("corrupt JPEG: refinement coefficient size")
                    new_value = p1 if self._bits.read_bit() != 0 else m1
                elif run != 15:
                    extra = self._bits.receive(run) if run > 0 else 0
                    self._eob_run = (1 << run) + extra  # decremented below, after the correction bits
                    break  # the rest of the block only carries correction bits
                # else ZRL: skip sixteen zeros

                # Advance over already-nonzero coefficients (reading their
                # correction bits) and the still-zero ones up to the target.
                while k <= self._spectral_end:
                    coefficient = base + ZIGZAG[k]
                    if block[coefficient] != 0:
                        if self._bits.read_bit() != 0 and (block[coefficient] & p1) == 0:
                            block[coefficient] += p1 if block[coefficient] >= 0 else m1
                    else:
                        run -= 1
                        if run < 0:
                            break
                    k += 1
                if new_value != 0:
                    if k > self._spectral_end:
                        raise ImageDecodeError("corrupt JPEG: AC coefficient index")
                    block[base + ZIGZAG[k]] = new_value
                k += 1

        if self._eob_run > 0:
            for k in range(k, self._spectral_end + 1):
                coefficient = base + ZIGZAG[k]
                if (block[coefficient] != 0 and self._bits.read_bit() != 0
                        and (block[coefficient] & p1) == 0):
                    block[coefficient] += p1 if block[coefficient] >= 0 else m1
            self._eob_run -= 1

    def _colorize(self) -> Tuple[int, int, Rows]:
        for component in self._components:
            stride = component.blocks_x * 8
            component.plane = bytearray(stride * component.blocks_y * 8)
            quant = self._quant[component.quant_id]  # type: ignore[index]
            for b in range(component.blocks_x * component.blocks_y):
                base = b * 64
                block = [0] * 64
                for i in range(64):
                    # natural-order coefficient at ZIGZAG[i] scales by the
                    # file's (zigzag-ordered) quant step i
                    block[ZIGZAG[i]] = component.coefs[base + ZIGZAG[i]] * quant[i]
                samples = _idct(block)
                bx, by = b % component.blocks_x, b // component.blocks_x
                for y in range(8):
                    o = (by * 8 + y) * stride + bx * 8
                    component.plane[o:o + 8] = bytes(samples[y * 8:y * 8 + 8])

        rotated = 5 <= self._orientation <= 8
        out_width = self._height if rotated else self._width
        out_height = self._width if rotated else self._height
        gray = len(self._components) == 1

        # Bring every component to full resolution (the luma plane too, if a
        # stream samples it below another component).
        planes: List[bytes] = []
        strides: List[int] = []
        for component in self._components:
            stride = component.blocks_x * 8
            height = (self._height * component.v + self._v_max - 1) // self._v_max
            if component.h == self._h_max and component.v == self._v_max:
                planes.append(bytes(component.plane))
                strides.append(stride)
            else:
                up = _upsample(bytes(component.plane), stride, component.plane_width, height,
                               self._h_max // component.h, self._v_max // component.v)
                planes.append(up)
                strides.append(component.plane_width * (self._h_max // component.h))
        y_plane = planes[0]
        cb_plane = y_plane if gray else planes[1]
        cr_plane = y_plane if gray else planes[2]
        y_stride = strides[0]
        cb_stride = y_stride if gray else strides[1]
        cr_stride = y_stride if gray else strides[2]
        # 3 components: YCbCr unless an Adobe marker says they are already RGB.
        ycbcr = not gray and not (self._adobe and self._adobe_transform == 0)

        rows: Rows = []
        for y in range(out_height):
            row: List[Tuple[int, int, int]] = []
            for x in range(out_width):
                # EXIF orientation: where the output pixel comes from in the stored image.
                u, v = {
                    2: (self._width - 1 - x, y),
                    3: (self._width - 1 - x, self._height - 1 - y),
                    4: (x, self._height - 1 - y),
                    5: (y, x),
                    6: (y, self._height - 1 - x),
                    7: (self._width - 1 - y, self._height - 1 - x),
                    8: (self._width - 1 - y, x),
                }.get(self._orientation, (x, y))

                luma = y_plane[v * y_stride + u]
                if gray:
                    r = g = b = luma
                else:
                    c1 = cb_plane[v * cb_stride + u]
                    c2 = cr_plane[v * cr_stride + u]
                    if not ycbcr:
                        r, g, b = c1, c2, luma
                    else:
                        c1 -= 128
                        c2 -= 128
                        # Fixed-point BT.601 conversion (the constants libjpeg uses).
                        r = max(0, min(255, luma + ((91881 * c2 + 32768) >> 16)))
                        g = max(0, min(255, luma - (((22554 * c1 + 46802 * c2) + 32768) >> 16)))
                        b = max(0, min(255, luma + ((116130 * c1 + 32768) >> 16)))
                row.append((r, g, b))
            rows.append(row)
        return out_width, out_height, rows


def _upsample(plane: bytes, stride: int, width: int, height: int, hx: int, vy: int) -> bytes:
    """Expands a component plane to full resolution. Horizontal and 2x2 halving
    use the triangle filter (weights 3/4 and 1/4) that libjpeg-based viewers
    apply, so chroma edges look the same as in other tools; other ratios
    replicate samples."""
    out_width, out_height = width * hx, height * vy
    result = bytearray(out_width * out_height)
    if hx == 2 and vy == 1:
        for y in range(height):
            src, dst = y * stride, y * out_width
            for x in range(width):
                c = plane[src + x]
                left = plane[src + max(0, x - 1)]
                right = plane[src + min(width - 1, x + 1)]
                result[dst + 2 * x] = (3 * c + left + 1) >> 2
                result[dst + 2 * x + 1] = (3 * c + right + 2) >> 2
    elif hx == 2 and vy == 2:
        # Vertical pass first (3/4 near row + 1/4 far row), then the horizontal
        # pass over the column sums: weights 9/16, 3/16, 3/16 and 1/16.
        sums = [0] * width
        for y in range(height):
            for half in range(2):
                far = (max(0, y - 1) if half == 0 else min(height - 1, y + 1)) * stride
                for x in range(width):
                    sums[x] = 3 * plane[y * stride + x] + plane[far + x]
                dst = (2 * y + half) * out_width
                for x in range(width):
                    last = sums[max(0, x - 1)]
                    nxt = sums[min(width - 1, x + 1)]
                    result[dst + 2 * x] = (3 * sums[x] + last + 8) >> 4
                    result[dst + 2 * x + 1] = (3 * sums[x] + nxt + 7) >> 4
    else:
        for y in range(out_height):
            src, dst = (y // vy) * stride, y * out_width
            for x in range(out_width):
                result[dst + x] = plane[src + x // hx]
    return bytes(result)


# ======================================================================
# Encoder (baseline, 4:2:0)
# ======================================================================

_DC_LUMA_BITS = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
_DC_LUMA_VALUES = list(range(12))
_DC_CHROMA_BITS = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
_DC_CHROMA_VALUES = list(range(12))
_AC_LUMA_BITS = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D]
_AC_LUMA_VALUES = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
    0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
    0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
]
_AC_CHROMA_BITS = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77]
_AC_CHROMA_VALUES = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0,
    0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
    0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
    0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
    0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
    0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
]

_LUMA_QUANT = [
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
]

_CHROMA_QUANT = [
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
] + [99] * 40


class _HuffmanCodes:
    """Canonical Huffman codes for the encoder: code and length per symbol."""

    def __init__(self, bits: List[int], values: List[int]) -> None:
        self._codes = [0] * 256
        self._lengths = [0] * 256
        code = 0
        k = 0
        for length in range(1, 17):
            for _ in range(bits[length - 1]):
                self._codes[values[k]] = code
                self._lengths[values[k]] = length
                code += 1
                k += 1
            code <<= 1

    def code(self, symbol: int) -> int:
        return self._codes[symbol]

    def length(self, symbol: int) -> int:
        return self._lengths[symbol]


class _BitWriter:
    """MSB-first bit writer with FF00 byte stuffing."""

    def __init__(self) -> None:
        self.output = bytearray()
        self._buffer = 0
        self._count = 0

    def write(self, value: int, length: int) -> None:
        if length:
            self._buffer = (self._buffer << length) | (value & ((1 << length) - 1))
        self._count += length
        while self._count >= 8:
            self._count -= 8
            b = (self._buffer >> self._count) & 0xFF
            self.output.append(b)
            if b == 0xFF:
                self.output.append(0x00)

    def flush(self) -> None:
        if self._count > 0:
            self.write(0x7F, 8 - self._count)  # pad with ones


def _scale_quant(table: List[int], quality: int) -> List[int]:
    scale = 5000 // quality if quality < 50 else 200 - quality * 2
    return [max(1, min(255, (t * scale + 50) // 100)) for t in table]


def _category(value: int) -> int:
    """Bit length of a nonzero value (the JPEG "size" category)."""
    magnitude, size = abs(value), 0
    while magnitude > 0:
        magnitude >>= 1
        size += 1
    return size


def encode_jpeg(width: int, height: int, rows: Rows, quality: int = 85) -> bytes:
    """Encodes RGB rows as a baseline JPEG (4:2:0 chroma subsampling, quality 1..100)."""
    quality = max(1, min(100, quality))
    mcus_x = (width + 15) // 16
    mcus_y = (height + 15) // 16
    luma_stride = mcus_x * 16
    chroma_stride = mcus_x * 8
    luma = [0.0] * (luma_stride * mcus_y * 16)
    cb = [0.0] * (chroma_stride * mcus_y * 8)
    cr = [0.0] * (chroma_stride * mcus_y * 8)

    # RGB -> YCbCr with the chroma averaged over 2x2 blocks (4:2:0).
    chroma_counts = [0] * (chroma_stride * mcus_y * 8)
    for y in range(height):
        row = rows[y]
        for x in range(width):
            r, g, b = row[x]
            luma[y * luma_stride + x] = 0.299 * r + 0.587 * g + 0.114 * b - 128.0
            ci = (y // 2) * chroma_stride + x // 2
            cb[ci] += -0.168736 * r - 0.331264 * g + 0.5 * b
            cr[ci] += 0.5 * r - 0.418688 * g - 0.081312 * b
            chroma_counts[ci] += 1
    for i in range(len(cb)):
        if chroma_counts[i] == 0:
            chroma_counts[i] = 1
        cb[i] /= chroma_counts[i]
        cr[i] /= chroma_counts[i]

    # Edge replication for the padding blocks of the last MCU row/column.
    chroma_rows = (height + 1) // 2
    chroma_cols = (width + 1) // 2
    for y in range(height):
        for x in range(width, luma_stride):
            luma[y * luma_stride + x] = luma[y * luma_stride + width - 1]
    for y in range(height, mcus_y * 16):
        luma[y * luma_stride:y * luma_stride + luma_stride] = \
            luma[(height - 1) * luma_stride:(height - 1) * luma_stride + luma_stride]
    for plane in (cb, cr):
        for y in range(chroma_rows):
            for x in range(chroma_cols, chroma_stride):
                plane[y * chroma_stride + x] = plane[y * chroma_stride + chroma_cols - 1]
        for y in range(chroma_rows, mcus_y * 8):
            plane[y * chroma_stride:y * chroma_stride + chroma_stride] = \
                plane[(chroma_rows - 1) * chroma_stride:(chroma_rows - 1) * chroma_stride + chroma_stride]

    luma_quant = _scale_quant(_LUMA_QUANT, quality)
    chroma_quant = _scale_quant(_CHROMA_QUANT, quality)
    dc_luma = _HuffmanCodes(_DC_LUMA_BITS, _DC_LUMA_VALUES)
    ac_luma = _HuffmanCodes(_AC_LUMA_BITS, _AC_LUMA_VALUES)
    dc_chroma = _HuffmanCodes(_DC_CHROMA_BITS, _DC_CHROMA_VALUES)
    ac_chroma = _HuffmanCodes(_AC_CHROMA_BITS, _AC_CHROMA_VALUES)

    out = bytearray(b"\xFF\xD8")  # SOI
    # APP0 JFIF
    out += b"\xFF\xE0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    # DQT
    out += b"\xFF\xDB\x00\x84\x00"
    for i in range(64):
        out.append(luma_quant[ZIGZAG[i]])
    out.append(0x01)
    for i in range(64):
        out.append(chroma_quant[ZIGZAG[i]])
    # SOF0
    out += b"\xFF\xC0\x00\x11\x08" + bytes((height >> 8, height, width >> 8, width, 3,
                                            0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01))
    # DHTs
    for info, bits_, values in ((0x00, _DC_LUMA_BITS, _DC_LUMA_VALUES),
                                (0x10, _AC_LUMA_BITS, _AC_LUMA_VALUES),
                                (0x01, _DC_CHROMA_BITS, _DC_CHROMA_VALUES),
                                (0x11, _AC_CHROMA_BITS, _AC_CHROMA_VALUES)):
        seg_len = 19 + len(values)
        out += b"\xFF\xC4" + bytes((seg_len >> 8, seg_len, info)) + bytes(bits_) + bytes(values)
    # SOS
    out += b"\xFF\xDA\x00\x0C\x03\x01\x00\x02\x11\x03\x11\x00\x3F\x00"

    bits = _BitWriter()

    def load(plane: List[float], offset: int, stride: int) -> List[float]:
        return [plane[offset + y * stride + x] for y in range(8) for x in range(8)]

    def encode_block(samples: List[float], quant: List[int], previous_dc: int,
                     dc: _HuffmanCodes, ac: _HuffmanCodes) -> int:
        coefficients = _fdct(samples)
        quantized = [max(-1023, min(1023, int(round(coefficients[i] / quant[i]))))
                     for i in range(64)]
        difference = quantized[0] - previous_dc
        size = _category(difference)
        bits.write(dc.code(size), dc.length(size))
        if size > 0:
            bits.write(difference - 1 if difference < 0 else difference, size)
        run = 0
        for k in range(1, 64):
            value = quantized[ZIGZAG[k]]
            if value == 0:
                run += 1
                continue
            while run >= 16:
                bits.write(ac.code(0xF0), ac.length(0xF0))  # ZRL
                run -= 16
            size = _category(value)
            bits.write(ac.code((run << 4) | size), ac.length((run << 4) | size))
            bits.write(value - 1 if value < 0 else value, size)
            run = 0
        if run > 0:
            bits.write(ac.code(0x00), ac.length(0x00))  # EOB
        return quantized[0]

    luma_dc = cb_dc = cr_dc = 0
    for my in range(mcus_y):
        for mx in range(mcus_x):
            for v in range(2):
                for h in range(2):
                    samples = load(luma, (my * 16 + v * 8) * luma_stride + mx * 16 + h * 8, luma_stride)
                    luma_dc = encode_block(samples, luma_quant, luma_dc, dc_luma, ac_luma)
            samples = load(cb, my * 8 * chroma_stride + mx * 8, chroma_stride)
            cb_dc = encode_block(samples, chroma_quant, cb_dc, dc_chroma, ac_chroma)
            samples = load(cr, my * 8 * chroma_stride + mx * 8, chroma_stride)
            cr_dc = encode_block(samples, chroma_quant, cr_dc, dc_chroma, ac_chroma)
    bits.flush()
    out += bits.output
    out += b"\xFF\xD9"  # EOI
    return bytes(out)


def decode_jpeg(data: bytes) -> Tuple[int, int, Rows]:
    """Decodes a JPEG (baseline or progressive) into RGB rows."""
    return _Decoder(data).decode()
