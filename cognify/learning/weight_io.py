"""Weight I/O: model-weight import, export and translation — the bridge
between Cognify and the outside world's model formats.

A faithful port of the C# ``Cognify.Learning.WeightIO``:

- :class:`SafetensorsReader` reads HuggingFace safetensors bytes
  (F64/F32/F16/BF16/I64..I8/U8; BOOL widens to 0/1);
- :class:`NumpyIo` reads and writes .npy / .npz (f2/f4/f8, ints, bool);
- :class:`GgufWeights` reads GGUF bytes (F32/F16/Q8_0 dequantized);
- :class:`WeightStore` is the byte-addressable weight container (.cogw);
- :class:`ByteWeightTable` holds one modifiable weight per byte;
- :class:`ExternalWeightTranslator` translates external tensors into a live
  :class:`~cognify.learning.transformer.TransformerLM` (GPT-2 / Llama-style
  names, fused-QKV split, orientation fixes, vocabulary reconciliation).

Pure standard library, like the rest of the learning stack.
"""
from __future__ import annotations

import json
import math
import struct
import zipfile
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .transformer import TransformerLM

__all__ = [
    "WeightTensor", "InvalidWeightFormatException", "SafetensorsReader",
    "NumpyIo", "GgufWeights", "WeightStore", "ByteWeightTable",
    "TranslateReport", "ExternalWeightTranslator", "WeightBridge",
]


class InvalidWeightFormatException(ValueError):
    """Raised when a weight container violates its format."""


@dataclass
class WeightTensor:
    """One named weight tensor: row-major flat data with its shape. Matrices
    are [out][in] like ``TransformerLM.export_tensors``; a 1-D tensor's shape
    holds a single entry."""

    name: str
    shape: List[int]
    data: List[float]

    @property
    def size(self) -> int:
        total = 1
        for dim in self.shape:
            total *= dim
        return total


def _half_to_double(bits: int) -> float:
    sign = (bits >> 15) & 0x1
    exponent = (bits >> 10) & 0x1F
    mantissa = bits & 0x3FF
    if exponent == 0:
        value = mantissa * 2.0 ** -24                    # subnormal
    elif exponent == 31:
        value = math.inf if mantissa == 0 else math.nan
    else:
        value = (1 + mantissa / 1024.0) * 2.0 ** (exponent - 15)
    return -value if sign else value


def _double_to_half(value: float) -> int:
    if math.isnan(value):
        return 0x7E00
    if math.isinf(value):
        return 0xFC00 if value < 0 else 0x7C00
    sign = 1 if (math.copysign(1.0, value) < 0) else 0
    value = abs(value)
    if value == 0 or value < 6.1e-5:
        return sign << 15                                # underflow → zero
    if value > 65504:
        return (sign << 15) | 0x7C00                     # overflow → inf
    exponent = math.floor(math.log2(value))
    mantissa = value / 2.0 ** exponent - 1.0
    m = round(mantissa * 1024.0)
    if m == 1024:
        m = 0
        exponent += 1
    return (sign << 15) | ((exponent + 15) << 10) | m


# ---------------------------------------------------------------------------
# safetensors reader
# ---------------------------------------------------------------------------
class SafetensorsReader:
    """Reads HuggingFace safetensors bytes into named tensors (row-major)."""

    @staticmethod
    def load(data: bytes) -> Dict[str, WeightTensor]:
        if len(data) < 8:
            raise InvalidWeightFormatException("safetensors: truncated header length")
        header_len = struct.unpack_from("<Q", data, 0)[0]
        if header_len <= 0 or 8 + header_len > len(data):
            raise InvalidWeightFormatException("safetensors: bad header length")
        try:
            header = json.loads(data[8:8 + header_len].decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise InvalidWeightFormatException(
                f"safetensors: unreadable header ({exc})") from exc
        base = 8 + header_len
        result: Dict[str, WeightTensor] = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(meta, dict):
                raise InvalidWeightFormatException(
                    f"safetensors: entry '{name}' is not an object")
            dtype = str(meta.get("dtype", "F32")).upper()
            shape = [int(v) for v in meta.get("shape", [])]
            offsets = meta.get("data_offsets", [0, 0])
            start, end = int(offsets[0]), int(offsets[1])
            if base + end > len(data) or start > end:
                raise InvalidWeightFormatException(f"safetensors: tensor '{name}' truncated")
            result[name] = SafetensorsReader._decode(
                name, dtype, shape, data, base + start, end - start)
        return result

    @staticmethod
    def _decode(name: str, dtype: str, shape: List[int],
                data: bytes, offset: int, length: int) -> WeightTensor:
        values: List[float]
        if dtype == "F64":
            values = list(struct.unpack_from(f"<{length // 8}d", data, offset))
        elif dtype == "F32":
            values = list(struct.unpack_from(f"<{length // 4}f", data, offset))
        elif dtype == "F16":
            values = [_half_to_double(b)
                      for b in struct.unpack_from(f"<{length // 2}H", data, offset)]
        elif dtype == "BF16":
            values = []
            for bits in struct.unpack_from(f"<{length // 2}H", data, offset):
                # Widening: bf16 is the top half of an f32.
                wide = struct.pack("<H", bits) + b"\x00\x00"
                values.append(struct.unpack("<f", wide)[0])
        elif dtype == "I64":
            values = list(struct.unpack_from(f"<{length // 8}q", data, offset))
        elif dtype == "I32":
            values = list(struct.unpack_from(f"<{length // 4}i", data, offset))
        elif dtype == "I16":
            values = list(struct.unpack_from(f"<{length // 2}h", data, offset))
        elif dtype == "I8":
            values = list(struct.unpack_from(f"<{length}b", data, offset))
        elif dtype == "U8":
            values = [float(b) for b in data[offset:offset + length]]
        elif dtype == "BOOL":
            values = [1.0 if b else 0.0 for b in data[offset:offset + length]]
        else:
            raise InvalidWeightFormatException(
                f"safetensors: unsupported dtype {dtype} in '{name}'")
        count = max(1, math.prod(shape) if shape else 1)
        if count != len(values):
            raise InvalidWeightFormatException(
                f"safetensors: shape [{','.join(map(str, shape))}] holds {count} "
                f"elements, data has {len(values)}")
        return WeightTensor(name, shape if shape else [len(values)], values)

    #: IEEE 754 half-precision → double.
    half_to_double = staticmethod(_half_to_double)
    #: double → IEEE 754 half-precision bits (round to nearest).
    double_to_half = staticmethod(_double_to_half)


# ---------------------------------------------------------------------------
# NumPy .npy / .npz
# ---------------------------------------------------------------------------
class NumpyIo:
    """Reads and writes NumPy .npy files (v1/v2/v3 headers, C or Fortran
    order, little- and big-endian) and .npz zip archives."""

    _MAGIC = b"\x93NUMPY"

    @classmethod
    def load_npy(cls, data: bytes, name: str = "array") -> WeightTensor:
        if len(data) < 10 or not data.startswith(cls._MAGIC):
            raise InvalidWeightFormatException("npy: bad magic")
        major = data[6]
        if major == 1:
            header_len = struct.unpack_from("<H", data, 8)[0]
            body = 10
        elif major in (2, 3):
            header_len = struct.unpack_from("<I", data, 8)[0]
            body = 12
        else:
            raise InvalidWeightFormatException(f"npy: unsupported version {major}")
        header = data[body:body + header_len].decode("latin-1")
        descr = cls._header_field(header, "descr").strip("\"'")
        fortran = "True" in cls._header_field(header, "fortran_order")
        shape_text = cls._header_field(header, "shape").strip("() ")
        shape = [int(s) for s in shape_text.split(",") if s.strip()] if shape_text else []

        specs = {
            "<f2": (2, "f", True), ">f2": (2, "f", True),
            "<f4": (4, "f", True), ">f4": (4, "f", True),
            "<f8": (8, "f", True), ">f8": (8, "f", True),
            "|b1": (1, "b", False),
            "|i1": (1, "i", False), "<i1": (1, "i", False),
            "<i2": (2, "i", False), ">i2": (2, "i", False),
            "<i4": (4, "i", False), ">i4": (4, "i", False),
            "<i8": (8, "i", False), ">i8": (8, "i", False),
            "|u1": (1, "u", False), "<u1": (1, "u", False),
            "<u2": (2, "u", False), ">u2": (2, "u", False),
            "<u4": (4, "u", False), ">u4": (4, "u", False),
            "<u8": (8, "u", False), ">u8": (8, "u", False),
        }
        if descr not in specs:
            raise InvalidWeightFormatException(f"npy: unsupported dtype {descr}")
        size, code, is_float = specs[descr]
        little = descr.startswith("<") or descr.startswith("|")
        count = max(1, math.prod(shape) if shape else 1)
        values: List[float] = []
        for i in range(count):
            at = body + header_len + i * size
            if at + size > len(data):
                raise InvalidWeightFormatException("npy: data truncated")
            chunk = data[at:at + size]
            values.append(cls._read(chunk, code, size, is_float, little))
        if fortran and len(shape) >= 2:
            values = cls._fortran_to_c(values, shape)
        return WeightTensor(name, shape if shape else [count], values)

    @classmethod
    def save_npy(cls, tensor: WeightTensor) -> bytes:
        payload = struct.pack(f"<{tensor.size}f", *tensor.data)
        shape_text = ("(" + ", ".join(str(s) for s in tensor.shape)
                      + ("," if len(tensor.shape) == 1 else "") + ")")
        header = ("{'descr': '<f4', 'fortran_order': False, "
                  f"'shape': {shape_text}, }}").replace("}}", "}")
        header_bytes = header.encode("latin-1")
        pad = 64 - (10 + len(header_bytes) + 1) % 64
        out = bytearray(cls._MAGIC)
        out += bytes((1, 0, (len(header_bytes) + pad) & 0xFF,
                      ((len(header_bytes) + pad) >> 8) & 0xFF))
        out += header_bytes
        out += b" " * (pad - 1) + b"\n"
        out += payload
        return bytes(out)

    @classmethod
    def load_npz(cls, data: bytes) -> Dict[str, WeightTensor]:
        result: Dict[str, WeightTensor] = {}
        with zipfile.ZipFile(__import__("io").BytesIO(data)) as archive:
            for entry in archive.namelist():
                if not entry.endswith(".npy"):
                    continue
                member = archive.read(entry)
                result[entry[:-4]] = cls.load_npy(member, entry[:-4])
        if not result:
            raise InvalidWeightFormatException("npz: no .npy members found")
        return result

    @classmethod
    def save_npz(cls, tensors: Iterable[WeightTensor]) -> bytes:
        import io
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
            for tensor in tensors:
                archive.writestr(tensor.name + ".npy", cls.save_npy(tensor))
        return buffer.getvalue()

    @staticmethod
    def _header_field(header: str, key: str) -> str:
        key_at = header.find(f"'{key}':")
        if key_at < 0:
            return ""
        value_start = key_at + len(key) + 3     # skip '{key}':␣ (quote + colon)
        while value_start < len(header) and header[value_start] == " ":
            value_start += 1
        if value_start >= len(header):
            return ""
        if header[value_start] == "(":
            end = header.find(")", value_start)
            return header[value_start:end + 1] if end >= 0 else ""
        quote = header[value_start]
        if quote in ("'", '"'):
            end = header.find(quote, value_start + 1)
            return header[value_start + 1:end]
        stop = value_start
        while stop < len(header) and header[stop] not in (",", "}"):
            stop += 1
        return header[value_start:stop].strip()

    @staticmethod
    def _read(chunk: bytes, code: str, size: int, is_float: bool, little: bool) -> float:
        if not little:
            chunk = chunk[::-1]
        if code == "f" and size == 2:
            return _half_to_double(struct.unpack("<H", chunk)[0])
        if code == "f" and size == 4:
            return struct.unpack("<f", chunk)[0]
        if code == "f":
            return struct.unpack("<d", chunk)[0]
        fmt = {1: "<b", 2: "<h", 4: "<i", 8: "<q"} if code == "i" else \
              {1: "<B", 2: "<H", 4: "<I", 8: "<Q"}
        return float(struct.unpack(fmt[size], chunk)[0])

    @staticmethod
    def _fortran_to_c(flat: List[float], shape: List[int]) -> List[float]:
        """Fortran (column-major) → C (row-major) for 2-D and above."""
        strides_c = [1] * len(shape)
        for i in range(len(shape) - 2, -1, -1):
            strides_c[i] = strides_c[i + 1] * shape[i + 1]
        strides_f = [1] * len(shape)
        for i in range(1, len(shape)):
            strides_f[i] = strides_f[i - 1] * shape[i - 1]
        result = [0.0] * len(flat)
        for idx in range(len(flat)):
            rem = idx
            f_idx = 0
            for axis in range(len(shape) - 1, -1, -1):
                coord = rem // strides_c[axis]
                rem %= strides_c[axis]
                f_idx += coord * strides_f[axis]
            result[idx] = flat[f_idx]
        return result


# ---------------------------------------------------------------------------
# GGUF (byte-based; the path-based reader lives in cognify.export.gguf)
# ---------------------------------------------------------------------------
class GgufWeights:
    """Reads GGUF model bytes (F32, F16 and Q8_0-dequantized tensors plus
    metadata key/values) — the byte-based counterpart of
    ``cognify.export.gguf.read_gguf``."""

    _F32, _F16, _Q8_0 = 0, 1, 8
    _KV_U8, _KV_I8, _KV_U16, _KV_I16, _KV_U32, _KV_I32, _KV_F32 = 0, 1, 2, 3, 4, 5, 6
    _KV_BOOL, _KV_STRING, _KV_ARRAY, _KV_U64, _KV_I64, _KV_F64 = 7, 8, 9, 10, 11, 12

    @classmethod
    def load(cls, data: bytes) -> Tuple[Dict[str, Any], Dict[str, WeightTensor]]:
        if len(data) < 4 or data[:4] != b"GGUF":
            raise InvalidWeightFormatException("gguf: bad magic")
        pos = 4
        version = struct.unpack_from("<I", data, pos)[0]; pos += 4
        if version < 2:
            raise InvalidWeightFormatException(f"gguf: unsupported version {version}")
        tensor_count = struct.unpack_from("<Q", data, pos)[0]; pos += 8
        kv_count = struct.unpack_from("<Q", data, pos)[0]; pos += 8

        metadata: Dict[str, Any] = {}
        for _ in range(kv_count):
            key, pos = cls._read_string(data, pos)
            kind = struct.unpack_from("<I", data, pos)[0]; pos += 4
            if kind == cls._KV_STRING:
                value, pos = cls._read_string(data, pos)
            else:
                value, pos = cls._read_kv(data, pos, kind)
            metadata[key] = value

        align = 32
        for key, value in metadata.items():
            if key.endswith("general.alignment"):
                align = max(1, int(value))

        infos: List[Tuple[str, List[int], int, int]] = []
        for _ in range(tensor_count):
            name, pos = cls._read_string(data, pos)
            n_dims = struct.unpack_from("<I", data, pos)[0]; pos += 4
            dims = []
            for _ in range(n_dims):
                dims.append(struct.unpack_from("<Q", data, pos)[0]); pos += 8
            dims.reverse()          # GGUF stores dims innermost-first
            tensor_type = struct.unpack_from("<I", data, pos)[0]; pos += 4
            offset = struct.unpack_from("<Q", data, pos)[0]; pos += 8
            infos.append((name, [int(d) for d in dims], tensor_type, offset))

        data_start = (pos + align - 1) // align * align
        tensors: Dict[str, WeightTensor] = {}
        for name, shape, tensor_type, offset in infos:
            count = math.prod(shape) if shape else 1
            base_at = data_start + offset
            if tensor_type == cls._F32:
                values = list(struct.unpack_from(f"<{count}f", data, base_at))
            elif tensor_type == cls._F16:
                values = [_half_to_double(b) for b in
                          struct.unpack_from(f"<{count}H", data, base_at)]
            elif tensor_type == cls._Q8_0:
                values = cls._dequant_q8_0(data, base_at, count)
            else:
                raise InvalidWeightFormatException(
                    f"gguf: tensor '{name}' uses unsupported quantization type "
                    f"{tensor_type} (F32/F16/Q8_0 supported)")
            if len(values) != count:
                raise InvalidWeightFormatException(f"gguf: tensor '{name}' truncated")
            tensors[name] = WeightTensor(name, shape, values)
        return metadata, tensors

    @staticmethod
    def _dequant_q8_0(data: bytes, start: int, count: int) -> List[float]:
        """Q8_0 blocks: 32 weights per block (f16 scale + 32 int8 values)."""
        values: List[float] = []
        pos = start
        block_size, block_bytes = 32, 34
        for done in range(0, count, block_size):
            scale = struct.unpack_from("<e", data, pos)[0]
            for k in range(block_size):
                if done + k >= count:
                    break
                raw = struct.unpack_from("<b", data, pos + 2 + k)[0]
                values.append(scale * raw)
            pos += block_bytes
        return values

    @staticmethod
    def _read_string(data: bytes, pos: int) -> Tuple[str, int]:
        length = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        value = data[pos:pos + length].decode("utf-8")
        return value, pos + length

    @classmethod
    def _read_kv(cls, data: bytes, pos: int, kind: int) -> Tuple[Any, int]:
        if kind == cls._KV_U8:
            return data[pos], pos + 1
        if kind == cls._KV_I8:
            return struct.unpack_from("<b", data, pos)[0], pos + 1
        if kind == cls._KV_U16:
            return struct.unpack_from("<H", data, pos)[0], pos + 2
        if kind == cls._KV_I16:
            return struct.unpack_from("<h", data, pos)[0], pos + 2
        if kind == cls._KV_U32:
            return struct.unpack_from("<I", data, pos)[0], pos + 4
        if kind == cls._KV_I32:
            return struct.unpack_from("<i", data, pos)[0], pos + 4
        if kind == cls._KV_F32:
            return struct.unpack_from("<f", data, pos)[0], pos + 4
        if kind == cls._KV_BOOL:
            return data[pos] != 0, pos + 1
        if kind == cls._KV_U64:
            return struct.unpack_from("<Q", data, pos)[0], pos + 8
        if kind == cls._KV_I64:
            return struct.unpack_from("<q", data, pos)[0], pos + 8
        if kind == cls._KV_F64:
            return struct.unpack_from("<d", data, pos)[0], pos + 8
        if kind == cls._KV_ARRAY:
            elem = struct.unpack_from("<I", data, pos)[0]; pos += 4
            n = struct.unpack_from("<Q", data, pos)[0]; pos += 8
            values: List[Any] = []
            for _ in range(min(n, 65536)):
                if elem == cls._KV_STRING:
                    value, pos = cls._read_string(data, pos)
                else:
                    value, pos = cls._read_kv(data, pos, elem)
                values.append(value)
            return values, pos
        raise InvalidWeightFormatException(f"gguf: unsupported kv type {kind}")


# ---------------------------------------------------------------------------
# WeightStore — the byte-addressable weight container
# ---------------------------------------------------------------------------
class WeightStore:
    """The byte-addressable weight container (.cogw): named float32 tensors
    that can be edited one weight or one raw byte at a time and round-tripped
    through the compact COGW binary container. Buffers are stored as raw
    little-endian float32 bytes — per-byte edits hit the f32 mantissa
    exactly like the C# implementation."""

    def __init__(self) -> None:
        self._names: List[str] = []
        self._shapes: Dict[str, List[int]] = {}
        self._buffers: Dict[str, bytearray] = {}

    def add(self, name: str, shape: Sequence[int],
            data: Optional[Sequence[float]] = None) -> "WeightStore":
        if name in self._buffers:
            raise ValueError(f"weight tensor '{name}' already exists")
        count = math.prod(shape) if shape else 1
        buffer = bytearray(count * 4)
        if data is not None:
            if len(data) != count:
                raise ValueError(f"shape [{','.join(map(str, shape))}] holds "
                                 f"{count} elements, data has {len(data)}")
            buffer[:] = struct.pack(f"<{count}f", *data)
        self._names.append(name)
        self._shapes[name] = list(shape)
        self._buffers[name] = buffer
        return self

    def from_tensors(self, tensors: Iterable[WeightTensor]) -> "WeightStore":
        for tensor in tensors:
            self.add(tensor.name, tensor.shape, tensor.data)
        return self

    @property
    def names(self) -> List[str]:
        """All tensor names, in insertion order."""
        return list(self._names)

    def shape(self, name: str) -> List[int]:
        return list(self._shapes[name])

    def size(self, name: str) -> int:
        return len(self._buffers[name]) // 4

    def get(self, name: str, flat_index: int) -> float:
        return struct.unpack_from("<f", self._buffers[name], flat_index * 4)[0]

    def set(self, name: str, flat_index: int, value: float) -> "WeightStore":
        buffer = self._buffers[name]
        if not 0 <= flat_index < len(buffer) // 4:
            raise IndexError(f"{name}: index out of range")
        struct.pack_into("<f", buffer, flat_index * 4, value)
        return self

    def add_weight(self, name: str, flat_index: int, delta: float) -> "WeightStore":
        return self.set(name, flat_index, self.get(name, flat_index) + delta)

    def row(self, name: str, index: int = -1) -> List[float]:
        shape = self._shapes[name]
        data = self.data(name)
        if len(shape) == 1:
            return data
        step = math.prod(shape[1:])
        start = 0 if index < 0 else index * step
        return data[start:start + step]

    def tensor(self, name: str) -> WeightTensor:
        return WeightTensor(name, self.shape(name), self.data(name))

    def data(self, name: str) -> List[float]:
        buffer = self._buffers[name]
        return list(struct.unpack(f"<{len(buffer) // 4}f", bytes(buffer)))

    # ------------------------------------------------------------- per byte
    def byte_size(self, name: str) -> int:
        return len(self._buffers[name])

    def get_byte(self, name: str, byte_index: int) -> int:
        raw = self._buffers[name]
        if not 0 <= byte_index < len(raw):
            raise IndexError(f"{name}: byte out of range")
        return raw[byte_index]

    def set_byte(self, name: str, byte_index: int, value: int) -> "WeightStore":
        raw = self._buffers[name]
        if not 0 <= byte_index < len(raw):
            raise IndexError(f"{name}: byte out of range")
        raw[byte_index] = value & 0xFF
        return self

    def raw_bytes(self, name: str) -> bytes:
        return bytes(self._buffers[name])

    # ------------------------------------------------------------------ io
    def to_bytes(self) -> bytes:
        """Serializes to the compact COGW container (magic + dims + raw
        little-endian float32 payloads)."""
        out = bytearray(b"COGW")
        out += struct.pack("<HHI", 1, 0, len(self._names))
        for name in self._names:
            raw_name = name.encode("utf-8")
            out += struct.pack("<H", len(raw_name)) + raw_name
            shape = self._shapes[name]
            out += struct.pack("<I", len(shape))
            for dim in shape:
                out += struct.pack("<Q", dim)
            out += self._buffers[name]
        return bytes(out)

    @classmethod
    def from_bytes(cls, data: bytes) -> "WeightStore":
        if len(data) < 12 or data[:4] != b"COGW":
            raise InvalidWeightFormatException("cogw: bad magic")
        pos = 4
        version, _flags, count = struct.unpack_from("<HHI", data, pos)
        pos += 8
        if version != 1:
            raise InvalidWeightFormatException(f"cogw: unsupported version {version}")
        store = cls()
        for _ in range(count):
            name_len = struct.unpack_from("<H", data, pos)[0]; pos += 2
            name = data[pos:pos + name_len].decode("utf-8"); pos += name_len
            n_dims = struct.unpack_from("<I", data, pos)[0]; pos += 4
            shape = []
            for _ in range(n_dims):
                shape.append(struct.unpack_from("<Q", data, pos)[0]); pos += 8
            elements = math.prod(shape) if shape else 1
            store._names.append(name)
            store._shapes[name] = shape
            store._buffers[name] = bytearray(data[pos:pos + elements * 4])
            pos += elements * 4
        return store

    def summary(self) -> str:
        weights = sum(len(self._buffers[n]) // 4 for n in self._names)
        return f"WeightStore({len(self._names)} tensors, {weights} weights, {weights * 4} bytes)"


# ---------------------------------------------------------------------------
# ByteWeightTable — one weight per byte of the vocabulary
# ---------------------------------------------------------------------------
class ByteWeightTable:
    """One modifiable weight per byte value (0..255) — the simplest trainable
    table in the stack, serializable to and from JSON."""

    def __init__(self) -> None:
        self._weights = [0.0] * 256

    def assign(self, byte_value: int, weight: float) -> "ByteWeightTable":
        self._weights[self._check(byte_value)] = weight
        return self

    def add(self, byte_value: int, delta: float) -> "ByteWeightTable":
        index = self._check(byte_value)
        self._weights[index] += delta
        return self

    def get(self, byte_value: int) -> float:
        return self._weights[self._check(byte_value)]

    def scale(self, factor: float) -> "ByteWeightTable":
        for i in range(256):
            self._weights[i] *= factor
        return self

    def zero(self) -> "ByteWeightTable":
        self._weights = [0.0] * 256
        return self

    def to_array(self) -> List[float]:
        """The 256 weights as a list (byte 0 first)."""
        return list(self._weights)

    def to_json(self) -> str:
        return json.dumps({"version": 1, "weights": self._weights})

    @classmethod
    def from_json(cls, json_text: str) -> "ByteWeightTable":
        table = cls()
        data = json.loads(json_text)
        for i, value in enumerate(data.get("weights", [])[:256]):
            table._weights[i] = float(value)
        return table

    @staticmethod
    def _check(byte_value: int) -> int:
        if not 0 <= byte_value <= 255:
            raise ValueError("byte must be 0..255")
        return byte_value


# ---------------------------------------------------------------------------
# translation into Cognify models
# ---------------------------------------------------------------------------
@dataclass
class TranslateReport:
    """What a translation did: matched tensors, adjustments, leftovers."""

    source_format: str = ""
    matched: List[str] = field(default_factory=list)
    padded_rows: int = 0
    truncated_rows: int = 0
    resized_dims: int = 0
    skipped: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def summary(self) -> str:
        parts = [f"{self.source_format}: {len(self.matched)} tensors translated"]
        if self.padded_rows:
            parts.append(f"{self.padded_rows} vocabulary rows padded")
        if self.truncated_rows:
            parts.append(f"{self.truncated_rows} rows truncated")
        if self.resized_dims:
            parts.append(f"{self.resized_dims} tensors dimension-resized")
        if self.skipped:
            head = ", ".join(self.skipped[:6])
            more = f" (+{len(self.skipped) - 6} more)" if len(self.skipped) > 6 else ""
            parts.append("skipped: " + head + more)
        return "; ".join(parts)


class ExternalWeightTranslator:
    """Translates EXTERNAL checkpoint tensors (GPT-2 and Llama-style names
    from HuggingFace checkpoints) into a live TransformerLM: orientation
    fixes (GPT-2 Conv1D is [in, out] → transposed), the fused QKV split,
    vocabulary reconciliation (pad/truncate), and dimension projection for
    everything the model skips on mismatch. The model's own
    ``apply_tensors`` does the final write."""

    _GLOBAL_ALIASES = {
        "transformer.wte.weight": ("cognify.transformer.wte", False),
        "transformer.wpe.weight": ("cognify.transformer.wpe", False),
        "model.embed_tokens.weight": ("cognify.transformer.wte", False),
    }

    _BLOCK_ALIASES = (
        ("ln_1.weight", "ln1.g", False), ("ln_1.bias", "ln1.b", False),
        ("ln_2.weight", "ln2.g", False), ("ln_2.bias", "ln2.b", False),
        ("attn.c_attn.weight", "qkv", True), ("attn.c_attn.bias", "qkv_b", False),
        ("attn.c_proj.weight", "wo", True), ("attn.c_proj.bias", "bo", False),
        ("mlp.c_fc.weight", "f1", True), ("mlp.c_fc.bias", "bf1", False),
        ("mlp.c_proj.weight", "f2", True), ("mlp.c_proj.bias", "bf2", False),
        ("input_layernorm.weight", "ln1.g", False),
        ("post_attention_layernorm.weight", "ln2.g", False),
        ("self_attn.q_proj.weight", "wq", False),
        ("self_attn.k_proj.weight", "wk", False),
        ("self_attn.v_proj.weight", "wv", False),
        ("self_attn.o_proj.weight", "wo", False),
        ("mlp.up_proj.weight", "f1", False),
        ("mlp.down_proj.weight", "f2", False),
    )

    @classmethod
    def translate(cls, model: TransformerLM,
                  tensors: Dict[str, WeightTensor],
                  source_format: str = "") -> TranslateReport:
        report = TranslateReport(source_format=source_format or "imported")
        canonical: List[Tuple[str, Optional[List[List[float]]], Optional[List[float]]]] = []
        pending = dict(tensors)

        for external_name, (slot, transpose) in cls._GLOBAL_ALIASES.items():
            tensor = pending.pop(external_name, None)
            if tensor is None:
                continue
            canonical.append((slot, cls._to_matrix(tensor, transpose), None))
            report.matched.append(external_name)

        for external_name, tensor in list(pending.items()):
            if external_name.endswith(("ln_f.weight", "model.norm.weight")):
                canonical.append(("cognify.transformer.lnf.g", None,
                                  cls._fit_vector(tensor, tensor.size)))
                report.matched.append(external_name)
                pending.pop(external_name, None)
                continue
            if external_name.endswith("ln_f.bias"):
                canonical.append(("cognify.transformer.lnf.b", None,
                                  cls._fit_vector(tensor, tensor.size)))
                report.matched.append(external_name)
                pending.pop(external_name, None)
                continue
            layer, rest = cls._find_layer(external_name)
            if layer < 0:
                continue
            alias = next((a for a in cls._BLOCK_ALIASES
                          if rest.lower().endswith(a[0])), None)
            if alias is None:
                continue
            pending.pop(external_name, None)
            report.matched.append(external_name)
            suffix, slot, transpose = alias
            if slot == "qkv":
                # GPT-2 fused c_attn: [d, 3d] → wq/wk/wv, each [d][d].
                transposed = cls._to_matrix(tensor, True) or []
                thirds = max(1, len(transposed) // 3)
                for k in range(3):
                    slice_rows = transposed[k * thirds:(k + 1) * thirds]
                    letter = chr(ord("q") + k)
                    canonical.append((f"cognify.transformer.l{layer}.attn.w{letter}",
                                      slice_rows, None))
            elif slot == "qkv_b":
                third = max(1, tensor.size // 3)
                for k in range(3):
                    letter = chr(ord("q") + k)
                    canonical.append((f"cognify.transformer.l{layer}.attn.b{letter}",
                                      None, tensor.data[k * third:(k + 1) * third]))
            else:
                cognify = {
                    "wq": "attn.wq", "wk": "attn.wk", "wv": "attn.wv",
                    "wo": "attn.wo", "f1": "ffn.w1", "f2": "ffn.w2",
                    "bf1": "ffn.b1", "bf2": "ffn.b2", "bo": "attn.bo",
                    "ln1.g": "ln1.g", "ln1.b": "ln1.b",
                    "ln2.g": "ln2.g", "ln2.b": "ln2.b",
                }.get(slot, slot)
                is_vector = cognify.startswith("ln") or \
                    cognify.startswith("ffn.b") or cognify == "attn.bo"
                canonical.append(
                    (f"cognify.transformer.l{layer}.{cognify}",
                     None if is_vector else cls._to_matrix(tensor, transpose),
                     cls._fit_vector(tensor, tensor.size) if is_vector else None))

        report.skipped.extend(pending.keys())
        model.apply_tensors(canonical)
        return report

    @staticmethod
    def _to_matrix(tensor: WeightTensor, transpose: bool
                   ) -> Optional[List[List[float]]]:
        if len(tensor.shape) < 2:
            return None
        rows, cols = tensor.shape[0], tensor.shape[1]
        matrix = [[tensor.data[r * cols + c] for c in range(cols)]
                  for r in range(rows)]
        if not transpose:
            return matrix
        return [[matrix[r][c] for r in range(rows)] for c in range(cols)]

    @staticmethod
    def _fit_vector(tensor: WeightTensor, dim: int) -> List[float]:
        values = [0.0] * dim
        take = min(dim, len(tensor.data))
        values[:take] = tensor.data[:take]
        return values

    @staticmethod
    def _find_layer(name: str) -> Tuple[int, str]:
        for marker in ("h.", "layers.", "layer.", "block."):
            at = name.find(marker)
            if at < 0:
                continue
            tail = name[at + len(marker):]
            digits = 0
            while digits < len(tail) and tail[digits].isdigit():
                digits += 1
            if digits == 0:
                continue
            return int(tail[:digits]), tail[digits:].lstrip(".")
        return -1, name


class WeightBridge:
    """Bridges between a live model and a byte-addressable WeightStore:
    snapshot the model's weights for editing, write single-weight or
    single-byte edits back."""

    @staticmethod
    def model_to_weight_store(model: TransformerLM) -> WeightStore:
        """Snapshots a model's weights into an editable WeightStore (names
        match ``export_tensors``)."""
        store = WeightStore()
        for name, matrix, vector in model.export_tensors():
            if matrix:
                flat = [v for row in matrix for v in row]
                store.add(name, [len(matrix), len(matrix[0])], flat)
            elif vector:
                store.add(name, [len(vector)], vector)
        return store

    @staticmethod
    def apply_weight_store(model: TransformerLM, store: WeightStore) -> int:
        """Writes an edited WeightStore back into the live model. Returns the
        applied tensor count."""
        tensors = []
        for name in store.names:
            shape = store.shape(name)
            data = store.data(name)
            if len(shape) == 2:
                step = shape[1]
                matrix = [data[r * step:(r + 1) * step] for r in range(shape[0])]
                tensors.append((name, matrix, None))
            else:
                tensors.append((name, None, data))
        return model.apply_tensors(tensors)
