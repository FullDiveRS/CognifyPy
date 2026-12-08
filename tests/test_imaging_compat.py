"""Codec compatibility tests: formats produced by other tools and our own
encoders — the Python mirror of the C# ``ImagingCompatibilityTests``."""
import io

import pytest

from cognify.capabilities.imaging import (decode_bmp, decode_image, decode_png,
                                          decode_pnm, encode_bmp, encode_image,
                                          encode_jpeg, encode_png, encode_ppm,
                                          extension_of, is_supported)
from cognify.capabilities.jpeg_codec import decode_jpeg, looks_like_jpeg

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:  # pragma: no cover
    HAS_PIL = False


def sample(width: int = 97, height: int = 61):
    return [[((x * 255 // (width - 1) + y) % 256,
              y * 255 // (height - 1),
              (x * 7 + y * 13) * 31 % 256) for x in range(width)]
            for y in range(height)]


def test_png_adaptive_filtering_never_makes_the_file_larger():
    image = sample()
    adaptive = encode_png(97, 61, image, adaptive=True)
    plain = encode_png(97, 61, image, adaptive=False)
    assert len(adaptive) <= len(plain)
    assert len(adaptive) < len(plain) / 4


@pytest.mark.parametrize("adaptive", [True, False])
def test_png_encode_decode_round_trips_exactly(adaptive):
    image = sample()
    decoded = decode_png(encode_png(97, 61, image, adaptive))
    assert decoded[2] == image


def test_png_adaptive_output_is_readable_by_pillow():
    if not HAS_PIL:
        pytest.skip("Pillow not installed")
    data = encode_png(97, 61, sample(), adaptive=True)
    image = Image.open(io.BytesIO(data)).convert("RGB")
    assert list(image.getdata()) == [p for row in sample() for p in row]


@pytest.mark.skipif(not HAS_PIL, reason="Pillow not installed")
@pytest.mark.parametrize("mode", ["1", "L", "P", "LA", "RGBA", "RGB"])
def test_png_decode_covers_bit_depths_palettes_and_alpha(mode):
    base = Image.new("RGB", (23, 11))
    base.putdata([(x * 11 % 256, y * 23 % 256, (x + y) % 256)
                  for y in range(11) for x in range(23)])
    variant = base.convert(mode)
    buf = io.BytesIO()
    variant.save(buf, "PNG")
    _, _, rows = decode_png(buf.getvalue())
    expected = list(variant.convert("RGB").getdata())
    got = [p for row in rows for p in row]
    delta = sum(abs(a - b) for pa, pb in zip(got, expected) for a, b in zip(pa, pb))
    assert delta <= 6 * len(got)  # sub-byte depths scale; 8-bit is exact


@pytest.mark.skipif(not HAS_PIL, reason="Pillow not installed")
def test_png_decode_handles_interlacing():
    base = Image.new("RGB", (33, 19))
    base.putdata([(x * 8 % 256, y * 13 % 256, (x * y) % 256)
                  for y in range(19) for x in range(33)])
    buf = io.BytesIO()
    base.save(buf, "PNG", interlace=True)
    _, _, rows = decode_png(buf.getvalue())
    expected = list(base.getdata())
    assert [p for row in rows for p in row] == expected


def test_pnm_decodes_ascii_and_sixteen_bit_samples():
    ascii_image = decode_pnm(b"P3\n2 1\n255\n255 0 0 0 255 0\n")
    assert ascii_image[2][0][0] == (255, 0, 0)
    assert ascii_image[2][0][1] == (0, 255, 0)

    # Two 16-bit gray samples scaled by maxval: 65535 is white,
    # 0x8000 is 32768*255/65535 = 127.
    sixteen = decode_pnm(b"P5\n2 1\n65535\n" + bytes([0xFF, 0xFF, 0x80, 0x00]))
    assert sixteen[2][0][0] == (255, 255, 255)
    assert sixteen[2][0][1] == (127, 127, 127)


def test_bmp_decodes_core_header_with_palette():
    # BITMAPCOREHEADER (12 bytes), 2x1 at 1 bit per pixel, two BGR palette entries.
    import struct
    out = bytearray(b"BM")
    out += struct.pack("<I", 14 + 12 + 6 + 4)          # file size
    out += b"\x00\x00\x00\x00"                          # reserved
    out += struct.pack("<I", 14 + 12 + 6)               # pixel offset
    out += struct.pack("<I", 12)                        # header size
    out += struct.pack("<HHHH", 2, 1, 1, 1)             # w, h, planes, bpp
    out += bytes([0, 0, 255, 255, 0, 0])                # palette: red, blue
    out += bytes([0x40, 0, 0, 0])                       # indices in the top bits
    image = decode_bmp(bytes(out))
    assert image[0] == 2 and image[1] == 1
    assert image[2][0][0] == (255, 0, 0)
    assert image[2][0][1] == (0, 0, 255)


@pytest.mark.skipif(not HAS_PIL, reason="Pillow not installed")
def test_bmp_round_trips_through_pillow():
    data = encode_bmp(97, 61, sample())
    image = Image.open(io.BytesIO(data)).convert("RGB")
    assert list(image.getdata()) == [p for row in sample() for p in row]
    assert decode_bmp(data)[2] == sample()


def test_image_io_recognises_jpeg_and_maps_its_extension():
    data = encode_jpeg(16, 16, sample(16, 16), 85)
    assert looks_like_jpeg(data)
    assert data[:3] == b"\xFF\xD8\xFF"
    assert is_supported(data)
    assert extension_of("jpeg") == ".jpg"
    assert len(encode_jpeg(16, 16, sample(16, 16), 85)) == len(data)


@pytest.mark.parametrize("quality", [85, 50])
def test_jpeg_encode_decode_keeps_dimensions_and_stays_close(quality):
    image = sample()
    data = encode_jpeg(97, 61, image, quality)
    width, height, decoded = decode_jpeg(data)
    assert width == 97 and height == 61
    error = sum(abs(image[y][x][c] - decoded[y][x][c])
                for y in range(61) for x in range(97) for c in range(3))
    mean = error / (61 * 97 * 3)
    assert mean < 40, f"mean absolute error {mean:.1f} at quality {quality}"


def test_corrupt_inputs_are_rejected_with_a_clear_error():
    with pytest.raises(Exception):
        decode_image(b"\x89PNG\r\n\x1a\n" + bytes(40))
    data = encode_jpeg(32, 32, sample(32, 32), 80)
    with pytest.raises(Exception):
        decode_image(data[:len(data) // 2])
    with pytest.raises(Exception):
        decode_image(bytes([1, 2, 3, 4, 5]))


@pytest.mark.skipif(not HAS_PIL, reason="Pillow not installed")
def test_jpeg_decode_matches_pillow_within_tolerance():
    # Pillow's own decode is the reference: our decoder must stay close.
    import random
    rng = random.Random(7)
    image = Image.new("RGB", (83, 47))
    image.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256))
                   for _ in range(83 * 47)])
    for kwargs in ({}, {"progressive": True}, {"progressive": True, "optimize": True}):
        buf = io.BytesIO()
        image.save(buf, "JPEG", q=90, **kwargs)
        _, _, rows = decode_jpeg(buf.getvalue())
        reference = list(Image.open(buf).getdata())
        delta = sum(abs(rows[y][x][c] - reference[y * 83 + x][c])
                    for y in range(47) for x in range(83) for c in range(3))
        mean = delta / (83 * 47 * 3)
        assert mean < 3.0, f"decoder diverges from Pillow ({mean:.2f}) for {kwargs}"


def test_image_dispatch_and_encode():
    png = encode_image(4, 2, [[(1, 2, 3)] * 4] * 2, "png")
    assert png[:4] == b"\x89PNG"
    assert decode_image(png)[2] == [[(1, 2, 3)] * 4] * 2
    ppm = encode_image(4, 2, [[(1, 2, 3)] * 4] * 2, "ppm")
    assert ppm[:2] == b"P6"
    assert decode_image(ppm)[2] == [[(1, 2, 3)] * 4] * 2
    bmp = encode_image(4, 2, [[(1, 2, 3)] * 4] * 2, "bmp")
    assert bmp[:2] == b"BM"
    assert decode_image(bmp)[2] == [[(1, 2, 3)] * 4] * 2
