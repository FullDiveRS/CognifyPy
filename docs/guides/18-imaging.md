# 18 — Imaging codecs

> **C#:** `src/Cognify/Imaging/` (ImageIO.cs, PixelBuffer.cs, PngCodec.cs, JpegCodec.cs, BmpCodec.cs, GifCodec.cs, GlyphAtlas.cs, OcrEngine.cs) · **Python:** `cognify/capabilities/imaging.py`, `jpeg_codec.py`, `gif_codec.py` · **Tests:** `ImagingCompatibilityTests` (+ `test_imaging_compat.py`)

## What it is

Hand-written, dependency-free image codecs underpinning everything that touches pixels — generated media, vision stimuli, round-trip tests. No System.Drawing, no external image library, byte-for-byte compatible with real files.

## The surface

`PixelBuffer` — packed RGB, row-major, 3 B/px, size limit 1..8192 per side: `GetPixel`/`SetPixel`, `ToGrayscale()` (Rec.601 luma), `IsUniform`, `Crop` (clamped). `ImageIO.Decode(byte[])` sniffs magic bytes and dispatches; `Load(path)`, `Encode(buffer, ImageFormat)` (JPEG at quality 85), `EncodeJpeg(buffer, quality)`, `ExtensionOf`, `IsSupported(byte[])`.

| Codec | Read | Write |
|---|---|---|
| **PNG** | bit depths 1/2/4/8/16; grayscale, RGB, palette (≤8bpp), gray+alpha, RGBA; **Adam7 interlaced**; 16-bit takes the high byte; sub-byte samples scaled by maxval; caps 2²⁰/side, 100 M pixels; APNG → first IDAT frame | 8-bit truecolor; **adaptive filtering**: every scanline tries filters 0–4 (None/Sub/Up/Average/Paeth) and keeps the one with the smallest sum-of-absolute-differences; zlib optimal; table CRC32 |
| **JPEG** | **baseline (SOF0/1) and progressive (SOF2)**; gray + YCbCr with any chroma subsampling; restart markers; **EXIF orientation**; Adobe APP14; shared DCT kernel; MSB-first bit reader with FF00 unstuffing | baseline export, quality 1–100 scaled by the libjpeg formula, **4:2:0 chroma subsampling**, standard Annex Huffman tables |
| **BMP** | 1/4/8-bit palette, 24-bit, 32-bit; `BITMAPCOREHEADER` or `BITMAPINFOHEADER`+ | 24-bit uncompressed |
| **GIF** | first frame / all frames; global+local color tables, sub-rectangles, interlacing, transparency, all three disposal methods with browser-style compositing; LZW decompress with corrupt-code detection | `EncodeAnimation(frames, delayCentiseconds)`: GIF89a, one palette (exact ≤256 colors else **median-cut**), NETSCAPE loop-forever, per-frame delay clamp; GIF-variant LZW (LSB-first, min code size = palette bits) |
| **PNM** | P1–P6 ASCII and binary (PBM/PGM/PPM), `#` comments, maxval to 65535 | binary P6 |

WebP is explicitly not built in. Helpers: `GlyphAtlas` (built-in bitmap font for caption stamping) and `OcrEngine` (reads stamped text back off generated stills — the mind can re-read its own images).

## Use

```csharp
var buffer = ImageIO.Load("photo.jpg");            // progressive JPEGs welcome
var small = buffer.Crop(10, 10, 200, 150).ToGrayscale();
File.WriteAllBytes("out.png", PngCodec.Encode(small, adaptive: true));
var frames = GifCodec.DecodeAllFrames(File.ReadAllBytes("anim.gif"));
```

```python
from cognify.capabilities.imaging import decode_image, encode_image
from cognify.capabilities.jpeg_codec import encode_jpeg
buffer = decode_image(open("photo.jpg", "rb").read())
png = encode_image(buffer, "png")
```

## Python twin

Full parity including adaptive PNG filters, APNG, wide format decode and the complete JPEG codec (`test_imaging_compat.py` shares the compatibility corpus philosophy with the C# suite).

## Gotchas

- JPEG decode honors EXIF orientation; pixel coordinates after decode are post-orientation.
- GIF encoding builds ONE palette for the whole animation — heavily varying palettes may quantize via median-cut.
- `ImageIO.Decode` throws descriptive `ImageDecodeException`s rather than returning nulls.
