import importlib.util
import io
import json
import math
import struct
import time
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from ecgai.core import FS, LEADS, N_SAMPLES, SignalStore, label_col
from ecgai.data import ptbxl
from ecgai.data.signal_utils import normalize_lead_name, to_canonical
from ecgai.data.store import create_signal_array, write_manifest
import ecgai.preprocess as preprocess_module
from ecgai.meta import SCHEMA_VERSION, ModelMeta, TaskMeta, check_input_check, check_preprocess, check_thresholds, parse_meta_json, risk_band, sigmoid
from ecgai.preprocess import (
    BMP16_ERROR,
    PreprocessSpec,
    UnsupportedImageError,
    bmp_bits_per_pixel,
    decode_gray,
    decode_image,
    exif_orientation,
    is_blank,
    jpeg_exif_orientation,
    letterbox,
    letterbox_box,
    model_input,
    model_input_from_bytes,
    png_exif_orientation,
    preprocess,
    preprocess_bytes,
    rotate_image,
    tiff_orientation,
    to_gray,
)
from ecgai.tasks import INPUT_CHECK_TASK, TASK_KEYS, TASKS


def test_task_registry_is_consistent():
    assert len(set(TASK_KEYS)) == len(TASKS)
    assert {t.group for t in TASKS} <= {"target", "finding", "aux"}
    assert {t.kind for t in TASKS} <= {"diagnosis", "risk"}


def test_to_canonical_resamples_reorders_and_pads():
    fs = 500
    t = np.arange(0, 8 * fs) / fs  # 8 s, shorter than the canonical 10 s
    names = ["V6", "AVR", "I"]
    sig = np.stack([0.5 * np.sin(2 * np.pi * 5 * t), np.full_like(t, -1.0), 1.5 * np.sin(2 * np.pi * 1 * t)], axis=1)
    out = to_canonical(sig, fs, names)
    assert out.shape == (12, N_SAMPLES) and out.dtype == np.int16
    n = 8 * FS
    # I: 1 Hz sine, 1.5 mV amplitude, in microvolts
    expected = 1500 * np.sin(2 * np.pi * 1 * np.arange(n) / FS)
    assert np.abs(out[LEADS.index("I"), 50 : n - 50] - expected[50 : n - 50]).max() < 15
    assert abs(out[LEADS.index("aVR"), 100 : n - 100].mean() + 1000) < 5
    assert np.abs(out[LEADS.index("V6"), 100 : n - 100]).max() == pytest.approx(500, abs=10)
    assert not out[LEADS.index("II")].any()  # absent lead stays zero
    assert not out[:, n + 5 :].any()  # padded tail is zero


def test_to_canonical_clips_and_handles_nan():
    sig = np.full((N_SAMPLES, 1), 100.0)  # 100 mV, far outside int16 microvolts
    sig[10, 0] = np.nan
    out = to_canonical(sig, FS, ["II"])
    assert out[LEADS.index("II")].max() == 32767
    assert out[LEADS.index("II"), 10] == 0


def test_normalize_lead_name():
    assert normalize_lead_name("AVF") == "aVF"
    assert normalize_lead_name(" v3 ") == "V3"
    assert normalize_lead_name("ii") == "II"


def test_to_gray_matches_documented_fixed_point_formula():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(40, 50, 3), dtype=np.uint8)
    r, g, b = (img[..., i].astype(np.int64) for i in range(3))
    expected = ((r * 4899 + g * 9617 + b * 1868 + 8192) >> 14).astype(np.uint8)
    np.testing.assert_array_equal(to_gray(img), expected)
    assert to_gray(expected) is expected  # gray input passes through


def test_letterbox_preserves_aspect_and_pads():
    img = np.zeros((100, 400), np.uint8)  # wide black image
    out = letterbox(img, 320, 448, pad_value=255)
    assert out.shape == (320, 448)
    new_h = 112  # round_half_up(100 * 448 / 400)
    top = (320 - new_h) // 2
    assert (out[:top] == 255).all() and (out[top + new_h :] == 255).all()
    assert (out[top : top + new_h] == 0).all()
    # tall image pads left and right
    out2 = letterbox(np.zeros((400, 100), np.uint8), 320, 448)
    assert (out2[:, :100] == 255).all() and (out2[:, 224] == 0).all()


def test_letterbox_upscales_small_images():
    out = letterbox(np.full((10, 14), 7, np.uint8), 320, 448)
    assert out.shape == (320, 448) and (out == 7).all()


def test_preprocess_shape_and_normalization():
    spec = PreprocessSpec(height=64, width=96)
    x = preprocess(np.full((64, 96, 3), 255, np.uint8), spec)
    assert x.shape == (1, 1, 64, 96) and x.dtype == np.float32
    assert np.allclose(x, (1.0 - spec.mean) / spec.std, atol=1e-5)
    assert PreprocessSpec.from_dict(spec.to_dict()) == spec
    assert spec.to_dict()["channels"] == 1


def test_to_gray_in_blocks_equals_one_pass(monkeypatch):
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, size=(97, 131, 3), dtype=np.uint8)
    img[:3] = 255  # the largest sum must not overflow
    img[3:6] = 0
    r, g, b = (img[..., i].astype(np.int64) for i in range(3))
    expected = ((r * 4899 + g * 9617 + b * 1868 + 8192) >> 14).astype(np.uint8)
    for block in (1, 7, 1000, 1 << 20):  # one pixel per block up to the whole image in one block
        monkeypatch.setattr(preprocess_module, "_GRAY_BLOCK_PIXELS", block)
        np.testing.assert_array_equal(to_gray(img), expected)


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def _raw_png(samples: np.ndarray, bit_depth: int, color_key=None, extra: bytes = b"") -> bytes:
    """A PNG written by hand, so that bit depth and the color key (tRNS) are exactly as wanted.

    samples: [H, W] gray or [H, W, 3] RGB, integer samples of the given bit depth.
    color_key: None, one gray sample, or three RGB samples that are marked transparent.
    """
    h, w = samples.shape[:2]
    color_type = 2 if samples.ndim == 3 else 0
    if bit_depth == 16:
        rows = [samples[y].astype(">u2").tobytes() for y in range(h)]
    elif bit_depth == 8:
        rows = [samples[y].astype(np.uint8).tobytes() for y in range(h)]
    else:  # 1, 2 or 4 bits per gray sample, packed from the high bit down
        bits = np.unpackbits(samples.astype(np.uint8)[..., None], axis=-1)[..., 8 - bit_depth :].reshape(h, -1)
        rows = [np.packbits(bits[y]).tobytes() for y in range(h)]
    chunks = _png_chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, bit_depth, color_type, 0, 0, 0)) + extra
    if color_key is not None:
        key = [color_key] if color_type == 0 else list(color_key)
        chunks += _png_chunk(b"tRNS", struct.pack(f">{len(key)}H", *key))
    raw = b"".join(b"\x00" + row for row in rows)
    return b"\x89PNG\r\n\x1a\n" + chunks + _png_chunk(b"IDAT", zlib.compress(raw)) + _png_chunk(b"IEND", b"")


def test_decode_16bit_gray_keeps_the_high_byte():
    """A 16-bit gray PNG must not turn white: Image.convert("RGB") clips every sample above 255."""
    rng = np.random.default_rng(2)
    samples = rng.integers(0, 65536, size=(24, 32), dtype=np.uint16)
    samples[0, :4] = (0, 255, 256, 65535)
    expected = (samples >> 8).astype(np.uint8)
    out = decode_image(_raw_png(samples, 16))
    assert out.shape == (24, 32, 3)
    for channel in range(3):
        np.testing.assert_array_equal(out[..., channel], expected)
    np.testing.assert_array_equal(decode_gray(_raw_png(samples, 16)), expected)
    # The same picture as Pillow writes it (mode I;16).
    buf = io.BytesIO()
    Image.fromarray(samples).save(buf, "PNG")
    np.testing.assert_array_equal(to_gray(decode_image(buf.getvalue())), expected)


@pytest.mark.parametrize("bit_depth", [1, 2, 4, 8, 16])
def test_decode_gray_color_key_is_composited_on_white(bit_depth):
    """A PNG color key (tRNS chunk) marks one sample value as transparent, at every bit depth."""
    rng = np.random.default_rng(bit_depth)
    top = (1 << bit_depth) - 1
    samples = rng.integers(0, top + 1, size=(24, 32)).astype(np.uint16)
    key = top // 2 + 1 if bit_depth > 1 else 0
    samples[::3, ::2] = key
    if bit_depth == 16:
        samples[1::3, 1::2] = key + 1  # same high byte as the key, different low byte: stays opaque
    eight_bit = (samples >> 8) if bit_depth == 16 else samples * (255 // top)
    expected = eight_bit.astype(np.uint8)
    expected[samples == key] = 255
    assert (samples == key).any()
    assert bit_depth == 1 or (expected != 255).any()  # with one bit, a transparent black leaves a white page
    data = _raw_png(samples, bit_depth, color_key=key)
    np.testing.assert_array_equal(to_gray(decode_image(data)), expected)
    np.testing.assert_array_equal(decode_gray(data), expected)
    # Without the key chunk the same pixels keep their gray level.
    np.testing.assert_array_equal(decode_gray(_raw_png(samples, bit_depth)), eight_bit.astype(np.uint8))


@pytest.mark.parametrize("bit_depth", [8, 16])
def test_decode_rgb_color_key_is_composited_on_white(bit_depth, monkeypatch):
    rng = np.random.default_rng(10 + bit_depth)
    top = (1 << bit_depth) - 1
    samples = rng.integers(0, top + 1, size=(24, 32, 3)).astype(np.uint16)
    key = (10, 200, 30) if bit_depth == 8 else (0x1234, 0xABCD, 0x00FF)
    samples[::2, ::3] = key
    near = (key[0] + 1, key[1], key[2])  # for 16 bits: same high bytes as the key, so only a full comparison tells them apart
    samples[1::2, 1::3] = near
    eight_bit = ((samples >> 8) if bit_depth == 16 else samples).astype(np.uint8)
    expected = eight_bit.copy()
    transparent = (samples == np.array(key)).all(axis=-1)
    expected[transparent] = 255
    assert transparent.sum() == 12 * 11 and not (expected[1::2, 1::3] == 255).all()
    data = _raw_png(samples, bit_depth, color_key=key)
    np.testing.assert_array_equal(decode_image(data), expected)
    np.testing.assert_array_equal(decode_gray(data), to_gray(expected))
    # In strips of a few rows the result is the same.
    monkeypatch.setattr(preprocess_module, "_GRAY_BLOCK_PIXELS", 100)
    np.testing.assert_array_equal(decode_gray(data), to_gray(expected))


def test_decode_gray_equals_to_gray_of_decode_image(monkeypatch):
    """The strip-wise decode used by the server gives the same bytes as the two steps apart."""
    rng = np.random.default_rng(3)
    rgb = rng.integers(0, 256, size=(61, 47, 3), dtype=np.uint8)
    rgba = np.dstack([rgb, rng.integers(0, 256, size=(61, 47), dtype=np.uint8)])
    exif = Image.Exif()
    exif[0x0112] = 5
    files = []
    for image, fmt, kwargs in [
        (Image.fromarray(rgb), "PNG", {}),
        (Image.fromarray(rgba, "RGBA"), "PNG", {}),
        (Image.fromarray(rgb).quantize(colors=16), "PNG", {"transparency": 3}),
        (Image.fromarray(rgb).convert("L"), "PNG", {}),
        (Image.fromarray(rgb).convert("LA"), "PNG", {}),
        (Image.fromarray(rgb).convert("1"), "PNG", {}),
        (Image.fromarray(rgb), "PNG", {"exif": exif}),
        (Image.fromarray(rgb), "JPEG", {"exif": exif}),
        (Image.fromarray(rgb), "BMP", {}),
        (Image.fromarray(rgb).quantize(colors=32), "GIF", {}),
        (Image.fromarray(rgba, "RGBA"), "WEBP", {"lossless": True}),
    ]:
        buf = io.BytesIO()
        image.save(buf, fmt, **kwargs)
        files.append(buf.getvalue())
    monkeypatch.setattr(preprocess_module, "_GRAY_BLOCK_PIXELS", 300)  # six rows per strip
    for data in files:
        np.testing.assert_array_equal(decode_gray(data), to_gray(decode_image(data)))


_XMP_ORIENTATION_6 = (
    b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    b'<rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/" tiff:Orientation="6"/></rdf:RDF></x:xmpmeta>'
)


def test_orientation_rule_exif_for_jpeg_and_png_only():
    """Only EXIF orientation counts, and only in JPEG and PNG (the rule Chromium follows)."""
    rng = np.random.default_rng(4)
    stored = np.kron(rng.integers(0, 2, size=(5, 8), dtype=np.uint8) * 255, np.ones((8, 8), np.uint8))  # blocks survive JPEG
    turned = np.rot90(stored, k=-1)  # what orientation 6 asks a viewer to show
    exif = Image.Exif()
    exif[0x0112] = 6

    def gray(fmt, **kwargs):
        buf = io.BytesIO()
        Image.fromarray(stored).save(buf, fmt, **kwargs)
        return buf.getvalue()

    def close(a, b):
        return a.shape == b.shape and np.abs(a.astype(int) - b.astype(int)).max() <= 40  # JPEG and lossy WebP noise

    assert close(decode_gray(gray("JPEG", quality=95, exif=exif)), turned)
    np.testing.assert_array_equal(decode_gray(gray("PNG", exif=exif)), turned)
    # EXIF inside WebP is ignored.
    np.testing.assert_array_equal(decode_gray(gray("WEBP", lossless=True, exif=exif)), stored)
    # Orientation that exists only in XMP is ignored, for JPEG and for PNG.
    png_xmp = PngInfo()
    png_xmp.add_itxt("XML:com.adobe.xmp", _XMP_ORIENTATION_6.decode())
    for data in (gray("JPEG", quality=95, xmp=_XMP_ORIENTATION_6), gray("PNG", pnginfo=png_xmp)):
        with Image.open(io.BytesIO(data)) as img:
            assert img.getexif().get(0x0112) == 6  # Pillow would turn this image; the contract does not
        assert close(decode_gray(data), stored)
    # No metadata at all.
    np.testing.assert_array_equal(decode_gray(gray("PNG")), stored)


def _orientation_entry(value: int, kind: int = 3, count: int = 1, order: str = "<") -> bytes:
    """One TIFF directory entry for the orientation tag. The valid form is kind 3 (SHORT) with count 1."""
    packed = struct.pack(order + "HH", value, 0) if kind == 3 else struct.pack(order + "I", value)
    return struct.pack(order + "HHI", 0x0112, kind, count) + packed


def _tiff(entries: list[bytes], order: str = "<", tail: bytes = b"") -> bytes:
    """A TIFF block whose first directory holds `entries`; `tail` follows the directory."""
    head = (b"II*\x00" if order == "<" else b"MM\x00*") + struct.pack(order + "I", 8)
    return head + struct.pack(order + "H", len(entries)) + b"".join(entries) + struct.pack(order + "I", 0) + tail


def _sub_directory_pointer(offset: int, kind: int = 4, count: int = 1) -> bytes:
    return struct.pack("<HHII", 0x8769, kind, count, offset)


def test_tiff_orientation_reads_only_the_documented_form():
    """Tag 0x0112 with type SHORT, count 1 and a value from 1 to 8. Anything else is skipped, as Chromium does."""
    for value in range(1, 9):
        assert tiff_orientation(_tiff([_orientation_entry(value)])) == value
        assert tiff_orientation(_tiff([_orientation_entry(value, order=">")], order=">")) == value
    for value in (0, 9, 262, 65535):  # 262 has 6 in its low byte
        assert tiff_orientation(_tiff([_orientation_entry(value)])) == 1
    # Off-spec forms that Pillow accepts and browsers do not.
    assert tiff_orientation(_tiff([_orientation_entry(6, kind=4)])) == 1  # type LONG
    assert tiff_orientation(_tiff([_orientation_entry(6, kind=4, order=">")], order=">")) == 1
    assert tiff_orientation(_tiff([_orientation_entry(6, count=2)])) == 1  # two values
    assert tiff_orientation(_tiff([_orientation_entry(6, count=0)])) == 1
    for kind in (1, 2, 7, 8):  # BYTE, ASCII, UNDEFINED, SSHORT
        assert tiff_orientation(_tiff([struct.pack("<HHI", 0x0112, kind, 1) + b"\x06\x00\x00\x00"])) == 1
    # Entries are read in file order: an entry that does not count is skipped, the first valid one wins.
    assert tiff_orientation(_tiff([_orientation_entry(3), _orientation_entry(6)])) == 3
    assert tiff_orientation(_tiff([_orientation_entry(3, kind=4), _orientation_entry(6)])) == 6
    assert tiff_orientation(_tiff([_orientation_entry(9), _orientation_entry(6)])) == 6
    assert tiff_orientation(_tiff([_orientation_entry(1), _orientation_entry(6)])) == 1
    other = struct.pack("<HHI", 0x010F, 2, 2) + b"A\x00\x00\x00"
    assert tiff_orientation(_tiff([other, _orientation_entry(6)])) == 6
    assert tiff_orientation(_tiff([other])) == 1 and tiff_orientation(_tiff([])) == 1
    # The Exif sub-directory (tag 0x8769, type LONG, count 1) is searched where its pointer stands, one level deep.
    sub6 = struct.pack("<H", 1) + _orientation_entry(6) + struct.pack("<I", 0)
    sub3 = struct.pack("<H", 1) + _orientation_entry(3) + struct.pack("<I", 0)
    assert tiff_orientation(_tiff([_sub_directory_pointer(26)], tail=sub6)) == 6
    assert tiff_orientation(_tiff([_sub_directory_pointer(38), _orientation_entry(6)], tail=sub3)) == 3
    assert tiff_orientation(_tiff([_orientation_entry(6), _sub_directory_pointer(38)], tail=sub3)) == 6
    assert tiff_orientation(_tiff([_sub_directory_pointer(26, kind=3)], tail=sub6)) == 1  # a pointer of the wrong type
    assert tiff_orientation(_tiff([_sub_directory_pointer(26, count=2)], tail=sub6)) == 1
    assert tiff_orientation(_tiff([_sub_directory_pointer(5000), _orientation_entry(6)])) == 6  # points outside the block
    nested = struct.pack("<H", 1) + _sub_directory_pointer(44) + struct.pack("<I", 0)
    assert tiff_orientation(_tiff([_sub_directory_pointer(26)], tail=nested + sub6)) == 1  # not followed a second time
    assert tiff_orientation(_tiff([struct.pack("<HHII", 0x8825, 4, 1, 26)], tail=sub6)) == 1  # the GPS directory is not searched
    # The header must be "II*\0" or "MM\0*", and a block that is cut off is read as far as its entries are complete.
    good = _tiff([_orientation_entry(6)])
    assert tiff_orientation(good) == 6
    assert tiff_orientation(b"II+\x00" + good[4:]) == 1 and tiff_orientation(b"MM*\x00" + good[4:]) == 1 and tiff_orientation(b"XX" + good[2:]) == 1
    assert tiff_orientation(good[:22]) == 6  # the entry is complete, the pointer to the next directory is missing
    assert tiff_orientation(good[:21]) == 1 and tiff_orientation(good[:18]) == 1 and tiff_orientation(good[:8]) == 1
    for junk in (b"", b"II", b"II*\x00", b"\x00" * 64, b"II*\x00\xff\xff\xff\xff", good[:4] + struct.pack("<I", 4000) + good[8:]):
        assert tiff_orientation(junk) == 1
    assert tiff_orientation(_tiff([_orientation_entry(6)])[:8] + struct.pack("<H", 500) + _orientation_entry(6)) == 6  # says 500 entries, has one


def test_tiff_orientation_reads_a_bounded_number_of_entries():
    """At most 1024 entries per block, so a crafted file cannot keep the reader busy.

    Before the limit, a block whose entries all point back to their own directory cost entries
    squared: 8.5 s for a 66 kB JPEG, minutes for a larger PNG.
    """
    other = struct.pack("<HHI", 0x010F, 2, 1) + b"\x00\x00\x00\x00"
    assert tiff_orientation(_tiff([other] * 1023 + [_orientation_entry(6)])) == 6  # entry 1024 is still read
    assert tiff_orientation(_tiff([other] * 1024 + [_orientation_entry(6)])) == 1  # entry 1025 is not
    sub = struct.pack("<H", 600) + other * 600 + struct.pack("<I", 0)
    behind = 8 + 2 + 12 * 2 + 4
    assert tiff_orientation(_tiff([_sub_directory_pointer(behind), _orientation_entry(6)], tail=sub)) == 6  # 600 + 2 entries
    assert tiff_orientation(_tiff([_sub_directory_pointer(8)] * 5400)) == 1
    crafted = _tiff([_sub_directory_pointer(8)] * 5400)
    started = time.perf_counter()
    for _ in range(20):
        assert tiff_orientation(crafted) == 1
    assert time.perf_counter() - started < 1.0


def _jpeg_with_segments(image: np.ndarray, *segments: bytes) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, "JPEG", quality=95)
    plain = buf.getvalue()
    return plain[:2] + b"".join(segments) + plain[2:]  # right behind the start marker


def _app1(content: bytes) -> bytes:
    return b"\xff\xe1" + struct.pack(">H", len(content) + 2) + content


def test_exif_orientation_in_off_spec_files_matches_the_browser():
    """Files on which Pillow's EXIF reader and Chromium disagree: the contract follows Chromium."""
    rng = np.random.default_rng(14)
    stored = np.kron(rng.integers(0, 2, size=(5, 8), dtype=np.uint8) * 255, np.ones((8, 8), np.uint8))  # blocks survive JPEG
    turned6, turned3 = np.rot90(stored, k=-1), stored[::-1, ::-1]

    def close(a, b):
        return a.shape == b.shape and np.abs(a.astype(int) - b.astype(int)).max() <= 40

    def jpeg(*tiff_blocks: bytes) -> bytes:
        return _jpeg_with_segments(stored, *(_app1(b"Exif\x00\x00" + block) for block in tiff_blocks))

    def png(*tiff_blocks: bytes, late: bytes = b"") -> bytes:
        data = _raw_png(stored, 8, extra=b"".join(_png_chunk(b"eXIf", block) for block in tiff_blocks))
        return data[:-12] + late + data[-12:]  # `late` goes behind the image data, in front of IEND

    t6, t3 = _tiff([_orientation_entry(6)]), _tiff([_orientation_entry(3)])
    long6, two6 = _tiff([_orientation_entry(6, kind=4)]), _tiff([_orientation_entry(6, count=2)])
    for data, expected, why in [
        (jpeg(t6), turned6, "the valid form"),
        (jpeg(long6), stored, "type LONG is not read"),
        (jpeg(two6), stored, "an entry with two values is not read"),
        (jpeg(t3, t6), turned3, "the first Exif segment counts"),
        (jpeg(long6, t6), stored, "also when the first one holds nothing usable"),
        (_jpeg_with_segments(stored, _app1(b"Exif\x00\x00"), _app1(b"Exif\x00\x00" + t6)), turned6, "an Exif segment without content is passed over"),
        (_jpeg_with_segments(stored, _app1(b"http://ns.adobe.com/xap/1.0/\x00<x/>"), _app1(b"Exif\x00\x00" + t6)), turned6, "an XMP segment in front"),
        (_jpeg_with_segments(stored, b"\xff\xe2" + struct.pack(">H", 60002) + bytes(60000), b"\xff\xe2" + struct.pack(">H", 60002) + bytes(60000), _app1(b"Exif\x00\x00" + t6)), turned6, "EXIF behind 120 kB of other segments"),
        (_jpeg_with_segments(stored, b"\xff\xff\xff" + _app1(b"Exif\x00\x00" + t6)), turned6, "fill bytes in front of the marker"),
        (_jpeg_with_segments(stored, b"\xff\xe2" + struct.pack(">H", len(t6) + 8) + b"Exif\x00\x00" + t6), stored, "Exif text in another kind of segment"),
        (jpeg(_tiff([_sub_directory_pointer(26)], tail=struct.pack("<H", 1) + _orientation_entry(6) + struct.pack("<I", 0))), turned6, "orientation in the Exif sub-directory"),
    ]:
        assert close(decode_gray(data), expected), why
        assert jpeg_exif_orientation(data) == exif_orientation(data, "JPEG") == exif_orientation(data, "MPO")
    for data, expected, why in [
        (png(t6), turned6, "the valid form"),
        (png(long6), stored, "type LONG is not read"),
        (png(two6), stored, "an entry with two values is not read"),
        (png(t6, t3), turned6, "the first eXIf chunk counts (Pillow reads the last one)"),
        (png(t3, t6), turned3, "the first eXIf chunk counts"),
        (png(b"", t6), stored, "also when the first chunk is empty"),
        (png(long6, t6), stored, "or holds nothing usable"),
        (png(b"Exif\x00\x00" + t6), stored, "the chunk holds the TIFF block alone, without the JPEG marker text"),
        (png(late=_png_chunk(b"eXIf", t6)), stored, "a chunk behind the image data is not read"),
        (png(t3, late=_png_chunk(b"eXIf", t6)), turned3, "the early chunk counts, the late one does not"),
    ]:
        np.testing.assert_array_equal(decode_gray(data), expected, err_msg=why)
        assert png_exif_orientation(data) == exif_orientation(data, "PNG")
    # The readers look at their own format only, and other formats have no orientation.
    assert jpeg_exif_orientation(png(t6)) == 1 and png_exif_orientation(jpeg(t6)) == 1
    assert exif_orientation(jpeg(t6), "WEBP") == 1 and exif_orientation(png(t6), None) == 1
    for junk in (b"", b"\xff\xd8", b"\xff\xd8\xff", b"\xff\xd8\xff\xe1", b"\xff\xd8\xff\xe1\x00", b"\xff\xd8" + b"\xff" * 50, b"\x89PNG\r\n\x1a\n", b"\x89PNG\r\n\x1a\n" + b"\xff" * 12, bytes(100)):
        assert jpeg_exif_orientation(junk) == 1 and png_exif_orientation(junk) == 1


@pytest.mark.filterwarnings("ignore:Corrupt EXIF data")  # Pillow's own reader complains about the broken blocks; it is not used for the orientation
def test_exif_orientation_table_shared_with_the_browser_tests():
    """web/tests/exif_variants.py lists hand-made files with the orientation Chromium applied; Python must agree."""
    path = Path(__file__).resolve().parents[1] / "web" / "tests" / "exif_variants.py"
    if not path.is_file():
        pytest.skip("web/tests/exif_variants.py is not in this checkout")
    spec = importlib.util.spec_from_file_location("exif_variants", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    variants = module.variants()
    assert len(variants) > 100
    names = {name for name, _, _ in variants}
    assert {"j_long6_le.jpg", "j_count2_le.jpg", "p_two_3_6.png", "j_subifd_only.jpg", "j_big_app2_before.jpg"} <= names
    base = module.base_picture()
    for name, data, orientation in variants:
        reader = jpeg_exif_orientation if name.endswith(".jpg") else png_exif_orientation
        assert reader(data) == orientation, name
        decoded = decode_gray(data)
        want = module.oriented(base, orientation)
        assert decoded.shape == want.shape, name
        assert all(abs(a - b) <= 6 for a, b in zip(module.quadrants(decoded), module.quadrants(want))), name


def _bmp(rgb: np.ndarray, bits: int) -> bytes:
    """A BMP with 16 (5 bits per channel) or 24 bits per pixel, written by hand."""
    h, w = rgb.shape[:2]
    if bits == 16:
        r, g, b = (rgb[..., i].astype(np.uint16) >> 3 for i in range(3))
        row = lambda y: ((r[y] << 10) | (g[y] << 5) | b[y]).astype("<u2").tobytes()  # noqa: E731
    else:
        row = lambda y: rgb[y, :, ::-1].tobytes()  # noqa: E731
    row_bytes = (w * bits // 8 + 3) // 4 * 4
    rows = b"".join(row(y).ljust(row_bytes, b"\x00") for y in range(h - 1, -1, -1))
    return struct.pack("<2sIHHI", b"BM", 54 + len(rows), 0, 0, 54) + struct.pack("<IiiHHIIiiII", 40, w, h, 1, bits, 0, len(rows), 2835, 2835, 0, 0) + rows


def test_16_bit_bmp_is_refused():
    """5 and 6 bit channels are widened to 8 bits differently by different decoders, so the contract refuses the format."""
    rng = np.random.default_rng(15)
    rgb = rng.integers(0, 256, size=(20, 30, 3), dtype=np.uint8)
    sixteen, usual = _bmp(rgb, 16), _bmp(rgb, 24)
    with Image.open(io.BytesIO(sixteen)) as img:
        assert img.format == "BMP" and img.size == (30, 20)  # a real file: Pillow would decode it
    assert bmp_bits_per_pixel(sixteen) == 16 and bmp_bits_per_pixel(usual) == 24
    for decode in (decode_gray, decode_image, lambda d: model_input_from_bytes(d, PreprocessSpec()), lambda d: preprocess_bytes(d, PreprocessSpec())):
        with pytest.raises(UnsupportedImageError, match="16 bits per pixel") as err:
            decode(sixteen)
        assert str(err.value) == BMP16_ERROR
    assert isinstance(UnsupportedImageError("x"), ValueError)
    np.testing.assert_array_equal(decode_image(usual), rgb)
    # A 16-bit file with bit masks (5-6-5) is refused in the same way.
    masks = struct.pack("<III", 0xF800, 0x07E0, 0x001F)
    with_masks = sixteen[:10] + struct.pack("<I", 66) + sixteen[14:30] + struct.pack("<I", 3) + sixteen[34:54] + masks + sixteen[54:]
    with pytest.raises(UnsupportedImageError):
        decode_gray(with_masks)
    # The header reader: the old 12-byte header keeps the bit count elsewhere, and other files give None.
    old_header = struct.pack("<2sIHHI", b"BM", 26, 0, 0, 26) + struct.pack("<IHHHH", 12, 30, 20, 1, 16) + bytes(8)
    assert bmp_bits_per_pixel(old_header) == 16
    assert bmp_bits_per_pixel(b"") is None and bmp_bits_per_pixel(sixteen[:29]) is None and bmp_bits_per_pixel(b"\x89PNG" + bytes(60)) is None


def test_rotate_image_is_exact_and_checked():
    img = np.arange(24, dtype=np.uint8).reshape(4, 6)
    assert rotate_image(img, 0) is img
    np.testing.assert_array_equal(rotate_image(img, 90), np.rot90(img, k=-1))
    np.testing.assert_array_equal(rotate_image(img, 90)[0], img[::-1, 0])  # clockwise: the left column becomes the top row
    np.testing.assert_array_equal(rotate_image(img, 180), img[::-1, ::-1])
    np.testing.assert_array_equal(rotate_image(img, 270), np.rot90(img, k=1))
    np.testing.assert_array_equal(rotate_image(rotate_image(img, 90), 270), img)
    for bad in (45, -90, 360, "90", None):
        with pytest.raises(ValueError, match="rotation"):
            rotate_image(img, bad)


def test_rotation_is_applied_before_the_letterbox():
    rng = np.random.default_rng(5)
    rgb = rng.integers(0, 256, size=(90, 200, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "PNG")
    data = buf.getvalue()
    spec = PreprocessSpec(height=64, width=96)
    for degrees in (0, 90, 180, 270):
        expected = preprocess(np.rot90(rgb, k=-(degrees // 90)), spec)
        np.testing.assert_array_equal(preprocess_bytes(data, spec, rotate=degrees), expected)
        prepared = model_input_from_bytes(data, spec, rotate=degrees)
        np.testing.assert_array_equal(prepared.tensor, expected)
        assert prepared.box == letterbox_box(*((200, 90) if degrees in (90, 270) else (90, 200)), 64, 96)
    np.testing.assert_array_equal(model_input(rgb, spec).tensor, preprocess(rgb, spec))
    with pytest.raises(ValueError):
        preprocess_bytes(data, spec, rotate=45)


def test_blank_rule():
    """blank = (hi - lo) < 16 on the picture inside the letterbox, with 0.1% stray pixels allowed at each end."""
    height, width = 320, 448
    full = letterbox_box(height, width, height, width)
    assert full == (0, 0, height, width)
    page = np.full((height, width), 250, np.uint8)
    assert is_blank(page, full)
    # Up to floor(pixels / 1000) stray pixels at each end do not count as content.
    tail = (height * width) // 1000
    page.reshape(-1)[:tail] = 0
    page.reshape(-1)[-tail:] = 255
    assert is_blank(page, full)
    page.reshape(-1)[tail] = 0  # one more dark pixel than the tail allows
    assert not is_blank(page, full)
    # The spread itself: 15 gray levels is blank, 16 is not.
    two_levels = np.full((height, width), 100, np.uint8)
    two_levels[:, ::2] = 115
    assert is_blank(two_levels, full)
    two_levels[:, ::2] = 116
    assert not is_blank(two_levels, full)
    # The padding around a letterboxed picture is not part of the picture.
    wide = np.full((100, 448), 60, np.uint8)  # uniform dark strip
    canvas = letterbox(wide, height, width, pad_value=255)
    assert canvas.min() == 60 and canvas.max() == 255
    assert is_blank(canvas, letterbox_box(100, 448, height, width))
    # A drawing is not blank, and model_input reports the same flag.
    rng = np.random.default_rng(6)
    drawing = np.full((300, 420, 3), 255, np.uint8)
    drawing[rng.integers(0, 300, 4000), rng.integers(0, 420, 4000)] = 0
    assert not model_input(drawing, PreprocessSpec()).blank
    assert model_input(np.full((300, 420, 3), 252, np.uint8), PreprocessSpec()).blank
    assert model_input(np.zeros((1, 1, 3), np.uint8), PreprocessSpec()).blank  # a single pixel has no contrast


_PEAK_MEMORY_CODE = """
import sys
import ecgai.preprocess as preprocess_module
from ecgai.preprocess import PreprocessSpec, model_input_from_bytes


def peak_bytes():
    # Peak resident memory of this process so far.
    try:
        with open("/proc/self/status") as status:  # Linux: VmHWM belongs to this process alone
            for line in status:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    import resource  # elsewhere: ru_maxrss, in bytes on macOS and in kilobytes on other systems
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


if sys.argv[3] == "one-block":
    preprocess_module._GRAY_BLOCK_PIXELS = 10**12  # the whole image as one block, the way the code once worked
data = open(sys.argv[1], "rb").read()
model_input_from_bytes(open(sys.argv[2], "rb").read(), PreprocessSpec())  # warm up on a tiny image
before = peak_bytes()
model_input_from_bytes(data, PreprocessSpec())
print(before, peak_bytes())
"""


def test_decode_memory_stays_bounded(tmp_path):
    """Decoding a large upload must not need many bytes per pixel (it once needed about 23).

    Runs in a fresh process and reads its peak memory. A 12 megapixel 1-bit PNG is a few
    kilobytes on disk; decoding it measured 3.0 bytes per pixel above the idle process, and
    11.9 when the gray conversion handles the whole image as one block. The limit is 5.

    On Linux the peak is VmHWM from /proc/self/status. ru_maxrss must not be used there: a
    child process starts with the peak of its parent, so under a large pytest process the
    difference came out as zero and the test could not fail.
    """
    if not Path("/proc/self/status").is_file():
        pytest.importorskip("resource")
    width, height = 4000, 3000
    path = tmp_path / "big.png"
    Image.new("1", (width, height), 1).save(path, "PNG")
    tiny = tmp_path / "tiny.png"
    Image.new("1", (40, 30), 1).save(tiny, "PNG")
    root = Path(__file__).resolve().parents[1]

    def bytes_per_pixel(mode: str) -> float:
        out = subprocess.run([sys.executable, "-c", _PEAK_MEMORY_CODE, str(path), str(tiny), mode], cwd=root, capture_output=True, text=True, timeout=180)
        assert out.returncode == 0, out.stderr
        before, after = (int(v) for v in out.stdout.split())
        return (after - before) / (width * height)

    per_pixel = bytes_per_pixel("strips")
    assert per_pixel < 5.0, f"decode needed {per_pixel:.1f} bytes per pixel"
    # At least the gray image itself (1 byte per pixel) must show up, or nothing was measured.
    assert per_pixel > 0.9, f"the measurement saw only {per_pixel:.2f} bytes per pixel"
    if Path("/proc/self/status").is_file():
        # The measurement is able to fail: with the memory-hungry variant it is over the limit.
        one_block = bytes_per_pixel("one-block")
        assert one_block > 5.0, f"the one-block variant measured only {one_block:.1f} bytes per pixel, so this test would not notice a regression"


def test_decode_image_composites_alpha_on_white():
    rgba = np.zeros((4, 4, 4), np.uint8)  # fully transparent black
    rgba[0, 0] = (10, 20, 30, 255)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG")
    out = decode_image(buf.getvalue())
    assert out.shape == (4, 4, 3)
    assert tuple(out[0, 0]) == (10, 20, 30) and tuple(out[1, 1]) == (255, 255, 255)


def test_model_meta_roundtrip_and_response(tmp_path):
    tasks = [TaskMeta.from_registry(k) for k in ("omi", "lvh", "aux_male", "amyloid")]
    tasks[0].trained = True
    tasks[0].calibration = {"a": 2.0, "b": -1.0}
    tasks[0].thresholds = {"sens90": {"threshold": 0.1, "sensitivity": 0.9, "specificity": 0.6}, "spec90": {"threshold": 0.4, "sensitivity": 0.7, "specificity": 0.9}}
    tasks[1].trained = True
    tasks[1].calibration = {"a": 1.0, "b": 0.0}
    tasks[2].trained = True
    tasks[2].calibration = {"a": 1.0, "b": 0.0}
    meta = ModelMeta(model_name="t", created_utc="2026-01-01T00:00:00Z", backbone="x", preprocess=PreprocessSpec().to_dict(), tasks=tasks)
    path = tmp_path / "model_meta.json"
    meta.save(path)
    loaded = ModelMeta.load(path)
    assert loaded.to_dict() == meta.to_dict()

    logits = np.array([1.0, 0.0, 3.0, 5.0])
    probs = loaded.probabilities(logits)
    assert probs[0] == pytest.approx(1 / (1 + np.exp(-1.0)))  # sigmoid(2 * 1 - 1)
    assert probs[1] == pytest.approx(0.5) and np.isnan(probs[3])

    resp = loaded.predict_response(logits)
    assert list(resp) == ["model", "input", "predictions", "unavailable", "disclaimer"]
    assert [p["key"] for p in resp["predictions"]] == ["omi", "lvh"]  # aux hidden, untrained excluded
    assert resp["predictions"][0]["band"] == "high" and resp["predictions"][1]["band"] is None
    assert [u["key"] for u in resp["unavailable"]] == ["amyloid"]
    assert risk_band(0.2, tasks[0].thresholds) == "intermediate" and risk_band(0.05, tasks[0].thresholds) == "low"
    # No input check in this model: the page check is unknown, and only the blank rule can make an image unusable.
    assert resp["input"] == {"blank": False, "ecg_page": None, "ecg_page_probability": None, "usable": True}
    assert loaded.predict_response(logits, blank=True)["input"] == {"blank": True, "ecg_page": None, "ecg_page_probability": None, "usable": False}
    assert loaded.to_dict()["schema_version"] == SCHEMA_VERSION == 2 and loaded.input_check is None

    tasks[1].calibration = None  # trained without calibration is invalid
    with pytest.raises(ValueError, match="calibration"):
        meta.validate()
    for bad in ({"a": float("nan"), "b": 0.0}, {"a": 1.0, "b": float("inf")}, {"a": "1.0", "b": 0.0}, {"a": 1.0}):
        tasks[1].calibration = bad
        with pytest.raises(ValueError, match="calibration"):
            meta.validate()
    tasks[1].calibration = {"a": 1.0, "b": 0.0}
    meta.validate()

    old = meta.to_dict()
    old["schema_version"] = 1  # files written before the band rule changed must not be read with the new rule
    with pytest.raises(ValueError, match="schema_version"):
        ModelMeta.from_dict(old)


def _thresholds(sens90: float, spec90: float) -> dict:
    return {
        "sens90": {"threshold": sens90, "sensitivity": 0.9, "specificity": 0.6},
        "spec90": {"threshold": spec90, "sensitivity": 0.7, "specificity": 0.9},
    }


def test_risk_band_rule():
    """low below both thresholds, high at or above both, also when the two are inverted."""
    usual = _thresholds(0.1, 0.4)
    inverted = _thresholds(0.4, 0.1)  # a strong head: the 90% sensitivity cut lies above the 90% specificity cut
    for thresholds in (usual, inverted):
        assert risk_band(0.0, thresholds) == "low"
        assert risk_band(0.0999, thresholds) == "low"
        assert risk_band(0.1, thresholds) == "intermediate"  # the lower cut itself is not low
        assert risk_band(0.25, thresholds) == "intermediate"
        assert risk_band(0.3999, thresholds) == "intermediate"
        assert risk_band(0.4, thresholds) == "high"  # the upper cut itself is high
        assert risk_band(1.0, thresholds) == "high"
    # A rare finding: both cuts are tiny, so a probability under 1% is already "high".
    assert risk_band(0.007, _thresholds(0.002, 0.006)) == "high"
    # Equal cuts leave no intermediate band.
    assert risk_band(0.2999, _thresholds(0.3, 0.3)) == "low" and risk_band(0.3, _thresholds(0.3, 0.3)) == "high"
    # No band without thresholds or without a usable probability.
    assert risk_band(0.5, None) is None and risk_band(0.5, {}) is None
    for p in (float("nan"), float("inf"), float("-inf"), None):
        assert risk_band(p, usual) is None
    assert risk_band(np.float32(0.5), usual) == "high"


def test_risk_band_is_null_when_a_threshold_is_not_a_finite_number():
    """A cut that is NaN, infinite, missing or not a number gives no band (riskBand in web/meta.js does the same).

    Before, NaN made every comparison false, so Python and JavaScript each named a band, and
    not always the same one; a missing value raised TypeError.
    """
    for bad in (float("nan"), float("inf"), float("-inf"), None, "0.1", True, [0.1], {}):
        for point in ("sens90", "spec90"):
            thresholds = _thresholds(0.1, 0.4)
            thresholds[point]["threshold"] = bad
            for p in (0.0, 0.05, 0.25, 0.9, 1.0, float("nan")):
                assert risk_band(p, thresholds) is None, (bad, point, p)
    for point in ("sens90", "spec90"):
        missing_value = _thresholds(0.1, 0.4)
        del missing_value[point]["threshold"]
        assert risk_band(0.5, missing_value) is None
        for entry in (None, 0.1, [0.1, 0.9, 0.6], "0.1"):
            assert risk_band(0.5, {**_thresholds(0.1, 0.4), point: entry}) is None
        assert risk_band(0.5, {k: v for k, v in _thresholds(0.1, 0.4).items() if k != point}) is None
    for not_an_object in ([0.1, 0.4], "thresholds", 0.4, True):
        assert risk_band(0.5, not_an_object) is None
    # Whole numbers and numpy numbers are numbers.
    assert risk_band(0.5, {"sens90": {"threshold": 0}, "spec90": {"threshold": 1}}) == "intermediate"
    assert risk_band(0.5, {"sens90": {"threshold": np.float64(0.1)}, "spec90": {"threshold": np.float32(0.4)}}) == "high"
    # Only the two cuts matter for the band: the other fields of the thresholds object are not read here.
    assert risk_band(0.05, {"sens90": {"threshold": 0.1}, "spec90": {"threshold": 0.4}}) == "low"


def test_sigmoid_is_the_reference_formula():
    for z in (-800.0, -40.0, -1.5, -1e-9, 0.0, 1e-9, 0.3, 2.0, 40.0, 800.0):
        expected = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
        assert sigmoid(z) == expected
        assert 0.0 <= sigmoid(z) <= 1.0
    assert sigmoid(0.0) == 0.5 and sigmoid(-800.0) == 0.0 and sigmoid(800.0) == 1.0
    assert math.isnan(sigmoid(float("nan")))
    # The calibration code uses scipy's expit. Like every other implementation (web/meta.js too)
    # it may differ from this one by a few units in the last place, and no more.
    special = pytest.importorskip("scipy.special")
    z = np.linspace(-30, 30, 2001)
    assert np.abs(np.array([sigmoid(v) for v in z]) - special.expit(z)).max() < 1e-15


def test_thresholds_must_hold_finite_numbers():
    good = {
        **_thresholds(0.1, 0.4),
        "n_pos": 40,
        "n_neg": 360,
        "bands": {"low": {"n": 220, "n_pos": 4}, "intermediate": {"n": 130, "n_pos": 8}, "high": {"n": 50, "n_pos": 28}},
        "test": {
            "sens90": {"sensitivity": 0.88, "specificity": 0.58},
            "spec90": {"sensitivity": 0.66, "specificity": 0.89},
            "n_pos": 30,
            "n_neg": 300,
            "bands": {"low": {"n": 180, "n_pos": 4}, "intermediate": {"n": 110, "n_pos": 6}, "high": {"n": 40, "n_pos": 20}},
        },
    }
    check_thresholds(None, "t")
    check_thresholds(good, "t")
    check_thresholds(_thresholds(0.1, 0.4), "t")  # counts, bands and test are optional
    check_thresholds({**good, "test": None}, "t")

    def changed(path, value):
        import copy

        out = copy.deepcopy(good)
        node = out
        for key in path[:-1]:
            node = node[key]
        if value is _MISSING:
            del node[path[-1]]
        else:
            node[path[-1]] = value
        return out

    bad_cases = [
        (("sens90", "threshold"), float("nan")),  # NaN makes every comparison false: every band would read "intermediate"
        (("spec90", "threshold"), float("inf")),
        (("sens90", "threshold"), None),
        (("sens90", "threshold"), "0.1"),
        (("sens90", "threshold"), True),
        (("spec90", "sensitivity"), float("nan")),
        (("spec90", "specificity"), _MISSING),
        (("sens90",), _MISSING),
        (("spec90",), None),
        (("n_pos",), -1),
        (("n_neg",), 1.5),
        (("bands", "high"), _MISSING),
        (("bands", "low", "n_pos"), 500),  # more positives than entries
        (("bands", "low", "n"), float("nan")),
        (("test", "sens90", "sensitivity"), float("nan")),
        (("test", "spec90"), _MISSING),
        (("test", "bands", "intermediate", "n"), "12"),
        (("test",), [1, 2]),
    ]
    for path, value in bad_cases:
        with pytest.raises(ValueError):
            check_thresholds(changed(path, value), "t")

    # validate() applies the same check to every task, trained or not.
    task = TaskMeta.from_registry("omi")
    task.trained = True
    task.calibration = {"a": 1.0, "b": 0.0}
    task.thresholds = changed(("sens90", "threshold"), float("nan"))
    meta = ModelMeta(model_name="t", created_utc="2026-01-01T00:00:00Z", backbone="x", preprocess=PreprocessSpec().to_dict(), tasks=[task])
    with pytest.raises(ValueError, match="omi"):
        meta.validate()
    task.thresholds = good
    meta.validate()


_MISSING = object()


def _meta_with_input_check(trained: bool = True, input_check: dict | None = None) -> ModelMeta:
    tasks = [TaskMeta.from_registry(k) for k in ("omi", "amyloid", "aux_male", INPUT_CHECK_TASK)]
    for task in (tasks[0], tasks[2]):
        task.trained = True
        task.calibration = {"a": 1.0, "b": 0.0}
    tasks[3].trained = trained
    tasks[3].calibration = {"a": 2.0, "b": 0.0} if trained else None
    if input_check is None:
        input_check = {"task": INPUT_CHECK_TASK, "threshold": 0.7, "ecg_pass_rate": 0.99, "non_ecg_reject_rate": 0.97, "n_ecg": 400, "n_non_ecg": 400}
    return ModelMeta(
        model_name="t", created_utc="2026-01-01T00:00:00Z", backbone="x", preprocess=PreprocessSpec().to_dict(), tasks=tasks, input_check=input_check
    )


def test_input_object_and_hidden_input_check_head(tmp_path):
    meta = _meta_with_input_check()
    meta.validate()
    path = tmp_path / "model_meta.json"
    meta.save(path)
    loaded = ModelMeta.load(path)
    assert loaded.input_check == meta.input_check and loaded.to_dict() == meta.to_dict()

    def response(page_logit: float, blank: bool = False) -> dict:
        return loaded.predict_response(np.array([0.3, 0.0, 0.0, page_logit]), blank=blank)

    # The head is hidden: it is never a prediction and never "not available".
    for resp in (response(3.0), response(-3.0), response(3.0, blank=True)):
        assert [p["key"] for p in resp["predictions"]] == ["omi"]
        assert [u["key"] for u in resp["unavailable"]] == ["amyloid"]
    untrained = _meta_with_input_check(trained=False).predict_response(np.zeros(4))
    assert [u["key"] for u in untrained["unavailable"]] == ["amyloid"]

    passed = response(3.0)["input"]  # sigmoid(2 * 3) is about 0.998, above the threshold 0.7
    assert passed == {"blank": False, "ecg_page": True, "ecg_page_probability": pytest.approx(sigmoid(6.0)), "usable": True}
    rejected = response(-3.0)["input"]
    assert rejected == {"blank": False, "ecg_page": False, "ecg_page_probability": pytest.approx(sigmoid(-6.0)), "usable": False}
    # The threshold itself passes (p >= threshold).
    at = math.log(0.7 / 0.3) / 2.0
    edge = response(at)["input"]
    assert edge["ecg_page_probability"] == pytest.approx(0.7)
    assert edge["ecg_page"] == (edge["ecg_page_probability"] >= 0.7)
    # Blank wins over a passed page check.
    assert response(3.0, blank=True)["input"] == {"blank": True, "ecg_page": True, "ecg_page_probability": pytest.approx(sigmoid(6.0)), "usable": False}
    # Unknown (null) when the head is not trained or the block is missing: then only blank counts.
    assert untrained["input"] == {"blank": False, "ecg_page": None, "ecg_page_probability": None, "usable": True}
    no_block = _meta_with_input_check()
    no_block.input_check = None
    assert no_block.predict_response(np.array([0.3, 0.0, 0.0, -9.0]))["input"]["ecg_page"] is None
    # The predictions are still listed when the input is not usable; the client decides what to show.
    assert response(-3.0)["predictions"][0]["probability"] == pytest.approx(sigmoid(0.3))


def test_input_check_block_is_validated():
    good = {"task": INPUT_CHECK_TASK, "threshold": 0.5, "ecg_pass_rate": 0.99, "non_ecg_reject_rate": 0.97, "n_ecg": 400, "n_non_ecg": 400}
    check_input_check(None)
    check_input_check(good)
    check_input_check({"task": INPUT_CHECK_TASK, "threshold": 0.5})  # the statistics are optional
    for change in (
        {"task": "omi"},
        {"task": None},
        {"threshold": 0.0},
        {"threshold": 1.0},
        {"threshold": float("nan")},
        {"threshold": "0.5"},
        {"threshold": None},
        {"ecg_pass_rate": 1.2},
        {"non_ecg_reject_rate": float("nan")},
        {"n_ecg": -3},
        {"n_non_ecg": 2.5},
    ):
        with pytest.raises(ValueError, match="input_check"):
            check_input_check({**good, **change})
    with pytest.raises(ValueError, match="input_check"):
        check_input_check([good])
    with pytest.raises(ValueError, match="input_check"):
        _meta_with_input_check(input_check={**good, "threshold": float("nan")}).validate()


def _meta_file_dict() -> dict:
    """A small valid model_meta.json as a dict, as json.loads would return it."""
    meta = _meta_with_input_check()
    meta.tasks[0].thresholds = _thresholds(0.1, 0.4)
    meta.tasks[0].metrics = {"test_clean": {"auroc": 0.8, "auroc_lo": 0.7, "auroc_hi": 0.9, "auprc": 0.4, "n": 100, "n_pos": 20}}
    meta.datasets = [{"key": "ptbxl", "name": "PTB-XL", "n_train": 17000}]
    return json.loads(json.dumps(meta.to_dict()))


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
def test_meta_file_with_a_number_that_is_not_finite_is_refused(tmp_path, literal):
    """NaN, Infinity and -Infinity are not JSON (browsers refuse them); json.loads alone accepts them."""
    good = json.dumps(_meta_file_dict(), indent=2)
    path = tmp_path / "model_meta.json"
    path.write_text(good)
    assert ModelMeta.load(path).to_dict() == _meta_file_dict()
    # In a place that no other check looks at, in a checked place, and as a text (which is fine).
    for target in ('"auroc": 0.8', '"n_train": 17000', '"a": 1.0', '"threshold": 0.7'):
        assert good.count(target) >= 1
        path.write_text(good.replace(target, f'{target.split(":")[0]}: {literal}', 1))
        with pytest.raises(ValueError, match="every number must be finite"):
            ModelMeta.load(path)
        with pytest.raises(ValueError, match="every number must be finite"):
            parse_meta_json(path.read_bytes())
    path.write_text(good.replace('"backbone": "x"', f'"backbone": "{literal}"'))
    assert ModelMeta.load(path).backbone == literal
    # A dict built in code is checked as well: no number that is not finite, anywhere.
    for value in (float("nan"), float("inf"), float("-inf"), np.float32("nan")):
        changed = _meta_file_dict()
        changed["tasks"][0]["metrics"]["test_clean"]["auroc"] = value
        with pytest.raises(ValueError, match=r"tasks\[0\]\.metrics\.test_clean\.auroc is not a finite number"):
            ModelMeta.from_dict(changed)
    changed = _meta_file_dict()
    changed["datasets"][0]["n_train"] = float("inf")
    with pytest.raises(ValueError, match=r"datasets\[0\]\.n_train is not a finite number"):
        ModelMeta.from_dict(changed)
    missing_metric = _meta_file_dict()
    missing_metric["tasks"][0]["metrics"]["test_clean"]["auroc"] = None  # a missing value is written as null
    ModelMeta.from_dict(missing_metric)


def test_meta_keys_are_checked_and_errors_name_the_key():
    """A file that does not fit the schema raises ValueError with the key in the message, never TypeError or KeyError."""
    ModelMeta.from_dict(_meta_file_dict())

    def changed(path, value):
        out = _meta_file_dict()
        node = out
        for key in path[:-1]:
            node = node[key]
        if value is _MISSING:
            del node[path[-1]]
        else:
            node[path[-1]] = value
        return out

    for path, value, message in [
        (("extra",), 1, "unknown key 'extra'"),
        (("tasks", 0, "threshold"), None, r"tasks\[0\]: unknown key 'threshold'"),
        (("tasks", 1, "name"), _MISSING, r"tasks\[1\]: missing key 'name'"),
        (("tasks", 0, "key"), _MISSING, r"tasks\[0\]: missing key 'key'"),
        (("tasks", 0, "description"), _MISSING, "missing key 'description'"),
        (("model_name",), _MISSING, "missing key 'model_name'"),
        (("created_utc",), _MISSING, "missing key 'created_utc'"),
        (("backbone",), _MISSING, "missing key 'backbone'"),
        (("preprocess",), _MISSING, "missing key 'preprocess'"),
        (("tasks",), _MISSING, "missing key 'tasks'"),
        (("schema_version",), _MISSING, "missing key 'schema_version'"),
        (("tasks",), None, "tasks must be a list"),
        (("tasks",), {"omi": 1}, "tasks must be a list"),
        (("tasks", 0), None, r"tasks\[0\] must be an object"),
        (("tasks", 2), ["aux_male"], r"tasks\[2\] must be an object"),
        (("tasks", 0, "key"), 5, r"tasks\[0\]\.key must be a string"),
        (("tasks", 0, "key"), None, r"tasks\[0\]\.key must be a string"),
        (("tasks", 0, "key"), ["omi"], r"tasks\[0\]\.key must be a string"),
        (("tasks", 0, "key"), "", r"tasks\[0\]\.key must be a string"),
        (("tasks", 0, "key"), "not_a_task", "'not_a_task' is not in the registry"),
        (("tasks", 0, "trained"), 1, "'omi': trained must be true or false"),
        (("tasks", 0, "trained"), None, "trained must be true or false"),
        (("tasks", 0, "trained"), "true", "trained must be true or false"),
        (("tasks", 0, "train_sources"), None, "train_sources must be a list"),
        (("tasks", 0, "train_sources"), "ptbxl", "train_sources must be a list"),
        (("tasks", 0, "calibration"), [1.0, 0.0], "calibration"),
        (("preprocess",), None, "preprocess must be an object"),
        (("preprocess",), [320, 448], "preprocess must be an object"),
    ]:
        with pytest.raises(ValueError, match=message):
            ModelMeta.from_dict(changed(path, value))
    for not_an_object in (None, [], [_meta_file_dict()], "meta", 5):
        with pytest.raises(ValueError, match="must be a JSON object"):
            ModelMeta.from_dict(not_an_object)
    # Keys with a default may be left out.
    for key in ("datasets", "notes", "disclaimer", "input_name", "output_name", "input_check"):
        ModelMeta.from_dict(changed((key,), _MISSING))
    for key in ("trained", "calibration", "metrics", "thresholds", "train_sources"):
        ModelMeta.from_dict(changed(("tasks", 1, key), _MISSING))  # tasks[1] is not trained
    # What the exporter writes (every field, through to_dict) is read back unchanged.
    assert ModelMeta.from_dict(_meta_file_dict()).to_dict() == _meta_file_dict()


def test_preprocess_block_is_validated():
    """The same checks as checkPreprocess in web/meta.js: sizes of 1 or more, a finite mean, a std above 0."""
    good = PreprocessSpec().to_dict()
    assert good == {"height": 320, "width": 448, "mean": 0.449, "std": 0.226, "pad_value": 255, "channels": 1, "letterbox": True}
    check_preprocess(good)
    check_preprocess({"height": 1, "width": 1, "mean": 0, "std": 1e-9})  # pad_value, channels and letterbox are optional
    check_preprocess({**good, "mean": -0.5, "pad_value": 0, "note": "unknown keys are not looked at"})
    nan, inf = float("nan"), float("inf")
    for key, values in {
        "height": (0, -320, 320.5, "320", None, True, nan, inf, _MISSING),
        "width": (0, -1, 448.25, "448", None, False, _MISSING),
        "mean": (None, "0.449", nan, inf, True, _MISSING),
        "std": (0, 0.0, -0.226, None, "0.226", nan, inf, True, _MISSING),
        "pad_value": (256, -1, 1.5, None, "255", True),
        "channels": (3, 0, "1", None, True),
        "letterbox": (False, None, 1, "true"),
    }.items():
        for value in values:
            block = {k: v for k, v in good.items() if k != key} if value is _MISSING else {**good, key: value}
            with pytest.raises(ValueError, match=f"preprocess.{key}"):
                check_preprocess(block)
            meta = _meta_with_input_check()
            meta.preprocess = block
            with pytest.raises(ValueError, match=f"preprocess.{key}"):
                meta.validate()  # the same error from validate(), never a TypeError
    for not_an_object in (None, [320, 448], "320x448", 5):
        with pytest.raises(ValueError, match="preprocess must be an object"):
            check_preprocess(not_an_object)
    assert _meta_with_input_check().spec == PreprocessSpec()


def test_meta_without_tasks_is_rejected():
    """The browser refuses a file without tasks (web/meta.js); the server must not accept it either."""
    meta = _meta_with_input_check(input_check=None)
    meta.validate()
    meta.tasks = []
    with pytest.raises(ValueError, match="no tasks"):
        meta.validate()


def _ptbxl_row(scp, s1=None, s2=None, age=60, sex=0, pacemaker=None, fold=1, patient=1):
    return dict(scp=scp, infarction_stadium1=s1, infarction_stadium2=s2, age=age, sex=sex, pacemaker=pacemaker, strat_fold=fold, patient_id=patient)


def test_ptbxl_label_rules():
    rows = [
        _ptbxl_row({"NORM": 100.0, "SR": 0.0}),  # 0 normal
        _ptbxl_row({"IMI": 100.0}, s1="Stadium I"),  # 1 acute MI
        _ptbxl_row({"ASMI": 80.0}, s1="Stadium III"),  # 2 old MI: negative for acute
        _ptbxl_row({"IMI": 35.0}),  # 3 uncertain MI: masked
        _ptbxl_row({"INJAS": 100.0}),  # 4 injury only: masked for MI and acute, positive ischemic
        _ptbxl_row({"AFIB": 0.0, "VCLVH": 0.0}),  # 5 AF with voltage criteria only
        _ptbxl_row({"ASMI": 100.0}, s1="unknown"),  # 6 unstaged MI: masked for acute
        _ptbxl_row({"LVH": 100.0, "1AVB": 100.0}, age=300, sex=1, pacemaker="ja, pacemaker"),  # 7
        _ptbxl_row({"WPW": 100.0}, s1="Stadium I"),  # 8 acute stage from report text, no MI code: masked
        _ptbxl_row({"NORM": 100.0, "AFIB": 0.0}),  # 9 NORM next to AF: not a normal ECG
        _ptbxl_row({"NORM": 80.0}, pacemaker="ja, nan"),  # 10 pacemaker noted without the word
    ]
    db = pd.DataFrame(rows)
    y = ptbxl.build_labels(db)

    def col(task):
        return y[label_col(task)].tolist()

    nan = float("nan")
    assert col("normal_ecg")[:2] == [1.0, 0.0]
    np.testing.assert_array_equal(col("mi_any"), [0.0, 1.0, 1.0, nan, nan, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(col("acute_mi_pattern"), [0.0, 1.0, 0.0, nan, nan, 0.0, nan, 0.0, nan, 0.0, 0.0])
    assert np.isnan(col("normal_ecg")[9]) and col("afib_flutter")[9] == 1.0
    assert col("paced")[10] == 1.0 and np.isnan(col("normal_ecg")[10])
    assert col("ischemic_sttc")[4] == 1.0 and col("ischemic_sttc")[0] == 0.0
    assert col("afib_flutter")[5] == 1.0 and col("afib_flutter")[0] == 0.0
    assert np.isnan(col("lvh")[5]) and col("lvh")[7] == 1.0 and col("lvh")[0] == 0.0
    assert col("av_block_1")[7] == 1.0
    assert col("paced")[7] == 1.0 and col("paced")[0] == 0.0
    assert col("aux_male")[0] == 1.0 and col("aux_male")[7] == 0.0
    assert col("aux_age_gt75")[7] == 1.0 and col("aux_age_gt75")[0] == 0.0  # age 300 means over 89


def test_store_roundtrip_and_leakage_check(tmp_path):
    arr = create_signal_array(tmp_path, 3)
    arr[1, 0, :] = 1234
    arr.flush()
    del arr
    manifest = pd.DataFrame(
        {
            "ecg_uid": ["t:1", "t:2", "t:3"],
            "dataset": "t",
            "patient_uid": ["t:a", "t:a", "t:b"],
            "split": ["train", "train", "test"],
            "sig_index": [0, 1, 2],
            "age": [50.0, np.nan, 70.0],
            "sex": ["M", "", "F"],
            label_col("lvh"): [1.0, 0.0, np.nan],
        }
    )
    store = write_manifest(tmp_path, manifest)
    assert isinstance(store, SignalStore)
    assert store.signal_mv(1)[0, 0] == pytest.approx(1.234)
    assert store.label_columns() == [label_col("lvh")]
    assert store.manifest["sex"].tolist() == ["M", "", "F"]

    leaky = manifest.copy()
    leaky.loc[1, "split"] = "test"  # patient t:a now in two splits
    with pytest.raises(ValueError, match="more than one split"):
        write_manifest(tmp_path, leaky)

    bad = manifest.copy()
    bad[label_col("not_a_task")] = 0.0
    with pytest.raises(ValueError, match="task registry"):
        write_manifest(tmp_path, bad)


def test_remove_held_tail_stretches_only_padded_records():
    from ecgai.data.signal_utils import remove_held_tail

    t = np.arange(5000) / 500.0
    clean = np.stack([np.sin(2 * np.pi * 1.3 * t), 0.5 * np.cos(2 * np.pi * 7.0 * t)], axis=1)
    same, removed = remove_held_tail(clean)
    assert removed == 0 and same is not None and np.array_equal(same, clean)

    padded = clean.copy()
    padded[-52:] = padded[-53]  # the last 52 samples repeat the last real one
    fixed, removed = remove_held_tail(padded)
    assert removed == 52 and fixed.shape == padded.shape
    # No frozen tail is left, the start is untouched, and the result is the real part stretched by about 1%.
    assert not np.all(fixed[-10:] == fixed[-1])
    np.testing.assert_allclose(fixed[0], clean[0], atol=1e-9)
    np.testing.assert_allclose(fixed[-1], padded[-53], atol=1e-9)
    stretched_t = np.linspace(0.0, (5000 - 52 - 1) / 500.0, 5000)
    expected = np.stack([np.sin(2 * np.pi * 1.3 * stretched_t), 0.5 * np.cos(2 * np.pi * 7.0 * stretched_t)], axis=1)
    np.testing.assert_allclose(fixed, expected, atol=2e-4)

    flat = np.zeros((5000, 2))
    assert remove_held_tail(flat)[1] == 0
