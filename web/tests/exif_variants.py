"""Hand-made JPEG and PNG files with usual and unusual EXIF blocks, for the orientation rule.

Each entry of variants() is (file name, file bytes, orientation). The orientation is the one
the contract rule in ecgai/preprocess.py gives (1 means "not turned"). The numbers were first
measured in Chromium 159 (createImageBitmap with imageOrientation "from-image"), and the rule
was written to match them. Three places use this table:

  - reference.py cases: the Python header reader must give the listed number, and
    preprocess_parity.mjs then checks the JavaScript header reader against the same numbers.
  - reference.py gray: every file is decoded with ecgai.preprocess, and e2e.mjs checks that
    Chromium decodes each file to the same picture (size and the four quadrant levels).

The picture is 48 wide and 32 high with four flat quadrants (gray 40, 100, 160, 220), so every
one of the eight orientations gives a different arrangement.

Left out on purpose, because the two decoders disagree on whether the file can be read at all
(Chromium 159 against Pillow 13), which is not a question of orientation:
  - a PNG whose eXIf chunk has a wrong checksum: Chromium drops the chunk and shows the picture,
    Pillow refuses the file;
  - a PNG with a chunk in front of IHDR: Chromium refuses the file, Pillow reads it.
"""
from __future__ import annotations

import io
import struct
import zlib

import numpy as np
from PIL import Image

WIDTH, HEIGHT = 48, 32
QUADRANT_LEVELS = (40, 100, 160, 220)  # top left, top right, bottom left, bottom right
LE, BE = "<", ">"


def base_picture() -> np.ndarray:
    """The stored picture: gray uint8 [HEIGHT, WIDTH] with four flat quadrants."""
    base = np.zeros((HEIGHT, WIDTH), np.uint8)
    base[: HEIGHT // 2, : WIDTH // 2] = QUADRANT_LEVELS[0]
    base[: HEIGHT // 2, WIDTH // 2 :] = QUADRANT_LEVELS[1]
    base[HEIGHT // 2 :, : WIDTH // 2] = QUADRANT_LEVELS[2]
    base[HEIGHT // 2 :, WIDTH // 2 :] = QUADRANT_LEVELS[3]
    return base


def oriented(gray: np.ndarray, orientation: int) -> np.ndarray:
    """`gray` after EXIF orientation 1..8 has been applied (the picture a viewer shows)."""
    if orientation == 2:
        return gray[:, ::-1]
    if orientation == 3:
        return gray[::-1, ::-1]
    if orientation == 4:
        return gray[::-1, :]
    if orientation == 5:
        return gray.T
    if orientation == 6:
        return np.rot90(gray, -1)
    if orientation == 7:
        return np.rot90(gray, 2).T
    if orientation == 8:
        return np.rot90(gray, 1)
    return gray


def quadrants(gray: np.ndarray) -> list[int]:
    """Rounded mean gray level of the four quadrants: top left, top right, bottom left, bottom right."""
    h, w = gray.shape
    parts = (gray[: h // 2, : w // 2], gray[: h // 2, w // 2 :], gray[h // 2 :, : w // 2], gray[h // 2 :, w // 2 :])
    return [int(round(float(p.mean()))) for p in parts]


# ---- TIFF blocks ---------------------------------------------------------------------------


def entry(tag: int, kind: int, count: int, value, order: str = LE) -> bytes:
    """One 12-byte directory entry. value: the 4 raw value bytes, or a number packed by its type."""
    if isinstance(value, int):
        if kind in (3, 8):  # SHORT, SSHORT: left-justified in the 4-byte field
            raw = struct.pack(order + "HH", value, 0)
        elif kind in (1, 2, 7):  # BYTE, ASCII, UNDEFINED
            raw = bytes([value, 0, 0, 0])
        else:
            raw = struct.pack(order + "I", value)
    else:
        raw = value
    return struct.pack(order + "HHI", tag, kind, count) + raw


def orient(value: int, order: str = LE, typ: int = 3, count: int = 1) -> bytes:
    """An orientation entry (tag 0x0112). The valid form is type 3 (SHORT) with count 1."""
    return entry(0x0112, typ, count, value, order)


def tiff(entries: list[bytes], order: str = LE, magic: int = 42, ifd_offset: int = 8, count: int | None = None, next_ifd: int = 0, tail: bytes = b"") -> bytes:
    """A TIFF block: header, the first directory at `ifd_offset`, then `tail`."""
    head = (b"II" if order == LE else b"MM") + struct.pack(order + "HI", magic, ifd_offset)
    n = len(entries) if count is None else count
    return head + b"\x00" * (ifd_offset - 8) + struct.pack(order + "H", n) + b"".join(entries) + struct.pack(order + "I", next_ifd) + tail


def sub_ifd(entries: list[bytes], order: str = LE) -> bytes:
    return struct.pack(order + "H", len(entries)) + b"".join(entries) + struct.pack(order + "I", 0)


# ---- JPEG ----------------------------------------------------------------------------------


def segment(marker: int, data: bytes) -> bytes:
    return bytes([0xFF, marker]) + struct.pack(">H", len(data) + 2) + data


def app1(tiff_block: bytes, header: bytes = b"Exif\x00\x00") -> bytes:
    return segment(0xE1, header + tiff_block)


def _plain_jpeg() -> bytes:
    buf = io.BytesIO()
    Image.fromarray(base_picture()).save(buf, "JPEG", quality=95)
    return buf.getvalue()


def _split_jpeg(data: bytes) -> tuple[list[bytes], bytes]:
    """The segments in front of the image data, and the rest of the file from SOS on."""
    pos = 2
    segments = []
    while data[pos + 1] != 0xDA:
        size = struct.unpack(">H", data[pos + 2 : pos + 4])[0]
        segments.append(data[pos : pos + 2 + size])
        pos += 2 + size
    return segments, data[pos:]


# ---- PNG -----------------------------------------------------------------------------------


def chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def exif_chunk(tiff_block: bytes) -> bytes:
    return chunk(b"eXIf", tiff_block)


def png(before: list[bytes] = (), after: list[bytes] = ()) -> bytes:
    """The picture as a gray PNG with extra chunks in front of the image data and behind it."""
    base = base_picture()
    raw = b"".join(b"\x00" + base[y].tobytes() for y in range(HEIGHT))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", WIDTH, HEIGHT, 8, 0, 0, 0, 0))
        + b"".join(before)
        + chunk(b"IDAT", zlib.compress(raw))
        + b"".join(after)
        + chunk(b"IEND", b"")
    )


# ---- the table -----------------------------------------------------------------------------


def variants() -> list[tuple[str, bytes, int]]:
    """(file name, file bytes, orientation under the contract rule) for every hand-made file."""
    JPEG = _plain_jpeg()
    SEGS, REST = _split_jpeg(JPEG)

    def jpeg(*inserted: bytes, at: int = 0, fill: bytes = b"") -> bytes:
        """The plain JPEG with extra segments in front of segment number `at` (0: right after the start marker)."""
        return b"\xff\xd8" + b"".join(SEGS[:at]) + fill + b"".join(inserted) + b"".join(SEGS[at:]) + REST

    out: list[tuple[str, bytes, int]] = []

    def add(name: str, data: bytes, orientation: int) -> None:
        out.append((name, data, orientation))

    T6 = tiff([orient(6)])
    T3 = tiff([orient(3)])
    TNONE = tiff([entry(0x010F, 2, 2, b"A\x00\x00\x00", LE)])
    TLONG6 = tiff([orient(6, typ=4)])
    SUB = 8 + 2 + 12 + 4  # offset right behind a first directory with one entry
    SUB2 = 8 + 2 + 24 + 4  # the same with two entries
    NEST = SUB + 2 + 12 + 4
    # Bytes 8..25 of a block: filler, then a complete orientation entry with value 3 at offset 14,
    # where a directory that is said to start at offset 0 has its second entry.
    CRAFT3 = b"\x00" * 6 + orient(3)

    # The valid form in both byte orders, and the two off-spec forms: type LONG, and two values.
    for order, tag in ((LE, "le"), (BE, "be")):
        add(f"j_short6_{tag}.jpg", jpeg(app1(tiff([orient(6, order)], order))), 6)
        add(f"j_long6_{tag}.jpg", jpeg(app1(tiff([orient(6, order, typ=4)], order))), 1)
        add(f"j_count2_{tag}.jpg", jpeg(app1(tiff([orient(6, order, count=2)], order))), 1)
        add(f"p_short6_{tag}.png", png(before=[exif_chunk(tiff([orient(6, order)], order))]), 6)
        add(f"p_long6_{tag}.png", png(before=[exif_chunk(tiff([orient(6, order, typ=4)], order))]), 1)
        add(f"p_count2_{tag}.png", png(before=[exif_chunk(tiff([orient(6, order, count=2)], order))]), 1)
    for value in range(1, 9):
        add(f"j_value{value}.jpg", jpeg(app1(tiff([orient(value)]))), value)
        add(f"p_value{value}.png", png(before=[exif_chunk(tiff([orient(value)]))]), value)
    add("j_count0.jpg", jpeg(app1(tiff([orient(6, count=0)]))), 1)
    add("j_byte6.jpg", jpeg(app1(tiff([orient(6, typ=1)]))), 1)
    add("j_sshort6.jpg", jpeg(app1(tiff([orient(6, typ=8)]))), 1)
    add("j_undefined6.jpg", jpeg(app1(tiff([orient(6, typ=7)]))), 1)
    add("j_value0.jpg", jpeg(app1(tiff([orient(0)]))), 1)
    add("j_value9.jpg", jpeg(app1(tiff([orient(9)]))), 1)
    add("j_value262.jpg", jpeg(app1(tiff([orient(262)]))), 1)  # low byte 6, high byte 1
    add("j_second_tag.jpg", jpeg(app1(tiff([entry(0x010F, 2, 2, b"A\x00\x00\x00", LE), orient(6)]))), 6)
    add("j_unsorted_tags.jpg", jpeg(app1(tiff([entry(0x0131, 2, 2, b"A\x00\x00\x00", LE), orient(6), entry(0x010F, 2, 2, b"A\x00\x00\x00", LE)]))), 6)
    add("j_dup_3_then_6.jpg", jpeg(app1(tiff([orient(3), orient(6)]))), 3)
    add("j_dup_long_then_short6.jpg", jpeg(app1(tiff([orient(3, typ=4), orient(6)]))), 6)
    add("j_dup_val9_then_6.jpg", jpeg(app1(tiff([orient(9), orient(6)]))), 6)
    add("j_two_seg_3_6.jpg", jpeg(app1(T3), app1(T6)), 3)
    add("j_two_seg_none_6.jpg", jpeg(app1(TNONE), app1(T6)), 1)
    add("j_two_seg_long_6.jpg", jpeg(app1(TLONG6), app1(T6)), 1)
    add("j_two_seg_badtiff_6.jpg", jpeg(app1(b"XX" + T6[2:]), app1(T6)), 1)
    add("j_two_seg_val9_6.jpg", jpeg(app1(tiff([orient(9)])), app1(T6)), 1)
    add("j_after_jfif.jpg", jpeg(app1(T6), at=1), 6)
    add("j_before_sos.jpg", jpeg(app1(T6), at=len(SEGS)), 6)
    add("j_fill_bytes.jpg", jpeg(app1(T6), fill=b"\xff\xff\xff"), 6)
    add("j_magic43.jpg", jpeg(app1(tiff([orient(6)], magic=43))), 1)
    add("j_magic0.jpg", jpeg(app1(tiff([orient(6)], magic=0))), 1)
    add("j_ifd_out_of_range.jpg", jpeg(app1(tiff([orient(6)])[:4] + struct.pack("<I", 4000) + tiff([orient(6)])[8:])), 1)
    add("j_ifd_offset_16.jpg", jpeg(app1(tiff([orient(6)], ifd_offset=16))), 6)
    add("j_ifd_offset_0.jpg", jpeg(app1(tiff([orient(6)])[:4] + struct.pack("<I", 0) + tiff([orient(6)])[8:])), 1)
    add("j_ifd_offset_2.jpg", jpeg(app1(tiff([orient(6)])[:4] + struct.pack("<I", 2) + tiff([orient(6)])[8:])), 1)
    add("j_header_fill.jpg", jpeg(app1(T6, header=b"Exif\x00\xff")), 6)
    add("j_header_lower.jpg", jpeg(app1(T6, header=b"exif\x00\x00")), 1)
    add("j_header_short.jpg", jpeg(app1(T6, header=b"Exif")), 1)
    add("j_ifd1_only.jpg", jpeg(app1(tiff([entry(0x010F, 2, 2, b"A\x00\x00\x00", LE)], next_ifd=8 + 2 + 12 + 4, tail=struct.pack("<H", 1) + orient(6) + struct.pack("<I", 0)))), 1)
    add("j_subifd_only.jpg", jpeg(app1(tiff([entry(0x8769, 4, 1, 8 + 2 + 12 + 4, LE)], tail=struct.pack("<H", 1) + orient(6) + struct.pack("<I", 0)))), 6)
    add("j_count_too_big.jpg", jpeg(app1(tiff([orient(6)], count=5))), 6)
    add("j_entry_cut.jpg", jpeg(app1(tiff([orient(6)])[: 8 + 2 + 10])), 1)
    add("j_entry_cut_at_value.jpg", jpeg(app1(tiff([orient(6)])[: 8 + 2 + 8])), 1)
    add("j_no_next_ifd.jpg", jpeg(app1(tiff([orient(6)])[: 8 + 2 + 12])), 6)
    add("j_xmp_then_exif.jpg", jpeg(segment(0xE1, b"http://ns.adobe.com/xap/1.0/\x00<x:xmpmeta xmlns:x='adobe:ns:meta/'/>"), app1(T6)), 6)
    add("j_big_app2_before.jpg", jpeg(segment(0xE2, b"junk" + b"\x00" * 60000), segment(0xE2, b"junk" + b"\x00" * 60000), app1(T6)), 6)
    add("j_com_before.jpg", jpeg(segment(0xFE, b"a comment"), app1(T6)), 6)
    add("j_app1_in_app2.jpg", jpeg(segment(0xE2, b"Exif\x00\x00" + T6)), 1)  # Exif text in the wrong segment type
    add("j_size_field_small.jpg", b"\xff\xd8" + b"\xff\xe1\x00\x02" + JPEG[2:], 1)  # an empty APP1, then the picture without EXIF
    add("p_value0.png", png(before=[exif_chunk(tiff([orient(0)]))]), 1)
    add("p_value9.png", png(before=[exif_chunk(tiff([orient(9)]))]), 1)
    add("p_byte6.png", png(before=[exif_chunk(tiff([orient(6, typ=1)]))]), 1)
    add("p_two_3_6.png", png(before=[exif_chunk(T3), exif_chunk(T6)]), 3)
    add("p_two_long_6.png", png(before=[exif_chunk(TLONG6), exif_chunk(T6)]), 1)
    add("p_two_none_6.png", png(before=[exif_chunk(TNONE), exif_chunk(T6)]), 1)
    add("p_two_badtiff_6.png", png(before=[exif_chunk(b"XX" + T6[2:]), exif_chunk(T6)]), 1)
    add("p_late.png", png(after=[exif_chunk(T6)]), 1)
    add("p_early_3_late_6.png", png(before=[exif_chunk(T3)], after=[exif_chunk(T6)]), 3)
    add("p_prefix.png", png(before=[exif_chunk(b"Exif\x00\x00" + T6)]), 1)
    add("p_dup_3_then_6.png", png(before=[exif_chunk(tiff([orient(3), orient(6)]))]), 3)
    add("p_dup_long_then_short6.png", png(before=[exif_chunk(tiff([orient(3, typ=4), orient(6)]))]), 6)
    add("p_second_tag.png", png(before=[exif_chunk(tiff([entry(0x010F, 2, 2, b"A\x00\x00\x00", LE), orient(6)]))]), 6)
    add("p_magic43.png", png(before=[exif_chunk(tiff([orient(6)], magic=43))]), 1)
    add("p_ifd_offset_16.png", png(before=[exif_chunk(tiff([orient(6)], ifd_offset=16))]), 6)
    add("p_empty_exif.png", png(before=[exif_chunk(b""), exif_chunk(T6)]), 1)
    add("p_after_other_chunks.png", png(before=[chunk(b"gAMA", struct.pack(">I", 45455)), chunk(b"tEXt", b"Comment\x00hello"), exif_chunk(T6)]), 6)
    add("p_ifd1_only.png", png(before=[exif_chunk(tiff([entry(0x010F, 2, 2, b"A\x00\x00\x00", LE)], next_ifd=8 + 2 + 12 + 4, tail=struct.pack("<H", 1) + orient(6) + struct.pack("<I", 0)))]), 1)
    add("p_count_too_big.png", png(before=[exif_chunk(tiff([orient(6)], count=5))]), 6)
    add("p_no_next_ifd.png", png(before=[exif_chunk(tiff([orient(6)])[: 8 + 2 + 12])]), 6)
    add("j_dup_1_then_6.jpg", jpeg(app1(tiff([orient(1), orient(6)]))), 1)
    add("j_dup_6_then_9.jpg", jpeg(app1(tiff([orient(6), orient(9)]))), 6)
    add("j_dup_6_then_3.jpg", jpeg(app1(tiff([orient(6), orient(3)]))), 6)
    add("j_dup_3_then_long6.jpg", jpeg(app1(tiff([orient(3), orient(6, typ=4)]))), 3)
    add("j_short_be_misplaced.jpg", jpeg(app1(tiff([entry(0x0112, 3, 1, b"\x00\x00\x00\x06", ">")], ">"))), 1)
    add("j_short_le_high_bytes.jpg", jpeg(app1(tiff([entry(0x0112, 3, 1, b"\x06\x00\xff\xff", "<")], "<"))), 6)
    add("j_sub3_then_root6.jpg", jpeg(app1(tiff([entry(0x8769, 4, 1, SUB2, LE), orient(6)], tail=sub_ifd([orient(3)])))), 3)
    add("j_root6_then_sub3.jpg", jpeg(app1(tiff([orient(6), entry(0x8769, 4, 1, SUB2, LE)], tail=sub_ifd([orient(3)])))), 6)
    add("j_sub_pointer_short.jpg", jpeg(app1(tiff([entry(0x8769, 3, 1, SUB, LE)], tail=sub_ifd([orient(6)])))), 1)
    add("j_sub_pointer_count2.jpg", jpeg(app1(tiff([entry(0x8769, 4, 2, SUB, LE)], tail=sub_ifd([orient(6)])))), 1)
    add("j_sub_be.jpg", jpeg(app1(tiff([entry(0x8769, 4, 1, SUB, ">")], ">", tail=sub_ifd([orient(6, ">")], ">")))), 6)
    add("j_sub_long6.jpg", jpeg(app1(tiff([entry(0x8769, 4, 1, SUB, LE)], tail=sub_ifd([orient(6, typ=4)])))), 1)
    add("j_sub_out_of_range.jpg", jpeg(app1(tiff([entry(0x8769, 4, 1, 5000, LE), orient(6)]))), 6)
    add("j_sub_bad_then_root6.jpg", jpeg(app1(tiff([entry(0x8769, 4, 1, SUB2, LE), orient(6)], tail=sub_ifd([orient(9)])))), 6)
    add("j_gps_only.jpg", jpeg(app1(tiff([entry(0x8825, 4, 1, SUB, LE)], tail=sub_ifd([orient(6)])))), 1)
    add("j_interop_only.jpg", jpeg(app1(tiff([entry(0xA005, 4, 1, SUB, LE)], tail=sub_ifd([orient(6)])))), 1)
    add("j_sub_nested.jpg", jpeg(app1(tiff([entry(0x8769, 4, 1, SUB, LE)], tail=sub_ifd([entry(0x8769, 4, 1, NEST, LE)]) + sub_ifd([orient(6)])))), 1)
    add("j_sub_loop.jpg", jpeg(app1(tiff([entry(0x8769, 4, 1, 8, LE), orient(6)]))), 6)
    add("j_sub_truncated.jpg", jpeg(app1(tiff([entry(0x8769, 4, 1, SUB, LE)], tail=struct.pack("<H", 3) + orient(6)))), 6)
    add("j_sub_twice.jpg", jpeg(app1(tiff([entry(0x8769, 4, 1, SUB2 + 18, LE), entry(0x8769, 4, 1, SUB2, LE)], tail=sub_ifd([orient(3)]) + sub_ifd([orient(6)])))), 6)
    add("j_two_seg_empty_6.jpg", jpeg(app1(b""), app1(T6)), 6)
    add("j_two_seg_hdr5_6.jpg", jpeg(segment(0xE1, b"Exif\x00"), app1(T6)), 6)
    add("j_two_seg_hdr4_6.jpg", jpeg(segment(0xE1, b"Exif"), app1(T6)), 6)
    add("j_two_seg_short_tiff_6.jpg", jpeg(app1(b"II*\x00"), app1(T6)), 1)
    add("j_ifd_at_end.jpg", jpeg(app1(b"II*\x00" + struct.pack("<I", 8))), 1)
    add("j_ifd_offset_eq_size.jpg", jpeg(app1(b"II*\x00" + struct.pack("<I", 26) + struct.pack("<H", 1) + orient(6) + struct.pack("<I", 0))), 1)
    add("j_zero_entries.jpg", jpeg(app1(tiff([]))), 1)
    add("j_garbage_ff00.jpg", b"\xff\xd8" + app1(T6) + JPEG[2:], 6)
    add("j_exif_twice_same.jpg", jpeg(app1(T6), app1(T6)), 6)
    add("j_app0_exif_text.jpg", jpeg(segment(0xE0, b"Exif\x00\x00" + T6)), 1)
    add("p_sub6.png", png(before=[exif_chunk(tiff([entry(0x8769, 4, 1, SUB, LE)], tail=sub_ifd([orient(6)])))]), 6)
    add("p_sub3_then_root6.png", png(before=[exif_chunk(tiff([entry(0x8769, 4, 1, SUB2, LE), orient(6)], tail=sub_ifd([orient(3)])))]), 3)
    add("p_dup_1_then_6.png", png(before=[exif_chunk(tiff([orient(1), orient(6)]))]), 1)
    add("p_dup_val9_then_6.png", png(before=[exif_chunk(tiff([orient(9), orient(6)]))]), 6)
    add("p_exif_after_sbit.png", png(before=[chunk(b"sBIT", b"\x08"), exif_chunk(T6)]), 6)
    add("p_exif_upper.png", png(before=[chunk(b"exIf", T6)]), 1)
    add("j_two_seg_len7_6.jpg", jpeg(segment(0xE1, b"Exif\x00\x00I"), app1(T6)), 1)
    add("j_two_seg_len8_6.jpg", jpeg(segment(0xE1, b"Exif\x00\x00II"), app1(T6)), 1)
    add("j_two_seg_len13_6.jpg", jpeg(segment(0xE1, b"Exif\x00\x00II*\x00\x08\x00\x00"), app1(T6)), 1)
    add("j_root_offset0_crafted.jpg", jpeg(app1(b"II*\x00" + struct.pack("<I", 0) + CRAFT3)), 3)
    add("j_sub_offset0_then_root6.jpg", jpeg(app1(b"II*\x00" + struct.pack("<I", 26) + CRAFT3 + struct.pack("<H", 2) + entry(0x8769, 4, 1, 0, LE) + orient(6) + struct.pack("<I", 0))), 3)
    add("j_sub_offset_eq_len.jpg", jpeg(app1(tiff([entry(0x8769, 4, 1, 8 + 2 + 24 + 4, LE), orient(6)]))), 6)
    add("p_exif_len1_then_6.png", png(before=[exif_chunk(b"I"), exif_chunk(T6)]), 1)
    add("j_mm_wrong_magic_order.jpg", jpeg(app1(b"MM*\x00" + tiff([orient(6, ">")], ">")[4:])), 1)
    names = [name for name, _, _ in out]
    assert len(set(names)) == len(names), "duplicate variant name"
    return out
