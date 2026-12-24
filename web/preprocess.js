/**
 * Image preprocessing for the browser. Mirrors ecgai/preprocess.py step by step.
 *
 * If you change anything here, change the Python file too and rerun the parity tests
 * (web/tests/preprocess_parity.mjs and web/tests/e2e.mjs).
 *
 * Pipeline (the "preprocess contract"):
 *   1. Decode to RGBA bytes at native size, no color management. 16-bit samples keep their
 *      high byte. Transparent pixels (alpha channel, palette transparency, PNG color key) are
 *      composited on white with the same integer formula as PIL.Image.alpha_composite.
 *      Orientation metadata: only EXIF orientation is applied, and only for JPEG (Exif APP1
 *      segment) and PNG (eXIf chunk before the image data). EXIF inside WebP and orientation
 *      stored only in XMP are ignored. Chromium's decoder follows exactly this rule, and
 *      ecgai/preprocess.py spells it out in full (which segment, which TIFF entries). Where a
 *      browser does not apply EXIF orientation at all, this file applies it by hand with the
 *      same rule (jpegExifOrientation, pngExifOrientation, tiffOrientation).
 *      16-bit BMP files are refused (BMP16_ERROR): decoders widen their 5 and 6 bit channels
 *      to 8 bits in different ways.
 *   1b. Optional rotation chosen by the user: 0, 90, 180 or 270 degrees clockwise.
 *   2. gray = (R * 4899 + G * 9617 + B * 1868 + 8192) >> 14
 *   3. Letterbox to (height, width): area averaging for downscale (cv2.INTER_AREA), bilinear
 *      with half-pixel centers for upscale (cv2.INTER_LINEAR), both reimplemented by hand so
 *      the result does not depend on the browser's canvas scaler.
 *   4. (gray / 255 - mean) / std into a Float32Array laid out [1, 1, height, width].
 *
 * Blank rule (isBlank), on the picture inside the letterbox, all integers:
 *      hist[g] = number of pixels with gray level g;  tail = floor(pixels / 1000)
 *      lo = smallest g with hist[0] + ... + hist[g] > tail
 *      hi = largest g with hist[g] + ... + hist[255] > tail
 *      blank = (hi - lo) < 16
 *
 * Everything above "Browser decode" is pure typed-array code with no DOM access, so it can be
 * imported and tested in Node.
 */

export const DEFAULT_SPEC = Object.freeze({ height: 320, width: 448, mean: 0.449, std: 0.226, pad_value: 255 });

/** Same cap as the Python server (ecgai/serve/app.py MAX_PIXELS). */
export const MAX_PIXELS = 60_000_000;

/** Blank rule constants, the same two numbers as in ecgai/preprocess.py. */
export const BLANK_TAIL_DIVISOR = 1000;
export const BLANK_MAX_SPREAD = 16;

/** Rotations the user may ask for, in degrees clockwise (ecgai.preprocess.ROTATIONS). */
export const ROTATIONS = [0, 90, 180, 270];

const fround = Math.fround;

/**
 * Turn a meta.preprocess object into a plain spec. Mirrors PreprocessSpec.from_dict.
 * The full check of the block is checkPreprocess in meta.js (run by validateMeta); this
 * function only refuses what it cannot use: every value must be a number (null, a string or
 * a missing value does not count as 0), sizes must be whole numbers of 1 or more, std above 0.
 */
export function specFromDict(d) {
  if (d === null || typeof d !== "object") throw new Error("invalid preprocess spec in model metadata");
  if ((d.channels ?? 1) !== 1) {
    throw new Error("only single-channel (grayscale) preprocessing is supported");
  }
  const spec = { height: d.height, width: d.width, mean: d.mean, std: d.std, pad_value: d.pad_value ?? 255 };
  const numbers = Object.values(spec).every((v) => typeof v === "number" && Number.isFinite(v));
  if (!(numbers && Number.isInteger(spec.height) && Number.isInteger(spec.width) && spec.height > 0 && spec.width > 0 && spec.std > 0 && Number.isInteger(spec.pad_value))) {
    throw new Error("invalid preprocess spec in model metadata");
  }
  return spec;
}

/** Python's _round_half_up: floor(x + 0.5). */
export function roundHalfUp(x) {
  return Math.floor(x + 0.5);
}

/**
 * OpenCV cvRound for non-negative values: round to nearest, ties to even.
 * (Math.round sends ties up, so an odd result on an exact tie is pulled back by one.)
 */
function cvRound(x) {
  const r = Math.round(x);
  return r - x === 0.5 && (r & 1) === 1 ? r - 1 : r;
}

function clampByte(v) {
  return v < 0 ? 0 : v > 255 ? 255 : v;
}

// ---------------------------------------------------------------------------------------
// Step 1b and 2: alpha composite on white, then fixed-point luminance
// ---------------------------------------------------------------------------------------

/**
 * One channel of PIL.Image.alpha_composite(white, image) for straight (not premultiplied)
 * alpha. c and a are 0..255. Same integer arithmetic as Pillow's AlphaComposite.c with an
 * opaque white destination: coef1 = a * 128, coef2 = (255 - a) * 128.
 */
function compositeOnWhite(c, a) {
  const t = c * a * 128 + 255 * (255 - a) * 128 + (0x80 << 7);
  return (((t >> 8) + t) >> 8) >> 7;
}

/**
 * RGBA bytes (straight alpha) to gray bytes.
 *
 * @param {Uint8Array|Uint8ClampedArray} rgba  length 4 * n, row-major R, G, B, A
 * @param {Uint8Array} out                     receives n gray values starting at outOffset
 * @param {number} outOffset
 * @returns {boolean} true if any pixel was not fully opaque
 */
export function rgbaToGray(rgba, out, outOffset = 0) {
  const n = rgba.length >> 2;
  let sawAlpha = false;
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    let r = rgba[p];
    let g = rgba[p + 1];
    let b = rgba[p + 2];
    const a = rgba[p + 3];
    if (a !== 255) {
      sawAlpha = true;
      if (a === 0) {
        r = g = b = 255;
      } else {
        r = compositeOnWhite(r, a);
        g = compositeOnWhite(g, a);
        b = compositeOnWhite(b, a);
      }
    }
    out[outOffset + i] = (r * 4899 + g * 9617 + b * 1868 + 8192) >> 14;
  }
  return sawAlpha;
}

// ---------------------------------------------------------------------------------------
// Step 3: resize, hand-written to match OpenCV for 8-bit single-channel images
// ---------------------------------------------------------------------------------------

/**
 * Coverage table of cv::computeResizeAreaTab. For every destination index it lists the source
 * indices it covers and the fraction of the destination cell each one fills. OpenCV drops
 * partial overlaps below 1e-3 of a source pixel and stores weights as float32; both details
 * are kept because they decide the rounding of exact ties.
 */
function areaTable(ssize, dsize, scale) {
  const cap = ssize * 2 + 2;
  const di = new Int32Array(cap);
  const si = new Int32Array(cap);
  const alpha = new Float32Array(cap);
  let k = 0;
  for (let dx = 0; dx < dsize; dx++) {
    const fsx1 = dx * scale;
    const fsx2 = fsx1 + scale;
    const cellWidth = Math.min(scale, ssize - fsx1);
    let sx1 = Math.ceil(fsx1);
    let sx2 = Math.floor(fsx2);
    sx2 = Math.min(sx2, ssize - 1);
    sx1 = Math.min(sx1, sx2);
    if (sx1 - fsx1 > 1e-3) {
      di[k] = dx;
      si[k] = sx1 - 1;
      alpha[k++] = (sx1 - fsx1) / cellWidth;
    }
    for (let sx = sx1; sx < sx2; sx++) {
      di[k] = dx;
      si[k] = sx;
      alpha[k++] = 1.0 / cellWidth;
    }
    if (fsx2 - sx2 > 1e-3) {
      di[k] = dx;
      si[k] = sx2;
      alpha[k++] = Math.min(Math.min(fsx2 - sx2, 1.0), cellWidth) / cellWidth;
    }
  }
  return { di, si, alpha, size: k };
}

/** cv2.INTER_AREA with integer scale factors (cv::resizeAreaFast_). */
function resizeAreaInteger(src, sw, sh, dw, dh, ix, iy) {
  const dst = new Uint8Array(dw * dh);
  if (ix === 2 && iy === 2) {
    for (let dy = 0; dy < dh; dy++) {
      const r0 = dy * 2 * sw;
      const r1 = r0 + sw;
      const o = dy * dw;
      for (let dx = 0; dx < dw; dx++) {
        const x = dx * 2;
        dst[o + dx] = (src[r0 + x] + src[r0 + x + 1] + src[r1 + x] + src[r1 + x + 1] + 2) >> 2;
      }
    }
    return dst;
  }
  const scale = fround(1 / (ix * iy));
  for (let dy = 0; dy < dh; dy++) {
    const o = dy * dw;
    for (let dx = 0; dx < dw; dx++) {
      let sum = 0;
      for (let ky = 0; ky < iy; ky++) {
        const p = (dy * iy + ky) * sw + dx * ix;
        for (let kx = 0; kx < ix; kx++) sum += src[p + kx];
      }
      dst[o + dx] = clampByte(cvRound(fround(sum * scale)));
    }
  }
  return dst;
}

/**
 * cv2.resize(src, (dw, dh), interpolation=cv2.INTER_AREA) for gray uint8, valid when neither
 * axis is enlarged (dw <= sw and dh <= sh).
 *
 * Exact fractional-coverage box filter. Accumulation runs in float32 in the same order as
 * OpenCV (horizontal pass per source row, then weighted row sums), and the final value is
 * rounded to nearest with ties to even.
 *
 * @param {Uint8Array} src  sw * sh gray bytes, row-major
 * @returns {Uint8Array}    dw * dh gray bytes
 */
export function resizeArea(src, sw, sh, dw, dh) {
  if (dw > sw || dh > sh) throw new Error("resizeArea only shrinks");
  // OpenCV derives the scale as 1 / (dst / src), not src / dst. The two can differ in the
  // last bit, which matters for the integer-scale test below.
  const scaleX = 1 / (dw / sw);
  const scaleY = 1 / (dh / sh);
  const ix = cvRound(scaleX);
  const iy = cvRound(scaleY);
  if (Math.abs(scaleX - ix) < Number.EPSILON && Math.abs(scaleY - iy) < Number.EPSILON) {
    return resizeAreaInteger(src, sw, sh, dw, dh, ix, iy);
  }

  const xt = areaTable(sw, dw, scaleX);
  const yt = areaTable(sh, dh, scaleY);
  const xdi = xt.di;
  const xsi = xt.si;
  const xa = xt.alpha;
  const xn = xt.size;
  const dst = new Uint8Array(dw * dh);
  const buf = new Float32Array(dw);
  const sum = new Float32Array(dw);
  let prevDy = yt.di[0];

  const flush = (dy) => {
    const o = dy * dw;
    for (let dx = 0; dx < dw; dx++) dst[o + dx] = clampByte(cvRound(sum[dx]));
  };

  for (let j = 0; j < yt.size; j++) {
    const beta = yt.alpha[j];
    const dy = yt.di[j];
    const row = yt.si[j] * sw;
    buf.fill(0);
    for (let k = 0; k < xn; k++) {
      const d = xdi[k];
      buf[d] = buf[d] + fround(src[row + xsi[k]] * xa[k]);
    }
    if (dy !== prevDy) {
      flush(prevDy);
      for (let dx = 0; dx < dw; dx++) sum[dx] = beta * buf[dx];
      prevDy = dy;
    } else {
      for (let dx = 0; dx < dw; dx++) sum[dx] = sum[dx] + fround(beta * buf[dx]);
    }
  }
  flush(prevDy);
  return dst;
}

/**
 * cv2.resize(src, (dw, dh), interpolation=cv2.INTER_LINEAR) for gray uint8, valid when
 * neither axis is shrunk (dw >= sw and dh >= sh).
 *
 * Bilinear with half-pixel centers and edge clamping, in OpenCV's fixed point: weights are
 * 11-bit integers (2048 = 1.0), the horizontal pass keeps 32-bit intermediates, and the
 * vertical pass is (((b0 * (h0 >> 4)) >> 16) + ((b1 * (h1 >> 4)) >> 16) + 2) >> 2.
 *
 * @param {Uint8Array} src  sw * sh gray bytes, row-major
 * @returns {Uint8Array}    dw * dh gray bytes
 */
export function resizeLinear(src, sw, sh, dw, dh) {
  if (dw < sw || dh < sh) throw new Error("resizeLinear only enlarges");
  const ONE = 2048;
  const scaleX = 1 / (dw / sw);
  const scaleY = 1 / (dh / sh);

  const xofs = new Int32Array(dw);
  const a0 = new Int32Array(dw);
  const a1 = new Int32Array(dw);
  for (let dx = 0; dx < dw; dx++) {
    let fx = fround((dx + 0.5) * scaleX - 0.5);
    let sx = Math.floor(fx);
    fx = fround(fx - sx);
    if (sx < 0) {
      fx = 0;
      sx = 0;
    }
    if (sx >= sw - 1) {
      fx = 0;
      sx = sw - 1;
    }
    xofs[dx] = sx;
    a0[dx] = cvRound(fround(1 - fx) * ONE);
    a1[dx] = cvRound(fx * ONE);
  }

  const dst = new Uint8Array(dw * dh);
  // Horizontal pass results for the two source rows in use, cached by source row index.
  let h0 = new Int32Array(dw);
  let h1 = new Int32Array(dw);
  let h0Row = -1;
  let h1Row = -1;
  const hresize = (row, out) => {
    const p = row * sw;
    for (let dx = 0; dx < dw; dx++) {
      const sx = xofs[dx];
      const w1 = a1[dx];
      out[dx] = w1 === 0 ? src[p + sx] * a0[dx] : src[p + sx] * a0[dx] + src[p + sx + 1] * w1;
    }
  };

  for (let dy = 0; dy < dh; dy++) {
    let fy = fround((dy + 0.5) * scaleY - 0.5);
    const sy = Math.floor(fy);
    fy = fround(fy - sy);
    const b0 = cvRound(fround(1 - fy) * ONE);
    const b1 = cvRound(fy * ONE);
    const r0 = sy < 0 ? 0 : sy >= sh ? sh - 1 : sy;
    const r1 = sy + 1 < 0 ? 0 : sy + 1 >= sh ? sh - 1 : sy + 1;

    if (r0 === h1Row && r0 !== h0Row) {
      // The lower row of the previous output line becomes the upper row of this one.
      const t = h0;
      h0 = h1;
      h1 = t;
      h0Row = h1Row;
      h1Row = -1;
    }
    if (h0Row !== r0) {
      hresize(r0, h0);
      h0Row = r0;
    }
    let lower = h0;
    if (r1 !== r0) {
      if (h1Row !== r1) {
        hresize(r1, h1);
        h1Row = r1;
      }
      lower = h1;
    }

    const o = dy * dw;
    for (let dx = 0; dx < dw; dx++) {
      dst[o + dx] = clampByte((((b0 * (h0[dx] >> 4)) >> 16) + ((b1 * (lower[dx] >> 4)) >> 16) + 2) >> 2);
    }
  }
  return dst;
}

/**
 * Resize a gray image to fit (spec.height, spec.width) keeping aspect ratio, centered on a
 * canvas filled with spec.pad_value. Mirrors ecgai.preprocess.letterbox.
 *
 * @param {Uint8Array} gray  w * h gray bytes, row-major
 * @returns {{data: Uint8Array, width: number, height: number, newWidth: number,
 *            newHeight: number, left: number, top: number, scale: number, method: string}}
 */
export function letterbox(gray, w, h, spec = DEFAULT_SPEC) {
  const { height, width } = spec;
  const padValue = spec.pad_value ?? 255;
  if (gray.length !== w * h) throw new Error(`expected ${w * h} gray bytes, got ${gray.length}`);
  const scale = Math.min(height / h, width / w);
  const newH = Math.min(Math.max(roundHalfUp(h * scale), 1), height);
  const newW = Math.min(Math.max(roundHalfUp(w * scale), 1), width);
  let resized = gray;
  let method = "none";
  if (newH !== h || newW !== w) {
    if (scale < 1.0) {
      resized = resizeArea(gray, w, h, newW, newH);
      method = "area";
    } else {
      resized = resizeLinear(gray, w, h, newW, newH);
      method = "linear";
    }
  }
  const data = new Uint8Array(width * height).fill(padValue);
  const top = Math.floor((height - newH) / 2);
  const left = Math.floor((width - newW) / 2);
  for (let y = 0; y < newH; y++) {
    data.set(resized.subarray(y * newW, (y + 1) * newW), (top + y) * width + left);
  }
  return { data, width, height, newWidth: newW, newHeight: newH, left, top, scale, method };
}

// ---------------------------------------------------------------------------------------
// Step 4: normalize
// ---------------------------------------------------------------------------------------

/**
 * Gray bytes [height * width] to the model input, Float32Array laid out [1, 1, height, width].
 *
 * numpy computes (gray / 255 - mean) / std in float32 with a rounding after every operation.
 * Math.fround after each step reproduces that bit for bit; a 256-entry table is enough because
 * the input has only 256 possible values.
 */
export function toTensor(gray, spec = DEFAULT_SPEC) {
  const mean = fround(spec.mean);
  const std = fround(spec.std);
  const lut = new Float32Array(256);
  for (let v = 0; v < 256; v++) lut[v] = fround(fround(fround(v / 255) - mean) / std);
  const out = new Float32Array(gray.length);
  for (let i = 0; i < gray.length; i++) out[i] = lut[gray[i]];
  return out;
}

/** Sum and mean of a tensor in double precision, for comparison with the server's debug payload. */
export function tensorStats(tensor) {
  let sum = 0;
  for (let i = 0; i < tensor.length; i++) sum += tensor[i];
  return { checksum: sum, mean: sum / tensor.length };
}

/** 32-bit FNV-1a hash of a byte array as 8 hex digits. Used to compare the gray model input exactly. */
export function fnv1a(bytes) {
  let h = 0x811c9dc5;
  for (let i = 0; i < bytes.length; i++) {
    h ^= bytes[i];
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(16).padStart(8, "0");
}

/**
 * The blank rule of the contract (see the top of this file). Mirrors ecgai.preprocess.is_blank.
 * True for a blank page, a failed capture, or a picture with almost no contrast.
 *
 * @param {Uint8Array} gray  the letterboxed model input, box.width * box.height gray bytes
 * @param {{width: number, left: number, top: number, newWidth: number, newHeight: number}} box
 *        where the picture sits inside the canvas (the object letterbox() returns)
 */
export function isBlank(gray, box) {
  const hist = new Uint32Array(256);
  for (let y = box.top; y < box.top + box.newHeight; y++) {
    const row = y * box.width;
    for (let x = box.left; x < box.left + box.newWidth; x++) hist[gray[row + x]]++;
  }
  const tail = Math.floor((box.newWidth * box.newHeight) / BLANK_TAIL_DIVISOR);
  let lo = 0;
  let hi = 255;
  for (let seen = 0; lo < 255; lo++) {
    seen += hist[lo];
    if (seen > tail) break;
  }
  for (let seen = 0; hi > 0; hi--) {
    seen += hist[hi];
    if (seen > tail) break;
  }
  return hi - lo < BLANK_MAX_SPREAD;
}

/**
 * Gray image of any size to the model input.
 *
 * @returns {{tensor: Float32Array, gray: Uint8Array, shape: number[], checksum: number,
 *            mean: number, hash: string, box: object, blank: boolean}}
 */
export function preprocessGray(gray, w, h, spec = DEFAULT_SPEC) {
  const box = letterbox(gray, w, h, spec);
  const tensor = toTensor(box.data, spec);
  const stats = tensorStats(tensor);
  return {
    tensor,
    gray: box.data,
    shape: [1, 1, spec.height, spec.width],
    checksum: stats.checksum,
    mean: stats.mean,
    hash: fnv1a(box.data),
    box,
    blank: isBlank(box.data, box),
  };
}

// ---------------------------------------------------------------------------------------
// EXIF orientation (pure byte parsing and gray-image transforms)
// ---------------------------------------------------------------------------------------

/**
 * Orientation from the image directory at `offset` of a TIFF block, or null.
 * @param {DataView} view  the TIFF block
 * @param {boolean} little  byte order
 * @param {number} offset  where the directory starts
 * @param {boolean} root  true for the first directory (IFD0), false for the Exif sub-directory
 */
const EXIF_MAX_ENTRIES = 1024; // directory entries read per TIFF block; the same number in ecgai/preprocess.py

function ifdOrientation(view, little, offset, root, budget) {
  const size = view.byteLength;
  if (offset + 2 > size) return null;
  // Only entries that are complete are read.
  const count = Math.min(view.getUint16(offset, little), Math.floor((size - offset - 2) / 12));
  for (let i = 0; i < count; i++) {
    // budget.left: entries that may still be read in this block (EXIF_MAX_ENTRIES in total, as in
    // ecgai/preprocess.py). Without it a crafted file whose entries all point back to their own
    // directory costs entries squared.
    if (budget.left <= 0) return null;
    budget.left -= 1;
    const entry = offset + 2 + 12 * i;
    const tag = view.getUint16(entry, little);
    const type = view.getUint16(entry + 2, little);
    const n = view.getUint32(entry + 4, little);
    if (tag === 0x0112 && type === 3 && n === 1) {
      // Orientation: type SHORT, one value, 1 to 8. Anything else is skipped.
      const value = view.getUint16(entry + 8, little);
      if (value >= 1 && value <= 8) return value;
    } else if (tag === 0x8769 && type === 4 && n === 1 && root) {
      // Pointer to the Exif sub-directory: searched at this point, one level only.
      const found = ifdOrientation(view, little, view.getUint32(entry + 8, little), false, budget);
      if (found !== null) return found;
    }
  }
  return null;
}

/**
 * EXIF orientation (1..8) of a TIFF block (the payload of an EXIF segment), or 1 when there is
 * none. Mirrors tiff_orientation in ecgai/preprocess.py, where the rule is written out.
 * @param {Uint8Array} bytes  the TIFF block, starting at its "II" or "MM" header
 */
export function tiffOrientation(bytes) {
  if (bytes.length < 8) return 1;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const header = view.getUint32(0);
  let little;
  if (header === 0x49492a00) little = true; // "II*\0"
  else if (header === 0x4d4d002a) little = false; // "MM\0*"
  else return 1;
  return ifdOrientation(view, little, view.getUint32(4, little), true, { left: EXIF_MAX_ENTRIES }) ?? 1;
}

/**
 * EXIF orientation (1..8) of a JPEG, or 1 when there is none. Mirrors jpeg_exif_orientation in
 * ecgai/preprocess.py: the first APP1 segment in front of the image data whose content starts
 * with "Exif" and a zero byte and is longer than 6 bytes. Orientation stored only in XMP is not
 * read.
 * @param {Uint8Array} bytes  the file
 */
export function jpegExifOrientation(bytes) {
  const n = bytes.length;
  if (n < 4 || bytes[0] !== 0xff || bytes[1] !== 0xd8) return 1;
  let pos = 2;
  while (pos < n) {
    if (bytes[pos] !== 0xff) return 1;
    while (pos < n && bytes[pos] === 0xff) pos++; // a marker may be preceded by any number of 0xFF fill bytes
    if (pos >= n) return 1;
    const marker = bytes[pos++];
    if (marker === 0xda || marker === 0xd9) return 1; // image data starts, or the file ends: no EXIF before the pixels
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd8)) continue; // markers without a length field
    if (pos + 2 > n) return 1;
    const size = (bytes[pos] << 8) | bytes[pos + 1];
    if (size < 2) return 1;
    const start = pos + 2;
    const end = Math.min(n, pos + size);
    const isExif =
      marker === 0xe1 &&
      end - start > 6 &&
      bytes[start] === 0x45 && // E
      bytes[start + 1] === 0x78 && // x
      bytes[start + 2] === 0x69 && // i
      bytes[start + 3] === 0x66 && // f
      bytes[start + 4] === 0;
    if (isExif) return tiffOrientation(bytes.subarray(start + 6, end));
    pos += size;
  }
  return 1;
}

const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

/**
 * EXIF orientation (1..8) of a PNG from its first eXIf chunk in front of the image data, or 1
 * when there is none. Later eXIf chunks are not read. Mirrors png_exif_orientation in
 * ecgai/preprocess.py.
 * @param {Uint8Array} bytes  the file
 */
export function pngExifOrientation(bytes) {
  const n = bytes.length;
  if (n < 16 || PNG_SIGNATURE.some((b, i) => bytes[i] !== b)) return 1;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let pos = 8;
  while (pos + 8 <= n) {
    const size = view.getUint32(pos);
    const type = view.getUint32(pos + 4);
    if (type === 0x49444154 || type === 0x49454e44) return 1; // IDAT or IEND: no eXIf before the pixels
    if (type === 0x65584966) return tiffOrientation(bytes.subarray(pos + 8, Math.min(n, pos + 8 + size))); // eXIf
    pos += 12 + size;
  }
  return 1;
}

/** Same words as BMP16_ERROR in ecgai/preprocess.py. */
export const BMP16_ERROR =
  "This BMP file stores 16 bits per pixel, which is not supported. Save the image as PNG or as a 24-bit BMP and try again.";

/**
 * Bits per pixel from the header of a BMP file, or null when the bytes are not a BMP file.
 * Mirrors bmp_bits_per_pixel in ecgai/preprocess.py.
 * @param {Uint8Array} bytes  the first part of the file (30 bytes are enough)
 */
export function bmpBitsPerPixel(bytes) {
  if (bytes.length < 30 || bytes[0] !== 0x42 || bytes[1] !== 0x4d) return null;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  // The old 12-byte header has 16-bit width and height fields, so the bit count sits earlier.
  return view.getUint16(view.getUint32(14, true) === 12 ? 24 : 28, true);
}

/**
 * Apply an EXIF orientation to a gray image, like PIL.ImageOps.exif_transpose.
 * @returns {{gray: Uint8Array, width: number, height: number}}
 */
export function applyOrientation(gray, w, h, orientation) {
  if (orientation < 2 || orientation > 8) return { gray, width: w, height: h };
  const swap = orientation >= 5;
  const ow = swap ? h : w;
  const oh = swap ? w : h;
  const out = new Uint8Array(ow * oh);
  for (let y = 0; y < oh; y++) {
    for (let x = 0; x < ow; x++) {
      let sx;
      let sy;
      switch (orientation) {
        case 2: sx = w - 1 - x; sy = y; break; // mirror horizontally
        case 3: sx = w - 1 - x; sy = h - 1 - y; break; // rotate 180
        case 4: sx = x; sy = h - 1 - y; break; // mirror vertically
        case 5: sx = y; sy = x; break; // transpose
        case 6: sx = y; sy = h - 1 - x; break; // rotate 90 clockwise
        case 7: sx = w - 1 - y; sy = h - 1 - x; break; // transverse
        default: sx = w - 1 - y; sy = x; break; // 8: rotate 90 counter-clockwise
      }
      out[y * ow + x] = gray[sy * w + sx];
    }
  }
  return { gray: out, width: ow, height: oh };
}

/**
 * Rotate a gray image clockwise by 0, 90, 180 or 270 degrees. Mirrors ecgai.preprocess.rotate_image.
 * @returns {{gray: Uint8Array, width: number, height: number}}
 */
export function rotateGray(gray, w, h, degrees) {
  if (!ROTATIONS.includes(degrees)) throw new Error(`rotation must be one of ${ROTATIONS.join(", ")}, got ${degrees}`);
  // The same three transforms as EXIF orientations 6 (90 clockwise), 3 (180) and 8 (270 clockwise).
  return applyOrientation(gray, w, h, { 0: 1, 90: 6, 180: 3, 270: 8 }[degrees]);
}

/** Image format from magic bytes: "png" | "jpeg" | "gif" | "bmp" | "webp" | null. */
export function sniffFormat(bytes) {
  const b = bytes;
  if (b.length >= 8 && b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47) return "png";
  if (b.length >= 3 && b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) return "jpeg";
  if (b.length >= 6 && b[0] === 0x47 && b[1] === 0x49 && b[2] === 0x46 && b[3] === 0x38) return "gif";
  if (b.length >= 2 && b[0] === 0x42 && b[1] === 0x4d) return "bmp";
  if (b.length >= 12 && b[0] === 0x52 && b[1] === 0x49 && b[2] === 0x46 && b[3] === 0x46 && b[8] === 0x57 && b[9] === 0x45 && b[10] === 0x42 && b[11] === 0x50) return "webp";
  return null;
}

// ---------------------------------------------------------------------------------------
// Browser decode (DOM from here on)
// ---------------------------------------------------------------------------------------

export class ImageInputError extends Error {}

// Options that keep the decoded bytes untouched: EXIF orientation applied (Chromium does that
// for JPEG and PNG only, which is the contract rule), no conversion from an embedded color
// profile (PIL ignores profiles too), and no premultiplication at decode.
const BITMAP_OPTIONS = { imageOrientation: "from-image", premultiplyAlpha: "none", colorSpaceConversion: "none" };

// 2 x 1 JPEG with EXIF orientation 6 (rotate 90 clockwise). A decoder that applies EXIF
// orientation reports it as 1 wide and 2 high.
const ORIENTATION_PROBE =
  "/9j/4AAQSkZJRgABAQAAAQABAAD/4QAiRXhpZgAATU0AKgAAAAgAAQESAAMAAAABAAYAAAAAAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/wAALCAABAAIBAREA/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/9oACAEBAAA/APrn4Bf8kJ+HH/Yt6b/6Sx1//9k=";

function base64ToBlob(b64, type) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Blob([bytes], { type });
}

/** Decode a blob to something drawImage accepts. Prefers createImageBitmap with exact options. */
async function loadSource(blob) {
  const undecodable = () => new ImageInputError("The image could not be decoded. The file may be truncated or corrupt.");
  if (typeof createImageBitmap === "function") {
    try {
      const bitmap = await createImageBitmap(blob, BITMAP_OPTIONS);
      return { source: bitmap, width: bitmap.width, height: bitmap.height, kind: "bitmap", close: () => bitmap.close() };
    } catch {
      // Either the options are unsupported or the decoder rejected the data: try the plain call.
    }
    try {
      const bitmap = await createImageBitmap(blob);
      return { source: bitmap, width: bitmap.width, height: bitmap.height, kind: "bitmap-default", close: () => bitmap.close() };
    } catch {
      // Stop here. An <img> element would still show the decodable part of a truncated file,
      // and the model would then score half an ECG that the Python decoder rejects.
      throw undecodable();
    }
  }
  // Browsers without createImageBitmap.
  const url = URL.createObjectURL(blob);
  try {
    const img = new Image();
    img.decoding = "async";
    img.src = url;
    await img.decode();
    return { source: img, width: img.naturalWidth, height: img.naturalHeight, kind: "img", close: () => {} };
  } catch {
    throw undecodable();
  } finally {
    URL.revokeObjectURL(url);
  }
}

function makeCanvas(w, h) {
  if (typeof OffscreenCanvas === "function") return new OffscreenCanvas(w, h);
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return c;
}

/**
 * Read a decoded image into gray bytes through a 2D canvas, in horizontal strips so that very
 * large images never need a full-size canvas or a full-size RGBA buffer. The canvas is used at
 * native size only (no scaling, no smoothing, "copy" compositing).
 *
 * A 2D canvas stores premultiplied alpha, so getImageData cannot return the original color of
 * a partly transparent pixel exactly. That does not change the result here: compositing on an
 * opaque white background depends only on the premultiplied color, round(c * a / 255), which
 * the canvas keeps. web/tests/e2e.mjs checks this in Chromium for all 65536 (color, alpha) pairs.
 */
function readGray2d(src) {
  const { width: w, height: h } = src;
  const gray = new Uint8Array(w * h);
  const stripH = Math.max(1, Math.min(h, Math.floor(4_000_000 / w)));
  const canvas = makeCanvas(w, stripH);
  const ctx = canvas.getContext("2d", { willReadFrequently: true, colorSpace: "srgb", alpha: true });
  if (!ctx) throw new ImageInputError("This browser cannot read image pixels (2D canvas is unavailable).");
  ctx.imageSmoothingEnabled = false;
  ctx.globalCompositeOperation = "copy";
  let sawAlpha = false;
  for (let y0 = 0; y0 < h; y0 += stripH) {
    const sh = Math.min(stripH, h - y0);
    ctx.clearRect(0, 0, w, stripH);
    ctx.drawImage(src.source, 0, y0, w, sh, 0, 0, w, sh);
    const data = ctx.getImageData(0, 0, w, sh, { colorSpace: "srgb" }).data;
    if (rgbaToGray(data, gray, y0 * w)) sawAlpha = true;
  }
  return { gray, sawAlpha };
}

const capabilityCache = new Map();

/** Does this decode path apply EXIF orientation by itself? Checked once per path with a probe JPEG. */
async function appliesExifOrientation(kind) {
  if (!capabilityCache.has(`exif:${kind}`)) {
    let applied = true;
    try {
      const probe = await loadSource(base64ToBlob(ORIENTATION_PROBE, "image/jpeg"));
      if (probe.kind === kind) applied = probe.width === 1 && probe.height === 2;
      probe.close();
    } catch {
      applied = true; // cannot tell; assume the browser handles it, as all current ones do
    }
    capabilityCache.set(`exif:${kind}`, applied);
  }
  return capabilityCache.get(`exif:${kind}`);
}

/**
 * Decode an image file to gray bytes at native size, oriented and composited on white.
 *
 * @param {Blob} blob
 * @returns {Promise<{gray: Uint8Array, width: number, height: number, format: string,
 *                    info: {decoder: string, hadAlpha: boolean, orientation: number}}>}
 *   gray is width * height bytes, row-major. info.decoder names the decode path that was used
 *   ("bitmap" is the exact one), info.orientation is the EXIF orientation applied by this
 *   code (1 when the browser applied it, which all current browsers do).
 */
export async function decodeImage(blob) {
  const head = new Uint8Array(await blob.slice(0, 65536).arrayBuffer());
  const format = sniffFormat(head);
  if (!format) {
    throw new ImageInputError(
      "Unsupported file type. Use a PNG, JPEG, WebP, GIF, or BMP image. For a PDF or a HEIC photo, take a screenshot of the ECG instead.",
    );
  }
  if (format === "bmp" && bmpBitsPerPixel(head) === 16) throw new ImageInputError(BMP16_ERROR);
  const src = await loadSource(blob);
  try {
    if (!(src.width > 0 && src.height > 0)) throw new ImageInputError("The image is empty.");
    if (src.width * src.height > MAX_PIXELS) {
      throw new ImageInputError(
        `The image is too large (${src.width} x ${src.height} pixels). The limit is ${MAX_PIXELS / 1e6} megapixels.`,
      );
    }
    const read = readGray2d(src);
    let gray = read.gray;
    let width = src.width;
    let height = src.height;
    let orientation = 1;
    if ((format === "jpeg" || format === "png") && !(await appliesExifOrientation(src.kind))) {
      // The whole file, like the Python side: the EXIF segment can sit behind large other segments.
      const bytes = new Uint8Array(await blob.arrayBuffer());
      orientation = format === "jpeg" ? jpegExifOrientation(bytes) : pngExifOrientation(bytes);
      ({ gray, width, height } = applyOrientation(gray, width, height, orientation));
    }
    return { gray, width, height, format, info: { decoder: src.kind, hadAlpha: read.sawAlpha, orientation } };
  } finally {
    src.close();
  }
}

/**
 * Full pipeline for the app: image file to model input.
 *
 * @param {Blob} blob
 * @param {object} spec    meta.preprocess (height, width, mean, std, pad_value)
 * @param {number} rotate  0, 90, 180 or 270: degrees to turn the decoded image clockwise
 * @returns {Promise<object>} preprocessGray(...) plus {srcWidth, srcHeight, format, info, rotate}.
 *   srcWidth and srcHeight describe the decoded file, before the rotation.
 */
export async function preprocessBlob(blob, spec = DEFAULT_SPEC, rotate = 0) {
  const decoded = await decodeImage(blob);
  const turned = rotateGray(decoded.gray, decoded.width, decoded.height, rotate);
  const result = preprocessGray(turned.gray, turned.width, turned.height, spec);
  return { ...result, srcWidth: decoded.width, srcHeight: decoded.height, format: decoded.format, info: decoded.info, rotate };
}
