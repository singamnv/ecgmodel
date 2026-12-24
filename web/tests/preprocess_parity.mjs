/**
 * Parity test for the pure parts of web/preprocess.js and web/meta.js against the Python
 * contract code (ecgai/preprocess.py, ecgai/meta.py). No browser needed.
 *
 *   node web/tests/preprocess_parity.mjs [--seed N] [--count N]
 *
 * Python (web/tests/reference.py) produces inputs and reference outputs; this script runs the
 * JavaScript on the same inputs and requires identical bytes. Exits non-zero on any mismatch.
 */
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { predictResponse } from "../meta.js";
import { applyOrientation, jpegExifOrientation, letterbox, rgbaToGray, toTensor } from "../preprocess.js";

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, "..", "..");
const python = process.env.ECGAI_PYTHON || join(root, ".venv", "bin", "python");

function arg(name, fallback) {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : fallback;
}

function bytes(path) {
  const b = readFileSync(path);
  return new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
}

/** Number of differing bytes and the largest absolute difference. */
function diff(a, b) {
  if (a.length !== b.length) return { count: Infinity, max: Infinity };
  let count = 0;
  let max = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d) {
      count++;
      if (d > max) max = d;
    }
  }
  return { count, max };
}

const dir = mkdtempSync(join(tmpdir(), "ecgai-parity-"));
let failures = 0;
const fail = (msg) => {
  failures++;
  console.error(`FAIL ${msg}`);
};

try {
  const gen = spawnSync(
    python,
    [join(here, "reference.py"), "cases", "--out", dir, "--seed", arg("seed", "0"), "--count", arg("count", "120")],
    { cwd: root, encoding: "utf8" },
  );
  if (gen.status !== 0) throw new Error(`reference.py failed:\n${gen.stderr}`);
  const cases = JSON.parse(readFileSync(join(dir, "cases.json"), "utf8"));

  // 1. Letterbox (area and bilinear resize, padding) against cv2.
  const methods = { none: 0, area: 0, linear: 0 };
  let worst = 0;
  const t0 = performance.now();
  for (const c of cases.letterbox) {
    const src = bytes(join(dir, `lb${c.id}.in`));
    const ref = bytes(join(dir, `lb${c.id}.out`));
    const got = letterbox(src, c.w, c.h, { height: c.height, width: c.width, pad_value: c.pad_value });
    methods[got.method]++;
    const d = diff(got.data, ref);
    if (d.count) {
      worst = Math.max(worst, d.max);
      fail(`letterbox ${c.w}x${c.h} -> ${c.width}x${c.height} (${got.method}, content ${c.kind}): ${d.count} pixels differ, max ${d.max}`);
    }
  }
  const lbMs = performance.now() - t0;
  console.log(
    `letterbox: ${cases.letterbox.length} cases (area ${methods.area}, linear ${methods.linear}, no resize ${methods.none}), ` +
      `max abs difference ${worst}, ${lbMs.toFixed(0)} ms in JS`,
  );

  // 2. Normalization, bit for bit.
  for (const t of cases.tensors) {
    const ref = new Uint8Array(bytes(join(dir, `tensor${t.id}.f32`)));
    const gray = Uint8Array.from({ length: 256 }, (_, i) => i);
    const got = new Uint8Array(toTensor(gray, { mean: t.mean, std: t.std }).buffer);
    const d = diff(got, ref);
    if (d.count) fail(`toTensor mean=${t.mean} std=${t.std}: ${d.count} bytes differ`);
  }
  console.log(`toTensor: ${cases.tensors.length} specs x 256 gray values, float32 bits identical`);

  // 3. Alpha compositing on white and luminance, every (color, alpha) pair.
  for (const name of ["alpha", "opaque"]) {
    const rgba = bytes(join(dir, `${name}.rgba`));
    const ref = bytes(join(dir, `${name}.gray`));
    const got = new Uint8Array(rgba.length / 4);
    const sawAlpha = rgbaToGray(rgba, got);
    const d = diff(got, ref);
    if (d.count) fail(`rgbaToGray ${name}: ${d.count} pixels differ, max ${d.max}`);
    if (sawAlpha !== (name === "alpha")) fail(`rgbaToGray ${name}: alpha flag is ${sawAlpha}`);
  }
  console.log("rgbaToGray: 65536 (color, alpha) pairs and 4096 opaque pixels identical to PIL");

  // 4. EXIF orientation: header parsing and the eight transforms.
  const base = bytes(join(dir, "orient.in"));
  for (const o of cases.orient) {
    const parsed = jpegExifOrientation(bytes(join(dir, `orient${o.orientation}.jpg`)));
    if (parsed !== o.orientation) fail(`jpegExifOrientation: got ${parsed}, expected ${o.orientation}`);
    const got = applyOrientation(base, o.w, o.h, o.orientation);
    const ref = bytes(join(dir, `orient${o.orientation}.out`));
    if (got.width !== o.out_w || got.height !== o.out_h || diff(got.gray, ref).count) {
      fail(`applyOrientation ${o.orientation}: differs from PIL exif_transpose`);
    }
  }
  console.log("orientation: 8 EXIF orientations parsed and transformed like PIL");

  // 5. predict_response against ecgai.meta for the shipped metadata.
  const metaPath = join(root, "web", "model", "model_meta.json");
  if (existsSync(metaPath) && cases.responses.length) {
    const meta = JSON.parse(readFileSync(metaPath, "utf8"));
    let maxProbDiff = 0;
    for (const r of cases.responses) {
      const got = predictResponse(meta, r.logits);
      const strip = (resp) => JSON.stringify({ ...resp, predictions: resp.predictions.map((p) => ({ ...p, probability: null })) });
      if (strip(got) !== strip(r.response)) fail("predictResponse: structure differs from ModelMeta.predict_response");
      got.predictions.forEach((p, i) => {
        maxProbDiff = Math.max(maxProbDiff, Math.abs(p.probability - r.response.predictions[i].probability));
      });
    }
    if (maxProbDiff > 1e-12) fail(`predictResponse: probability differs by ${maxProbDiff}`);
    console.log(`predictResponse: ${cases.responses.length} logit vectors, identical JSON, max probability difference ${maxProbDiff.toExponential(1)}`);
  } else {
    console.log("predictResponse: skipped (web/model/model_meta.json not found; run scripts/make_dummy_model.py)");
  }
} finally {
  rmSync(dir, { recursive: true, force: true });
}

if (failures) {
  console.error(`${failures} failure(s)`);
  process.exit(1);
}
console.log("OK");
