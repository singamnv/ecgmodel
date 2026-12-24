/**
 * Parity test for the pure parts of web/preprocess.js and web/meta.js against the Python
 * contract code (ecgai/preprocess.py, ecgai/meta.py). No browser needed.
 *
 *   node web/tests/preprocess_parity.mjs [--seed N] [--count N]
 *
 * Python (web/tests/reference.py) produces inputs and reference outputs; this script runs the
 * JavaScript on the same inputs and requires identical bytes. Exits non-zero on any mismatch.
 *
 * Covered: letterbox, normalization, alpha compositing, EXIF orientation (JPEG and PNG header
 * parsers on usual and on off-spec files, the eight transforms, and the kinds of orientation
 * the contract ignores), the BMP header reader, user rotation, the blank rule, the band rule
 * (also with malformed thresholds), sigmoid, metadata validation, and the result object.
 * The unit tests of web/format.js (tests/unit.mjs) run at the end.
 *
 * The metadata used here is the placeholder of scripts/make_dummy_model.py, written into a
 * temporary directory for this run. web/model/ is never read, so the result does not depend
 * on the model that is shipped there.
 */
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { APPLIES_NOTE, RHYTHM_GATE_TASKS, SINUS_ONLY_TASKS, predictResponse, riskBand, sigmoid, validateMeta } from "../meta.js";
import {
  applyOrientation,
  bmpBitsPerPixel,
  isBlank,
  jpegExifOrientation,
  letterbox,
  pngExifOrientation,
  preprocessGray,
  rgbaToGray,
  rotateGray,
  specFromDict,
  tiffOrientation,
  toTensor,
} from "../preprocess.js";
import { runUnitTests } from "./unit.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, "..", "..");
const python = process.env.ECGAI_PYTHON || join(root, ".venv", "bin", "python");

// The reference values come from Python. Without an interpreter nothing below can run, so say
// that first, and say how to name another one.
{
  const probe = spawnSync(python, ["-c", "pass"], { encoding: "utf8" });
  if (probe.error) {
    console.error(
      `Cannot start the Python interpreter "${python}" (${probe.error.code ?? probe.error.message}).\n` +
        "This test runs Python for the reference values. Create the environment of README.md (Quick start),\n" +
        "or set the environment variable ECGAI_PYTHON to the python of an environment that has the packages of the project, for example:\n" +
        "  ECGAI_PYTHON=/path/to/python node web/tests/preprocess_parity.mjs",
    );
    process.exit(1);
  }
}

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
  // The placeholder model, written for this run. Python and JavaScript both read this copy.
  const modelDir = join(dir, "model");
  const dummy = spawnSync(python, [join(root, "scripts", "make_dummy_model.py"), "--out", modelDir], { cwd: root, encoding: "utf8" });
  if (dummy.status !== 0) throw new Error(`make_dummy_model.py failed:\n${dummy.stderr}`);
  const gen = spawnSync(
    python,
    [join(here, "reference.py"), "cases", "--out", dir, "--model-dir", modelDir, "--seed", arg("seed", "0"), "--count", arg("count", "120")],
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
    const parsedPng = pngExifOrientation(bytes(join(dir, `orient${o.orientation}.png`)));
    if (parsedPng !== o.orientation) fail(`pngExifOrientation: got ${parsedPng}, expected ${o.orientation}`);
    const got = applyOrientation(base, o.w, o.h, o.orientation);
    const ref = bytes(join(dir, `orient${o.orientation}.out`));
    if (got.width !== o.out_w || got.height !== o.out_h || diff(got.gray, ref).count) {
      fail(`applyOrientation ${o.orientation}: differs from PIL exif_transpose`);
    }
  }
  // Orientation the contract ignores (Python leaves these files as stored, see reference.py).
  if (pngExifOrientation(bytes(join(dir, "orient_late.png"))) !== 1) fail("pngExifOrientation: an eXIf chunk after the image data must be ignored");
  if (jpegExifOrientation(bytes(join(dir, "orient_xmp.jpg"))) !== 1) fail("jpegExifOrientation: orientation stored only in XMP must be ignored");
  if (pngExifOrientation(bytes(join(dir, "orient6.jpg"))) !== 1 || jpegExifOrientation(bytes(join(dir, "orient6.png"))) !== 1) {
    fail("the JPEG and PNG orientation parsers must each ignore the other format");
  }
  console.log("orientation: 8 EXIF orientations parsed (JPEG and PNG) and transformed like PIL; late eXIf and XMP-only ignored");

  // 4a. EXIF header readers on hand-made files (exif_variants.py): the valid form, off-spec
  // forms (type LONG, two values, several EXIF blocks, the Exif sub-directory, cut-off blocks).
  // The numbers are the ones Python gives, and Chromium was measured to apply the same.
  let exifWrong = 0;
  for (const c of cases.exif_headers) {
    const data = bytes(join(dir, "exif", c.name));
    const got = c.format === "jpeg" ? jpegExifOrientation(data) : pngExifOrientation(data);
    if (got !== c.orientation) {
      exifWrong++;
      fail(`${c.format === "jpeg" ? "jpegExifOrientation" : "pngExifOrientation"}(${c.name}): got ${got}, Python says ${c.orientation}`);
    }
  }
  if (cases.exif_headers.length < 100) fail(`expected at least 100 hand-made EXIF files, got ${cases.exif_headers.length}`);
  for (const name of ["j_long6_le.jpg", "j_count2_le.jpg", "p_two_3_6.png", "j_subifd_only.jpg"]) {
    if (!cases.exif_headers.some((c) => c.name === name)) fail(`the hand-made EXIF file ${name} is missing from the cases`);
  }
  // Bytes that are no TIFF block at all.
  for (const junk of [new Uint8Array(0), new Uint8Array(7), new Uint8Array(64), Uint8Array.from([0x49, 0x49, 0x2a, 0x00, 0xff, 0xff, 0xff, 0xff])]) {
    if (tiffOrientation(junk) !== 1) fail(`tiffOrientation: ${junk.length} junk bytes did not give 1`);
  }
  // The entry limit (1024 per block, as in ecgai/preprocess.py, tests/test_core.py holds the same cases):
  // an orientation in entry 1024 is read, one in entry 1025 is not, and a crafted block whose
  // entries all point back to their own directory is answered at once.
  {
    const block = (entries) => {
      const out = new Uint8Array(8 + 2 + 12 * entries.length);
      const view = new DataView(out.buffer);
      out.set([0x49, 0x49, 0x2a, 0x00]);
      view.setUint32(4, 8, true);
      view.setUint16(8, entries.length, true);
      entries.forEach(([tag, type, count, value], i) => {
        const at = 10 + 12 * i;
        view.setUint16(at, tag, true);
        view.setUint16(at + 2, type, true);
        view.setUint32(at + 4, count, true);
        view.setUint32(at + 8, value, true);
      });
      return out;
    };
    const other = [0x010f, 2, 1, 0];
    const six = [0x0112, 3, 1, 6];
    if (tiffOrientation(block([...Array(1023).fill(other), six])) !== 6) fail("tiffOrientation: entry 1024 must still be read");
    if (tiffOrientation(block([...Array(1024).fill(other), six])) !== 1) fail("tiffOrientation: entry 1025 must not be read");
    const started = performance.now();
    if (tiffOrientation(block(Array(5400).fill([0x8769, 4, 1, 8]))) !== 1) fail("tiffOrientation: crafted block must give 1");
    if (performance.now() - started > 200) fail("tiffOrientation: a crafted block of 5400 self-pointing entries took more than 0.2 s");
  }
  console.log(`EXIF header readers: ${cases.exif_headers.length} hand-made JPEG and PNG files, ${cases.exif_headers.length - exifWrong} read like Python`);

  // 4a2. BMP header: bits per pixel (16-bit BMP files are refused on both sides).
  {
    const header = (bits, dibSize = 40) => {
      const b = new Uint8Array(54);
      const view = new DataView(b.buffer);
      b[0] = 0x42;
      b[1] = 0x4d;
      view.setUint32(14, dibSize, true);
      view.setUint16(dibSize === 12 ? 24 : 28, bits, true);
      return b;
    };
    for (const bits of [1, 4, 8, 16, 24, 32]) {
      if (bmpBitsPerPixel(header(bits)) !== bits) fail(`bmpBitsPerPixel: ${bits}-bit header read as ${bmpBitsPerPixel(header(bits))}`);
      if (bmpBitsPerPixel(header(bits, 12)) !== bits) fail(`bmpBitsPerPixel: ${bits}-bit header (old 12-byte form) read as ${bmpBitsPerPixel(header(bits, 12))}`);
      if (bmpBitsPerPixel(header(bits, 124)) !== bits) fail(`bmpBitsPerPixel: ${bits}-bit header (124-byte form) read as ${bmpBitsPerPixel(header(bits, 124))}`);
    }
    if (bmpBitsPerPixel(new Uint8Array(54)) !== null || bmpBitsPerPixel(header(16).subarray(0, 29)) !== null) fail("bmpBitsPerPixel: bytes that are not a BMP header must give null");
    console.log("BMP header: bits per pixel read for 3 header forms");
  }

  // 4b. User rotation, clockwise, against np.rot90.
  for (const r of cases.rotations) {
    const got = rotateGray(base, r.w, r.h, r.degrees);
    const ref = bytes(join(dir, `rotate${r.degrees}.out`));
    if (got.width !== r.out_w || got.height !== r.out_h || diff(got.gray, ref).count) fail(`rotateGray ${r.degrees}: differs from ecgai.preprocess.rotate_image`);
  }
  for (const bad of [45, -90, 360, "90", null, undefined, 1.5]) {
    let threw = false;
    try {
      rotateGray(base, 7, 5, bad);
    } catch {
      threw = true;
    }
    if (!threw) fail(`rotateGray accepted the rotation ${String(bad)}`);
  }
  console.log(`rotation: ${cases.rotations.length} rotations identical to Python, other values refused`);

  // 4c. Blank rule on letterboxed pictures.
  let blankCount = 0;
  for (const c of cases.blank) {
    const src = bytes(join(dir, `blank${c.id}.in`));
    const spec = { height: c.height, width: c.width, pad_value: 255 };
    const box = letterbox(src, c.w, c.h, spec);
    const got = isBlank(box.data, box);
    if (got) blankCount++;
    if (got !== c.blank) fail(`isBlank ${c.w}x${c.h} (case ${c.id}): got ${got}, Python says ${c.blank}`);
    const viaPipeline = preprocessGray(src, c.w, c.h, { height: c.height, width: c.width, pad_value: 255, mean: 0.449, std: 0.226 }).blank;
    if (viaPipeline !== c.blank) fail(`preprocessGray(...).blank ${c.w}x${c.h} (case ${c.id}): got ${viaPipeline}, Python says ${c.blank}`);
  }
  console.log(`blank rule: ${cases.blank.length} pictures (${blankCount} blank) classified like Python`);

  // 4d. Band rule, including inverted thresholds and probabilities that are not finite.
  const special = { nan: NaN, inf: Infinity, "-inf": -Infinity };
  for (const c of cases.bands) {
    const p = typeof c.p === "string" ? special[c.p] : c.p;
    const got = riskBand(p, c.thresholds);
    if (got !== c.band) fail(`riskBand(${c.p}, ${JSON.stringify(c.thresholds && [c.thresholds.sens90.threshold, c.thresholds.spec90.threshold])}): got ${got}, Python says ${c.band}`);
  }
  // Thresholds that are not well formed (a cut that is NaN, a string, missing, ...): always null.
  const decodeSpecial = (v) => {
    if (Array.isArray(v)) return v.map(decodeSpecial);
    if (v !== null && typeof v === "object") return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, decodeSpecial(x)]));
    return v === "__nan__" ? NaN : v === "__inf__" ? Infinity : v === "__-inf__" ? -Infinity : v;
  };
  for (const c of cases.bands_malformed) {
    const p = typeof c.p === "string" ? special[c.p] : c.p;
    let got;
    try {
      got = riskBand(p, decodeSpecial(c.thresholds));
    } catch (err) {
      got = `an exception (${err.message})`;
    }
    if (got !== c.band) fail(`riskBand(${c.p}, ${JSON.stringify(c.thresholds)}): got ${got}, Python says ${c.band}`);
  }
  if (cases.bands_malformed.length < 50) fail("too few malformed threshold cases");
  console.log(`band rule: ${cases.bands.length} cases identical to ecgai.meta.risk_band, ${cases.bands_malformed.length} cases with malformed thresholds give no band on both sides`);

  // 4e. Sigmoid. Both sides use the same two branches; exp() itself is a different library
  // function on each side and may differ by a few units in the last place, so the comparison
  // allows that much (4 * 2^-52 absolute; results are at most 1) and prints what it found.
  let maxSigmoidDiff = 0;
  let sigmoidDiffering = 0;
  let worstZ = 0;
  for (const c of cases.sigmoid) {
    const got = sigmoid(c.z);
    const d = Math.abs(got - c.p);
    if (d > 0) sigmoidDiffering++;
    if (d > maxSigmoidDiff) {
      maxSigmoidDiff = d;
      worstZ = c.z;
    }
    if (!(got >= 0 && got <= 1)) fail(`sigmoid(${c.z}) = ${got} is outside 0..1`);
  }
  if (maxSigmoidDiff > 4 * Number.EPSILON) fail(`sigmoid differs from ecgai.meta.sigmoid by ${maxSigmoidDiff} at z = ${worstZ}`);
  if (cases.sigmoid.length < 3000) fail(`expected a few thousand sigmoid values, got ${cases.sigmoid.length}`);
  if (sigmoid(0) !== 0.5 || sigmoid(-800) !== 0 || sigmoid(800) !== 1 || !Number.isNaN(sigmoid(NaN))) fail("sigmoid: wrong value at 0, -800, 800 or NaN");
  console.log(
    `sigmoid: ${cases.sigmoid.length} values, ${sigmoidDiffering} differ from Python, largest difference ${maxSigmoidDiff.toExponential(2)}` +
      (maxSigmoidDiff > 0 ? ` (${(maxSigmoidDiff / Number.EPSILON).toFixed(1)} x 2^-52, at z = ${worstZ})` : "") +
      `, allowed ${(4 * Number.EPSILON).toExponential(2)}`,
  );

  // 5. predict_response against ecgai.meta for the placeholder metadata.
  if (!cases.responses.length) fail("reference.py wrote no predict_response cases");
  {
    const meta = JSON.parse(readFileSync(join(modelDir, "model_meta.json"), "utf8"));
    let maxProbDiff = 0;
    // The cases of the rule about sinus rhythm ECGs bring their own (changed) metadata.
    const ruleCases = cases.sinus_rule?.cases ?? [];
    for (const r of [...cases.responses, ...ruleCases]) {
      const got = predictResponse(r.meta ?? meta, r.logits, r.blank);
      if (JSON.stringify(Object.keys(got)) !== JSON.stringify(Object.keys(r.response))) fail("predictResponse: keys or key order differ");
      const { ecg_page_probability: gotP, ...gotInput } = got.input;
      const { ecg_page_probability: refP, ...refInput } = r.response.input;
      if (JSON.stringify(gotInput) !== JSON.stringify(refInput)) fail(`predictResponse: input ${JSON.stringify(gotInput)} differs from ${JSON.stringify(refInput)}`);
      if ((gotP === null) !== (refP === null) || Math.abs((gotP ?? 0) - (refP ?? 0)) > 1e-12) fail("predictResponse: input.ecg_page_probability differs");
      got.input.ecg_page_probability = r.response.input.ecg_page_probability; // compared above with a tolerance
      const strip = (resp) => JSON.stringify({ ...resp, predictions: resp.predictions.map((p) => ({ ...p, probability: null })) });
      if (strip(got) !== strip(r.response)) fail("predictResponse: structure differs from ModelMeta.predict_response");
      got.predictions.forEach((p, i) => {
        maxProbDiff = Math.max(maxProbDiff, Math.abs(p.probability - r.response.predictions[i].probability));
      });
    }
    if (maxProbDiff > 1e-12) fail(`predictResponse: probability differs by ${maxProbDiff}`);
    const states = new Set(cases.responses.map((r) => `${r.response.input.blank}/${r.response.input.ecg_page}/${r.response.input.usable}`));
    if (meta.input_check && states.size < 4) fail(`predictResponse: expected all four input states, saw ${[...states].join(", ")}`);
    console.log(`predictResponse: ${cases.responses.length} logit vectors, identical JSON, max probability difference ${maxProbDiff.toExponential(1)}, input states ${[...states].join(" ")}`);

    // 5b. Estimates that apply only to sinus rhythm ECGs: the constants of ecgai/meta.py and
    // web/meta.js are the same, and "applies" is the same for metadata in which the rule fires
    // and does not fire (the responses were compared as whole JSON texts in the loop above).
    {
      const rule = cases.sinus_rule ?? { tasks: [], gates: [], note: "", cases: [] };
      const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
      if (!same(rule.tasks, SINUS_ONLY_TASKS)) fail(`SINUS_ONLY_TASKS: Python has ${JSON.stringify(rule.tasks)}, web/meta.js has ${JSON.stringify(SINUS_ONLY_TASKS)}`);
      if (!same(rule.gates, RHYTHM_GATE_TASKS)) fail(`RHYTHM_GATE_TASKS: Python has ${JSON.stringify(rule.gates)}, web/meta.js has ${JSON.stringify(RHYTHM_GATE_TASKS)}`);
      if (rule.note !== APPLIES_NOTE) fail(`APPLIES_NOTE: Python has ${JSON.stringify(rule.note)}, web/meta.js has ${JSON.stringify(APPLIES_NOTE)}`);
      const fired = new Set();
      const quiet = new Set();
      for (const c of ruleCases) {
        const rows = predictResponse(c.meta, c.logits, c.blank).predictions;
        const out = rows.filter((p) => p.applies === false).map((p) => p.key);
        const want = c.fires ? SINUS_ONLY_TASKS : [];
        if (!same(out, want)) fail(`sinus rule, case ${c.name}: rows that do not apply are ${JSON.stringify(out)}, expected ${JSON.stringify(want)}`);
        if (!rows.every((p) => (p.applies === false ? p.applies_note === APPLIES_NOTE : p.applies === true && !Object.hasOwn(p, "applies_note")))) {
          fail(`sinus rule, case ${c.name}: "applies" and "applies_note" do not fit together`);
        }
        (c.fires ? fired : quiet).add(c.name);
      }
      if (fired.size < 2 || quiet.size < 3) fail(`sinus rule: expected cases with and without the rule, got ${[...fired].join(", ")} and ${[...quiet].join(", ")}`);
      console.log(
        `sinus rule: constants as in ecgai/meta.py (tasks ${SINUS_ONLY_TASKS.join(", ")}; gates ${RHYTHM_GATE_TASKS.join(", ")}), ` +
          `${ruleCases.length} responses identical; the rule fires in the cases ${[...fired].join(", ")} and not in ${[...quiet].join(", ")}`,
      );
    }

    // 6. validateMeta accepts and rejects the same files as ModelMeta.from_dict. The one check
    // that only Python has (task key not in the registry) is marked python_only: accepted here.
    let accepted = 0;
    let pythonOnly = 0;
    for (const c of cases.validation) {
      const changed = structuredClone(meta);
      if (c.path.length) {
        let node = changed;
        for (const key of c.path.slice(0, -1)) node = node[key];
        const last = c.path[c.path.length - 1];
        if (c.value === "__delete__") delete node[last];
        else node[last] = c.value === "__nan__" ? NaN : c.value === "__inf__" ? Infinity : c.value === "__-inf__" ? -Infinity : c.value;
      }
      let ok = true;
      let message = "";
      try {
        validateMeta(changed);
      } catch (err) {
        ok = false;
        message = err instanceof TypeError ? `TypeError: ${err.message}` : "";
      }
      if (ok) accepted++;
      const expected = c.python_only ? true : c.ok;
      if (c.python_only) pythonOnly++;
      if (ok !== expected) fail(`validateMeta: ${JSON.stringify(c.path)} = ${JSON.stringify(c.value)} is ${ok ? "accepted" : "rejected"} here but ${c.ok ? "accepted" : "rejected"} by Python`);
      // A rejection must be a worded message, not an accident such as reading a property of null.
      if (message) fail(`validateMeta: ${JSON.stringify(c.path)} = ${JSON.stringify(c.value)} was rejected with a ${message}`);
      // What validateMeta accepts, specFromDict must be able to use.
      if (ok) {
        try {
          specFromDict(changed.preprocess);
        } catch (err) {
          fail(`specFromDict refused a preprocess block that validateMeta accepted (${JSON.stringify(c.path)} = ${JSON.stringify(c.value)}): ${err.message}`);
        }
      }
    }
    if (!cases.validation.length || !cases.validation[0].ok || cases.validation[0].path.length) fail("validateMeta: the unchanged metadata must be accepted");
    if (pythonOnly !== 1) fail(`expected exactly one check that only Python has, the cases list ${pythonOnly}`);
    for (const bad of [null, undefined, 5, "meta", [], [meta]]) {
      let threw = false;
      try {
        validateMeta(bad);
      } catch {
        threw = true;
      }
      if (!threw) fail(`validateMeta accepted ${JSON.stringify(bad)}`);
    }
    for (const bad of [null, undefined, {}, { ...meta.preprocess, mean: null }, { ...meta.preprocess, mean: "0.449" }, { ...meta.preprocess, std: 0 }, { ...meta.preprocess, height: 0 }, { ...meta.preprocess, width: "448" }]) {
      let threw = false;
      try {
        specFromDict(bad);
      } catch {
        threw = true;
      }
      if (!threw) fail(`specFromDict accepted ${JSON.stringify(bad)}`);
    }
    console.log(
      `validateMeta: ${cases.validation.length} changed files, ${accepted - pythonOnly} accepted and ${cases.validation.length - accepted} rejected, as in Python; ` +
        `${pythonOnly} accepted here and rejected by Python (task key not in the registry, a check only Python has)`,
    );
  }

  // 7. Formatting and band texts (tests/unit.mjs).
  const unitChecks = runUnitTests(fail);
  console.log(`format.js: ${unitChecks} unit checks`);
} finally {
  rmSync(dir, { recursive: true, force: true });
}

if (failures) {
  console.error(`${failures} failure(s)`);
  process.exit(1);
}
console.log("OK");
