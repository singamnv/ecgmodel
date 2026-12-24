/**
 * Model metadata helpers for the browser. Mirrors ecgai/meta.py (ModelMeta.validate, sigmoid,
 * ModelMeta.probabilities, ModelMeta.input_status, ModelMeta.predict_response, risk_band,
 * sinus_only_rule_fires): same checks, same numbers, same output object, same key order. Pure
 * functions, no DOM access.
 * The contract itself (thresholds object, band rule, input check, result object) is written
 * out in the docstring of ecgai/meta.py; web/tests/preprocess_parity.mjs compares the two.
 *
 * Probability for a task:  p = sigmoid(a * logit + b)  with (a, b) from Platt scaling on the
 * validation split. Untrained tasks never produce a prediction.
 *
 * One check exists only in Python: whether a task key is in the task registry (ecgai.tasks).
 * This file has no copy of the registry.
 */

export const SCHEMA_VERSION = 2;

/** Key of the hidden input check head (ecgai.tasks.INPUT_CHECK_TASK). */
export const INPUT_CHECK_TASK = "aux_ecg_page";

export const BANDS = ["low", "intermediate", "high"];

// Estimates that are defined only for ECGs in sinus rhythm without pacing, and the heads that
// tell that the ECG is not one. The same three values as in ecgai/meta.py (SINUS_ONLY_TASKS,
// RHYTHM_GATE_TASKS, APPLIES_NOTE); tests/test_serve.py and web/tests/preprocess_parity.mjs
// compare the two files.
export const SINUS_ONLY_TASKS = ["af_risk_1y", "af_risk_5y"];
export const RHYTHM_GATE_TASKS = ["afib_flutter", "paced"];
export const APPLIES_NOTE = "This estimate is defined only for sinus rhythm ECGs. The model flags this ECG for atrial fibrillation, flutter, or paced rhythm.";

/** A real, finite number. JSON metadata carries numbers, so strings and null do not count. */
export function isNumber(v) {
  return typeof v === "number" && Number.isFinite(v);
}

/** A whole number of zero or more. */
function isCount(v) {
  return isNumber(v) && v >= 0 && Number.isInteger(v);
}

const isObject = (v) => v !== null && typeof v === "object" && !Array.isArray(v);

// Keys of model_meta.json, the fields of ModelMeta and TaskMeta in ecgai/meta.py. The second
// list of each pair names the keys a file must have.
const META_KEYS = ["model_name", "created_utc", "backbone", "preprocess", "tasks", "datasets", "notes", "disclaimer", "schema_version", "input_name", "output_name", "input_check"];
const META_REQUIRED = ["model_name", "created_utc", "backbone", "preprocess", "tasks", "schema_version"];
const TASK_KEYS = ["key", "name", "group", "kind", "description", "trained", "calibration", "metrics", "thresholds", "train_sources"];
const TASK_REQUIRED = ["key", "name", "group", "kind", "description"];

/** Throw for a key that is not known or a required key that is missing. Mirrors _check_keys. */
function checkKeys(obj, required, known, where) {
  for (const key of Object.keys(obj)) {
    if (!known.includes(key)) throw new Error(`${where}: unknown key "${key}"`);
  }
  for (const key of required) {
    if (!Object.hasOwn(obj, key)) throw new Error(`${where}: missing key "${key}"`);
  }
}

/** Throw when a number anywhere inside `value` is not finite. Mirrors _check_finite. */
function checkFinite(value, where) {
  if (typeof value === "number") {
    if (!Number.isFinite(value)) throw new Error(`${where} is not a finite number`);
  } else if (Array.isArray(value)) {
    value.forEach((v, i) => checkFinite(v, `${where}[${i}]`));
  } else if (value !== null && typeof value === "object") {
    for (const [k, v] of Object.entries(value)) checkFinite(v, `${where}.${k}`);
  }
}

/** Throw unless `preprocess` is a well-formed preprocess block. Mirrors check_preprocess. */
export function checkPreprocess(preprocess) {
  if (!isObject(preprocess)) throw new Error("preprocess must be an object");
  for (const name of ["height", "width"]) {
    if (!isCount(preprocess[name]) || preprocess[name] < 1) throw new Error(`preprocess.${name} must be a whole number of 1 or more`);
  }
  if (!isNumber(preprocess.mean)) throw new Error("preprocess.mean must be a finite number");
  if (!isNumber(preprocess.std) || !(preprocess.std > 0)) throw new Error("preprocess.std must be a finite number above 0");
  if (Object.hasOwn(preprocess, "pad_value") && (!isCount(preprocess.pad_value) || preprocess.pad_value > 255)) {
    throw new Error("preprocess.pad_value must be a whole number from 0 to 255");
  }
  if (Object.hasOwn(preprocess, "channels") && preprocess.channels !== 1) throw new Error("preprocess.channels must be 1 (grayscale)");
  if (Object.hasOwn(preprocess, "letterbox") && preprocess.letterbox !== true) throw new Error("preprocess.letterbox must be true");
}

function checkBands(bands, where) {
  if (!isObject(bands)) throw new Error(`${where}: bands must be an object`);
  for (const name of BANDS) {
    const b = bands[name];
    if (!isObject(b) || !isCount(b.n) || !isCount(b.n_pos) || b.n_pos > b.n) {
      throw new Error(`${where}: bands.${name} needs whole numbers n and n_pos with n_pos <= n`);
    }
  }
}

function checkCounts(obj, where) {
  for (const name of ["n_pos", "n_neg"]) {
    if (obj[name] != null && !isCount(obj[name])) throw new Error(`${where}: ${name} must be a whole number`);
  }
  if (obj.bands != null) checkBands(obj.bands, where);
}

/** Throw unless `thresholds` is null or a well-formed thresholds object. Mirrors check_thresholds. */
export function checkThresholds(thresholds, where = "thresholds") {
  if (thresholds == null) return;
  if (!isObject(thresholds)) throw new Error(`${where}: must be an object or null`);
  for (const point of ["sens90", "spec90"]) {
    const entry = thresholds[point];
    if (!isObject(entry) || !["threshold", "sensitivity", "specificity"].every((k) => isNumber(entry[k]))) {
      throw new Error(`${where}: ${point} needs finite numbers threshold, sensitivity and specificity`);
    }
  }
  checkCounts(thresholds, where);
  const test = thresholds.test;
  if (test != null) {
    if (!isObject(test)) throw new Error(`${where}: test must be an object or null`);
    for (const point of ["sens90", "spec90"]) {
      const entry = test[point];
      if (!isObject(entry) || !["sensitivity", "specificity"].every((k) => isNumber(entry[k]))) {
        throw new Error(`${where}: test.${point} needs finite numbers sensitivity and specificity`);
      }
    }
    checkCounts(test, `${where}: test`);
  }
}

/** Throw unless `inputCheck` is null or a well-formed input check block. Mirrors check_input_check. */
export function checkInputCheck(inputCheck) {
  if (inputCheck == null) return;
  if (!isObject(inputCheck)) throw new Error("input_check must be an object or null");
  if (inputCheck.task !== INPUT_CHECK_TASK) throw new Error(`input_check.task must be "${INPUT_CHECK_TASK}"`);
  const t = inputCheck.threshold;
  if (!isNumber(t) || !(t > 0 && t < 1)) {
    throw new Error("input_check.threshold must be a finite number between 0 and 1 (both excluded)");
  }
  for (const name of ["ecg_pass_rate", "non_ecg_reject_rate"]) {
    const v = inputCheck[name];
    if (v != null && (!isNumber(v) || v < 0 || v > 1)) throw new Error(`input_check.${name} must be a number from 0 to 1`);
  }
  for (const name of ["n_ecg", "n_non_ecg"]) {
    if (inputCheck[name] != null && !isCount(inputCheck[name])) throw new Error(`input_check.${name} must be a whole number`);
  }
}

/**
 * Throw if the metadata cannot be used by this app. Mirrors ModelMeta.from_dict and
 * ModelMeta.validate: unknown and missing keys, the preprocess block, the tasks, the
 * thresholds, the input check, and no number that is not finite anywhere in the file.
 * The one check left to Python is whether each task key is in the task registry.
 * `meta` is the parsed file. JSON.parse already refuses NaN and Infinity written as words.
 */
export function validateMeta(meta) {
  if (!isObject(meta)) throw new Error("model metadata must be a JSON object");
  checkKeys(meta, META_REQUIRED, META_KEYS, "model metadata");
  if (!Array.isArray(meta.tasks)) throw new Error("model metadata: tasks must be a list");
  meta.tasks.forEach((t, i) => {
    if (!isObject(t)) throw new Error(`model metadata: tasks[${i}] must be an object`);
    checkKeys(t, TASK_REQUIRED, TASK_KEYS, `model metadata: tasks[${i}]`);
  });
  if (meta.schema_version !== SCHEMA_VERSION) {
    throw new Error(`unsupported schema_version ${meta.schema_version} (this app reads version ${SCHEMA_VERSION})`);
  }
  checkPreprocess(meta.preprocess);
  if (meta.tasks.length === 0) throw new Error("model metadata lists no tasks");
  meta.tasks.forEach((t, i) => {
    if (typeof t.key !== "string" || !t.key) throw new Error(`model metadata: tasks[${i}].key must be a string`);
    if (Object.hasOwn(t, "trained") && typeof t.trained !== "boolean") throw new Error(`task "${t.key}": trained must be true or false`);
    if (Object.hasOwn(t, "train_sources") && !Array.isArray(t.train_sources)) throw new Error(`task "${t.key}": train_sources must be a list`);
  });
  const seen = new Set();
  for (const t of meta.tasks) {
    if (seen.has(t.key)) throw new Error("duplicate task keys in meta");
    seen.add(t.key);
    if (t.trained) {
      const c = t.calibration;
      if (!isObject(c) || !isNumber(c.a) || !isNumber(c.b)) {
        throw new Error(`trained task "${t.key}" needs a finite Platt calibration`);
      }
    }
    checkThresholds(t.thresholds, `task "${t.key}" thresholds`);
  }
  checkInputCheck(meta.input_check);
  checkFinite(meta, "model metadata");
}

/**
 * Risk band of a calibrated probability. The single definition is ecgai.meta.risk_band:
 *   lo = min(sens90.threshold, spec90.threshold);  hi = max(of the same two)
 *   "high"          p >= hi
 *   "low"           p <  lo
 *   "intermediate"  otherwise
 * Returns null when the task has no thresholds, when p is not a finite number, and when
 * either threshold is missing or not a finite number.
 */
export function riskBand(p, thresholds) {
  if (!isObject(thresholds) || !isObject(thresholds.sens90) || !isObject(thresholds.spec90)) return null;
  const a = thresholds.sens90.threshold;
  const b = thresholds.spec90.threshold;
  if (!isNumber(a) || !isNumber(b) || !isNumber(p)) return null;
  const lo = Math.min(a, b);
  const hi = Math.max(a, b);
  if (p >= hi) return "high";
  if (p < lo) return "low";
  return "intermediate";
}

/**
 * Logistic function. Same two branches as the reference ecgai.meta.sigmoid:
 *   z >= 0:  1 / (1 + exp(-z))
 *   z <  0:  exp(z) / (1 + exp(z))
 * The result can differ from the Python one by a few units in the last place, because
 * Math.exp and Python's math.exp are different library functions (this is true of every
 * implementation, on every platform). It is harmless: thresholds are midpoints between
 * observed values, so a difference that small does not move a probability across a cut.
 * web/tests/preprocess_parity.mjs measures the largest difference on a few thousand values.
 */
export function sigmoid(z) {
  if (z >= 0) return 1.0 / (1.0 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1.0 + e);
}

/**
 * Calibrated probabilities from raw logits.
 * @param {object} meta                      parsed model_meta.json
 * @param {ArrayLike<number>} logits         length = meta.tasks.length
 * @returns {number[]}                       NaN for untrained tasks
 */
export function probabilities(meta, logits) {
  if (logits.length !== meta.tasks.length) {
    throw new Error(`expected ${meta.tasks.length} logits, got ${logits.length}`);
  }
  return meta.tasks.map((t, i) => (t.trained ? sigmoid(t.calibration.a * Number(logits[i]) + t.calibration.b) : NaN));
}

/**
 * The "input" object of the result. Mirrors ModelMeta.input_status.
 * @param {object} meta
 * @param {number[]} probs   output of probabilities()
 * @param {boolean} blank    result of isBlank() in preprocess.js for the same image
 * @returns {{blank: boolean, ecg_page: boolean|null, ecg_page_probability: number|null, usable: boolean}}
 */
export function inputStatus(meta, probs, blank) {
  let ecgPage = null;
  let probability = null;
  const check = meta.input_check;
  if (check) {
    meta.tasks.forEach((t, i) => {
      if (t.key === check.task && t.trained && Number.isFinite(probs[i])) {
        probability = probs[i];
        ecgPage = probability >= check.threshold;
      }
    });
  }
  return { blank: Boolean(blank), ecg_page: ecgPage, ecg_page_probability: probability, usable: !blank && ecgPage !== false };
}

/**
 * True when the estimates in SINUS_ONLY_TASKS do not apply to this result: a head in
 * RHYTHM_GATE_TASKS is in its "high" band. A gate head that is missing (not trained) or has no
 * band (no thresholds) does not fire the rule. Mirrors sinus_only_rule_fires in ecgai/meta.py.
 * @param {{key: string, band: string|null}[]} predictions   the predictions of one result
 */
export function sinusOnlyRuleFires(predictions) {
  return predictions.some((p) => RHYTHM_GATE_TASKS.includes(p.key) && p.band === "high");
}

/**
 * The result object shared with the Python API (ModelMeta.predict_response).
 * Every prediction carries "applies": false for the new AF estimates when a rhythm head reads
 * the ECG as atrial fibrillation, flutter or paced rhythm (then with "applies_note"), true
 * otherwise. Probability and band stay in the entry as the model returned them.
 * @param {object} meta
 * @param {ArrayLike<number>} logits
 * @param {boolean} blank   result of isBlank() for the image the logits came from
 */
export function predictResponse(meta, logits, blank = false) {
  const probs = probabilities(meta, logits);
  const shown = [];
  const unavailable = [];
  meta.tasks.forEach((t, i) => {
    if (t.group === "aux" || t.key === INPUT_CHECK_TASK) return;
    if (!t.trained) {
      unavailable.push({ key: t.key, name: t.name, group: t.group, description: t.description });
      return;
    }
    shown.push({ task: t, probability: probs[i], band: riskBand(probs[i], t.thresholds) });
  });
  const gate = sinusOnlyRuleFires(shown.map((s) => ({ key: s.task.key, band: s.band })));
  const predictions = shown.map(({ task: t, probability, band }) => {
    const applies = !(gate && SINUS_ONLY_TASKS.includes(t.key));
    return {
      key: t.key,
      name: t.name,
      group: t.group,
      kind: t.kind,
      description: t.description,
      probability,
      band,
      applies,
      ...(applies ? {} : { applies_note: APPLIES_NOTE }),
      metrics: t.metrics ?? null,
      thresholds: t.thresholds ?? null,
      train_sources: t.train_sources ?? [],
    };
  });
  return {
    model: { name: meta.model_name, created_utc: meta.created_utc, backbone: meta.backbone },
    input: inputStatus(meta, probs, blank),
    predictions,
    unavailable,
    disclaimer: meta.disclaimer,
  };
}

/** Tasks the model does not predict, available before any image is run (same shape as response.unavailable). */
export function unavailableTasks(meta) {
  return meta.tasks
    .filter((t) => t.group !== "aux" && t.key !== INPUT_CHECK_TASK && !t.trained)
    .map((t) => ({ key: t.key, name: t.name, group: t.group, description: t.description }));
}
