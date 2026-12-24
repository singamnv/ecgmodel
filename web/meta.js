/**
 * Model metadata helpers for the browser. Mirrors ecgai/meta.py (ModelMeta.validate,
 * ModelMeta.probabilities, ModelMeta.predict_response, risk_band): same inputs, same output
 * object, same key order. Pure functions, no DOM access.
 *
 * Probability for a task:  p = sigmoid(a * logit + b)  with (a, b) from Platt scaling on the
 * validation split. Untrained tasks never produce a prediction.
 */

export const SCHEMA_VERSION = 1;

/** Throw if the metadata cannot be used by this app. Mirrors ModelMeta.validate. */
export function validateMeta(meta) {
  if (!meta || typeof meta !== "object") throw new Error("model metadata is missing");
  if (meta.schema_version !== SCHEMA_VERSION) throw new Error(`unsupported schema_version ${meta.schema_version}`);
  if (!Array.isArray(meta.tasks) || meta.tasks.length === 0) throw new Error("model metadata lists no tasks");
  const seen = new Set();
  for (const t of meta.tasks) {
    if (seen.has(t.key)) throw new Error("duplicate task keys in meta");
    seen.add(t.key);
    if (t.trained) {
      const c = t.calibration;
      if (!c || !Number.isFinite(Number(c.a)) || !Number.isFinite(Number(c.b))) {
        throw new Error(`trained task "${t.key}" needs a finite Platt calibration`);
      }
    }
  }
}

/**
 * Risk band of a calibrated probability.
 *   "high"          p >= thresholds.spec90.threshold  (validation specificity 90%)
 *   "intermediate"  p >= thresholds.sens90.threshold  (validation sensitivity 90%)
 *   "low"           otherwise
 * Returns null when the task has no thresholds.
 */
export function riskBand(p, thresholds) {
  if (!thresholds || !("spec90" in thresholds) || !("sens90" in thresholds)) return null;
  const hi = Number(thresholds.spec90.threshold);
  const lo = Number(thresholds.sens90.threshold);
  if (p >= hi) return "high";
  if (p >= lo) return "intermediate";
  return "low";
}

/** Numerically stable logistic function, written like the Python reference. */
function sigmoid(z) {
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
  return meta.tasks.map((t, i) => (t.trained ? sigmoid(Number(t.calibration.a) * Number(logits[i]) + Number(t.calibration.b)) : NaN));
}

/** The result object shared with the Python API (ModelMeta.predict_response). */
export function predictResponse(meta, logits) {
  const probs = probabilities(meta, logits);
  const predictions = [];
  const unavailable = [];
  meta.tasks.forEach((t, i) => {
    if (t.group === "aux") return;
    if (!t.trained) {
      unavailable.push({ key: t.key, name: t.name, group: t.group, description: t.description });
      return;
    }
    predictions.push({
      key: t.key,
      name: t.name,
      group: t.group,
      kind: t.kind,
      description: t.description,
      probability: probs[i],
      band: riskBand(probs[i], t.thresholds),
      metrics: t.metrics ?? null,
      thresholds: t.thresholds ?? null,
      train_sources: t.train_sources ?? [],
    });
  });
  return {
    model: { name: meta.model_name, created_utc: meta.created_utc, backbone: meta.backbone },
    predictions,
    unavailable,
    disclaimer: meta.disclaimer,
  };
}

/** Tasks the model does not predict, available before any image is run (same shape as response.unavailable). */
export function unavailableTasks(meta) {
  return meta.tasks
    .filter((t) => t.group !== "aux" && !t.trained)
    .map((t) => ({ key: t.key, name: t.name, group: t.group, description: t.description }));
}
