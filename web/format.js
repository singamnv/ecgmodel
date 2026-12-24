/**
 * Number formatting, the texts that explain the bands, and the fixed line under the name of a
 * row. Pure functions, no DOM access, so they can be tested in Node (web/tests/unit.mjs).
 *
 * Band rule (the single definition is ecgai.meta.risk_band):
 *   lo = min(sens90.threshold, spec90.threshold);  hi = max(of the same two)
 *   high when p >= hi, low when p < lo, intermediate otherwise.
 * The two thresholds are called "cuts" in the texts.
 */

/** A real, finite number. null, undefined and strings are "missing", never zero. */
export function isNumber(v) {
  return typeof v === "number" && Number.isFinite(v);
}

/** A rate from 0 to 1 as a whole percentage, or "n/a" when the value is missing. */
export function formatRate(x) {
  return isNumber(x) ? `${Math.round(x * 100)}%` : "n/a";
}

/** A count with thousands separators, or "n/a" when the value is missing. */
export function formatCount(n) {
  return isNumber(n) ? n.toLocaleString("en-US") : "n/a";
}

/** A metric such as an AUROC with three decimals, or "n/a" when the value is missing. */
export function formatMetric(v) {
  return isNumber(v) ? v.toFixed(3) : "n/a";
}

// ---------------------------------------------------------------------------------------
// Percentages of a result row
// ---------------------------------------------------------------------------------------

/** Decimals the app normally prints for a probability given in percent. */
function probabilityDigits(v) {
  return v < 10 || v > 90 ? 1 : 0;
}

/** Decimals the app normally prints for a cut given in percent: at least one significant digit. */
function cutDigits(v) {
  if (v >= 10) return 0;
  if (v >= 0.1) return 1;
  return v >= 0.01 ? 2 : 3;
}

// Enough to tell apart any two different numbers a model can produce (about 17 significant digits).
const MAX_EXTRA_DIGITS = 15;
const rounded = (v, digits) => Number(v.toFixed(digits));

/**
 * Decimals the cuts of a task are printed with: the smallest number, at least `extra`, with
 * which two different cuts are printed as two different numbers. Without this the cuts
 * 15.44% and 15.49% both print as "15%", and the texts say "Intermediate: 15% to below 15%".
 *
 * @param {number[]} values  the cuts of the task, from 0 to 1 (may be empty, or one value)
 * @param {number} extra     extra decimals the row asks for (from extraDigits())
 * @returns {number}         `extra` in the normal case
 */
function distinctCutDigits(values, extra = 0) {
  let e = extra;
  const same = () => values.some((a, i) => values.some((b, j) => j > i && a !== b && formatCut(a, e) === formatCut(b, e)));
  while (e < MAX_EXTRA_DIGITS && same()) e += 1;
  return e;
}

/**
 * distinctCutDigits for the two cuts of bandCuts(): the extra decimals the cuts are printed
 * with in the band texts. bandNote() and bandDetails() call it, and extraDigits() uses the same
 * rule, so a row never needs to call it itself.
 *
 * @param {{lo: {value: number}, hi: {value: number}}|null} cuts   from bandCuts()
 * @param {number} extra    extra decimals the row asks for (from extraDigits())
 */
export function cutExtra(cuts, extra = 0) {
  return cuts ? distinctCutDigits([cuts.lo.value, cuts.hi.value], extra) : extra;
}

/**
 * Extra decimals a row needs so that the printed probability and the printed cuts keep their
 * true order. Without this a probability just below a cut can be printed with the same number
 * as the cut ("82%" in the intermediate band next to "high at 82% or above").
 * The cuts are compared as the band texts print them: with these extra decimals, or with more
 * when the two cuts would otherwise print the same (distinctCutDigits).
 *
 * @param {number} p         probability from 0 to 1
 * @param {number[]} cuts    the cuts of the task, from 0 to 1 (may be empty)
 * @returns {number}         0 in the normal case
 */
export function extraDigits(p, cuts) {
  if (!isNumber(p)) return 0;
  const v = p * 100;
  for (let extra = 0; extra <= MAX_EXTRA_DIGITS; extra++) {
    const cutExtraDigits = distinctCutDigits(cuts, extra);
    const ok = cuts.every((c) => {
      const t = c * 100;
      const shownCut = rounded(t, cutDigits(t) + cutExtraDigits);
      if (extra === 0 && v < 0.1) return p < c && shownCut >= 0.1; // printed as "<0.1%"
      if (extra === 0 && v > 99.9) return p >= c && shownCut <= 99.9; // printed as ">99.9%"
      const shown = rounded(v, probabilityDigits(v) + extra);
      return p < c ? shown < shownCut : shown >= shownCut;
    });
    if (ok) return extra;
  }
  return MAX_EXTRA_DIGITS;
}

/** A probability from 0 to 1 as a percentage. `extra` comes from extraDigits(). */
export function formatProbability(p, extra = 0) {
  const v = p * 100;
  if (extra === 0) {
    if (v < 0.1) return "<0.1%";
    if (v > 99.9) return ">99.9%";
  }
  return `${v.toFixed(probabilityDigits(v) + extra)}%`;
}

/** A cut from 0 to 1 as a percentage. `extra` comes from cutExtra() (band texts) or extraDigits(). */
export function formatCut(c, extra = 0) {
  const v = c * 100;
  return `${v.toFixed(cutDigits(v) + extra)}%`;
}

/** n_pos of n as a percentage with enough digits for small shares, or "" when n is zero. */
export function formatShare(nPos, n) {
  if (!isNumber(nPos) || !isNumber(n) || n <= 0) return "";
  const v = (nPos / n) * 100;
  if (nPos > 0 && v < 0.1) return "<0.1%";
  return `${v.toFixed(v < 10 && nPos > 0 ? 1 : 0)}%`;
}

// ---------------------------------------------------------------------------------------
// Band texts
// ---------------------------------------------------------------------------------------

/**
 * The two cuts of a thresholds object in band order, or null without thresholds.
 * `point` names the operating point each cut comes from ("sens90" or "spec90").
 */
export function bandCuts(thresholds) {
  if (!thresholds || !thresholds.sens90 || !thresholds.spec90) return null;
  const a = { value: thresholds.sens90.threshold, point: "sens90" };
  const b = { value: thresholds.spec90.threshold, point: "spec90" };
  const [lo, hi] = a.value <= b.value ? [a, b] : [b, a];
  return { lo, hi };
}

/** "the finding" or, for a risk task, "the event": what a positive label is called in the texts. */
function positiveNoun(kind) {
  return kind === "risk" ? "the event" : "the finding";
}

/**
 * "In this band, 508 of 692 had the finding (73%)." or "" without counts. `subject` names what
 * is counted when the sentence before it has not done so ("validation ECGs").
 */
function bandCountSentence(counts, kind, subject = "") {
  if (!counts || !isNumber(counts.n) || !isNumber(counts.n_pos)) return "";
  if (counts.n === 0) return "No validation ECG fell in this band.";
  const who = subject ? ` ${subject}` : "";
  return `In this band, ${formatCount(counts.n_pos)} of ${formatCount(counts.n)}${who} had ${positiveNoun(kind)} (${formatShare(counts.n_pos, counts.n)}).`;
}

/**
 * The sentence shown inside a result row, under the name. It says what the band chip means and
 * how many validation ECGs in that band were positive, so that "High" next to a small
 * percentage is not read as "probable" and "Low" is not read as a rule-out. The counts come
 * from the thresholds object (bands and n_pos). Without them the sentence says in words what
 * the cut does.
 *
 * @param {string|null} band     "low" | "intermediate" | "high" | null
 * @param {object|null} thresholds
 * @param {string} kind          "diagnosis" | "risk"
 * @param {number} extra         from extraDigits(); the cuts get more decimals when they need them (cutExtra)
 * @returns {string}             "" when there is no band
 */
export function bandNote(band, thresholds, kind, extra = 0) {
  const cuts = bandCuts(thresholds);
  if (!band || !cuts) return "";
  const digits = cutExtra(cuts, extra); // more decimals when the two cuts would print the same
  const lo = formatCut(cuts.lo.value, digits);
  const hi = formatCut(cuts.hi.value, digits);
  const noun = positiveNoun(kind);
  const counts = thresholds.bands?.[band];
  const counted = counts && isNumber(counts.n) && isNumber(counts.n_pos) && counts.n > 0;
  if (band === "high") {
    // Without counts the row cannot show how rare the finding is in this band, so it says it in words.
    if (!counted) return `High: at or above the ${hi} cut, which flags at most 10% of validation ECGs without ${noun}. High does not mean that ${noun} is likely.`;
    const share = formatShare(counts.n_pos, counts.n);
    return `High: at or above the ${hi} cut. ${formatCount(counts.n_pos)} of the ${formatCount(counts.n)} validation ECGs in this band had ${noun} (${share}), ${formatCount(counts.n - counts.n_pos)} did not. High is not a rule-in.`;
  }
  if (band === "low") {
    // The sentence counts the positives that scored this low, so that Low is not read as a rule-out.
    if (!counted || !isNumber(thresholds.n_pos)) return `Low: below the ${lo} cut, which still catches at least 90% of validation ECGs with ${noun}. Low is not a rule-out.`;
    const share = formatShare(counts.n_pos, counts.n);
    return `Low: below the ${lo} cut. ${formatCount(counts.n_pos)} of the ${formatCount(thresholds.n_pos)} validation ECGs with ${noun} scored this low, and they are ${formatCount(counts.n_pos)} of the ${formatCount(counts.n)} ECGs in this band (${share}). Low is not a rule-out.`;
  }
  return `Intermediate: between the ${lo} cut and the ${hi} cut. ${bandCountSentence(counts, kind, "validation ECGs")}`.trim();
}

/**
 * Everything the opened row says about bands and cuts.
 *
 * @returns {null | {bands: {name: string, label: string, range: string, counts: string[]}[],
 *                   cuts: string[], source: string}}
 *   bands   one entry per band: its range and what it held on validation data (and on test data)
 *   cuts    sensitivity and specificity at each cut
 *   source  which data the rates in `cuts` come from
 */
export function bandDetails(thresholds, kind, extra = 0) {
  const cuts = bandCuts(thresholds);
  if (!cuts) return null;
  const digits = cutExtra(cuts, extra); // more decimals when the two cuts would print the same
  const lo = formatCut(cuts.lo.value, digits);
  const hi = formatCut(cuts.hi.value, digits);
  const test = thresholds.test ?? null;
  const ranges = { low: `below ${lo}`, intermediate: `${lo} to below ${hi}`, high: `${hi} or above` };
  const labels = { low: "Low", intermediate: "Intermediate", high: "High" };
  const names = cuts.lo.value === cuts.hi.value ? ["low", "high"] : ["low", "intermediate", "high"];
  const countLine = (counts, split) => {
    if (!counts || !isNumber(counts.n) || !isNumber(counts.n_pos)) return null;
    if (counts.n === 0) return `${split}: no ECG in this band`;
    return `${split}: ${formatCount(counts.n_pos)} of ${formatCount(counts.n)} ECGs had ${positiveNoun(kind)} (${formatShare(counts.n_pos, counts.n)})`;
  };
  const bands = names.map((name) => ({
    name,
    label: labels[name],
    range: ranges[name],
    counts: [countLine(thresholds.bands?.[name], "Validation"), countLine(test?.bands?.[name], "Test")].filter(Boolean),
  }));

  // Rates at each cut: held-out test values when they exist, otherwise the validation values.
  const rates = (point) => (test?.[point] ? test[point] : thresholds[point]);
  const rateLine = (cut, text) => `${text} cut: sensitivity ${formatRate(rates(cut.point).sensitivity)}, specificity ${formatRate(rates(cut.point).specificity)}`;
  const size = (obj) =>
    isNumber(obj?.n_pos) && isNumber(obj?.n_neg) ? ` (${formatCount(obj.n_pos)} ECGs with ${positiveNoun(kind)}, ${formatCount(obj.n_neg)} without)` : "";
  const source = test
    ? `These rates were measured on held-out test data${size(test)}, which was not used to choose the cuts.`
    : `These rates were measured on the validation data${size(thresholds)} that was also used to choose the cuts, so they are optimistic. No held-out test rates were stored.`;
  return { bands, cuts: [rateLine(cuts.lo, lo), rateLine(cuts.hi, hi)], source };
}

// ---------------------------------------------------------------------------------------
// The fixed line under the name of a row
// ---------------------------------------------------------------------------------------

/**
 * The export whose test results the "shipped" parts of ROW_SCOPE quote: model_name and
 * created_utc of web/model/model_meta.json. After a new export, measure the numbers again,
 * rewrite the "shipped" parts, and set these two values to the new file.
 * web/tests/unit.mjs fails while the file and this constant differ.
 */
export const MEASURED_ON = Object.freeze({ model_name: "image_cpu_convnext_atto", created_utc: "2026-12-24T18:54:24Z" });

/** The line under the two new AF rows. `span` is "1 year" or "5 years". */
function sinusScope(span) {
  return {
    always:
      "Only for sinus rhythm ECGs of patients without known atrial fibrillation. " +
      "Check the rhythm yourself: this row is hidden only when the model flags atrial fibrillation, flutter, or pacing, and that flag can miss. " +
      "On such an ECG the number means nothing. " +
      `Calibrated to hospital patients who had another ECG at the same hospital ${span} or more later.`,
    shipped: "The flag missed about 1 in 7 test ECGs in atrial fibrillation, and likely more on rotated or faint pictures.",
  };
}

/** Said in front of the line of a row for which the loaded model stores no cuts, so the row has no band. */
const NO_BAND = "No band: too few examples.";

/**
 * One fixed line under the name of a row: what the estimate is for. Shown with and without a
 * result. Each entry has these parts:
 *   noBand   optional: NO_BAND. Shown in front of the line when the loaded metadata has no cuts
 *            for the row. A model that stores cuts for it draws a band, and must not say "No band".
 *   always   true for any model trained on these datasets (the label and whom it is calibrated to)
 *   shipped  numbers measured on the test split of the model named in MEASURED_ON. Shown only
 *            when the loaded metadata is that model, so another export never prints them.
 */
export const ROW_SCOPE = Object.freeze({
  omi: {
    always:
      "Calibrated to ECGs taken within 24 hours before angiography at one hospital, where about 1 in 10 is an occlusion MI. " +
      "A high value mostly means that an acute MI is likely, not that the artery is occluded. A low value excludes nothing.",
    shipped: "About 6% of the low band test ECGs came with an acute MI (30 of 489).",
  },
  af_risk_1y: sinusScope("1 year"),
  af_risk_5y: sinusScope("5 years"),
  acute_mi: {
    always: "A hospital diagnosis, not an ECG reading. Calibrated to patients sent to angiography (ECGs up to 7 days before it), where about 15% had an acute MI.",
  },
  acute_mi_pattern: {
    noBand: NO_BAND,
    always: "The label is rare (about 1 in 130 ECGs), so the percentage stays small even when the pattern is there. A small number does not exclude ST elevation.",
    shipped: "Of the 14 labeled test ECGs, 8 scored below 5%. ECGs without the label score about 0.02%.",
  },
  low_voltage: {
    noBand: NO_BAND,
    always: "The label is rare (about 1 in 120 ECGs), so the percentage stays small even when it is there.",
    shipped: "The 18 labeled test ECGs scored about 5% (none above 20%). ECGs without the label score about 0.3%.",
  },
});

/** True when `meta` stores two usable cuts for the task `key`, so that its row is drawn with a band. */
function hasBand(key, meta) {
  const task = Array.isArray(meta?.tasks) ? meta.tasks.find((t) => t && t.key === key) : null;
  const cuts = bandCuts(task?.thresholds);
  return cuts !== null && isNumber(cuts.lo.value) && isNumber(cuts.hi.value);
}

/** True when `meta` (model_meta.json, or the "model" object of a result) is the export named in MEASURED_ON. */
export function isMeasuredModel(meta) {
  return Boolean(meta) && meta.model_name === MEASURED_ON.model_name && meta.created_utc === MEASURED_ON.created_utc;
}

/**
 * The line under the name of the row `key` for the model described by `meta`: the "noBand"
 * part when `meta` has no cuts for the row, the "always" part, and the "shipped" part when
 * `meta` is the export named in MEASURED_ON. Returns "" for a row without a line.
 *
 * @param {string} key                                         task key of the row
 * @param {{model_name?: string, created_utc?: string, tasks?: object[]}|null} meta   the loaded model_meta.json
 */
export function rowScope(key, meta) {
  if (!Object.hasOwn(ROW_SCOPE, key)) return "";
  const { noBand, always, shipped } = ROW_SCOPE[key];
  const parts = [];
  if (noBand && !hasBand(key, meta)) parts.push(noBand);
  parts.push(always);
  if (shipped && isMeasuredModel(meta)) parts.push(shipped);
  return parts.join(" ");
}
