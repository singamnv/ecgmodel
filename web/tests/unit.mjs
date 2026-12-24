/**
 * Unit tests for web/format.js (number formatting, band texts, and the fixed line under the
 * name of a row) and for the rule in web/meta.js that says which estimates apply to an ECG.
 * No browser, no Python.
 *
 *   node web/tests/unit.mjs
 *
 * preprocess_parity.mjs runs runUnitTests() too, so those checks are part of the standard test
 * run. They read no file.
 *
 * Run by itself, this file also runs runShippedModelTests(): the model in web/model/ must be
 * the export that MEASURED_ON in web/format.js names, because some row lines quote test
 * results of that export. After a new export this check fails until the lines are measured
 * again and MEASURED_ON is updated.
 */
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import {
  MEASURED_ON,
  ROW_SCOPE,
  bandCuts,
  bandDetails,
  bandNote,
  cutExtra,
  extraDigits,
  formatCount,
  formatCut,
  formatMetric,
  formatProbability,
  formatRate,
  formatShare,
  isMeasuredModel,
  rowScope,
} from "../format.js";
import { APPLIES_NOTE, RHYTHM_GATE_TASKS, SINUS_ONLY_TASKS, predictResponse, riskBand, sinusOnlyRuleFires } from "../meta.js";

function thresholds(sens90, spec90, more = {}) {
  return {
    sens90: { threshold: sens90, sensitivity: 0.9, specificity: 0.6 },
    spec90: { threshold: spec90, sensitivity: 0.7, specificity: 0.9 },
    ...more,
  };
}

/**
 * Run all checks. `fail` is called with a message for every failed check.
 * @returns {number} how many checks ran
 */
export function runUnitTests(fail) {
  let count = 0;
  const equal = (got, want, what) => {
    count++;
    if (got !== want) fail(`${what}: got ${JSON.stringify(got)}, expected ${JSON.stringify(want)}`);
  };
  const ok = (condition, what) => {
    count++;
    if (!condition) fail(what);
  };

  // ---- missing values are "n/a", never 0 (a metric stored as null is not an AUROC of 0.000) ----
  for (const missing of [null, undefined, NaN, Infinity, -Infinity, "0.5", "", true, {}, []]) {
    equal(formatMetric(missing), "n/a", `formatMetric(${String(missing)})`);
    equal(formatRate(missing), "n/a", `formatRate(${String(missing)})`);
    equal(formatCount(missing), "n/a", `formatCount(${String(missing)})`);
  }
  equal(formatMetric(0), "0.000", "formatMetric(0)");
  equal(formatMetric(0.91234), "0.912", "formatMetric(0.91234)");
  equal(formatRate(0), "0%", "formatRate(0)");
  equal(formatRate(0.899), "90%", "formatRate(0.899)");
  equal(formatCount(0), "0", "formatCount(0)");
  equal(formatCount(12345), "12,345", "formatCount(12345)");
  equal(formatShare(21, 236), "8.9%", "formatShare(21, 236)");
  equal(formatShare(508, 692), "73%", "formatShare(508, 692)");
  equal(formatShare(0, 50), "0%", "formatShare(0, 50)");
  equal(formatShare(1, 5000), "<0.1%", "formatShare(1, 5000)");
  equal(formatShare(3, 0), "", "formatShare(3, 0)");

  // ---- the usual way a probability and a cut are printed ----
  equal(formatProbability(0.0004), "<0.1%", "formatProbability(0.0004)");
  equal(formatProbability(0.9995), ">99.9%", "formatProbability(0.9995)");
  equal(formatProbability(0.007), "0.7%", "formatProbability(0.007)");
  equal(formatProbability(0.5), "50%", "formatProbability(0.5)");
  equal(formatProbability(0.957), "95.7%", "formatProbability(0.957)");
  equal(formatCut(0.13245), "13%", "formatCut(0.13245)");
  equal(formatCut(0.01285), "1.3%", "formatCut(0.01285)");
  equal(formatCut(0.00415), "0.4%", "formatCut(0.00415)");
  equal(formatCut(0.0004), "0.04%", "formatCut(0.0004)");

  // ---- extra decimals when rounding would put the percentage on the wrong side of a cut ----
  // 81.6% is intermediate under a cut of 82.3%; both would print as "82%".
  equal(extraDigits(0.816, [0.2, 0.823]), 1, "extraDigits(0.816, cut 0.823)");
  equal(formatProbability(0.816, 1), "81.6%", "formatProbability(0.816, 1)");
  equal(formatCut(0.823, 1), "82.3%", "formatCut(0.823, 1)");
  // Far from every cut: no extra digit.
  equal(extraDigits(0.5, [0.2, 0.823]), 0, "extraDigits(0.5)");
  equal(extraDigits(0.5, []), 0, "extraDigits without cuts");
  equal(extraDigits(NaN, [0.2]), 0, "extraDigits(NaN)");
  // A probability at or above a cut that rounds below it (0.4996 with a cut of 0.4995 is fine: 50% and 50%).
  equal(extraDigits(0.4996, [0.4995]), 0, "extraDigits(0.4996, cut 0.4995)");
  // Very small values: "<0.1%" is only right when the cut is printed as 0.1% or more.
  equal(extraDigits(0.0004, [0.004, 0.013]), 0, "extraDigits(0.0004) below small cuts");
  ok(extraDigits(0.0004, [0.0003, 0.013]) > 0, "0.04% at or above a cut of 0.03% needs more digits than '<0.1%'");
  // For random probabilities and cuts the printed order always matches the true order.
  let seed = 12345;
  const random = () => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return seed / 0x7fffffff;
  };
  let wrongOrder = 0;
  let needed = 0;
  let sameCuts = 0;
  for (let i = 0; i < 20000; i++) {
    const scale = [1, 0.1, 0.01][i % 3];
    const c = random() * scale;
    // Half of the probabilities sit within 0.6 percentage points of the cut, where rounding bites.
    const p = Math.min(1, Math.max(0, i % 2 ? random() * scale : c + (random() - 0.5) * 0.012 * scale));
    const cuts = [c, Math.min(1, c + random() * 0.3)];
    const extra = extraDigits(p, cuts);
    if (extra > 0) needed++;
    const shownP = formatProbability(p, extra);
    // The band texts print the cuts with cutExtra(): more decimals when the two would print the same.
    const digits = cutExtra({ lo: { value: cuts[0] }, hi: { value: cuts[1] } }, extra);
    if (formatCut(cuts[0], digits) === formatCut(cuts[1], digits) && cuts[0] !== cuts[1]) sameCuts++;
    for (const cut of cuts) {
      const shownCut = Number.parseFloat(formatCut(cut, digits));
      const value = shownP.startsWith("<") ? 0.05 : shownP.startsWith(">") ? 99.95 : Number.parseFloat(shownP);
      if (p < cut ? !(value < shownCut) : !(value >= shownCut)) wrongOrder++;
    }
  }
  equal(wrongOrder, 0, "printed percentage and printed cut in the wrong order (20000 random cases)");
  ok(needed > 100, `the random cases should include many that need an extra digit, found ${needed}`);
  equal(sameCuts, 0, "two different cuts printed as the same number (20000 random cases)");

  // ---- two cuts that round to the same number get decimals until they differ ----
  // The cuts of ischemic_sttc in the shipped model. Printed as "15%" and "15%" the texts said
  // "Intermediate: 15% to below 15%" and listed the same cut line twice.
  const close = thresholds(0.15485784686550141, 0.1544461437482523);
  equal(cutExtra(bandCuts(close)), 1, "cutExtra for cuts of 15.44% and 15.49%");
  equal(cutExtra(bandCuts(close), 3), 3, "cutExtra keeps the digits the row asks for");
  equal(cutExtra(bandCuts(thresholds(0.13245, 0.35695))), 0, "cutExtra for cuts far apart");
  equal(cutExtra(bandCuts(thresholds(0.3, 0.3))), 0, "cutExtra for equal cuts");
  equal(cutExtra(null, 2), 2, "cutExtra without cuts");
  const closeDetails = bandDetails(close, "diagnosis");
  equal(closeDetails.bands.map((b) => b.range).join(" | "), "below 15.4% | 15.4% to below 15.5% | 15.5% or above", "ranges for cuts of 15.44% and 15.49%");
  equal(closeDetails.cuts[0], "15.4% cut: sensitivity 70%, specificity 90%", "first cut line for close cuts");
  equal(closeDetails.cuts[1], "15.5% cut: sensitivity 90%, specificity 60%", "second cut line for close cuts");
  equal(bandNote("intermediate", close, "diagnosis"), "Intermediate: between the 15.4% cut and the 15.5% cut.", "intermediate note for close cuts");
  ok(/^Low: below the 15\.4% cut,/.test(bandNote("low", close, "diagnosis")), "low note for close cuts");
  ok(/^High: at or above the 15\.5% cut,/.test(bandNote("high", close, "diagnosis")), "high note for close cuts");
  // The percentage of the row keeps its order with the cuts as they are printed.
  for (const [prob, band, percent, lo, hi] of [
    [0.055, "low", "5.5%", "15.4%", "15.5%"],
    [0.1543, "low", "15%", "15.4%", "15.5%"],
    [0.1546, "intermediate", "15.46%", "15.44%", "15.49%"],
    [0.15495, "high", "15.5%", "15.4%", "15.5%"],
    [0.62, "high", "62%", "15.4%", "15.5%"],
  ]) {
    const extra = extraDigits(prob, [0.1544461437482523, 0.15485784686550141]);
    equal(riskBand(prob, close), band, `band of ${prob} with close cuts`);
    equal(formatProbability(prob, extra), percent, `percentage of ${prob} with close cuts`);
    const ranges = bandDetails(close, "diagnosis", extra).bands.map((b) => b.range);
    equal(ranges[0], `below ${lo}`, `low range next to ${percent}`);
    equal(ranges[2], `${hi} or above`, `high range next to ${percent}`);
  }

  // ---- estimates that apply only to sinus rhythm ECGs (the rule of ecgai.meta) ----
  equal(SINUS_ONLY_TASKS.join(","), "af_risk_1y,af_risk_5y", "SINUS_ONLY_TASKS");
  equal(RHYTHM_GATE_TASKS.join(","), "afib_flutter,paced", "RHYTHM_GATE_TASKS");
  equal(
    APPLIES_NOTE,
    "This estimate is defined only for sinus rhythm ECGs. The model flags this ECG for atrial fibrillation, flutter, or paced rhythm.",
    "APPLIES_NOTE",
  );
  equal(sinusOnlyRuleFires([{ key: "afib_flutter", band: "high" }]), true, "rule fires on afib_flutter high");
  equal(sinusOnlyRuleFires([{ key: "paced", band: "high" }, { key: "afib_flutter", band: "low" }]), true, "rule fires on paced high");
  equal(sinusOnlyRuleFires([{ key: "afib_flutter", band: "intermediate" }, { key: "paced", band: "low" }]), false, "no rule below the high band");
  equal(sinusOnlyRuleFires([{ key: "afib_flutter", band: null }, { key: "paced", band: null }]), false, "a gate without a band never fires");
  equal(sinusOnlyRuleFires([{ key: "normal_ecg", band: "high" }, { key: "af_risk_1y", band: "high" }]), false, "other heads never fire the rule");
  equal(sinusOnlyRuleFires([]), false, "no predictions, no rule");

  // predictResponse: logits [afib_flutter, paced, af_risk_1y, af_risk_5y, normal_ecg], identity calibration.
  const task = (key, more = {}) => ({
    key,
    name: key,
    group: "rhythm",
    kind: "diagnosis",
    description: "",
    trained: true,
    calibration: { a: 1, b: 0 },
    thresholds: thresholds(0.3, 0.6),
    metrics: null,
    train_sources: [],
    ...more,
  });
  const ruleMeta = (changes = {}) => ({
    model_name: "unit",
    created_utc: "2026-01-01T00:00:00Z",
    backbone: "none",
    disclaimer: "test",
    input_check: null,
    tasks: ["afib_flutter", "paced", "af_risk_1y", "af_risk_5y", "normal_ecg"].map((key) => task(key, changes[key])),
  });
  const up = 3; // sigmoid(3) = 0.95, above the high cut of 0.6
  const down = -3; // sigmoid(-3) = 0.05, below the low cut of 0.3
  const applies = (meta, logits) => predictResponse(meta, logits).predictions.map((p) => `${p.key}=${p.applies}`).join(" ");
  const allApply = "afib_flutter=true paced=true af_risk_1y=true af_risk_5y=true normal_ecg=true";
  const afRowsOut = "afib_flutter=true paced=true af_risk_1y=false af_risk_5y=false normal_ecg=true";
  equal(applies(ruleMeta(), [down, down, up, up, up]), allApply, "sinus rhythm: every row applies");
  equal(applies(ruleMeta(), [up, down, up, up, up]), afRowsOut, "afib_flutter high: the AF risk rows do not apply");
  equal(applies(ruleMeta(), [down, up, down, down, down]), afRowsOut, "paced high: the AF risk rows do not apply");
  equal(applies(ruleMeta(), [0, 0, up, up, up]), allApply, "gates in the intermediate band: every row applies");
  equal(applies(ruleMeta({ afib_flutter: { thresholds: null }, paced: { thresholds: null } }), [up, up, up, up, up]), allApply, "gates without thresholds never fire");
  equal(
    applies(ruleMeta({ afib_flutter: { trained: false, calibration: null }, paced: { trained: false, calibration: null } }), [up, up, up, up, up]),
    "af_risk_1y=true af_risk_5y=true normal_ecg=true",
    "gates that are not trained never fire",
  );
  // Inverted cuts on the gate (sens90 above spec90, as in the shipped model): high is still at or above the larger cut.
  equal(applies(ruleMeta({ paced: { thresholds: thresholds(0.6, 0.3) } }), [down, up, up, up, up]), afRowsOut, "gate with inverted cuts");
  const fired = predictResponse(ruleMeta(), [up, down, up, down, up]).predictions;
  const af1 = fired.find((p) => p.key === "af_risk_1y");
  const af5 = fired.find((p) => p.key === "af_risk_5y");
  equal(af1.applies_note, APPLIES_NOTE, "a row that does not apply carries the note");
  equal(af1.band, "high", "a row that does not apply keeps its band");
  equal(af5.band, "low", "a row that does not apply keeps its band (low)");
  ok(Math.abs(af1.probability - 1 / (1 + Math.exp(-3))) < 1e-12, "a row that does not apply keeps its probability");
  equal(
    Object.keys(af1).join(","),
    "key,name,group,kind,description,probability,band,applies,applies_note,metrics,thresholds,train_sources",
    "keys of a row that does not apply",
  );
  const gateRow = fired.find((p) => p.key === "afib_flutter");
  equal(Object.keys(gateRow).join(","), "key,name,group,kind,description,probability,band,applies,metrics,thresholds,train_sources", "keys of a row that applies");
  equal(Object.hasOwn(gateRow, "applies_note"), false, "a row that applies has no note");

  // ---- band cuts and band texts ----
  const usual = thresholds(0.13245, 0.35695, {
    n_pos: 739,
    n_neg: 1842,
    bands: { low: { n: 1388, n_pos: 73 }, intermediate: { n: 501, n_pos: 158 }, high: { n: 692, n_pos: 508 } },
    test: {
      sens90: { sensitivity: 0.874, specificity: 0.702 },
      spec90: { sensitivity: 0.657, specificity: 0.886 },
      n_pos: 504,
      n_neg: 1257,
      bands: { low: { n: 945, n_pos: 63 }, intermediate: { n: 342, n_pos: 110 }, high: { n: 474, n_pos: 331 } },
    },
  });
  equal(JSON.stringify(bandCuts(usual)), JSON.stringify({ lo: { value: 0.13245, point: "sens90" }, hi: { value: 0.35695, point: "spec90" } }), "bandCuts, usual order");
  const inverted = thresholds(0.41235, 0.22415);
  equal(JSON.stringify(bandCuts(inverted)), JSON.stringify({ lo: { value: 0.22415, point: "spec90" }, hi: { value: 0.41235, point: "sens90" } }), "bandCuts, inverted");
  equal(bandCuts(null), null, "bandCuts(null)");

  // High: how many ECGs of the band had the finding and how many did not. Low: how many of the
  // ECGs with the finding scored this low. Neither sentence is worded like a rule-in or a rule-out.
  equal(
    bandNote("high", usual, "diagnosis"),
    "High: at or above the 36% cut. 508 of the 692 validation ECGs in this band had the finding (73%), 184 did not. High is not a rule-in.",
    "high note",
  );
  equal(
    bandNote("low", usual, "diagnosis"),
    "Low: below the 13% cut. 73 of the 739 validation ECGs with the finding scored this low, and they are 73 of the 1,388 ECGs in this band (5.3%). Low is not a rule-out.",
    "low note",
  );
  for (const band of ["low", "intermediate", "high"]) {
    const text = bandNote(band, usual, "diagnosis");
    ok(!/catches at least 90%|flags at most 10%/.test(text), `${band} note with counts still words the cut like a rule-out or rule-in: ${text}`);
  }
  // The numbers of the occlusion MI row of the shipped model (web/model/model_meta.json).
  const omiLike = thresholds(0.0612, 0.2512, { n_pos: 82, n_neg: 659, bands: { low: { n: 449, n_pos: 8 }, intermediate: { n: 180, n_pos: 27 }, high: { n: 112, n_pos: 47 } } });
  equal(
    bandNote("low", omiLike, "diagnosis"),
    "Low: below the 6.1% cut. 8 of the 82 validation ECGs with the finding scored this low, and they are 8 of the 449 ECGs in this band (1.8%). Low is not a rule-out.",
    "low note, occlusion MI numbers",
  );
  equal(
    bandNote("high", omiLike, "diagnosis"),
    "High: at or above the 25% cut. 47 of the 112 validation ECGs in this band had the finding (42%), 65 did not. High is not a rule-in.",
    "high note, occlusion MI numbers",
  );
  // No ECG with the finding in the low band: the sentence says 0, and still no rule-out.
  equal(
    bandNote("low", thresholds(0.004, 0.02, { n_pos: 55, bands: { low: { n: 1916, n_pos: 0 }, intermediate: { n: 201, n_pos: 5 }, high: { n: 66, n_pos: 50 } } }), "diagnosis"),
    "Low: below the 0.4% cut. 0 of the 55 validation ECGs with the finding scored this low, and they are 0 of the 1,916 ECGs in this band (0%). Low is not a rule-out.",
    "low note without a positive in the band",
  );
  const mid = bandNote("intermediate", usual, "diagnosis");
  ok(/between the 13% cut and the 36% cut/.test(mid) && /158 of 501 validation ECGs had the finding \(32%\)/.test(mid), `intermediate note: ${mid}`);
  equal(bandNote(null, usual, "diagnosis"), "", "no note without a band");
  equal(bandNote("high", null, "diagnosis"), "", "no note without thresholds");

  // A rare finding: "High" next to 1.9% must say how few ECGs in that band had the finding.
  const rare = thresholds(0.00415, 0.01285, { bands: { low: { n: 1531, n_pos: 2 }, intermediate: { n: 413, n_pos: 3 }, high: { n: 236, n_pos: 21 } } });
  equal(riskBand(0.019, rare), "high", "a probability of 1.9% is in the high band of a rare finding");
  equal(
    bandNote("high", rare, "diagnosis"),
    "High: at or above the 1.3% cut. 21 of the 236 validation ECGs in this band had the finding (8.9%), 215 did not. High is not a rule-in.",
    "rare high note",
  );
  // Band counts without the number of ECGs with the finding (n_pos): the low note falls back to words.
  equal(
    bandNote("low", rare, "diagnosis"),
    "Low: below the 0.4% cut, which still catches at least 90% of validation ECGs with the finding. Low is not a rule-out.",
    "low note without n_pos",
  );
  // A cut that is not a finite number gives no band at all (the same rule as risk_band in
  // ecgai/meta.py), and then there is no band text either.
  for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, null, undefined, "0.1", true, [0.1], {}]) {
    for (const point of ["sens90", "spec90"]) {
      const broken = thresholds(0.1, 0.4);
      broken[point].threshold = bad;
      equal(riskBand(0.25, broken), null, `no band when ${point}.threshold is ${JSON.stringify(bad) ?? String(bad)} (${typeof bad})`);
    }
  }
  equal(riskBand(0.25, { sens90: { threshold: 0.1 } }), null, "no band without the spec90 entry");
  equal(riskBand(0.25, { sens90: null, spec90: { threshold: 0.4 } }), null, "no band when an entry is null");
  equal(riskBand(0.25, [0.1, 0.4]), null, "no band when the thresholds are not an object");
  equal(riskBand(Number.NaN, thresholds(0.1, 0.4)), null, "no band for a probability that is not a number");
  equal(riskBand(0.25, thresholds(0.1, 0.4)), "intermediate", "the usual case still has a band");
  equal(bandNote(riskBand(0.25, thresholds(Number.NaN, 0.4)), thresholds(Number.NaN, 0.4), "diagnosis"), "", "no band text for a broken cut");

  // Without band counts (an older export) the notes say in words what the cut does, and that
  // High is not "likely" and Low is not a rule-out.
  equal(
    bandNote("high", thresholds(0.004, 0.013), "diagnosis"),
    "High: at or above the 1.3% cut, which flags at most 10% of validation ECGs without the finding. High does not mean that the finding is likely.",
    "high note without counts",
  );
  equal(
    bandNote("low", thresholds(0.004, 0.013), "diagnosis"),
    "Low: below the 0.4% cut, which still catches at least 90% of validation ECGs with the finding. Low is not a rule-out.",
    "low note without counts",
  );
  // A band that held no validation ECG has nothing to count: the same words.
  const emptyBand = thresholds(0.13245, 0.35695, { n_pos: 739, bands: { low: { n: 0, n_pos: 0 }, intermediate: { n: 501, n_pos: 158 }, high: { n: 0, n_pos: 0 } } });
  ok(/^High: at or above the 36% cut, which flags at most 10%/.test(bandNote("high", emptyBand, "diagnosis")), "high note for an empty band");
  ok(/^Low: below the 13% cut, which still catches at least 90%/.test(bandNote("low", emptyBand, "diagnosis")), "low note for an empty band");
  // A risk task talks about an event, not a finding.
  ok(/in this band had the event \(73%\)/.test(bandNote("high", usual, "risk")), "risk tasks say 'the event' in the high note");
  ok(/validation ECGs with the event scored this low/.test(bandNote("low", usual, "risk")), "risk tasks say 'the event' in the low note");
  ok(/without the event/.test(bandNote("high", thresholds(0.004, 0.013), "risk")) && /with the event/.test(bandNote("low", thresholds(0.004, 0.013), "risk")), "risk tasks say 'the event' without counts");
  // With extra digits the note prints the cut the same way as the row.
  ok(/the 35\.7% cut/.test(bandNote("high", usual, "diagnosis", 1)), "note uses the extra digit");

  // ---- the fixed line under the name of a row (rowScope) ----
  // Two parts: "always" holds for any model trained on these datasets; "shipped" quotes test
  // results of one export and is shown only when the loaded metadata is that export. Two rows
  // also start with "No band: too few examples." when the metadata has no cuts for them (the
  // metadata objects of this first block name no tasks, so the sentence is there).
  const shippedMeta = { ...MEASURED_ON, backbone: "any", tasks: [] };
  const otherMeta = { model_name: "dummy-untrained", created_utc: "2026-01-01T00:00:00Z" };
  const sinusLine = (span) =>
    "Only for sinus rhythm ECGs of patients without known atrial fibrillation. Check the rhythm yourself: this row is hidden only when the model flags atrial fibrillation, flutter, or pacing, and that flag can miss. " +
    `On such an ECG the number means nothing. Calibrated to hospital patients who had another ECG at the same hospital ${span} or more later.`;
  const afShipped = "The flag missed about 1 in 7 test ECGs in atrial fibrillation, and likely more on rotated or faint pictures.";
  const lines = {
    omi: [
      "Calibrated to ECGs taken within 24 hours before angiography at one hospital, where about 1 in 10 is an occlusion MI. A high value mostly means that an acute MI is likely, not that the artery is occluded. A low value excludes nothing.",
      "About 6% of the low band test ECGs came with an acute MI (30 of 489).",
    ],
    af_risk_1y: [sinusLine("1 year"), afShipped],
    af_risk_5y: [sinusLine("5 years"), afShipped],
    acute_mi: ["A hospital diagnosis, not an ECG reading. Calibrated to patients sent to angiography (ECGs up to 7 days before it), where about 15% had an acute MI.", ""],
    acute_mi_pattern: [
      "No band: too few examples. The label is rare (about 1 in 130 ECGs), so the percentage stays small even when the pattern is there. A small number does not exclude ST elevation.",
      "Of the 14 labeled test ECGs, 8 scored below 5%. ECGs without the label score about 0.02%.",
    ],
    low_voltage: [
      "No band: too few examples. The label is rare (about 1 in 120 ECGs), so the percentage stays small even when it is there.",
      "The 18 labeled test ECGs scored about 5% (none above 20%). ECGs without the label score about 0.3%.",
    ],
  };
  equal(Object.keys(ROW_SCOPE).sort().join(","), Object.keys(lines).sort().join(","), "rows with a fixed line");
  for (const [key, [always, shipped]] of Object.entries(lines)) {
    // The shipped model: both parts. Any other model: the first part alone.
    equal(rowScope(key, shippedMeta), shipped ? `${always} ${shipped}` : always, `line of ${key} for the model named in MEASURED_ON`);
    equal(rowScope(key, otherMeta), always, `line of ${key} for another model`);
    equal(rowScope(key, { ...MEASURED_ON, created_utc: "2027-01-01T00:00:00Z" }), always, `line of ${key} for a later export under the same name`);
    equal(rowScope(key, { ...MEASURED_ON, model_name: "other" }), always, `line of ${key} for another model name with the same date`);
    equal(rowScope(key, null), always, `line of ${key} without metadata`);
    equal(rowScope(key, {}), always, `line of ${key} for metadata without a name`);
    // Numbers measured on a test split belong in the "shipped" part only.
    ok(!/test ECGs/.test(always), `the part of ${key} that is shown for every model quotes test results: ${always}`);
    ok(!/[\u2013\u2014]/.test(`${always}${shipped}`), `the line of ${key} holds a dash character`);
  }
  // "No band: too few examples." is said only when the loaded metadata has no cuts for the row.
  // A model that stores cuts for it draws a band chip, and the line must not contradict the chip.
  for (const [key, [always, shipped]] of Object.entries(lines)) {
    const said = always.startsWith("No band: too few examples. ");
    equal(said, ["acute_mi_pattern", "low_voltage"].includes(key), `the line of ${key} starts with the sentence about a missing band`);
    const rest = said ? always.slice("No band: too few examples. ".length) : always;
    const withCuts = (model, cuts) => ({ ...model, tasks: [{ key: "other" }, { key, thresholds: cuts }] });
    equal(rowScope(key, withCuts(otherMeta, thresholds(0.004, 0.013))), rest, `line of ${key} for a model that stores cuts for the row`);
    equal(rowScope(key, withCuts(MEASURED_ON, thresholds(0.004, 0.013))), shipped ? `${rest} ${shipped}` : rest, `line of ${key} for the measured model with cuts for the row`);
    equal(rowScope(key, withCuts(otherMeta, null)), always, `line of ${key} for a model without cuts for the row`);
    equal(rowScope(key, withCuts(otherMeta, thresholds(Number.NaN, 0.013))), always, `line of ${key} for a model with a cut that is not a number (no band is drawn)`);
  }
  equal(rowScope("normal_ecg", shippedMeta), "", "a row without a line");
  equal(rowScope("toString", shippedMeta), "", "a key that is a property of every object has no line");
  equal(isMeasuredModel(shippedMeta), true, "isMeasuredModel for the model named in MEASURED_ON");
  equal(isMeasuredModel(otherMeta), false, "isMeasuredModel for another model");
  equal(isMeasuredModel(undefined), false, "isMeasuredModel without metadata");
  ok(typeof MEASURED_ON.model_name === "string" && /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$/.test(MEASURED_ON.created_utc), `MEASURED_ON is ${JSON.stringify(MEASURED_ON)}`);

  // ---- details of an opened row ----
  const details = bandDetails(usual, "diagnosis");
  equal(details.bands.map((b) => b.name).join(","), "low,intermediate,high", "three bands");
  equal(details.bands[0].range, "below 13%", "low range");
  equal(details.bands[1].range, "13% to below 36%", "intermediate range");
  equal(details.bands[2].range, "36% or above", "high range");
  equal(details.bands[2].counts[0], "Validation: 508 of 692 ECGs had the finding (73%)", "validation count line");
  equal(details.bands[2].counts[1], "Test: 331 of 474 ECGs had the finding (70%)", "test count line");
  // Rates come from the held-out test split when it exists, and the text says so.
  equal(details.cuts[0], "13% cut: sensitivity 87%, specificity 70%", "rates at the lower cut are test rates");
  equal(details.cuts[1], "36% cut: sensitivity 66%, specificity 89%", "rates at the upper cut are test rates");
  ok(/held-out test data \(504 ECGs with the finding, 1,257 without\)/.test(details.source) && /not used to choose the cuts/.test(details.source), `source: ${details.source}`);
  // Without a test block: validation rates, named as such and called optimistic.
  const valOnly = bandDetails({ ...usual, test: null }, "diagnosis");
  equal(valOnly.cuts[0], "13% cut: sensitivity 90%, specificity 60%", "validation rates at the lower cut");
  ok(/validation data \(739 ECGs with the finding, 1,842 without\)/.test(valOnly.source) && /optimistic/.test(valOnly.source), `source without test: ${valOnly.source}`);
  equal(valOnly.bands[2].counts.length, 1, "no test count line without a test block");
  // Inverted thresholds: the lower cut is the 90% specificity point, and its rates go with it.
  const inv = bandDetails(inverted, "diagnosis");
  equal(inv.cuts[0], "22% cut: sensitivity 70%, specificity 90%", "inverted: lower cut is spec90");
  equal(inv.cuts[1], "41% cut: sensitivity 90%, specificity 60%", "inverted: upper cut is sens90");
  equal(inv.bands[0].counts.length, 0, "no count lines without band counts");
  // Missing rates print as n/a.
  const holes = bandDetails({ ...usual, test: { sens90: { sensitivity: null, specificity: 0.7 }, spec90: { sensitivity: 0.6 } } }, "diagnosis");
  equal(holes.cuts[0], "13% cut: sensitivity n/a, specificity 70%", "missing sensitivity prints n/a");
  equal(holes.cuts[1], "36% cut: sensitivity 60%, specificity n/a", "missing specificity prints n/a");
  // Equal cuts: there is no intermediate band to describe.
  equal(bandDetails(thresholds(0.3, 0.3), "diagnosis").bands.map((b) => b.name).join(","), "low,high", "equal cuts have two bands");
  equal(bandDetails(null, "diagnosis"), null, "no details without thresholds");
  // An empty band is said to be empty, not shown as 0 of 0.
  const empty = bandDetails({ ...usual, test: null, bands: { ...usual.bands, intermediate: { n: 0, n_pos: 0 } } }, "diagnosis");
  equal(empty.bands[1].counts[0], "Validation: no ECG in this band", "empty band");
  return count;
}

/**
 * The model in web/model/ against the row lines of web/format.js. Some lines quote test
 * results of one export (the "shipped" parts of ROW_SCOPE). They may only be printed for that
 * export, so MEASURED_ON must name the model that is shipped. Also checks the counts of those
 * lines that the metadata itself holds, and the two band sentences of the occlusion MI row.
 *
 * `fail` is called with a message for every failed check.
 * @returns {number} how many checks ran
 */
export function runShippedModelTests(fail) {
  let count = 0;
  const equal = (got, want, what) => {
    count++;
    if (got !== want) fail(`${what}: got ${JSON.stringify(got)}, expected ${JSON.stringify(want)}`);
  };
  const path = fileURLToPath(new URL("../model/model_meta.json", import.meta.url));
  let meta;
  try {
    meta = JSON.parse(readFileSync(path, "utf8"));
  } catch (err) {
    fail(`web/model/model_meta.json could not be read (${err.message}). The row lines of web/format.js cannot be checked against the shipped model.`);
    return count + 1;
  }
  count++;
  if (!isMeasuredModel(meta)) {
    fail(
      `web/model/model_meta.json is the model "${meta.model_name}" created ${meta.created_utc}, but the row lines in web/format.js quote test results of ` +
        `"${MEASURED_ON.model_name}" created ${MEASURED_ON.created_utc} (MEASURED_ON). The page does not print those numbers for this model. ` +
        'After a new export: measure the numbers again, rewrite the "shipped" parts of ROW_SCOPE, and set MEASURED_ON to the new file.',
    );
    return count; // the checks below describe the export named in MEASURED_ON
  }
  const tasks = Object.fromEntries(meta.tasks.map((t) => [t.key, t]));
  // Every row with a line is a row of this model.
  for (const key of Object.keys(ROW_SCOPE)) equal(tasks[key]?.trained === true, true, `the row "${key}" has a fixed line and is a trained task of the shipped model`);
  // The line as the page prints it for this file: all parts. The two rows that say "No band"
  // have no cuts in the shipped model, and every other row with a line has cuts.
  for (const [key, parts] of Object.entries(ROW_SCOPE)) {
    equal(rowScope(key, meta), [parts.noBand, parts.always, parts.shipped].filter(Boolean).join(" "), `the line of "${key}" for the shipped model`);
    equal(tasks[key]?.thresholds === null, Boolean(parts.noBand), `the row "${key}" of the shipped model has no cuts, and its line says "No band"`);
  }
  // Counts in the lines that the metadata holds.
  const pattern = tasks.acute_mi_pattern?.metrics?.test_clean ?? {};
  equal(`${pattern.n_pos} labeled, about 1 in ${Math.round(pattern.n / pattern.n_pos / 10) * 10}`, "14 labeled, about 1 in 130", "acute MI pattern, test split of the shipped model");
  const voltage = tasks.low_voltage?.metrics?.test_clean ?? {};
  equal(`${voltage.n_pos} labeled, about 1 in ${Math.round(voltage.n / voltage.n_pos / 10) * 10}`, "18 labeled, about 1 in 120", "low QRS voltage, test split of the shipped model");
  equal(tasks.omi?.thresholds?.test?.bands?.low?.n, 489, "occlusion MI, test ECGs in the low band of the shipped model");
  const share = (t) => t.n_pos / Object.values(t.bands).reduce((sum, b) => sum + b.n, 0);
  equal(Math.round(share(tasks.omi.thresholds) * 100), 11, "occlusion MI, percent of the validation ECGs with the label (the line says about 1 in 10)");
  equal(Math.round(share(tasks.acute_mi.thresholds) * 100), 15, "acute MI, percent of the validation ECGs with the diagnosis (the line says about 15%)");
  // The two band sentences of the occlusion MI row, from the shipped thresholds.
  equal(
    bandNote("low", tasks.omi.thresholds, tasks.omi.kind),
    "Low: below the 6.1% cut. 8 of the 82 validation ECGs with the finding scored this low, and they are 8 of the 449 ECGs in this band (1.8%). Low is not a rule-out.",
    "low note of the occlusion MI row of the shipped model",
  );
  equal(
    bandNote("high", tasks.omi.thresholds, tasks.omi.kind),
    "High: at or above the 25% cut. 47 of the 112 validation ECGs in this band had the finding (42%), 65 did not. High is not a rule-in.",
    "high note of the occlusion MI row of the shipped model",
  );
  // "30 of 489" comes from the export report (omi_by_acute_mi), when the report of this export is there.
  const reportPath = fileURLToPath(new URL("../../reports/export_report.json", import.meta.url));
  if (existsSync(reportPath)) {
    const report = JSON.parse(readFileSync(reportPath, "utf8"));
    const low = report.omi_by_acute_mi?.test?.bands?.low;
    if (report.model_name === MEASURED_ON.model_name && low) {
      equal(`${low.n_acute_mi} of ${low.n}`, "30 of 489", "acute MI among the test ECGs of the occlusion MI low band (reports/export_report.json)");
      equal(Math.round((low.n_acute_mi / low.n) * 100), 6, "the same as a percentage (the line says about 6%)");
    }
  }
  return count;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  let failures = 0;
  const fail = (message) => {
    failures++;
    console.error(`FAIL ${message}`);
  };
  const count = runUnitTests(fail);
  const shipped = runShippedModelTests(fail);
  if (failures) {
    console.error(`${failures} of ${count + shipped} checks failed`);
    process.exit(1);
  }
  console.log(`OK: ${count} checks, and ${shipped} checks of the row lines against web/model/model_meta.json`);
}
