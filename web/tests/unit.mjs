/**
 * Unit tests for web/format.js (number formatting and band texts). No browser, no Python.
 *
 *   node web/tests/unit.mjs
 *
 * preprocess_parity.mjs runs the same checks through runUnitTests(), so they are part of the
 * standard test run.
 */
import { fileURLToPath } from "node:url";

import {
  bandCuts,
  bandDetails,
  bandNote,
  extraDigits,
  formatCount,
  formatCut,
  formatMetric,
  formatProbability,
  formatRate,
  formatShare,
} from "../format.js";
import { riskBand } from "../meta.js";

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
  for (let i = 0; i < 20000; i++) {
    const scale = [1, 0.1, 0.01][i % 3];
    const c = random() * scale;
    // Half of the probabilities sit within 0.6 percentage points of the cut, where rounding bites.
    const p = Math.min(1, Math.max(0, i % 2 ? random() * scale : c + (random() - 0.5) * 0.012 * scale));
    const cuts = [c, Math.min(1, c + random() * 0.3)];
    const extra = extraDigits(p, cuts);
    if (extra > 0) needed++;
    const shownP = formatProbability(p, extra);
    for (const cut of cuts) {
      const shownCut = Number.parseFloat(formatCut(cut, extra));
      const value = shownP.startsWith("<") ? 0.05 : shownP.startsWith(">") ? 99.95 : Number.parseFloat(shownP);
      if (p < cut ? !(value < shownCut) : !(value >= shownCut)) wrongOrder++;
    }
  }
  equal(wrongOrder, 0, "printed percentage and printed cut in the wrong order (20000 random cases)");
  ok(needed > 100, `the random cases should include many that need an extra digit, found ${needed}`);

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

  const high = bandNote("high", usual, "diagnosis");
  ok(/^High: at or above the 36% cut/.test(high), `high note names the cut: ${high}`);
  ok(/flags at most 10% of validation ECGs without the finding/.test(high), `high note says what the cut does: ${high}`);
  ok(/508 of 692 had the finding \(73%\)/.test(high), `high note gives the validation count: ${high}`);
  const low = bandNote("low", usual, "diagnosis");
  ok(/^Low: below the 13% cut/.test(low) && /catches at least 90%/.test(low) && /73 of 1,388 had the finding \(5\.3%\)/.test(low), `low note: ${low}`);
  const mid = bandNote("intermediate", usual, "diagnosis");
  ok(/between the 13% cut and the 36% cut/.test(mid) && /158 of 501 validation ECGs had the finding \(32%\)/.test(mid), `intermediate note: ${mid}`);
  equal(bandNote(null, usual, "diagnosis"), "", "no note without a band");
  equal(bandNote("high", null, "diagnosis"), "", "no note without thresholds");

  // A rare finding: "High" next to 1.9% must say how few ECGs in that band had the finding.
  const rare = thresholds(0.00415, 0.01285, { bands: { low: { n: 1531, n_pos: 2 }, intermediate: { n: 413, n_pos: 3 }, high: { n: 236, n_pos: 21 } } });
  equal(riskBand(0.019, rare), "high", "a probability of 1.9% is in the high band of a rare finding");
  const rareHigh = bandNote("high", rare, "diagnosis");
  ok(/at or above the 1\.3% cut/.test(rareHigh) && /21 of 236 had the finding \(8\.9%\)/.test(rareHigh), `rare high note: ${rareHigh}`);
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

  // Without band counts (an older export) the note says in words that High is not "likely".
  const noCounts = bandNote("high", thresholds(0.004, 0.013), "diagnosis");
  ok(/High does not mean that the finding is likely/.test(noCounts), `high note without counts: ${noCounts}`);
  // A risk task talks about an event, not a finding.
  ok(/without the event/.test(bandNote("high", usual, "risk")) && /had the event/.test(bandNote("high", usual, "risk")), "risk tasks say 'the event'");
  // With extra digits the note prints the cut the same way as the row.
  ok(/the 35\.7% cut/.test(bandNote("high", usual, "diagnosis", 1)), "note uses the extra digit");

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

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  let failures = 0;
  const count = runUnitTests((message) => {
    failures++;
    console.error(`FAIL ${message}`);
  });
  if (failures) {
    console.error(`${failures} of ${count} checks failed`);
    process.exit(1);
  }
  console.log(`OK: ${count} checks`);
}
