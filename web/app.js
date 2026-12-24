/**
 * ECG image model web app.
 *
 * Default mode: the image is decoded, preprocessed (preprocess.js), and run through the ONNX
 * model with onnxruntime-web (WebAssembly) entirely on this device.
 * With ?server=1 the original file is posted to /api/predict instead and the same result
 * object is rendered, for old devices and for parity tests.
 * ?threads=N caps the WebAssembly thread count (default: up to 4, and always 1 when the page
 * is not cross-origin isolated).
 *
 * Every result carries an "input" object (see ecgai/meta.py). When input.usable is false (the
 * image is blank, or the input check did not recognise a 12-lead ECG page) the rows are drawn
 * without percentages and bands, and the page says why.
 *
 * Every prediction carries "applies" (see ecgai/meta.py). A row with applies false (a new AF
 * estimate on an ECG that the model reads as atrial fibrillation, flutter or paced rhythm) is
 * drawn without percentage, band and bar, with a note that says why, and is left out of the
 * summary for screen readers.
 *
 * Sample ECGs: when samples/samples.json is there, the page shows a row of buttons under the
 * upload box. A click downloads that picture from this site and hands it to the same code as a
 * pasted image. Without the file the row stays hidden.
 *
 * After every run, window.__ecgLast holds {inputChecksum, inputMean, logits, response, ...}
 * for automated tests.
 */
import {
  bandCuts,
  bandDetails,
  bandNote,
  extraDigits,
  formatCount,
  formatCut,
  formatMetric,
  formatProbability,
  isNumber,
} from "./format.js";
import { APPLIES_NOTE, SINUS_ONLY_TASKS, predictResponse, validateMeta } from "./meta.js";
import { ImageInputError, preprocessBlob, specFromDict } from "./preprocess.js";

// Tells startup-check.js that the scripts of the app loaded and ran.
document.documentElement.dataset.app = "started";

const MAX_FILE_BYTES = 15 * 1024 * 1024; // same limit as the server
// Same wording as the server (ecgai/serve/app.py NON_FINITE_ERROR).
const NON_FINITE_ERROR = "The model returned a non-finite output for this image.";
const PARAMS = new URLSearchParams(location.search);
const SERVER_MODE = PARAMS.get("server") === "1";
// ?threads=N caps the number of WebAssembly threads (for troubleshooting and benchmarks).
const THREAD_CAP = Math.max(1, Math.trunc(Number(PARAMS.get("threads"))) || 4);
const GROUPS = ["target", "finding"];
const BAND_LABEL = { low: "Low", intermediate: "Intermediate", high: "High" };
// Labels where a high probability is reassuring, so the "high" chip is not drawn as a warning.
const BENIGN_WHEN_HIGH = new Set(["normal_ecg"]);
// One fixed line under the name of a row: what the estimate is for. Shown with and without a result.
const SINUS_SCOPE = "Applies to sinus rhythm ECGs of patients without known atrial fibrillation.";
const ROW_SCOPE = {
  omi: "Calibrated to patients sent to angiography, where about 1 in 10 ECGs is an occlusion MI. A high value mostly means that an acute MI is likely.",
  ...Object.fromEntries(SINUS_ONLY_TASKS.map((key) => [key, SINUS_SCOPE])),
};
// The note of a row whose estimate does not apply to this ECG ("applies": false in the result).
const NOT_SHOWN_NOTE = `Not shown. ${APPLIES_NOTE}`;
const ACCESS_LABEL = {
  open: "Open access",
  restricted_dua: "Restricted (signed data use agreement)",
  credentialed: "Credentialed access",
};

const $ = (id) => document.getElementById(id);

/** An error whose message is already worded for the user. */
class UserError extends Error {}

const state = {
  meta: null,
  spec: null,
  ort: null, // the onnxruntime-web module, loaded on demand in browser mode
  session: null,
  threads: 1,
  file: null, // the image on screen
  inputSeq: 0, // counts the images handed to handleFile and the sample downloads that were started
  rotation: 0, // degrees clockwise chosen with the rotate button, for the image on screen
  shown: null, // {response, forced} of the result on screen; forced = "show estimates anyway" was used
  ready: null, // promise that resolves when metadata (and the model, in browser mode) is loaded
  startError: null, // message shown when loading failed; no image can be analyzed then
  runId: 0,
  queue: Promise.resolve(),
  openRows: new Set(),
  previewUrl: null,
};

// ---------------------------------------------------------------------------------------
// Small DOM helpers
// ---------------------------------------------------------------------------------------

/** Create an element. Text is always set with textContent, never as HTML. */
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value == null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.filter((c) => c != null));
  return node;
}

function setState(name, text) {
  document.documentElement.dataset.state = name;
  $("status-text").textContent = text;
}

function showError(message) {
  const box = $("error");
  box.textContent = message;
  box.hidden = false;
}

function clearError() {
  $("error").hidden = true;
  $("error").textContent = "";
}

function announce(text) {
  $("announcer").textContent = text;
}

// ---------------------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------------------

function formatMs(ms) {
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
}

function formatBytes(n) {
  return n >= 1024 * 1024 ? `${(n / (1024 * 1024)).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`;
}

function formatDate(utc) {
  const d = new Date(utc);
  return Number.isNaN(d.getTime()) ? String(utc ?? "") : `${d.toISOString().slice(0, 10)} (UTC)`;
}

/** Plain names of the evaluation sets the exporter writes (ecgai/train/export.py). */
const CONDITION_NAMES = {
  val_clean: "Validation, clean pages",
  val_photo: "Validation, simulated photos",
  test_clean: "Test, clean pages",
  test_photo: "Test, simulated photos",
  test_varied: "Test, varied pages (rare layouts, gains and speeds)",
};

/**
 * Name of a metric condition. Known names get their plain text, "test_clean_<dataset>" becomes
 * "Test, clean pages, <dataset name> only", and anything else is shown as words ("val_photo" to
 * "Val photo"), because condition names are free text.
 */
function humanize(key) {
  const name = String(key);
  if (Object.hasOwn(CONDITION_NAMES, name)) return CONDITION_NAMES[name];
  if (name.startsWith("test_clean_")) return `Test, clean pages, ${datasetName(name.slice("test_clean_".length))} only`;
  const s = name.replace(/[_-]+/g, " ").trim();
  return s.charAt(0).toUpperCase() + s.slice(1);
}

function datasetName(key) {
  const d = (state.meta?.datasets ?? []).find((x) => x.key === key);
  return d?.name ?? key;
}

// ---------------------------------------------------------------------------------------
// Results rendering (driven by the predict_response object in every mode)
// ---------------------------------------------------------------------------------------

function metricsTable(metrics) {
  const entries = Object.entries(metrics ?? {}).filter(([, m]) => m && typeof m === "object");
  if (!entries.length) return el("p", { class: "hint", text: "No performance metrics were stored for this task." });
  const head = el("tr", {}, ...["Evaluation set", "AUROC (interval)", "AUPRC", "ECGs", "Positives"].map((h) => el("th", { scope: "col", text: h })));
  const rows = entries.map(([condition, m]) => {
    // A value that could not be computed is stored as null and printed as "n/a", never as 0.
    let auroc = formatMetric(m.auroc);
    if (isNumber(m.auroc_lo) && isNumber(m.auroc_hi)) {
      auroc += ` (${formatMetric(m.auroc_lo)} to ${formatMetric(m.auroc_hi)})`;
    }
    // data-label feeds the stacked layout used on narrow screens (see styles.css).
    return el(
      "tr",
      {},
      el("th", { scope: "row", text: humanize(condition) }),
      el("td", { text: auroc, "data-label": "AUROC (interval)" }),
      el("td", { text: formatMetric(m.auprc), "data-label": "AUPRC" }),
      el("td", { text: formatCount(m.n), "data-label": "ECGs" }),
      el("td", { text: formatCount(m.n_pos), "data-label": "Positives" }),
    );
  });
  return el(
    "div",
    { class: "table-wrap" },
    el("table", {}, el("caption", { text: "Performance on evaluation data" }), el("thead", {}, head), el("tbody", {}, ...rows)),
  );
}

/** The "Bands" and "Cuts" entries of an opened row. `extra` keeps the digits in step with the row. */
function bandEntries(p, extra) {
  const details = bandDetails(p.thresholds, p.kind, extra);
  if (!details) {
    return [
      el("dt", { text: "Bands" }),
      el("dd", { text: "No thresholds were stored for this task (too few validation examples), so no band is shown." }),
    ];
  }
  const bands = el(
    "ul",
    { class: "band-list" },
    ...details.bands.map((b) =>
      el("li", { "data-band": b.name }, el("strong", { text: `${b.label}: ` }), `${b.range}.`, ...b.counts.map((c) => el("span", { class: "band-count", text: `${c}.` }))),
    ),
  );
  const cuts = el("ul", { class: "band-list" }, ...details.cuts.map((c) => el("li", { text: `${c}.` })), el("li", { class: "cut-source", text: details.source }));
  return [el("dt", { text: "Bands" }), el("dd", {}, bands), el("dt", { text: "Cuts" }), el("dd", {}, cuts)];
}

function rowDetails(p, extra) {
  const sources = (p.train_sources ?? []).map(datasetName);
  return el(
    "div",
    { class: "row-details" },
    el("p", { text: p.description }),
    el(
      "dl",
      {},
      el("dt", { text: "Type" }),
      el("dd", { text: p.kind === "risk" ? "Risk of a future event" : "Condition or finding present at the time of the ECG" }),
      ...bandEntries(p, extra),
      el("dt", { text: "Training data" }),
      el("dd", { text: sources.length ? sources.join(", ") : "Not recorded" }),
    ),
    metricsTable(p.metrics),
  );
}

/**
 * One prediction row. Without a value the row shows only the name: `p.probability` is null in
 * the idle state (no image yet), and `withhold` hides the values of an image that is not usable.
 * A row whose estimate does not apply to this ECG (`p.applies` is false) takes the same path:
 * no percentage, no band, and no bar, with NOT_SHOWN_NOTE in place of the band sentence.
 */
function buildRow(p, withhold) {
  const notApplicable = !withhold && p.applies === false && isNumber(p.probability);
  const hasValue = !withhold && !notApplicable && isNumber(p.probability);
  const band = hasValue ? p.band : null;
  const li = el("li", { class: "row", "data-key": p.key, "data-band": band ?? "" });
  if (band) li.classList.add(`band-${band}`);
  if (BENIGN_WHEN_HIGH.has(p.key)) li.classList.add("benign");
  if (notApplicable) li.dataset.applies = "false";
  // The scope line would repeat the note of a row that is not shown.
  const scope = !notApplicable && Object.hasOwn(ROW_SCOPE, p.key) ? ROW_SCOPE[p.key] : "";
  if (scope) li.classList.add("has-scope");

  const cuts = bandCuts(p.thresholds);
  const cutValues = cuts ? [...new Set([cuts.lo.value, cuts.hi.value])] : [];
  // More decimals when the usual rounding would print the probability on the wrong side of a cut.
  const extra = hasValue ? extraDigits(p.probability, cutValues) : 0;

  const fill = el("span", { class: "bar-fill" });
  // Set through the CSSOM (not a style attribute) so a strict Content-Security-Policy allows it.
  fill.style.width = hasValue ? `${Math.max(0, Math.min(100, p.probability * 100))}%` : "0%";
  const bar = el("span", { class: "bar", "aria-hidden": "true", hidden: notApplicable }, fill);
  for (const x of cutValues) {
    const tick = el("span", { class: "tick" });
    tick.style.left = `${Math.max(0, Math.min(100, x * 100))}%`;
    bar.append(tick);
  }

  const note = notApplicable ? NOT_SHOWN_NOTE : band ? bandNote(band, p.thresholds, p.kind, extra) : "";
  const summary = el(
    "summary",
    {},
    el("span", { class: "chevron", "aria-hidden": "true" }),
    el("span", { class: "row-name", text: p.name }),
    band ? el("span", { class: "chip", text: BAND_LABEL[band] ?? band }) : null,
    el("span", { class: "row-pct", text: hasValue ? formatProbability(p.probability, extra) : "" }),
    // The note of a row that is not shown already says so in words.
    hasValue || notApplicable ? null : el("span", { class: "visually-hidden", text: withhold ? "estimate not shown" : "no result yet" }),
    scope ? el("span", { class: "row-scope", text: scope }) : null,
    bar,
    note ? el("span", { class: "row-note", text: note }) : null,
  );
  const details = el("details", {}, summary, rowDetails(p, extra));
  details.open = state.openRows.has(p.key);
  details.addEventListener("toggle", () => {
    if (details.open) state.openRows.add(p.key);
    else state.openRows.delete(p.key);
  });
  li.append(details);
  return li;
}

/**
 * Render a predict_response object. Used for results from the browser model, results from the
 * server, and (with probabilities set to null) the idle list shown before any image.
 * With `withhold` the rows are drawn without percentages and bands.
 */
function renderResults(response, withhold = false) {
  for (const group of GROUPS) {
    const list = $(`rows-${group}`);
    const items = response.predictions.filter((p) => p.group === group);
    list.replaceChildren(...items.map((p) => buildRow(p, withhold)));
    if (!items.length) {
      list.append(el("li", { class: "row" }, el("p", { class: "hint row-empty", text: "This model has no trained task in this group." })));
    }
  }
  const unavailable = [...response.unavailable].sort((a, b) => GROUPS.indexOf(a.group) - GROUPS.indexOf(b.group));
  $("rows-unavailable").replaceChildren(
    ...unavailable.map((u) =>
      el(
        "li",
        { "data-key": u.key },
        el(
          "span",
          { class: "unavailable-name" },
          u.name,
          el("span", { class: "unavailable-tag", text: u.group === "target" ? "clinical target" : "ECG finding" }),
        ),
        el("span", { text: u.description }),
      ),
    ),
  );
  $("unavailable-block").hidden = unavailable.length === 0;
}

/** The response shape with no probabilities, used before the first image. */
function idleResponse(meta) {
  const response = predictResponse(meta, new Float32Array(meta.tasks.length));
  for (const p of response.predictions) {
    p.probability = null;
    p.band = null;
    p.applies = true; // nothing was computed yet, so no rule can have fired
    delete p.applies_note;
  }
  return response;
}

/**
 * The summary for screen readers. Rows that do not apply to this ECG ("applies": false) are
 * counted as not shown and are never named in a band.
 */
function summarize(response) {
  const shown = response.predictions.filter((p) => p.applies !== false);
  const names = (band) => shown.filter((p) => p.band === band).map((p) => p.name);
  const high = names("high");
  const mid = names("intermediate");
  const left = response.predictions.length - shown.length;
  let text = `Analysis complete, ${shown.length} estimates.`;
  if (high.length) text += ` High band: ${high.join("; ")}.`;
  if (mid.length) text += ` Intermediate band: ${mid.join("; ")}.`;
  if (left) text += ` ${left} ${left === 1 ? "estimate is" : "estimates are"} not shown, because ${left === 1 ? "it does" : "they do"} not apply to this ECG.`;
  return text;
}

// ---------------------------------------------------------------------------------------
// Input check: what the page says when the image is not usable
// ---------------------------------------------------------------------------------------

const INPUT_NOTES = {
  blank: {
    title: "This image looks blank.",
    text:
      "The picture the model received has almost no contrast, so no estimates are shown. " +
      "A picture with very low contrast is treated the same way, for example thin colored lines on a dark screen. " +
      "Check the preview. A tighter crop around the ECG, or a photo with more contrast, usually passes.",
  },
  notEcg: {
    title: "This does not look like a full 12-lead ECG page.",
    text:
      "No estimates are shown, because the model only knows complete, upright 12-lead ECG pages. " +
      "If the page lies on its side or is upside down, turn it with the Rotate button under your image. " +
      "This check was trained on generated examples and can be wrong on unusual real pages.",
  },
  forced: {
    title: "This does not look like a full 12-lead ECG page.",
    text: "The estimates below are shown because you asked for them. They mean nothing if the image is not a complete, upright 12-lead ECG page.",
  },
};

/** Which note applies to an "input" object: "blank", "notEcg", "forced", or null when the image is usable. */
function inputNoteKind(input, forced) {
  if (!input || input.usable) return null;
  if (input.blank) return "blank"; // a blank image is never shown with numbers
  return forced ? "forced" : "notEcg";
}

function showInputNote(kind) {
  const note = $("input-note");
  note.hidden = kind == null;
  note.dataset.kind = kind ?? "";
  $("input-note-title").textContent = kind ? INPUT_NOTES[kind].title : "";
  $("input-note-text").textContent = kind ? INPUT_NOTES[kind].text : "";
  $("show-anyway").hidden = kind !== "notEcg";
}

/** Draw state.shown: the rows, the note about the input, and the hint. */
function renderShown() {
  const { response, forced } = state.shown;
  const kind = inputNoteKind(response.input, forced);
  const withhold = kind === "blank" || kind === "notEcg";
  $("results-panel").classList.toggle("is-idle", withhold);
  renderResults(response, withhold);
  showInputNote(kind);
  $("results-hint").hidden = true;
  if (withhold) announce(`${INPUT_NOTES[kind].title} No estimates are shown.`);
  else announce((kind === "forced" ? "Estimates shown although the image does not look like a 12-lead ECG page. " : "") + summarize(response));
}

/**
 * Back to the list without numbers. Called as soon as a new image is accepted, so that the
 * numbers of the previous image never stand next to the new picture, also when the new run
 * fails. Before the metadata has loaded there is nothing on screen to reset.
 */
function resetResults() {
  state.shown = null;
  if (!state.meta) return;
  $("run-info").textContent = "";
  showInputNote(null);
  announce("");
  clearModelInput("");
  $("results-panel").classList.add("is-idle");
  renderResults(idleResponse(state.meta));
  $("results-hint").hidden = false;
}

// ---------------------------------------------------------------------------------------
// Metadata-driven page sections
// ---------------------------------------------------------------------------------------

function renderAbout(meta) {
  const shown = meta.tasks.filter((t) => t.group !== "aux" && t.trained).length;
  const missing = meta.tasks.filter((t) => t.group !== "aux" && !t.trained).length;
  const check = meta.input_check;
  const checkTrained = check && meta.tasks.some((t) => t.key === check.task && t.trained);
  let checkText = "None. This model cannot tell whether an image is an ECG page, so it shows estimates for any picture.";
  if (checkTrained) {
    checkText = "The model first decides whether the image is a full 12-lead ECG page and shows estimates only if it is.";
    if (isNumber(check.ecg_pass_rate) && isNumber(check.non_ecg_reject_rate)) {
      const pct = (x) => `${(x * 100).toFixed(1)}%`;
      checkText +=
        ` On its evaluation images it accepted ${pct(check.ecg_pass_rate)} of ${formatCount(check.n_ecg)} ECG pages` +
        ` and turned away ${pct(check.non_ecg_reject_rate)} of ${formatCount(check.n_non_ecg)} other images.`;
    }
    checkText += " The other images were generated examples, so real pictures can be judged wrongly.";
  }
  const facts = [
    ["Model", meta.model_name],
    ["Created", formatDate(meta.created_utc)],
    ["Backbone", meta.backbone],
    ["Input", `${state.spec.width} x ${state.spec.height} grayscale, aspect ratio kept (letterboxed)`],
    ["Input check", checkText],
    ["Estimates", `${shown} shown, ${missing} not available`],
    ["Runs", SERVER_MODE ? "On this site's server (server mode)" : `In your browser (WebAssembly, ${state.threads} ${state.threads === 1 ? "thread" : "threads"})`],
  ];
  // Each label and value pair sits in its own wrapper so the pair stays together in the grid.
  $("about-facts").replaceChildren(
    ...facts.map(([k, v]) =>
      el("div", { class: k === "Input check" ? "fact fact-wide" : "fact" }, el("dt", { text: k }), el("dd", { text: v, "data-fact": k.toLowerCase() })),
    ),
  );
  $("about-notes").textContent = meta.notes ?? "";
  $("about-notes").hidden = !meta.notes;

  const datasets = meta.datasets ?? [];
  $("datasets-title").hidden = datasets.length === 0;
  $("about-datasets").replaceChildren(
    ...datasets.map((d) => {
      const isWebUrl = typeof d.url === "string" && /^https:\/\//.test(d.url);
      const name = isWebUrl
        ? el("a", { class: "dataset-name", href: d.url, target: "_blank", rel: "noopener noreferrer", text: d.name ?? d.key })
        : el("span", { class: "dataset-name", text: d.name ?? d.key });
      const lines = [];
      if (d.license) lines.push(`License: ${d.license}`);
      if (d.access) lines.push(`Access: ${ACCESS_LABEL[d.access] ?? d.access}`);
      if (d.n_train != null) lines.push(`Training ECGs: ${formatCount(d.n_train)}`);
      return el(
        "li",
        {},
        name,
        ...lines.map((text) => el("span", { class: "dataset-meta", text })),
        d.citation ? el("span", { text: d.citation }) : null,
        d.note ? el("span", { class: "dataset-meta", text: d.note }) : null,
      );
    }),
  );
}

function renderMeta(meta) {
  if (meta.disclaimer) $("disclaimer").textContent = meta.disclaimer;
  $("placeholder-notice").hidden = !/dummy|untrained|placeholder/i.test(meta.model_name ?? "");
  renderAbout(meta);
  $("results-panel").classList.add("is-idle");
  renderResults(idleResponse(meta));
}

// ---------------------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------------------

async function fetchJson(url) {
  const res = await fetch(url, { cache: "no-cache" });
  if (!res.ok) throw new Error(`Could not load ${url} (HTTP ${res.status}).`);
  return res.json();
}

/** Download a file with progress reporting. */
async function fetchBytes(url, onProgress) {
  const res = await fetch(url, { cache: "no-cache" });
  if (!res.ok) throw new Error(`Could not load ${url} (HTTP ${res.status}).`);
  const total = Number(res.headers.get("content-length")) || 0;
  if (!res.body) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onProgress(received, total);
  }
  const out = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.length;
  }
  return out;
}

async function loadModel(meta) {
  // The runtime is loaded here, not with a static import at the top of the file, so that a
  // missing or blocked runtime file gives a readable message instead of a page that never
  // starts, and so that server mode does not download it at all.
  let ort;
  try {
    ort = await import("./vendor/ort/ort.wasm.min.mjs");
  } catch (err) {
    console.error(err);
    throw new Error("the model runtime (vendor/ort/ort.wasm.min.mjs) could not be loaded");
  }
  state.ort = ort;
  ort.env.logLevel = "error";
  ort.env.wasm.wasmPaths = new URL("vendor/ort/", document.baseURI).href;
  // Threads need SharedArrayBuffer, which browsers expose only on cross-origin isolated pages.
  // Half the logical cores (at most 4) is onnxruntime-web's own default: logical cores are
  // often hyperthreads, and oversubscribing them makes inference slower, not faster.
  const cores = navigator.hardwareConcurrency || 1;
  state.threads = globalThis.crossOriginIsolated === true ? Math.max(1, Math.min(THREAD_CAP, Math.ceil(cores / 2))) : 1;
  ort.env.wasm.numThreads = state.threads;

  const bytes = await fetchBytes("model/model.onnx", (received, total) => {
    setState("loading", total ? `Loading model, ${formatBytes(received)} of ${formatBytes(total)}` : `Loading model, ${formatBytes(received)}`);
  });
  setState("loading", "Preparing model");
  let session;
  try {
    session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  } catch (err) {
    console.error(err);
    // The runtime's own message is a long internal trace; say what is wrong in plain words.
    const external = /external data/i.test(String(err?.message ?? err));
    throw new Error(
      external
        ? "model.onnx keeps its weights in a separate data file. It must be exported as a single file"
        : "this browser could not start the model (WebAssembly runtime error)",
    );
  }
  if (!session.inputNames.includes(meta.input_name) || !session.outputNames.includes(meta.output_name)) {
    throw new Error(`The model file does not match its metadata (expected input "${meta.input_name}" and output "${meta.output_name}").`);
  }
  state.session = session;
}

async function init() {
  // When this file arrived very late, startup-check.js has already said that the app could
  // not start. It starts now, so that message goes away.
  clearError();
  if (SERVER_MODE) {
    $("privacy-text").textContent =
      "Server mode: your image is sent to this site's server for processing. The server keeps it in memory only and does not store or log it.";
  }
  setState("loading", "Loading model");
  const meta = await fetchJson(SERVER_MODE ? "api/meta" : "model/model_meta.json");
  validateMeta(meta);
  state.meta = meta;
  state.spec = specFromDict(meta.preprocess);
  renderMeta(meta);
  if (!SERVER_MODE) {
    await loadModel(meta);
    renderAbout(meta); // thread count is known now
  }
  setState("ready", SERVER_MODE ? "Ready (server mode)" : "Ready");
}

// ---------------------------------------------------------------------------------------
// Inference
// ---------------------------------------------------------------------------------------

async function runInBrowser(pre) {
  const input = new state.ort.Tensor("float32", pre.tensor, pre.shape);
  const output = await state.session.run({ [state.meta.input_name]: input });
  const logits = Array.from(output[state.meta.output_name].data);
  // Same rule and same words as the server: one bad logit fails the whole run. Nothing is
  // shown, because a model that returns NaN for one task cannot be trusted for the others.
  if (!logits.every(Number.isFinite)) throw new UserError(NON_FINITE_ERROR);
  return { logits, response: predictResponse(state.meta, logits, pre.blank) };
}

async function runOnServer(file, rotation) {
  const form = new FormData();
  form.append("image", file, file.name || "ecg");
  const res = await fetch(`api/predict?debug=1&rotate=${rotation}`, { method: "POST", body: form });
  let body = null;
  try {
    body = await res.json();
  } catch {
    // not JSON; handled below
  }
  if (!res.ok || !body) {
    const detail = body && typeof body.detail === "string" ? body.detail : `The server answered with HTTP ${res.status}.`;
    throw new UserError(detail);
  }
  const { debug, ...response } = body;
  return { logits: debug?.logits ?? [], response, debug };
}

function drawModelInput(pre) {
  const canvas = $("preview-model");
  canvas.width = state.spec.width;
  canvas.height = state.spec.height;
  const rgba = new Uint8ClampedArray(pre.gray.length * 4);
  for (let i = 0, p = 0; i < pre.gray.length; i++, p += 4) {
    rgba[p] = rgba[p + 1] = rgba[p + 2] = pre.gray[i];
    rgba[p + 3] = 255;
  }
  canvas.getContext("2d").putImageData(new ImageData(rgba, state.spec.width, state.spec.height), 0, 0);
  const { box } = pre;
  const factor = box.scale < 1 ? 1 / box.scale : box.scale;
  const how =
    box.method === "area" ? `reduced ${factor.toFixed(1)}x by area averaging` : box.method === "linear" ? `enlarged ${factor.toFixed(1)}x, bilinear` : "not resized";
  $("model-info").textContent = `${state.spec.width} x ${state.spec.height} grayscale, ${how}`;
  $("model-figure").classList.remove("is-empty");
}

/** Empty the "What the model sees" picture and say why under it. */
function clearModelInput(reason) {
  const canvas = $("preview-model");
  canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
  $("model-info").textContent = reason;
  $("model-figure").classList.add("is-empty");
}

function showOriginal(file) {
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = URL.createObjectURL(file);
  $("preview-original").src = state.previewUrl;
  $("original-info").textContent = formatBytes(file.size);
  $("previews").hidden = false;
}

/** Turn the "Your image" preview to match state.rotation (the frame is styled by data-rotate). */
function showRotation() {
  $("original-frame").dataset.rotate = String(state.rotation);
  $("rotate-state").textContent = state.rotation ? `Turned ${state.rotation} degrees clockwise.` : "";
}

/**
 * Bring the result into view when its heading is outside the window. On a phone the results
 * start below the previews, far under the button that was tapped. When the two previews fit
 * above the heading they stay in view too, because the user should look at them first.
 * The scroll is not animated for users who ask for reduced motion.
 */
function revealResults() {
  const title = $("results-title").getBoundingClientRect();
  if (title.top >= 0 && title.bottom <= window.innerHeight) return;
  const previews = $("previews");
  const top = previews.hidden ? null : previews.getBoundingClientRect().top;
  const both = top !== null && top <= title.top && title.bottom - top <= window.innerHeight;
  const behavior = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";
  (both ? previews : $("results-panel")).scrollIntoView({ block: "start", behavior });
}

/** Analyze one image. `reveal`: scroll to the result when it is drawn (a new image, not a turn of the same one). */
async function analyze(file, runId, rotation, reveal) {
  await state.ready;
  if (runId !== state.runId) return; // a newer image replaced this one while it waited
  const panel = $("results-panel");
  setState("busy", "Analyzing");
  panel.classList.add("is-busy");
  try {
    const t0 = performance.now();
    let pre = null;
    try {
      pre = await preprocessBlob(file, state.spec, rotation);
    } catch (err) {
      // In server mode the server decodes the file itself, so a local failure only costs the preview.
      if (!SERVER_MODE) throw err;
    }
    if (runId !== state.runId) return; // a newer image arrived during decoding; leave its screen alone
    if (pre) {
      $("original-info").textContent = `${pre.srcWidth} x ${pre.srcHeight} pixels, ${pre.format.toUpperCase()}, ${formatBytes(file.size)}`;
    }
    // In browser mode this picture is the model input. In server mode the server builds its
    // own, so the local picture is shown only once the server has confirmed that it is the same.
    if (!SERVER_MODE) drawModelInput(pre);
    else clearModelInput("waiting for the server");
    const t1 = performance.now();
    const result = SERVER_MODE ? await runOnServer(file, rotation) : await runInBrowser(pre);
    const t2 = performance.now();
    if (runId !== state.runId) return;

    // Server mode: compare the picture built here with the one the server built (hash of the
    // gray bytes). Only a match may be shown as "what the model sees".
    let inputMatchesServer = null;
    if (SERVER_MODE) {
      const serverHash = result.debug?.input_hash ?? null;
      inputMatchesServer = pre && serverHash ? pre.hash === serverHash : null;
      if (inputMatchesServer) drawModelInput(pre);
      else if (inputMatchesServer === false) {
        clearModelInput("Not shown: the server decoded this file differently from this browser, so the picture built here is not what the model received.");
      } else clearModelInput(pre ? "Not shown: the server did not report which picture it used." : "Preview not available in this browser.");
    }

    state.shown = { response: result.response, forced: false };
    renderShown();
    const where = SERVER_MODE ? "on the server" : "in your browser";
    $("run-info").textContent = `Computed ${where} in ${formatMs(t2 - t0)} (image preparation ${formatMs(t1 - t0)}, model ${formatMs(t2 - t1)})`;
    if (reveal) revealResults();

    window.__ecgLast = {
      // In server mode these describe the tensor the server built, from its debug payload.
      inputChecksum: SERVER_MODE ? (result.debug?.input_checksum ?? null) : pre.checksum,
      inputMean: SERVER_MODE ? (result.debug?.input_mean ?? null) : pre.mean,
      logits: result.logits,
      response: result.response,
      input: result.response.input ?? null,
      mode: SERVER_MODE ? "server" : "browser",
      runId,
      rotation,
      forced: false, // true once "Show estimates anyway" was used for this result
      inputHash: SERVER_MODE ? (result.debug?.input_hash ?? null) : pre.hash,
      inputShape: SERVER_MODE ? (result.debug?.input_shape ?? null) : pre.shape,
      inputGray: pre ? pre.gray : null, // Uint8Array [height * width]: the picture built in this browser
      inputMatchesServer, // server mode: true when the server built the same picture, null when unknown
      localInput: pre ? { checksum: pre.checksum, mean: pre.mean, hash: pre.hash, blank: pre.blank } : null,
      source: pre ? { width: pre.srcWidth, height: pre.srcHeight, format: pre.format, ...pre.info, resize: pre.box.method } : null,
      timing: { preprocessMs: t1 - t0, inferenceMs: t2 - t1, totalMs: t2 - t0 },
      threads: SERVER_MODE ? null : state.threads,
    };
    setState("ready", SERVER_MODE ? "Ready (server mode)" : "Ready");
  } catch (err) {
    if (runId !== state.runId) return;
    const expected = err instanceof ImageInputError || err instanceof UserError; // already worded for the user
    if (!expected) console.error(err);
    showError(expected ? err.message : `The analysis failed: ${err?.message ?? err}`);
    if (SERVER_MODE) clearModelInput(""); // nothing confirmed by the server, so no picture
    setState("ready", SERVER_MODE ? "Ready (server mode)" : "Ready");
  } finally {
    if (runId === state.runId) panel.classList.remove("is-busy");
  }
}

/**
 * Start a run for the image on screen with the current rotation. The old result is cleared
 * first (resetResults) and stays cleared if this run fails. With `reveal` the page scrolls to
 * the result when it is drawn (revealResults).
 */
function startRun(reveal = false) {
  const runId = ++state.runId;
  resetResults();
  const { file, rotation } = state;
  // Runs are serialized (one model call at a time); only the newest image is analyzed.
  state.queue = state.queue.then(() => analyze(file, runId, rotation, reveal)).catch((err) => console.error(err));
}

/**
 * Entry point for every input path (paste, drop, file chooser, camera, sample button).
 * `sample` is the samples.json entry when the file is one of the sample ECGs.
 */
function handleFile(file, sample = null) {
  if (!file) return;
  state.inputSeq++; // a sample that is still downloading must not replace this image later
  if (state.startError) {
    showError(state.startError); // nothing can run; keep saying why
    return;
  }
  clearError();
  if (file.size === 0) {
    showError("The file is empty.");
    return;
  }
  if (file.size > MAX_FILE_BYTES) {
    showError(`This file is ${formatBytes(file.size)}. The limit is ${formatBytes(MAX_FILE_BYTES)}.`);
    return;
  }
  state.file = file;
  state.rotation = 0;
  showOriginal(file);
  showRotation();
  showSampleNote(sample);
  startRun(true);
}

/** The rotate button: turn the image on screen a quarter turn clockwise and analyze it again. */
function rotateImage() {
  if (!state.file || state.startError) return;
  clearError();
  state.rotation = (state.rotation + 90) % 360;
  showRotation();
  startRun(); // no scroll: the user is looking at the preview and may turn it again
}

/** "Show estimates anyway": the user overrides the input check for the result on screen. */
function showAnyway() {
  if (!state.shown || inputNoteKind(state.shown.response.input, false) !== "notEcg") return;
  state.shown.forced = true;
  renderShown();
  if (window.__ecgLast) window.__ecgLast.forced = true;
  $("results-title").focus(); // the button is gone now; keep keyboard focus in the results
}

// ---------------------------------------------------------------------------------------
// Sample ECGs
// ---------------------------------------------------------------------------------------

// A sample file is a plain file name in the samples folder, never a path.
const SAMPLE_FILE = /^[A-Za-z0-9][A-Za-z0-9_.-]*\.(png|jpe?g|webp)$/;
const SAMPLE_TYPE = { png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", webp: "image/webp" };

/** The usable entries of a samples.json object: [] when it does not have the expected shape. */
function sampleEntries(index) {
  if (!index || typeof index !== "object" || !Array.isArray(index.samples)) return [];
  const text = (v) => typeof v === "string" && v.trim() !== "";
  return index.samples.filter((s) => s && typeof s === "object" && text(s.file) && SAMPLE_FILE.test(s.file) && text(s.caption));
}

/** Under the sample buttons: which sample is on screen. Hidden for any other image. */
function showSampleNote(sample) {
  const note = $("samples-current");
  note.hidden = !sample;
  note.textContent = sample ? `Sample on screen: ${sample.caption}${typeof sample.style === "string" && sample.style ? `, ${sample.style}` : ""}.` : "";
}

/** A click on a sample button: download the picture and treat it like a pasted image. */
async function loadSample(sample) {
  if (state.startError) {
    showError(state.startError);
    return;
  }
  clearError();
  const seq = ++state.inputSeq;
  try {
    const res = await fetch(`samples/${sample.file}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const blob = await res.blob();
    if (seq !== state.inputSeq) return; // another image was chosen while this one was downloading
    const type = SAMPLE_TYPE[sample.file.split(".").pop().toLowerCase()];
    handleFile(new File([blob], sample.file, { type }), sample);
  } catch (err) {
    if (seq !== state.inputSeq) return;
    console.error(err);
    showError("The sample image could not be loaded. Check your connection and try again.");
  }
}

/**
 * Show the row "Try a sample ECG" when this site has samples/samples.json. The row stays
 * hidden when the file is missing (a static host without the samples folder) or unusable.
 */
async function initSamples() {
  let index = null;
  try {
    const res = await fetch("samples/samples.json", { cache: "no-cache" });
    if (!res.ok) return;
    index = await res.json();
  } catch {
    return;
  }
  const samples = sampleEntries(index);
  if (!samples.length) return;
  $("samples-buttons").replaceChildren(
    ...samples.map((sample) => {
      const label = typeof sample.label === "string" && sample.label.trim() ? sample.label : sample.caption;
      const photo = typeof sample.style === "string" && /photo/i.test(sample.style);
      const button = el("button", { type: "button", class: "btn btn-small", "data-sample": sample.file, title: sample.caption, text: photo ? `${label}, photo` : label });
      button.addEventListener("click", () => loadSample(sample));
      return button;
    }),
  );
  if (typeof index.attribution === "string" && index.attribution.trim()) $("samples-credit").textContent = index.attribution;
  $("samples").hidden = false;
}

// ---------------------------------------------------------------------------------------
// Input wiring
// ---------------------------------------------------------------------------------------

/** First image file in a DataTransfer (clipboard or drag and drop), or null. */
function imageFromTransfer(transfer) {
  if (!transfer) return null;
  const files = [...(transfer.files ?? [])];
  for (const item of transfer.items ?? []) {
    if (item.kind === "file") {
      const f = item.getAsFile();
      if (f && !files.includes(f)) files.push(f);
    }
  }
  return files.find((f) => f.type.startsWith("image/")) ?? files[0] ?? null;
}

function bindInputs() {
  const fileInput = $("file-input");
  const cameraInput = $("camera-input");
  $("choose-button").addEventListener("click", () => fileInput.click());
  $("camera-button").addEventListener("click", () => cameraInput.click());
  $("rotate-button").addEventListener("click", rotateImage);
  $("show-anyway").addEventListener("click", showAnyway);
  for (const input of [fileInput, cameraInput]) {
    input.addEventListener("change", () => {
      handleFile(input.files?.[0]);
      input.value = ""; // allow choosing the same file again
    });
  }

  document.addEventListener("paste", (event) => {
    const file = imageFromTransfer(event.clipboardData);
    if (file) {
      event.preventDefault();
      handleFile(file);
    } else {
      showError("The clipboard does not hold an image. Copy the ECG image itself (or take a screenshot), then paste again.");
    }
  });

  if (navigator.clipboard?.read) {
    const pasteButton = $("paste-button");
    pasteButton.hidden = false;
    pasteButton.addEventListener("click", async () => {
      clearError();
      try {
        for (const item of await navigator.clipboard.read()) {
          const type = item.types.find((t) => t.startsWith("image/"));
          if (type) {
            const blob = await item.getType(type);
            handleFile(new File([blob], "clipboard-image", { type }));
            return;
          }
        }
        showError("The clipboard does not hold an image. Copy the ECG image itself (or take a screenshot), then paste again.");
      } catch {
        showError("The browser did not allow reading the clipboard. Press Ctrl + V or Cmd + V instead.");
      }
    });
  }

  // Drag and drop anywhere on the page. The counter handles dragenter and dragleave firing
  // for every child element the pointer crosses.
  let depth = 0;
  const hasFiles = (event) => [...(event.dataTransfer?.types ?? [])].includes("Files");
  window.addEventListener("dragenter", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    depth++;
    document.body.classList.add("dragging");
  });
  window.addEventListener("dragover", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
  });
  window.addEventListener("dragleave", (event) => {
    if (!hasFiles(event)) return;
    depth = Math.max(0, depth - 1);
    if (depth === 0) document.body.classList.remove("dragging");
  });
  window.addEventListener("drop", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    depth = 0;
    document.body.classList.remove("dragging");
    handleFile(imageFromTransfer(event.dataTransfer));
  });
}

bindInputs();
initSamples().catch((err) => console.error(err)); // on its own: the row does not wait for the model, and a failure here does not stop the app
state.ready = init();
state.ready.catch((err) => {
  console.error(err);
  const reason = String(err?.message ?? err).replace(/[.\s]+$/, "");
  state.startError = `The model could not be loaded: ${reason}. Reload the page to try again.`;
  setState("error", "Could not start");
  showError(state.startError);
});
