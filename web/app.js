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
 * After every run, window.__ecgLast holds {inputChecksum, inputMean, logits, response, ...}
 * for automated tests.
 */
import * as ort from "./vendor/ort/ort.wasm.min.mjs";
import { predictResponse, validateMeta } from "./meta.js";
import { ImageInputError, preprocessBlob, specFromDict } from "./preprocess.js";

const MAX_FILE_BYTES = 15 * 1024 * 1024; // same limit as the server
const PARAMS = new URLSearchParams(location.search);
const SERVER_MODE = PARAMS.get("server") === "1";
// ?threads=N caps the number of WebAssembly threads (for troubleshooting and benchmarks).
const THREAD_CAP = Math.max(1, Math.trunc(Number(PARAMS.get("threads"))) || 4);
const GROUPS = ["target", "finding"];
const BAND_LABEL = { low: "Low", intermediate: "Intermediate", high: "High" };
// Labels where a high probability is reassuring, so the "high" chip is not drawn as a warning.
const BENIGN_WHEN_HIGH = new Set(["normal_ecg"]);
const ACCESS_LABEL = {
  open: "Open access",
  restricted_dua: "Restricted (signed data use agreement)",
  credentialed: "Credentialed access",
};

const $ = (id) => document.getElementById(id);

const state = {
  meta: null,
  spec: null,
  session: null,
  threads: 1,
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

function formatPercent(p) {
  const v = p * 100;
  if (v < 0.1) return "<0.1%";
  if (v > 99.9) return ">99.9%";
  if (v < 10 || v > 90) return `${v.toFixed(1)}%`;
  return `${Math.round(v)}%`;
}

function formatThreshold(t) {
  const v = Number(t) * 100;
  return `${v < 10 ? v.toFixed(1) : Math.round(v)}%`;
}

function formatRate(x) {
  return Number.isFinite(Number(x)) ? `${Math.round(Number(x) * 100)}%` : "not recorded";
}

function formatCount(n) {
  return Number.isFinite(Number(n)) ? Number(n).toLocaleString("en-US") : "n/a";
}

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

/** "val_photo" to "Val photo". Metric condition names come from the exporter and are free text. */
function humanize(key) {
  const s = String(key).replace(/[_-]+/g, " ").trim();
  return s.charAt(0).toUpperCase() + s.slice(1);
}

function datasetName(key) {
  const d = (state.meta?.datasets ?? []).find((x) => x.key === key);
  return d?.name ?? key;
}

// ---------------------------------------------------------------------------------------
// Results rendering (driven by the predict_response object in every mode)
// ---------------------------------------------------------------------------------------

function bandsText(thresholds) {
  if (!thresholds || !thresholds.sens90 || !thresholds.spec90) {
    return "No validation thresholds were stored for this task, so no band is shown.";
  }
  const lo = Number(thresholds.sens90.threshold);
  const hi = Number(thresholds.spec90.threshold);
  if (lo > hi) {
    return (
      `High at ${formatThreshold(hi)} or above, low below that. There is no intermediate band: on validation data ` +
      `the threshold with 90% sensitivity (${formatThreshold(lo)}) lies above the threshold with 90% specificity.`
    );
  }
  return (
    `Low below ${formatThreshold(lo)}, intermediate from ${formatThreshold(lo)} to below ${formatThreshold(hi)}, ` +
    `high at ${formatThreshold(hi)} or above. On validation data the ${formatThreshold(lo)} threshold had ` +
    `${formatRate(thresholds.sens90.sensitivity)} sensitivity and ${formatRate(thresholds.sens90.specificity)} specificity; ` +
    `the ${formatThreshold(hi)} threshold had ${formatRate(thresholds.spec90.sensitivity)} sensitivity and ` +
    `${formatRate(thresholds.spec90.specificity)} specificity.`
  );
}

function metricsTable(metrics) {
  const entries = Object.entries(metrics ?? {}).filter(([, m]) => m && typeof m === "object");
  if (!entries.length) return el("p", { class: "hint", text: "No validation metrics were stored for this task." });
  const head = el("tr", {}, ...["Validation set", "AUROC (interval)", "AUPRC", "ECGs", "Positives"].map((h) => el("th", { scope: "col", text: h })));
  const rows = entries.map(([condition, m]) => {
    const fixed = (v) => (Number.isFinite(Number(v)) ? Number(v).toFixed(3) : "n/a");
    let auroc = fixed(m.auroc);
    if (Number.isFinite(Number(m.auroc_lo)) && Number.isFinite(Number(m.auroc_hi))) {
      auroc += ` (${fixed(m.auroc_lo)} to ${fixed(m.auroc_hi)})`;
    }
    // data-label feeds the stacked layout used on narrow screens (see styles.css).
    return el(
      "tr",
      {},
      el("th", { scope: "row", text: humanize(condition) }),
      el("td", { text: auroc, "data-label": "AUROC (interval)" }),
      el("td", { text: fixed(m.auprc), "data-label": "AUPRC" }),
      el("td", { text: formatCount(m.n), "data-label": "ECGs" }),
      el("td", { text: formatCount(m.n_pos), "data-label": "Positives" }),
    );
  });
  return el(
    "div",
    { class: "table-wrap" },
    el("table", {}, el("caption", { text: "Validation performance" }), el("thead", {}, head), el("tbody", {}, ...rows)),
  );
}

function rowDetails(p) {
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
      el("dt", { text: "Bands" }),
      el("dd", { text: bandsText(p.thresholds) }),
      el("dt", { text: "Training data" }),
      el("dd", { text: sources.length ? sources.join(", ") : "Not recorded" }),
    ),
    metricsTable(p.metrics),
  );
}

/** One prediction row. `p.probability` is null in the idle state (no image yet). */
function buildRow(p) {
  const hasValue = typeof p.probability === "number" && Number.isFinite(p.probability);
  const band = hasValue ? p.band : null;
  const li = el("li", { class: "row", "data-key": p.key, "data-band": band ?? "" });
  if (band) li.classList.add(`band-${band}`);
  if (BENIGN_WHEN_HIGH.has(p.key)) li.classList.add("benign");

  const fill = el("span", { class: "bar-fill" });
  // Set through the CSSOM (not a style attribute) so a strict Content-Security-Policy allows it.
  fill.style.width = hasValue ? `${Math.max(0, Math.min(100, p.probability * 100))}%` : "0%";
  const bar = el("span", { class: "bar", "aria-hidden": "true" }, fill);
  const t = p.thresholds;
  if (t && t.sens90 && t.spec90) {
    const lo = Number(t.sens90.threshold);
    const hi = Number(t.spec90.threshold);
    for (const x of lo <= hi ? [lo, hi] : [hi]) {
      const tick = el("span", { class: "tick" });
      tick.style.left = `${Math.max(0, Math.min(100, x * 100))}%`;
      bar.append(tick);
    }
  }

  const summary = el(
    "summary",
    {},
    el("span", { class: "chevron", "aria-hidden": "true" }),
    el("span", { class: "row-name", text: p.name }),
    band ? el("span", { class: "chip", text: BAND_LABEL[band] ?? band }) : null,
    el("span", { class: "row-pct", text: hasValue ? formatPercent(p.probability) : "" }),
    hasValue ? null : el("span", { class: "visually-hidden", text: "no result yet" }),
    bar,
  );
  const details = el("details", {}, summary, rowDetails(p));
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
 */
function renderResults(response) {
  for (const group of GROUPS) {
    const list = $(`rows-${group}`);
    const items = response.predictions.filter((p) => p.group === group);
    list.replaceChildren(...items.map(buildRow));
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
  }
  return response;
}

function summarize(response) {
  const names = (band) => response.predictions.filter((p) => p.band === band).map((p) => p.name);
  const high = names("high");
  const mid = names("intermediate");
  let text = `Analysis complete, ${response.predictions.length} estimates.`;
  if (high.length) text += ` High band: ${high.join("; ")}.`;
  if (mid.length) text += ` Intermediate band: ${mid.join("; ")}.`;
  return text;
}

// ---------------------------------------------------------------------------------------
// Metadata-driven page sections
// ---------------------------------------------------------------------------------------

function renderAbout(meta) {
  const shown = meta.tasks.filter((t) => t.group !== "aux" && t.trained).length;
  const missing = meta.tasks.filter((t) => t.group !== "aux" && !t.trained).length;
  const facts = [
    ["Model", meta.model_name],
    ["Created", formatDate(meta.created_utc)],
    ["Backbone", meta.backbone],
    ["Input", `${state.spec.width} x ${state.spec.height} grayscale, aspect ratio kept (letterboxed)`],
    ["Estimates", `${shown} shown, ${missing} not available`],
    ["Runs", SERVER_MODE ? "On this site's server (server mode)" : `In your browser (WebAssembly, ${state.threads} ${state.threads === 1 ? "thread" : "threads"})`],
  ];
  // Each label and value pair sits in its own wrapper so the pair stays together in the grid.
  $("about-facts").replaceChildren(
    ...facts.map(([k, v]) => el("div", { class: "fact" }, el("dt", { text: k }), el("dd", { text: v, "data-fact": k.toLowerCase() }))),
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
  const input = new ort.Tensor("float32", pre.tensor, pre.shape);
  const output = await state.session.run({ [state.meta.input_name]: input });
  const logits = Array.from(output[state.meta.output_name].data);
  return { logits, response: predictResponse(state.meta, logits) };
}

async function runOnServer(file) {
  const form = new FormData();
  form.append("image", file, file.name || "ecg");
  const res = await fetch("api/predict?debug=1", { method: "POST", body: form });
  let body = null;
  try {
    body = await res.json();
  } catch {
    // not JSON; handled below
  }
  if (!res.ok || !body) {
    const detail = body && typeof body.detail === "string" ? body.detail : `The server answered with HTTP ${res.status}.`;
    throw new ImageInputError(detail);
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
}

/**
 * True when the picture inside the letterbox has almost no contrast: a blank page, a failed
 * capture, or a file the browser could only partly decode. Compares the 0.1st and 99.9th
 * percentile of the gray levels, so a few stray pixels do not count as content.
 */
function looksBlank(pre) {
  const { box } = pre;
  const hist = new Uint32Array(256);
  for (let y = box.top; y < box.top + box.newHeight; y++) {
    const row = y * box.width;
    for (let x = box.left; x < box.left + box.newWidth; x++) hist[pre.gray[row + x]]++;
  }
  const total = box.newWidth * box.newHeight;
  const tail = Math.floor(total * 0.001);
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
  return hi - lo < 16;
}

function clearModelInput(reason) {
  const canvas = $("preview-model");
  canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
  $("model-info").textContent = reason;
}

function showOriginal(file) {
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = URL.createObjectURL(file);
  $("preview-original").src = state.previewUrl;
  $("original-info").textContent = formatBytes(file.size);
  $("previews").hidden = false;
}

async function analyze(file, runId) {
  await state.ready;
  if (runId !== state.runId) return; // a newer image replaced this one while it waited
  const panel = $("results-panel");
  setState("busy", "Analyzing");
  panel.classList.add("is-busy");
  try {
    const t0 = performance.now();
    let pre = null;
    try {
      pre = await preprocessBlob(file, state.spec);
    } catch (err) {
      // In server mode the server decodes the file itself, so a local failure only costs the preview.
      if (!SERVER_MODE) throw err;
    }
    if (pre) {
      drawModelInput(pre);
      $("original-info").textContent = `${pre.srcWidth} x ${pre.srcHeight} pixels, ${pre.format.toUpperCase()}, ${formatBytes(file.size)}`;
    } else {
      clearModelInput("preview not available in this browser");
    }
    const t1 = performance.now();
    const result = SERVER_MODE ? await runOnServer(file) : await runInBrowser(pre);
    const t2 = performance.now();
    if (runId !== state.runId) return;

    panel.classList.remove("is-idle");
    renderResults(result.response);
    $("results-hint").hidden = true;
    const blank = pre ? looksBlank(pre) : false;
    $("input-warning").hidden = !blank;
    const where = SERVER_MODE ? "on the server" : "in your browser";
    $("run-info").textContent = `Computed ${where} in ${formatMs(t2 - t0)} (image preparation ${formatMs(t1 - t0)}, model ${formatMs(t2 - t1)})`;
    announce((blank ? "Warning: the image looks blank. " : "") + summarize(result.response));

    window.__ecgLast = {
      // In server mode these describe the tensor the server built, from its debug payload.
      inputChecksum: SERVER_MODE ? (result.debug?.input_checksum ?? null) : pre.checksum,
      inputMean: SERVER_MODE ? (result.debug?.input_mean ?? null) : pre.mean,
      logits: result.logits,
      response: result.response,
      mode: SERVER_MODE ? "server" : "browser",
      runId,
      inputHash: SERVER_MODE ? (result.debug?.input_hash ?? null) : pre.hash,
      inputShape: SERVER_MODE ? (result.debug?.input_shape ?? null) : pre.shape,
      inputGray: pre ? pre.gray : null, // Uint8Array [height * width], the exact picture the model saw
      localInput: pre ? { checksum: pre.checksum, mean: pre.mean, hash: pre.hash } : null,
      source: pre ? { width: pre.srcWidth, height: pre.srcHeight, format: pre.format, ...pre.info, resize: pre.box.method, looksBlank: blank } : null,
      timing: { preprocessMs: t1 - t0, inferenceMs: t2 - t1, totalMs: t2 - t0 },
      threads: SERVER_MODE ? null : state.threads,
    };
    setState("ready", SERVER_MODE ? "Ready (server mode)" : "Ready");
  } catch (err) {
    if (runId !== state.runId) return;
    const expected = err instanceof ImageInputError; // a problem with the file, already worded for the user
    if (!expected) console.error(err);
    showError(expected ? err.message : `The analysis failed: ${err?.message ?? err}`);
    setState("ready", SERVER_MODE ? "Ready (server mode)" : "Ready");
  } finally {
    if (runId === state.runId) panel.classList.remove("is-busy");
  }
}

/** Entry point for every input path (paste, drop, file chooser, camera). */
function handleFile(file) {
  if (!file) return;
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
  const runId = ++state.runId;
  showOriginal(file);
  // Runs are serialized (one model call at a time); only the newest image is analyzed.
  state.queue = state.queue.then(() => analyze(file, runId)).catch((err) => console.error(err));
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
state.ready = init();
state.ready.catch((err) => {
  console.error(err);
  const reason = String(err?.message ?? err).replace(/[.\s]+$/, "");
  state.startError = `The model could not be loaded: ${reason}. Reload the page to try again.`;
  setState("error", "Could not start");
  showError(state.startError);
});
