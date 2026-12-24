/**
 * End-to-end parity test: the browser app against the Python server.
 *
 *   node web/tests/e2e.mjs [--screenshots DIR] [--headed]
 *
 * Starts `python -m ecgai.serve` on a free port, opens the page in Chromium (Playwright), and
 * for every test image in web/tests/fixtures/ checks that
 *   (a) the file chooser input works,
 *   (b) a synthetic paste event carrying the image file works,
 *   (c) the tensor the browser builds matches the server's (checksum, mean, hash, and a
 *       pixel-by-pixel comparison with ecgai.preprocess run directly),
 *   (d) every probability from the in-browser model is within 0.01 of /api/predict,
 *   (e) ?server=1 mode renders the same rows.
 * It also checks drag and drop, a rejected non-image file, that the page makes no request to
 * another origin and (in the default mode) never uploads the image, and that the app works
 * from a plain static file server (single thread, no cross-origin isolation).
 *
 * Exits non-zero on any failure and prints the measured differences and timings.
 *
 * Playwright is expected to be installed globally; it is loaded with a fallback to require()
 * because Node resolves global packages (NODE_PATH) for require() but not for import.
 */
import { spawn, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { createRequire } from "node:module";
import net from "node:net";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, "..", "..");
const python = process.env.ECGAI_PYTHON || join(root, ".venv", "bin", "python");
const fixturesDir = join(here, "fixtures");

// Lossless containers must reproduce the Python tensor bit for bit. Lossy ones depend on the
// decoder: PIL and Chromium both use libjpeg-turbo and libwebp, but versions and options can
// differ, so they get a small measured tolerance instead (see LOSSY_TOLERANCE).
const FIXTURES = [
  { file: "large.png", type: "image/png", lossless: true, note: "3000 x 2200, area downscale" },
  { file: "small.png", type: "image/png", lossless: true, note: "300 x 200, bilinear upscale" },
  { file: "wide.png", type: "image/png", lossless: true, note: "4000 x 500, padded top and bottom" },
  { file: "tall.png", type: "image/png", lossless: true, note: "600 x 3000, padded left and right" },
  { file: "rgba.png", type: "image/png", lossless: true, note: "RGBA, soft transparent edges" },
  { file: "palette.png", type: "image/png", lossless: true, note: "palette with a transparent color" },
  { file: "photo.jpg", type: "image/jpeg", lossless: false, note: "JPEG 4:2:0, quality 85" },
  { file: "exif6.jpg", type: "image/jpeg", lossless: false, note: "JPEG with EXIF orientation 6" },
  { file: "lossless.webp", type: "image/webp", lossless: true, note: "lossless WebP" },
  { file: "lossy.webp", type: "image/webp", lossless: false, note: "lossy WebP, quality 80" },
  { file: "screen.gif", type: "image/gif", lossless: true, note: "GIF, 64 colors" },
  { file: "screen.bmp", type: "image/bmp", lossless: true, note: "BMP 640 x 480" },
];

// Tolerances for lossy formats, on the gray model input (0..255 levels) and on the mean of the
// normalized tensor. Decoders may round the inverse DCT and the chroma upsampling differently
// by a level per source pixel; after area averaging that is at most one level in the model
// input. With Pillow 13.0 and Chromium 159 the three lossy fixtures decode identically (0
// differing pixels even at native size), so this tolerance is headroom for other versions.
const LOSSY_TOLERANCE = { maxGrayDiff: 1, maxDifferingFraction: 0.02, meanDiff: 2e-3 };
const EXACT_TOLERANCE = { checksumDiff: 1e-6, meanDiff: 1e-9 };
const PROBABILITY_TOLERANCE = 0.01;

const args = process.argv.slice(2);
const screenshotsDir = args.includes("--screenshots") ? resolve(args[args.indexOf("--screenshots") + 1]) : null;
const headed = args.includes("--headed");

const failures = [];
const fail = (msg) => {
  failures.push(msg);
  console.error(`  FAIL ${msg}`);
};
const check = (condition, msg) => {
  if (!condition) fail(msg);
  return condition;
};

async function loadChromium() {
  let pw;
  try {
    pw = await import("playwright");
  } catch {
    pw = createRequire(import.meta.url)("playwright");
  }
  const chromium = pw.chromium ?? pw.default?.chromium;
  if (!chromium) throw new Error("Playwright is not available (expected a global installation).");
  return chromium;
}

function freePort() {
  return new Promise((resolvePort, reject) => {
    const srv = net.createServer();
    srv.on("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const { port } = srv.address();
      srv.close(() => resolvePort(port));
    });
  });
}

async function waitForHttp(url, child, label, timeoutMs = 60000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    if (child.exitCode !== null) throw new Error(`${label} exited early with code ${child.exitCode}\n${child.log.join("")}`);
    try {
      const res = await fetch(url);
      if (res.ok) return;
    } catch {
      // not up yet
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error(`${label} did not answer at ${url} within ${timeoutMs} ms\n${child.log.join("")}`);
}

function startProcess(cmd, cmdArgs) {
  const child = spawn(cmd, cmdArgs, { cwd: root, stdio: ["ignore", "pipe", "pipe"] });
  child.log = [];
  child.stdout.on("data", (d) => child.log.push(String(d)));
  child.stderr.on("data", (d) => child.log.push(String(d)));
  return child;
}

function stopProcess(child) {
  if (!child || child.exitCode !== null) return Promise.resolve();
  return new Promise((done) => {
    child.once("exit", done);
    child.kill("SIGTERM");
    setTimeout(() => child.exitCode === null && child.kill("SIGKILL"), 3000).unref();
  });
}

/** POST a file to the server from Node, like any API client would. */
async function serverPredict(base, name, bytes, type) {
  const form = new FormData();
  form.append("image", new Blob([bytes], { type }), name);
  const res = await fetch(`${base}/api/predict?debug=1`, { method: "POST", body: form });
  if (!res.ok) throw new Error(`/api/predict answered ${res.status} for ${name}: ${await res.text()}`);
  return res.json();
}

/** Open the app and wait until the model is loaded. Collects console errors and requests. */
async function openApp(context, url) {
  const page = await context.newPage();
  page.consoleErrors = [];
  page.requests = [];
  page.on("console", (m) => {
    if (m.type() === "error") page.consoleErrors.push(m.text());
  });
  page.on("pageerror", (e) => page.consoleErrors.push(`pageerror: ${e.message}`));
  page.on("request", (r) => page.requests.push({ url: r.url(), method: r.method() }));
  await page.goto(url, { waitUntil: "load" });
  await page.waitForSelector('html[data-state="ready"], html[data-state="error"]', { timeout: 120000 });
  const state = await page.evaluate(() => document.documentElement.dataset.state);
  if (state !== "ready") {
    throw new Error(`the app failed to start at ${url}: ${await page.evaluate(() => document.getElementById("error").textContent)}`);
  }
  return page;
}

const currentRun = (page) => page.evaluate(() => window.__ecgLast?.runId ?? 0);

/** Wait for a run newer than `previous` and return the result with the gray input as bytes. */
async function nextResult(page, previous) {
  await page.waitForFunction((prev) => (window.__ecgLast?.runId ?? 0) > prev || !document.getElementById("error").hidden, previous, { timeout: 120000 });
  const error = await page.evaluate(() => (document.getElementById("error").hidden ? null : document.getElementById("error").textContent));
  if (error) throw new Error(`the page reported: ${error}`);
  const last = await page.evaluate(() => {
    const l = window.__ecgLast;
    let gray = null;
    if (l.inputGray) {
      let bin = "";
      for (let i = 0; i < l.inputGray.length; i += 0x8000) bin += String.fromCharCode(...l.inputGray.subarray(i, i + 0x8000));
      gray = btoa(bin);
    }
    return { ...l, inputGray: gray };
  });
  last.inputGray = last.inputGray ? new Uint8Array(Buffer.from(last.inputGray, "base64")) : null;
  return last;
}

async function chooseFile(page, path) {
  const previous = await currentRun(page);
  const chooser = page.waitForEvent("filechooser");
  await page.click("#choose-button");
  await (await chooser).setFiles(path);
  return nextResult(page, previous);
}

/** Dispatch a synthetic clipboard or drop event that carries the image as a File. */
async function sendTransferEvent(page, kind, name, bytes, type) {
  const previous = await currentRun(page);
  await page.evaluate(
    ({ kind, name, b64, type }) => {
      const bin = atob(b64);
      const data = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) data[i] = bin.charCodeAt(i);
      const transfer = new DataTransfer();
      transfer.items.add(new File([data], name, { type }));
      if (kind === "paste") {
        document.dispatchEvent(new ClipboardEvent("paste", { clipboardData: transfer, bubbles: true, cancelable: true }));
      } else {
        window.dispatchEvent(new DragEvent("drop", { dataTransfer: transfer, bubbles: true, cancelable: true }));
      }
    },
    { kind, name, b64: Buffer.from(bytes).toString("base64"), type },
  );
  return nextResult(page, previous);
}

/** Run decodeImage from preprocess.js in the page and return the size and SHA-256 of the gray image. */
function decodeInPage(page, bytes, type) {
  return page.evaluate(
    async ({ b64, type }) => {
      const { decodeImage } = await import("./preprocess.js");
      const bin = atob(b64);
      const data = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) data[i] = bin.charCodeAt(i);
      const decoded = await decodeImage(new Blob([data], { type }));
      const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", decoded.gray));
      return { width: decoded.width, height: decoded.height, sha256: [...digest].map((b) => b.toString(16).padStart(2, "0")).join(""), info: decoded.info };
    },
    { b64: Buffer.from(bytes).toString("base64"), type },
  );
}

/** What the page shows: prediction rows (in order) and the "not available" list. */
function renderedRows(page) {
  return page.evaluate(() => ({
    rows: [...document.querySelectorAll("#rows-target .row[data-key], #rows-finding .row[data-key]")].map((li) => ({
      key: li.dataset.key,
      list: li.closest("ul").id,
      name: li.querySelector(".row-name").textContent,
      percent: li.querySelector(".row-pct").textContent,
      band: li.querySelector(".chip")?.textContent ?? null,
    })),
    unavailable: [...document.querySelectorAll("#rows-unavailable li")].map((li) => li.dataset.key),
  }));
}

function grayDiff(a, b) {
  if (!a || !b || a.length !== b.length) return { count: Infinity, max: Infinity };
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

function maxAbsDiff(a, b) {
  if (a.length !== b.length) return Infinity;
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

function probabilityDiff(a, b) {
  if (a.predictions.length !== b.predictions.length) return Infinity;
  let m = 0;
  a.predictions.forEach((p, i) => {
    m = b.predictions[i].key === p.key ? Math.max(m, Math.abs(p.probability - b.predictions[i].probability)) : Infinity;
  });
  return m;
}

const median = (xs) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];

async function main() {
  for (const required of ["model.onnx", "model_meta.json"]) {
    if (!existsSync(join(root, "web", "model", required))) {
      throw new Error(`web/model/${required} is missing. Run: .venv/bin/python scripts/make_dummy_model.py`);
    }
  }
  if (![...FIXTURES.map((f) => f.file), "blank.png"].every((f) => existsSync(join(fixturesDir, f)))) {
    console.log("generating fixtures");
    const gen = spawnSync(python, [join(here, "make_fixtures.py")], { cwd: root, encoding: "utf8" });
    if (gen.status !== 0) throw new Error(`make_fixtures.py failed:\n${gen.stderr}`);
  }
  const meta = JSON.parse(readFileSync(join(root, "web", "model", "model_meta.json"), "utf8"));
  const pixels = meta.preprocess.height * meta.preprocess.width;

  const work = mkdtempSync(join(tmpdir(), "ecgai-e2e-"));
  let server = null;
  let staticServer = null;
  let browser = null;
  try {
    // Reference model inputs straight from ecgai.preprocess, independent of the server.
    const ref = spawnSync(python, [join(here, "reference.py"), "gray", "--out", work, ...FIXTURES.map((f) => join(fixturesDir, f.file))], { cwd: root, encoding: "utf8" });
    if (ref.status !== 0) throw new Error(`reference.py failed:\n${ref.stderr}`);

    const port = await freePort();
    const base = `http://127.0.0.1:${port}`;
    server = startProcess(python, ["-m", "ecgai.serve", "--host", "127.0.0.1", "--port", String(port)]);
    await waitForHttp(`${base}/api/health`, server, "ecgai.serve");
    console.log(`server: ${base} (model "${meta.model_name}", ${meta.tasks.length} tasks)`);

    const chromium = await loadChromium();
    browser = await chromium.launch({ headless: !headed });
    console.log(`browser: Chromium ${browser.version()}`);
    const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
    const page = await openApp(context, `${base}/`);
    const serverPage = await openApp(context, `${base}/?server=1`);
    const env = await page.evaluate(() => ({ isolated: self.crossOriginIsolated, cores: navigator.hardwareConcurrency }));

    // Page-level checks that do not depend on an image.
    const texts = await page.evaluate(() => ({
      disclaimer: document.getElementById("disclaimer").textContent,
      privacy: document.getElementById("privacy-text").textContent,
      aux: document.querySelectorAll('[data-key^="aux_"]').length,
      idleRows: document.querySelectorAll(".row[data-key]").length,
    }));
    const expectedUnavailable = meta.tasks.filter((t) => t.group !== "aux" && !t.trained).map((t) => t.key);
    const expectedRows = meta.tasks.filter((t) => t.group !== "aux" && t.trained).map((t) => t.key);
    check(texts.disclaimer === meta.disclaimer, "the disclaimer from the meta file is not shown");
    check(/not uploaded/.test(texts.privacy), "the privacy note does not say that the image is not uploaded");
    check(/sent to this site's server/.test(await serverPage.evaluate(() => document.getElementById("privacy-text").textContent)), "server mode does not say that the image is uploaded");
    check(texts.aux === 0, "aux tasks are rendered");
    check(texts.idleRows === expectedRows.length, `expected ${expectedRows.length} rows before any image, found ${texts.idleRows}`);

    const decodedRef = JSON.parse(readFileSync(join(work, "decoded.json"), "utf8"));

    // Every (color, alpha) pair: the decode and the composite on white must match PIL exactly.
    {
      const got = await decodeInPage(page, readFileSync(join(work, "alpha_all.png")), "image/png");
      const want = decodedRef["alpha_all.png"];
      check(got.sha256 === want.sha256 && got.width === want.width && got.height === want.height, "decoding 65536 (color, alpha) pairs differs from PIL");
      console.log(`transparency: 65536 (color, alpha) pairs decoded and composited on white ${got.sha256 === want.sha256 ? "identically to PIL" : "DIFFERENTLY from PIL"}`);
    }

    const results = [];
    for (const fx of FIXTURES) {
      const path = join(fixturesDir, fx.file);
      const bytes = readFileSync(path);
      const reference = new Uint8Array(readFileSync(join(work, `${fx.file}.gray`)));
      console.log(`${fx.file} (${fx.note})`);

      const api = await serverPredict(base, fx.file, bytes, fx.type);
      const { debug, ...apiResponse } = api;

      // (a) file chooser, in-browser inference
      const viaChooser = await chooseFile(page, path);
      check(viaChooser.mode === "browser", `${fx.file}: expected browser mode`);

      // Decode parity at native resolution, before any resize (stricter than the model input).
      const native = await decodeInPage(page, bytes, fx.type);
      const nativeRef = decodedRef[fx.file];
      const nativeSame = native.sha256 === nativeRef.sha256;
      check(native.width === nativeRef.width && native.height === nativeRef.height, `${fx.file}: decoded size ${native.width} x ${native.height}, Python has ${nativeRef.width} x ${nativeRef.height}`);
      if (fx.lossless) check(nativeSame, `${fx.file}: the decoded image at native size differs from PIL`);

      // (c) tensor parity
      const d = grayDiff(viaChooser.inputGray, reference);
      const checksumDiff = Math.abs(viaChooser.inputChecksum - debug.input_checksum);
      const meanDiff = Math.abs(viaChooser.inputMean - debug.input_mean);
      check(JSON.stringify(viaChooser.inputShape) === JSON.stringify(debug.input_shape), `${fx.file}: input shape ${viaChooser.inputShape} differs from the server's ${debug.input_shape}`);
      if (fx.lossless) {
        check(d.count === 0, `${fx.file}: ${d.count} of ${pixels} model input pixels differ from Python (max ${d.max} levels)`);
        check(viaChooser.inputHash === debug.input_hash, `${fx.file}: input hash ${viaChooser.inputHash} differs from the server's ${debug.input_hash}`);
        check(checksumDiff <= EXACT_TOLERANCE.checksumDiff, `${fx.file}: checksum differs by ${checksumDiff}`);
        check(meanDiff <= EXACT_TOLERANCE.meanDiff, `${fx.file}: mean differs by ${meanDiff}`);
      } else {
        check(d.max <= LOSSY_TOLERANCE.maxGrayDiff, `${fx.file}: model input differs from Python by up to ${d.max} gray levels`);
        check(d.count / pixels <= LOSSY_TOLERANCE.maxDifferingFraction, `${fx.file}: ${d.count} of ${pixels} model input pixels differ from Python`);
        check(meanDiff <= LOSSY_TOLERANCE.meanDiff, `${fx.file}: mean differs by ${meanDiff}`);
      }

      // (d) probabilities
      const logitDiff = maxAbsDiff(viaChooser.logits, debug.logits);
      const probDiff = probabilityDiff(viaChooser.response, apiResponse);
      check(probDiff <= PROBABILITY_TOLERANCE, `${fx.file}: a probability differs from /api/predict by ${probDiff}`);
      const { predictions: bp, ...browserRest } = viaChooser.response;
      const { predictions: ap, ...apiRest } = apiResponse;
      check(JSON.stringify(browserRest) === JSON.stringify(apiRest), `${fx.file}: response fields other than predictions differ from /api/predict`);
      check(
        JSON.stringify(bp.map((p) => ({ ...p, probability: 0, band: 0 }))) === JSON.stringify(ap.map((p) => ({ ...p, probability: 0, band: 0 }))),
        `${fx.file}: prediction entries (names, metrics, thresholds, sources) differ from /api/predict`,
      );
      const shown = await renderedRows(page);
      check(JSON.stringify(shown.rows.map((r) => r.key)) === JSON.stringify(expectedRows), `${fx.file}: rendered rows ${shown.rows.map((r) => r.key)} are not the trained tasks in registry order`);
      check(JSON.stringify(shown.unavailable) === JSON.stringify(expectedUnavailable), `${fx.file}: the "not available" list is ${shown.unavailable}`);
      check(shown.rows.every((r) => r.percent.endsWith("%")), `${fx.file}: a row has no percentage`);

      // (b) synthetic paste event
      const viaPaste = await sendTransferEvent(page, "paste", fx.file, bytes, fx.type);
      check(viaPaste.inputHash === viaChooser.inputHash, `${fx.file}: paste produced a different model input than the file chooser`);
      check(maxAbsDiff(viaPaste.logits, viaChooser.logits) === 0, `${fx.file}: paste produced different logits than the file chooser`);

      // (e) server mode renders the same rows
      const viaServer = await chooseFile(serverPage, path);
      const shownServer = await renderedRows(serverPage);
      check(viaServer.mode === "server", `${fx.file}: expected server mode`);
      check(JSON.stringify(shownServer.rows.map((r) => [r.key, r.list, r.name])) === JSON.stringify(shown.rows.map((r) => [r.key, r.list, r.name])), `${fx.file}: server mode renders different rows`);
      check(JSON.stringify(shownServer.unavailable) === JSON.stringify(shown.unavailable), `${fx.file}: server mode renders a different "not available" list`);
      check(probabilityDiff(viaServer.response, viaChooser.response) <= PROBABILITY_TOLERANCE, `${fx.file}: server mode probabilities differ from browser mode`);
      if (fx.lossless) {
        check(JSON.stringify(shownServer.rows) === JSON.stringify(shown.rows), `${fx.file}: server mode shows different percentages or bands`);
        check(viaServer.localInput?.hash === viaServer.inputHash, `${fx.file}: the preview in server mode is not the tensor the server used`);
      }

      check(viaChooser.source.looksBlank === false && (await page.evaluate(() => document.getElementById("input-warning").hidden)), `${fx.file}: flagged as a blank image`);

      results.push({
        file: fx.file,
        lossless: fx.lossless,
        source: viaChooser.source,
        nativeSame,
        differingPixels: d.count,
        maxGrayDiff: d.max,
        checksumDiff,
        meanDiff,
        logitDiff,
        probDiff,
        preprocessMs: viaChooser.timing.preprocessMs,
        inferenceMs: viaChooser.timing.inferenceMs,
        pasteInferenceMs: viaPaste.timing.inferenceMs,
        serverPreprocessMs: debug.timing_ms.preprocess,
        serverInferenceMs: debug.timing_ms.inference,
      });
    }

    // Truncated files: the browser must refuse them like the server does, not score the part
    // that happens to decode.
    for (const fx of FIXTURES.filter((f) => ["large.png", "photo.jpg", "lossless.webp", "screen.gif", "screen.bmp"].includes(f.file))) {
      const bytes = readFileSync(join(fixturesDir, fx.file));
      const cut = bytes.subarray(0, Math.floor(bytes.length / 2));
      const before = await page.evaluate(() => window.__ecgLast.runId);
      await page.setInputFiles("#file-input", { name: fx.file, mimeType: fx.type, buffer: cut });
      await page.waitForFunction((b) => !document.getElementById("error").hidden || window.__ecgLast.runId > b, before, { timeout: 30000 });
      const got = await page.evaluate((b) => ({ ran: window.__ecgLast.runId > b, error: document.getElementById("error").hidden ? "" : document.getElementById("error").textContent, state: document.documentElement.dataset.state }), before);
      check(!got.ran && /could not be decoded/.test(got.error) && got.state === "ready", `${fx.file} cut in half: the browser did not reject it (${JSON.stringify(got)})`);
      const form = new FormData();
      form.append("image", new Blob([cut], { type: fx.type }), fx.file);
      const api = await fetch(`${base}/api/predict`, { method: "POST", body: form });
      check(api.status === 400, `${fx.file} cut in half: the server answered ${api.status}, expected 400`);
    }
    console.log("truncated files (PNG, JPEG, WebP, GIF, BMP): rejected by the browser and by the server");

    // A blank page still runs, with a visible warning that the estimates mean nothing.
    {
      const blank = await chooseFile(page, join(fixturesDir, "blank.png"));
      const warned = await page.evaluate(() => !document.getElementById("input-warning").hidden);
      check(blank.source.looksBlank === true && warned, "a blank image did not produce the blank-input warning");
      console.log("blank image: warning shown");
    }

    // Drag and drop, with one image.
    {
      const fx = FIXTURES[0];
      const dropped = await sendTransferEvent(page, "drop", fx.file, readFileSync(join(fixturesDir, fx.file)), fx.type);
      const first = results[0];
      check(dropped.source.width === first.source.width && dropped.inputGray.length === pixels, "drag and drop did not produce a result");
      console.log("drag and drop: ok");
    }

    // Privacy and isolation: same-origin requests only, and no upload in the default mode.
    const foreign = [...page.requests, ...serverPage.requests].filter((r) => !r.url.startsWith(base) && !r.url.startsWith("blob:") && !r.url.startsWith("data:"));
    check(foreign.length === 0, `the page requested other origins: ${foreign.map((r) => r.url).join(", ")}`);
    const uploads = page.requests.filter((r) => r.method !== "GET" || r.url.includes("/api/"));
    check(uploads.length === 0, `the default mode sent requests that could carry the image: ${uploads.map((r) => `${r.method} ${r.url}`).join(", ")}`);
    check(serverPage.requests.some((r) => r.method === "POST" && r.url.includes("/api/predict")), "server mode did not call /api/predict");
    check(page.consoleErrors.length === 0, `console errors in browser mode: ${page.consoleErrors.join(" | ")}`);
    check(serverPage.consoleErrors.length === 0, `console errors in server mode: ${serverPage.consoleErrors.join(" | ")}`);

    // A file that is not an image is rejected with a visible message, and the app keeps working.
    {
      const before = await currentRun(page);
      await page.setInputFiles("#file-input", { name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("this is not an image") });
      await page.waitForSelector("#error:not([hidden])", { timeout: 30000 });
      const message = await page.evaluate(() => document.getElementById("error").textContent);
      check(/Unsupported file type/.test(message), `unexpected message for a non-image file: ${message}`);
      check((await currentRun(page)) === before, "a non-image file produced a result");
      const again = await chooseFile(page, join(fixturesDir, FIXTURES[1].file));
      check(again.inputGray.length === pixels, "the app did not recover after a rejected file");
      console.log("non-image file: rejected with a visible message, app recovered");
    }

    if (screenshotsDir) {
      mkdirSync(screenshotsDir, { recursive: true });
      for (const [name, viewport, scheme] of [
        ["desktop-light", { width: 1280, height: 900 }, "light"],
        ["desktop-dark", { width: 1280, height: 900 }, "dark"],
        ["phone-light", { width: 390, height: 844 }, "light"],
        ["phone-dark", { width: 390, height: 844 }, "dark"],
      ]) {
        const mobile = viewport.width < 600;
        const ctx = await browser.newContext({ viewport, colorScheme: scheme, deviceScaleFactor: mobile ? 2 : 1, isMobile: mobile, hasTouch: mobile });
        const shotPage = await openApp(ctx, `${base}/`);
        await chooseFile(shotPage, join(fixturesDir, "photo.jpg"));
        await shotPage.click('li[data-key="omi"] summary');
        await shotPage.waitForTimeout(400);
        const overflow = await shotPage.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
        check(overflow <= 0, `${name}: the page scrolls horizontally by ${overflow} px`);
        await shotPage.screenshot({ path: join(screenshotsDir, `${name}-full.png`), fullPage: true });
        await shotPage.evaluate(() => window.scrollTo(0, 0));
        await shotPage.screenshot({ path: join(screenshotsDir, `${name}-top.png`) });
        await shotPage.evaluate(() => document.getElementById("results-panel").scrollIntoView({ block: "start" }));
        await shotPage.screenshot({ path: join(screenshotsDir, `${name}-results.png`) });
        await ctx.close();
      }
      console.log(`screenshots: ${screenshotsDir}`);
    }

    // Static hosting: no Python server, no cross-origin isolation, one thread.
    const staticPort = await freePort();
    staticServer = startProcess(python, ["-m", "http.server", String(staticPort), "--bind", "127.0.0.1", "--directory", join(root, "web")]);
    await waitForHttp(`http://127.0.0.1:${staticPort}/index.html`, staticServer, "http.server");
    const staticPage = await openApp(context, `http://127.0.0.1:${staticPort}/`);
    const staticEnv = await staticPage.evaluate(() => self.crossOriginIsolated);
    await chooseFile(staticPage, join(fixturesDir, "large.png")); // warm-up run
    const viaStatic = await chooseFile(staticPage, join(fixturesDir, "large.png"));
    const viaIsolated = await chooseFile(page, join(fixturesDir, "large.png"));
    check(staticEnv === false && viaStatic.threads === 1, `static hosting should run single-threaded, got ${viaStatic.threads} threads (isolated: ${staticEnv})`);
    check(viaStatic.inputHash === viaIsolated.inputHash, "static hosting produced a different model input");
    check(maxAbsDiff(viaStatic.logits, viaIsolated.logits) <= 1e-4, "static hosting produced different logits");
    check(staticPage.consoleErrors.length === 0, `console errors on static hosting: ${staticPage.consoleErrors.join(" | ")}`);

    // ---- report ----
    console.log("\nColumns: native = decoded gray image at native size identical to PIL; differing px and max gray diff are on the model input.");
    console.log("file            decoder  resize  alpha  native  differing px  max gray diff  checksum diff  mean diff   max logit diff  max prob diff  prep ms  model ms");
    for (const r of results) {
      console.log(
        [
          r.file.padEnd(15),
          r.source.decoder.padEnd(8),
          r.source.resize.padEnd(7),
          (r.source.hadAlpha ? "yes" : "no").padEnd(6),
          (r.nativeSame ? "same" : "differs").padEnd(7),
          String(r.differingPixels).padStart(12),
          String(r.maxGrayDiff).padStart(14),
          r.checksumDiff.toExponential(2).padStart(14),
          r.meanDiff.toExponential(2).padStart(10),
          r.logitDiff.toExponential(2).padStart(15),
          r.probDiff.toExponential(2).padStart(14),
          r.preprocessMs.toFixed(0).padStart(8),
          r.inferenceMs.toFixed(1).padStart(9),
        ].join(" "),
      );
    }
    const warm = results.slice(1).flatMap((r) => [r.inferenceMs, r.pasteInferenceMs]);
    console.log(
      `\nin-browser inference (${meta.model_name}, WASM, ${viaIsolated.threads} threads, cross-origin isolated: ${env.isolated}, ${env.cores} cores): ` +
        `first run ${results[0].inferenceMs.toFixed(1)} ms, later runs median ${median(warm).toFixed(1)} ms (min ${Math.min(...warm).toFixed(1)}, max ${Math.max(...warm).toFixed(1)})`,
    );
    console.log(`in-browser inference on static hosting (1 thread): ${viaStatic.timing.inferenceMs.toFixed(1)} ms`);
    console.log(`in-browser preprocessing: median ${median(results.map((r) => r.preprocessMs)).toFixed(0)} ms, max ${Math.max(...results.map((r) => r.preprocessMs)).toFixed(0)} ms (decode included)`);
    console.log(`server (onnxruntime CPU): preprocessing median ${median(results.map((r) => r.serverPreprocessMs)).toFixed(0)} ms, inference median ${median(results.map((r) => r.serverInferenceMs)).toFixed(1)} ms`);
    console.log(`largest differences: checksum ${Math.max(...results.map((r) => r.checksumDiff)).toExponential(2)}, mean ${Math.max(...results.map((r) => r.meanDiff)).toExponential(2)}, logit ${Math.max(...results.map((r) => r.logitDiff)).toExponential(2)}, probability ${Math.max(...results.map((r) => r.probDiff)).toExponential(2)}`);
  } finally {
    if (browser) await browser.close();
    await stopProcess(server);
    await stopProcess(staticServer);
    rmSync(work, { recursive: true, force: true });
  }
}

try {
  await main();
} catch (err) {
  fail(err?.stack ?? String(err));
}
if (failures.length) {
  console.error(`\n${failures.length} failure(s)`);
  process.exit(1);
}
console.log("\nOK: all end-to-end checks passed");
