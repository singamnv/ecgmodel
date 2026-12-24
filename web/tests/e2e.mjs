/**
 * End-to-end parity test: the browser app against the Python server.
 *
 *   node web/tests/e2e.mjs [--screenshots DIR] [--headed]
 *
 * Writes the placeholder model (scripts/make_dummy_model.py) into a temporary directory, starts
 * `python -m ecgai.serve --model-dir <that directory>` on a free port, opens the page in
 * Chromium (Playwright), and for every test image in web/tests/fixtures/ checks that
 *   (a) the file chooser input works,
 *   (b) a synthetic paste event carrying the image file works,
 *   (c) the tensor the browser builds matches the server's (checksum, mean, hash, and a
 *       pixel-by-pixel comparison with ecgai.preprocess run directly),
 *   (d) every probability from the in-browser model is within 0.01 of /api/predict,
 *   (e) ?server=1 mode renders the same rows.
 * It also checks
 *   - the input check: a blank image and an image that is not an ECG show no percentages, with
 *     the reason, and only the second offers "Show estimates anyway"; a picture with very low
 *     contrast counts as blank, and a tighter crop or a brighter picture of it does not,
 *   - EXIF orientation written in unusual ways (about 130 hand-made files): Chromium and
 *     ecgai.preprocess turn each file the same way,
 *   - a BMP with 16 bits per pixel: refused by the page and by the server with the same words,
 *   - that the results are cleared as soon as a new image is accepted and stay cleared when
 *     the new run fails,
 *   - the Rotate button in both modes, against ecgai.preprocess with the same rotation,
 *   - server mode when the server builds a different picture than the browser,
 *   - a model that returns a non-finite value, a missing runtime file, a script that fails
 *     to load, and a script download that never ends (the startup check),
 *   - missing metric values ("n/a") and a percentage next to a cut that rounds to the same number,
 *   - estimates that apply only to sinus rhythm ECGs: with placeholder metadata in which a
 *     rhythm head is always in its high band, the two AF risk rows show no percentage, no band
 *     and no bar, with the reason, in browser mode and in server mode, and are left out of the
 *     summary for screen readers; with a rhythm head that is low, has no bands or is not
 *     trained, they show their percentage and one line that says whom they apply to,
 *   - the fixed line under the name of a row: the part that holds for any model is shown for
 *     the placeholder, and the test results of the shipped model are added only when the
 *     loaded metadata carries the name and date in MEASURED_ON (web/format.js), in both modes,
 *   - the layout: the two previews stand at the top of the results, above a paragraph that says
 *     that no real picture was tested; in a 1366 x 768 window the previews, the Rotate button
 *     and the first number are in view together after a sample; the input panel can be read
 *     to its end at every scroll position,
 *   - a file that cannot be used (empty, not an image, cut in half, refused by the server):
 *     the message is inside the window (desktop and phone), no picture, no broken picture icon
 *     and no Rotate button stay, and the message says that the earlier result was removed,
 *   - a picture that is much wider or taller than one page (two pages side by side, a half
 *     page): a yellow note, which follows the Rotate button and goes with the next picture,
 *   - the mark on every row after "Show estimates anyway",
 *   - a phone-sized window: the page scrolls to a new result (without animation when reduced
 *     motion is asked for), and the metrics table of an opened row fits its box,
 *   - the sample ECGs (web/samples/): a click on a sample button gives the same result state
 *     as dropping that file, in browser mode, in server mode and on a static host, and the row
 *     is not shown when samples.json is missing or unusable,
 *   - drag and drop, a rejected non-image file, that the page makes no request to another
 *     origin and (in the default mode) never uploads the image, and that the app works from a
 *     plain static file server (single thread, no cross-origin isolation).
 *
 * The page states checked here were written for the placeholder model (its input check is a
 * brightness rule, and the test pictures are not ECG pages). So this test never uses the model
 * in web/model/: the server gets the temporary placeholder, and the static file server serves
 * a temporary folder that links the app files and holds the same placeholder as model/. The
 * result is the same whatever web/model/ holds. A real model is checked with
 * scripts/check_web_model.py instead.
 *
 * Exits non-zero on any failure and prints the measured differences and timings.
 *
 * Playwright is expected to be installed globally; it is loaded with a fallback to require()
 * because Node resolves global packages (NODE_PATH) for require() but not for import.
 *
 * Python: <repository>/.venv/bin/python, or the interpreter named in the environment variable
 * ECGAI_PYTHON. It needs the packages of the project (README.md, Quick start).
 */
import { spawn, spawnSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, symlinkSync } from "node:fs";
import { createRequire } from "node:module";
import net from "node:net";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { MEASURED_ON, ROW_SCOPE, formatCut, formatProbability, rowScope } from "../format.js";
import { APPLIES_NOTE, SINUS_ONLY_TASKS } from "../meta.js";
import { BMP16_ERROR } from "../preprocess.js";

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, "..", "..");
const webDir = resolve(here, "..");
const python = process.env.ECGAI_PYTHON || join(root, ".venv", "bin", "python");
const fixturesDir = join(here, "fixtures");
// model_name of the placeholder (scripts/make_dummy_model.py MODEL_NAME). The server and every
// page of this test must report it: that is the proof that web/model/ was not used.
const PLACEHOLDER_MODEL = "dummy-untrained";
// Entries of the web folder that are not part of the served app (ecgai/serve/app.py
// _UNSERVED_TOP_LEVEL), and the model folder, which the test replaces with the placeholder.
const NOT_LINKED = new Set(["model", "tests", "scripts", "node_modules", "package.json", "package-lock.json", "README.md"]);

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
  { file: "gray16.png", type: "image/png", lossless: true, note: "16-bit gray PNG (the high byte is kept)" },
  { file: "gray16_key.png", type: "image/png", lossless: true, note: "16-bit gray PNG with a color key" },
  { file: "gray4_key.png", type: "image/png", lossless: true, note: "4-bit gray PNG with a color key" },
  { file: "rgb_key.png", type: "image/png", lossless: true, note: "8-bit RGB PNG with a color key" },
  { file: "rgb16_key.png", type: "image/png", lossless: true, note: "16-bit RGB PNG with a color key" },
  { file: "exif6.png", type: "image/png", lossless: true, note: "PNG with EXIF orientation 6 (applied)" },
  { file: "exif6.webp", type: "image/webp", lossless: true, note: "WebP with EXIF orientation 6 (ignored)" },
  { file: "xmp6.jpg", type: "image/jpeg", lossless: false, note: "JPEG with orientation only in XMP (ignored)" },
  // EXIF written in ways the standard does not allow. Pillow's own reader would turn the two
  // JPEG files and would use the second chunk of the PNG; browsers do not, and the contract
  // follows the browsers. `size` is the decoded width and height both sides must report.
  { file: "exif_long.jpg", type: "image/jpeg", lossless: false, size: [900, 1200], note: "JPEG, EXIF orientation 6 with type LONG (ignored)" },
  { file: "exif_count2.jpg", type: "image/jpeg", lossless: false, size: [900, 1200], note: "JPEG, EXIF orientation entry with two values (ignored)" },
  { file: "exif_two.png", type: "image/png", lossless: true, size: [1200, 900], note: "PNG with two eXIf chunks, 6 then 3 (the first is applied)" },
];
// Images for the input check: no ECG on them.
const INPUT_CHECK_FIXTURES = ["blank.png", "not_ecg.png"];
// Thin blue traces on a black screen (blank after the downscale), a tighter crop of it, and the same traces in a bright color.
const LOW_CONTRAST_FIXTURES = ["dark_screen.png", "dark_screen_crop.png", "dark_screen_bright.png"];
// A BMP with 16 bits per pixel: refused on both sides.
const REFUSED_FIXTURES = ["bmp16.bmp"];
const ALL_FIXTURE_FILES = [...FIXTURES.map((f) => f.file), ...INPUT_CHECK_FIXTURES, ...LOW_CONTRAST_FIXTURES, ...REFUSED_FIXTURES];
// startup-check.js gives up after this many milliseconds (HARD_LIMIT_MS there).
const STARTUP_HARD_LIMIT_MS = 30000;
// Model inputs after a rotation are compared for these (one lossless with heavy letterboxing, one JPEG).
const ROTATED = ["wide.png", "photo.jpg"];
const BAND_LABEL = { low: "Low", intermediate: "Intermediate", high: "High" };
// Same wording as ecgai/serve/app.py NON_FINITE_ERROR.
const NON_FINITE_ERROR = "The model returned a non-finite output for this image.";
// The small print under the sample buttons (index.html, and "attribution" in samples.json).
const SAMPLES_CREDIT = "Sample pages are drawn from PTB-XL recordings (Wagner et al., Sci Data 2020, CC BY 4.0).";
const SAMPLE_TYPES = { png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg" };
// What the page prints in a row whose estimate does not apply to the ECG (web/app.js NOT_SHOWN_NOTE).
// The fixed line under the name of a row is rowScope() of web/format.js; unit.mjs pins its words.
const NOT_SHOWN_NOTE = "Not shown. This estimate is defined only for sinus rhythm ECGs. The model flags this ECG for atrial fibrillation, flutter, or paced rhythm.";
// Added to the message about a file that cannot be used when it took an earlier picture off the screen (web/app.js EARLIER_GONE).
const EARLIER_GONE = "The earlier picture and its result are no longer shown.";
// The tag on every row with a number after "Show estimates anyway" (web/app.js OVERRIDE_TAG).
const OVERRIDE_TAG = "input check overridden";
// The paragraph above the first row (web/index.html, id results-caveat).
const RESULTS_CAVEAT =
  "Not tested on real pictures. Every number below was measured on ECG pages drawn by a computer. No real photo, scan, or printout has been tested, so accuracy on your image is unknown. " +
  "The input check does not reliably notice two ECGs in one picture, half a page, a small page in a large picture, or a page rotated by 15 to 20 degrees: " +
  'compare "What the model sees" with one whole, upright ECG page before you read a number.';
// The yellow note for a picture that is much wider or taller than one page (web/index.html, id shape-note).
const SHAPE_NOTE = "Check the preview. This picture is much wider or taller than one ECG page. It may show two ECGs, half a page, or a page that does not fill the picture. The estimates below are then wrong.";
// The limits of that note (web/app.js PAGE_SHAPE): width divided by height of the picture as the model sees it.
const PAGE_SHAPE = { min: 0.8, max: 2.6 };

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

// The reference values and the test server come from Python. Without an interpreter nothing
// below can run, so say that first, and say how to name another one.
{
  const probe = spawnSync(python, ["-c", "pass"], { encoding: "utf8" });
  if (probe.error) {
    console.error(
      `Cannot start the Python interpreter "${python}" (${probe.error.code ?? probe.error.message}).\n` +
        "This test runs Python for the reference values and for the test server. Create the environment of README.md (Quick start),\n" +
        "or set the environment variable ECGAI_PYTHON to the python of an environment that has the packages of the project, for example:\n" +
        "  ECGAI_PYTHON=/path/to/python node web/tests/e2e.mjs",
    );
    process.exit(1);
  }
}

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

// Every process this script starts, so that none is left running if the script dies.
const started = new Set();

function startProcess(cmd, cmdArgs) {
  const child = spawn(cmd, cmdArgs, { cwd: root, stdio: ["ignore", "pipe", "pipe"] });
  started.add(child);
  child.once("exit", () => started.delete(child));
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
async function serverPredict(base, name, bytes, type, rotate = 0) {
  const form = new FormData();
  form.append("image", new Blob([bytes], { type }), name);
  const res = await fetch(`${base}/api/predict?debug=1&rotate=${rotate}`, { method: "POST", body: form });
  if (!res.ok) throw new Error(`/api/predict answered ${res.status} for ${name}: ${await res.text()}`);
  return res.json();
}

/**
 * Open the app and wait until it has started or failed. Collects console errors and requests.
 * `prepare(page)` runs before the page loads, for request interception.
 * Returns the page; page.startState is "ready" or "error".
 */
async function openPage(context, url, prepare = null) {
  const page = await context.newPage();
  page.consoleErrors = [];
  page.requests = [];
  page.on("console", (m) => {
    if (m.type() === "error") page.consoleErrors.push(m.text());
  });
  page.on("pageerror", (e) => page.consoleErrors.push(`pageerror: ${e.message}`));
  page.on("request", (r) => page.requests.push({ url: r.url(), method: r.method() }));
  if (prepare) await prepare(page);
  await page.goto(url, { waitUntil: "load" });
  await page.waitForSelector('html[data-state="ready"], html[data-state="error"]', { timeout: 120000 });
  page.startState = await page.evaluate(() => document.documentElement.dataset.state);
  return page;
}

/**
 * Open the app while the download of the scripts that match `pattern` is held open (the
 * requests are never answered). Returns at once: the load event does not come while a script
 * download hangs. page.held lists the waiting requests, page.openedAt is the time of opening,
 * and window.__startErrorAfterMs in the page is set when the page turns to the error state.
 */
async function openHeld(context, url, pattern) {
  const page = await context.newPage();
  page.consoleErrors = [];
  page.held = [];
  page.on("pageerror", (e) => page.consoleErrors.push(`pageerror: ${e.message}`));
  await page.addInitScript(() => {
    const t0 = performance.now();
    new MutationObserver(() => {
      if (document.documentElement?.dataset.state === "error" && window.__startErrorAfterMs === undefined) window.__startErrorAfterMs = performance.now() - t0;
    }).observe(document, { attributes: true, subtree: true, attributeFilter: ["data-state"] });
  });
  await page.route(pattern, (route) => page.held.push(route));
  page.openedAt = Date.now();
  await page.goto(url, { waitUntil: "commit" });
  return page;
}

/** Open the app and wait until the model is loaded. */
async function openApp(context, url, prepare = null) {
  const page = await openPage(context, url, prepare);
  if (page.startState !== "ready") {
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

/** Click the Rotate button and wait for the new result. */
async function rotateOnce(page) {
  const previous = await currentRun(page);
  await page.click("#rotate-button");
  return nextResult(page, previous);
}

/** What the page shows around the results: the note about the input, the hint, the previews. */
function panelState(page) {
  return page.evaluate(() => {
    const note = document.getElementById("input-note");
    const visible = (id) => {
      const node = document.getElementById(id);
      return !node.hidden && node.getClientRects().length > 0;
    };
    return {
      noteVisible: visible("input-note"),
      noteKind: note.dataset.kind ?? "",
      noteTitle: document.getElementById("input-note-title").textContent,
      noteText: document.getElementById("input-note-text").textContent,
      showAnywayVisible: visible("show-anyway"),
      hintVisible: visible("results-hint"),
      runInfo: document.getElementById("run-info").textContent,
      announcer: document.getElementById("announcer").textContent,
      idle: document.getElementById("results-panel").classList.contains("is-idle"),
      modelEmpty: document.getElementById("model-figure").classList.contains("is-empty"),
      modelInfo: document.getElementById("model-info").textContent,
      originalInfo: document.getElementById("original-info").textContent,
      rotate: document.getElementById("original-frame").dataset.rotate,
      rotateState: document.getElementById("rotate-state").textContent,
      error: document.getElementById("error").hidden ? "" : document.getElementById("error").textContent,
      status: document.getElementById("status-text").textContent,
      state: document.documentElement.dataset.state,
      previewsVisible: visible("previews"),
      rotateVisible: visible("rotate-button"),
      shapeNote: visible("shape-note") ? document.getElementById("shape-note").textContent.replace(/\s+/g, " ").trim() : "",
      forced: document.getElementById("results-panel").classList.contains("is-forced"),
    };
  });
}

/**
 * Where things are in the window: top and bottom of each element in CSS pixels (null when it
 * is not drawn), the window height and the scroll position. `inside(name)` on the result says
 * whether the whole element is in the window, and `stacked(...names)` whether the elements
 * are all drawn and stand one under the other in that order.
 */
async function placeOf(page, selectors) {
  const got = await page.evaluate((selectors) => {
    const out = { height: window.innerHeight, width: window.innerWidth, scrollY: Math.round(window.scrollY), at: {} };
    for (const [name, selector] of Object.entries(selectors)) {
      const node = document.querySelector(selector);
      if (!node || node.getClientRects().length === 0) out.at[name] = null;
      else {
        const r = node.getBoundingClientRect();
        out.at[name] = { top: Math.round(r.top), bottom: Math.round(r.bottom), left: Math.round(r.left), right: Math.round(r.right) };
      }
    }
    return out;
  }, selectors);
  got.inside = (name) => got.at[name] !== null && got.at[name].top >= 0 && got.at[name].bottom <= got.height && got.at[name].left >= 0 && got.at[name].right <= got.width;
  got.stacked = (...names) => names.every((name) => got.at[name] !== null) && names.slice(1).every((name, i) => got.at[names[i]].bottom <= got.at[name].top);
  return got;
}

/** Wait until the page has stopped scrolling (a smooth scroll takes a few hundred milliseconds). */
async function settleScroll(page) {
  let last = -1;
  for (let i = 0; i < 40; i++) {
    const now = await page.evaluate(() => window.scrollY);
    if (now === last) return;
    last = now;
    await page.waitForTimeout(100);
  }
}

/**
 * Hand a file to the page that it must refuse, and wait for the message. Returns the state
 * around the results and whether a new result was stored.
 */
async function giveRefused(page, file) {
  const before = await currentRun(page);
  await page.evaluate(() => (document.getElementById("error").hidden = true)); // a message of an earlier file must not end the wait
  await page.setInputFiles("#file-input", file);
  await page.waitForFunction((b) => !document.getElementById("error").hidden || (window.__ecgLast?.runId ?? 0) > b, before, { timeout: 30000 });
  await settleScroll(page);
  const state = await panelState(page);
  return { ...state, ran: (await currentRun(page)) > before };
}

/**
 * Build a PNG in the page. From a picture file: "pair" puts the picture twice side by side,
 * "half" keeps its left half. Without a file, "dark": a wide dark picture with gray bars
 * (1350 x 500), which is not blank and which the brightness rule of the placeholder model
 * turns away. Returns the bytes.
 */
async function composePicture(page, bytes, type, how) {
  const b64 = await page.evaluate(
    async ({ b64, type, how }) => {
      const canvas = document.createElement("canvas");
      if (how === "dark") {
        canvas.width = 1350;
        canvas.height = 500;
        const ctx = canvas.getContext("2d");
        ctx.fillStyle = "rgb(10, 10, 10)";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = "rgb(90, 90, 90)";
        for (let i = 0; i < 9; i++) ctx.fillRect(50 + i * 145, 60, 70, 380);
        return canvas.toDataURL("image/png").split(",")[1];
      }
      const bin = atob(b64);
      const data = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) data[i] = bin.charCodeAt(i);
      const bitmap = await createImageBitmap(new Blob([data], { type }));
      canvas.width = how === "pair" ? bitmap.width * 2 : Math.floor(bitmap.width / 2);
      canvas.height = bitmap.height;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(bitmap, 0, 0);
      if (how === "pair") ctx.drawImage(bitmap, bitmap.width, 0);
      return canvas.toDataURL("image/png").split(",")[1];
    },
    { b64: bytes ? Buffer.from(bytes).toString("base64") : "", type, how },
  );
  return Buffer.from(b64, "base64");
}

/** Hand bytes to the page as a chosen file and wait for the new result. */
async function giveBytes(page, name, bytes, type) {
  const previous = await currentRun(page);
  await page.setInputFiles("#file-input", { name, mimeType: type, buffer: bytes });
  return nextResult(page, previous);
}

/** The band labels on screen, and the colors the chips and the bars are drawn in. */
function bandColors(page) {
  return page.evaluate(() => {
    const distinct = (selector, read) => [...new Set([...document.querySelectorAll(selector)].map(read))];
    return {
      bands: distinct(".rows .row .chip", (n) => n.textContent),
      chips: distinct(".rows .row .chip", (n) => getComputedStyle(n).backgroundColor),
      bars: distinct(".rows .row .bar-fill", (n) => getComputedStyle(n).backgroundColor),
      tagsVisible: [...document.querySelectorAll(".rows .row .row-flag")].every((n) => n.getClientRects().length > 0),
    };
  });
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

/** The row "Try a sample ECG" as the page shows it. */
function samplesRow(page) {
  return page.evaluate(() => {
    const row = document.getElementById("samples");
    const current = document.getElementById("samples-current");
    return {
      visible: !row.hidden && row.getClientRects().length > 0,
      title: document.getElementById("samples-title").textContent,
      buttons: [...document.querySelectorAll("#samples-buttons button")].map((b) => ({ file: b.dataset.sample, text: b.textContent, title: b.title })),
      credit: document.getElementById("samples-credit").textContent,
      current: current.hidden ? "" : current.textContent,
    };
  });
}

/** Click the button of a sample and wait for the new result. */
async function clickSample(page, file) {
  const previous = await currentRun(page);
  await page.click(`#samples-buttons button[data-sample="${file}"]`);
  return nextResult(page, previous);
}

/** Everything the page shows for a result, as one text: the state around the rows and the rows. The timing line is left out. */
async function shownResult(page) {
  const { runInfo, ...state } = await panelState(page);
  const rows = (await renderedRows(page)).rows.map((r) => [r.key, r.percent, r.band, r.note, r.barWidth, r.barVisible, r.scope, r.applies]);
  return JSON.stringify({ state, rows });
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

/**
 * Run decodeImage in the page for many small files at once. Returns, per file, the decoded
 * width and height and the mean gray level of the four quadrants (top left, top right, bottom
 * left, bottom right), or {error} when the page refused the file.
 */
function decodeQuadrantsInPage(page, files) {
  return page.evaluate(
    async (files) => {
      const { decodeImage } = await import("./preprocess.js");
      const out = [];
      for (const { b64, type } of files) {
        const bin = atob(b64);
        const data = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) data[i] = bin.charCodeAt(i);
        try {
          const { gray, width, height, info } = await decodeImage(new Blob([data], { type }));
          const mean = (x0, x1, y0, y1) => {
            let sum = 0;
            for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) sum += gray[y * width + x];
            return Math.round(sum / ((x1 - x0) * (y1 - y0)));
          };
          const mx = width >> 1;
          const my = height >> 1;
          out.push({ width, height, decoder: info.decoder, orientation: info.orientation, quadrants: [mean(0, mx, 0, my), mean(mx, width, 0, my), mean(0, mx, my, height), mean(mx, width, my, height)] });
        } catch (err) {
          out.push({ error: String(err?.message ?? err) });
        }
      }
      return out;
    },
    files.map((f) => ({ b64: Buffer.from(f.bytes).toString("base64"), type: f.type })),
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
      note: li.querySelector(".row-note")?.textContent ?? null,
      barWidth: li.querySelector(".bar-fill").style.width,
      barVisible: li.querySelector(".bar").getClientRects().length > 0,
      scope: li.querySelector(".row-scope")?.textContent ?? null,
      flag: li.querySelector(".row-flag")?.textContent ?? null,
      applies: li.dataset.applies ?? "",
      hiddenText: li.querySelector("summary .visually-hidden")?.textContent ?? null,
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

/**
 * A folder for a plain static file server: every file of the app (links to the entries of
 * `web`, or copies where links are not allowed), and `modelDir` as its model/ folder. The
 * model folder of `web` itself is left out, so its content cannot reach the test.
 */
function buildStaticDir(target, web, modelDir) {
  mkdirSync(target, { recursive: true });
  const link = (from, to) => {
    try {
      symlinkSync(from, to, statSync(from).isDirectory() ? "dir" : "file");
    } catch {
      cpSync(from, to, { recursive: true });
    }
  };
  for (const name of readdirSync(web)) {
    if (NOT_LINKED.has(name) || name.startsWith(".")) continue;
    link(join(web, name), join(target, name));
  }
  link(modelDir, join(target, "model"));
  return target;
}

async function main() {
  if (!ALL_FIXTURE_FILES.every((f) => existsSync(join(fixturesDir, f)))) {
    console.log("generating fixtures");
    const gen = spawnSync(python, [join(here, "make_fixtures.py")], { cwd: root, encoding: "utf8" });
    if (gen.status !== 0) throw new Error(`make_fixtures.py failed:\n${gen.stderr}`);
  }

  const work = mkdtempSync(join(tmpdir(), "ecgai-e2e-"));
  let server = null;
  let staticServer = null;
  let ruleServer = null;
  let browser = null;
  try {
    // The placeholder model, written for this run. Everything below uses this copy.
    const modelDir = join(work, "model");
    const dummy = spawnSync(python, [join(root, "scripts", "make_dummy_model.py"), "--out", modelDir], { cwd: root, encoding: "utf8" });
    if (dummy.status !== 0) throw new Error(`make_dummy_model.py failed:\n${dummy.stderr}`);
    const meta = JSON.parse(readFileSync(join(modelDir, "model_meta.json"), "utf8"));
    const pixels = meta.preprocess.height * meta.preprocess.width;
    if (meta.model_name !== PLACEHOLDER_MODEL) throw new Error(`make_dummy_model.py wrote the model "${meta.model_name}", expected "${PLACEHOLDER_MODEL}"`);

    // Reference model inputs straight from ecgai.preprocess, independent of the server.
    const ref = spawnSync(
      python,
      [
        join(here, "reference.py"),
        "gray",
        "--out",
        work,
        "--model-dir",
        modelDir,
        ...ROTATED.flatMap((name) => ["--rotate", name]),
        ...[...FIXTURES.map((f) => f.file), ...INPUT_CHECK_FIXTURES, ...LOW_CONTRAST_FIXTURES].map((f) => join(fixturesDir, f)),
      ],
      { cwd: root, encoding: "utf8" },
    );
    if (ref.status !== 0) throw new Error(`reference.py failed:\n${ref.stderr}`);

    const port = await freePort();
    const base = `http://127.0.0.1:${port}`;
    server = startProcess(python, ["-m", "ecgai.serve", "--host", "127.0.0.1", "--port", String(port), "--model-dir", modelDir, "--web-dir", webDir]);
    await waitForHttp(`${base}/api/health`, server, "ecgai.serve");
    {
      const health = await (await fetch(`${base}/api/health`)).json();
      const served = await (await fetch(`${base}/model/model_meta.json`)).json();
      check(health.model === PLACEHOLDER_MODEL && served.model_name === PLACEHOLDER_MODEL, `the server does not use the placeholder model: /api/health says "${health.model}", /model/model_meta.json says "${served.model_name}"`);
    }
    console.log(`server: ${base} (model "${meta.model_name}" from a temporary directory, ${meta.tasks.length} tasks)`);

    const chromium = await loadChromium();
    browser = await chromium.launch({ headless: !headed });
    console.log(`browser: Chromium ${browser.version()}`);
    const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
    // Two pages whose script downloads never end: app.js itself, and one of its imports. They
    // are opened now and looked at further down, once the startup check has given up waiting.
    const hungApp = await openHeld(context, `${base}/`, "**/app.js");
    const hungImport = await openHeld(context, `${base}/`, "**/meta.js");
    const page = await openApp(context, `${base}/`);
    const serverPage = await openApp(context, `${base}/?server=1`);
    const env = await page.evaluate(() => ({ isolated: self.crossOriginIsolated, cores: navigator.hardwareConcurrency }));

    // Page-level checks that do not depend on an image.
    const texts = await page.evaluate(() => ({
      disclaimer: document.getElementById("disclaimer").textContent,
      privacy: document.getElementById("privacy-text").textContent,
      aux: document.querySelectorAll('[data-key^="aux_"]').length,
      idleRows: document.querySelectorAll(".row[data-key]").length,
      uploadHint: document.querySelector("#dropzone .hint").textContent,
      pictureRules: [...document.querySelectorAll("#picture-rules li")].map((li) => li.textContent),
      privacyIds: document.getElementById("privacy-ids").textContent,
      previewsHint: document.querySelector(".previews-hint").textContent.replace(/\s+/g, " ").trim(),
      caveat: document.getElementById("results-caveat").textContent.replace(/\s+/g, " ").trim(),
      unavailableHint: document.querySelector("#unavailable-block .hint").textContent.replace(/\s+/g, " ").trim(),
      // Document order inside the results panel: previews, note about the input, note about the shape, caveat, first row.
      order: ["previews", "input-note", "shape-note", "results-caveat", "rows-target"].map((id) => {
        const node = document.getElementById(id);
        return { id, inPanel: document.getElementById("results-panel").contains(node), before: [...document.querySelectorAll("#previews, #input-note, #shape-note, #results-caveat, #rows-target")].indexOf(node) };
      }),
      errorPlace: {
        inInputPanel: document.querySelector(".input-panel").contains(document.getElementById("error")),
        afterDropzone: document.getElementById("dropzone").nextElementSibling?.id ?? "",
      },
      touchText: [...document.querySelectorAll("#dropzone p")].map((p) => p.textContent.replace(/\s+/g, " ").trim()),
      explainItems: [...document.querySelectorAll(".explain > li")].map((li) => li.textContent.replace(/\s+/g, " ").trim()),
      inputCheckFact: document.querySelector('[data-fact="input check"]')?.textContent ?? "",
      explain: document.querySelector(".explain").textContent,
      appFlag: document.documentElement.dataset.app,
    }));
    const expectedUnavailable = meta.tasks.filter((t) => t.group !== "aux" && !t.trained).map((t) => t.key);
    const expectedRows = meta.tasks.filter((t) => t.group !== "aux" && t.trained).map((t) => t.key);
    check(texts.disclaimer === meta.disclaimer, "the disclaimer from the meta file is not shown");
    check(/not uploaded/.test(texts.privacy), "the privacy note does not say that the image is not uploaded");
    check(/sent to this site's server/.test(await serverPage.evaluate(() => document.getElementById("privacy-text").textContent)), "server mode does not say that the image is uploaded");
    check(texts.aux === 0, "aux tasks (among them the hidden input check head) are rendered");
    check(texts.idleRows === expectedRows.length, `expected ${expectedRows.length} rows before any image, found ${texts.idleRows}`);
    check(/PNG, JPEG, WebP, GIF, or BMP, up to 15 MB/.test(texts.uploadHint), `the upload box does not name the file types: ${texts.uploadHint}`);
    // What the picture must look like, next to the upload box: one line per rule.
    for (const [what, pattern] of [
      ["one ECG per picture, with all 12 leads", /^One ECG per picture, with all 12 leads in view\.$/],
      ["the page fills the picture", /fills the picture\. Crop away desk, window, and wide margins\.$/],
      ["upright and straight, with the Rotate button", /upright and straight\. Turn a sideways or upside-down page with the Rotate button/],
      ["10 mm/mV and 25 mm/s", /10 mm\/mV and 25 mm\/s/],
      ["traces darker than the grid", /traces are clearly darker than the grid/],
    ]) {
      check(texts.pictureRules.some((line) => pattern.test(line)), `the rules next to the upload box do not say: ${what} (${JSON.stringify(texts.pictureRules)})`);
    }
    check(texts.pictureRules.length === 5, `expected 5 picture rules next to the upload box, found ${texts.pictureRules.length}`);
    check(
      texts.previewsHint ===
        "Check the right-hand picture before you read the numbers: one whole ECG page, upright, straight, and legible. Do not rely on the input check to notice a sideways or upside-down page: it was tested on generated pages only. If the preview is not upright, use Rotate. If part of the page is missing or unreadable, crop or retake the image.",
      `the hint under the previews is: ${texts.previewsHint}`,
    );
    // The previews stand in the results panel, above the paragraph about real pictures, which stands above the first row.
    check(texts.order.every((o, i) => o.inPanel && o.before === i), `the results panel does not hold, in this order, the previews, the two notes, the caveat and the rows: ${JSON.stringify(texts.order)}`);
    check(texts.caveat === RESULTS_CAVEAT, `the paragraph above the first row is: ${texts.caveat}`);
    // The message box stands right under the upload box, where the buttons are.
    check(texts.errorPlace.inInputPanel && texts.errorPlace.afterDropzone === "error", `the message box is not directly under the upload box: ${JSON.stringify(texts.errorPlace)}`);
    check(texts.touchText.some((t) => /Real photos have not been tested yet\.$/.test(t)), `the upload box does not say that real photos are untested: ${JSON.stringify(texts.touchText)}`);
    // The hint above "Not available in this model" names, in a clinician's words, targets that are in that list, and no other.
    {
      const words = { lvsd: "heart failure", hcm: "hypertrophic cardiomyopathy", amyloid: "cardiac amyloidosis" };
      const missing = meta.tasks.filter((t) => t.group !== "aux" && !t.trained && Object.hasOwn(words, t.key)).map((t) => words[t.key]);
      const present = meta.tasks.filter((t) => t.trained && Object.hasOwn(words, t.key)).map((t) => words[t.key]);
      check(missing.length > 0 && missing.every((w) => texts.unavailableHint.toLowerCase().includes(w)), `the hint above the missing targets does not name ${JSON.stringify(missing)}: ${texts.unavailableHint}`);
      check(present.every((w) => !texts.unavailableHint.toLowerCase().includes(w)), `the hint above the missing targets names a target this model has (${JSON.stringify(present)}): ${texts.unavailableHint}`);
      check(/ (is|are) not predicted\. These were not trained in this model, because no open dataset carries the label\. A missing row is not a negative result\.$/.test(texts.unavailableHint), `the hint above the missing targets is: ${texts.unavailableHint}`);
    }
    check(/^Crop or cover the patient's name and numbers before you share a picture or send one to a server API\.$/.test(texts.privacyIds), `the privacy note does not ask to cover patient names and numbers: ${texts.privacyIds}`);
    check(
      (await serverPage.evaluate(() => document.getElementById("privacy-ids").textContent)) === texts.privacyIds,
      "server mode dropped the line about patient names and numbers",
    );
    // "How to read these numbers": the first item, the new items, and the reasons behind the picture rules.
    check(
      texts.explainItems[0] ===
        "Never tested on a real picture. Every number on this page was measured on ECG pages drawn by a computer from stored signals, some with simulated photo effects. No real photo, scan, or printout from an ECG machine has been tested. Accuracy on your image is unknown.",
      `the first item of "How to read these numbers" is: ${texts.explainItems[0]}`,
    );
    check(
      texts.explainItems.includes(
        "Rows are calibrated separately. Each row was calibrated on its own set of ECGs. The occlusion MI percentage can be higher than the acute MI percentage, although every occlusion MI is an acute MI. Do not compare one row with another.",
      ),
      "the explanation does not say that rows are calibrated separately",
    );
    check(/how many validation ECGs in that band really had the finding/.test(texts.explain) && !/validation ECG images/.test(texts.explain), "the explanation counts images, not ECGs, in the bands");
    {
      const last = texts.explainItems.at(-1);
      for (const [what, pattern] of [
        ["two ECGs in one picture", /One ECG per picture\. Two ECGs in one picture are usually not detected/],
        ["a small page", /fills the picture\. A page that covers half of the picture width or less/],
        ["rotation of more than about 10 degrees", /More than about 10 degrees of rotation makes the estimates worse/],
        ["turned pages", /The page is upright\. Do not rely on the input check to notice a sideways or upside-down page: it was tested on generated pages only\. If the preview is not upright, use Rotate\./],
        ["gain and speed", /10 mm\/mV and 25 mm\/s\. The model does not read the calibration pulse\. Other gains shift the voltage findings\. At 50 mm\/s atrial fibrillation is under-read and first degree AV block is over-read\./],
        ["missing leads", /All 12 leads are in view\. The input check does not reliably notice missing leads/],
        ["faint traces", /traces are clearly darker than the grid/],
      ]) {
        check(pattern.test(last), `the last item of "How to read these numbers" does not cover ${what}: ${last}`);
      }
      check(/can pass the check and get worse or wrong estimates without a warning/.test(last), "the last item does not say that a picture can pass the check without a warning");
      check(!/may not notice a turned page|other speeds weaken/.test(texts.explain + texts.previewsHint), "the page still carries the old sentences about turned pages or other speeds");
    }
    check(/accepted 99\.1% of 4,000 ECG pages/.test(texts.inputCheckFact) && /generated examples/.test(texts.inputCheckFact), `the About section does not describe the input check: ${texts.inputCheckFact}`);
    check(/High can stand next to a percentage of only a few percent/.test(texts.explain) && !/1% or 2%/.test(texts.explain), "the explanation does not say that High can stand next to a percentage of only a few percent");
    check(texts.appFlag === "started", "app.js did not set the started flag for the startup check");
    {
      const idle = await panelState(page);
      const idleRows = await renderedRows(page);
      check(!idle.noteVisible && idle.hintVisible && idle.idle && idle.runInfo === "", `unexpected idle state: ${JSON.stringify(idle)}`);
      check(idleRows.rows.every((r) => r.percent === "" && r.band === null && r.note === null), "rows show values before any image");
      check(idleRows.rows.every((r) => r.applies === "" && r.hiddenText === "no result yet"), "idle rows are marked as not applicable, or do not say 'no result yet'");
      // Rows with a fixed line under the name say what the estimate is for, also before any
      // image. The placeholder is not the model whose test results the lines quote, so only
      // the part that holds for any model is shown (web/format.js ROW_SCOPE, "always"). The
      // placeholder stores cuts for the acute MI pattern row, so that row gets a band and its
      // line does not start with "No band".
      const withLine = expectedRows.filter((key) => Object.hasOwn(ROW_SCOPE, key));
      check(JSON.stringify(withLine) === JSON.stringify(["omi", "acute_mi", "acute_mi_pattern"]), `rows of the placeholder with a fixed line: ${JSON.stringify(withLine)}`);
      for (const r of idleRows.rows) {
        const want = Object.hasOwn(ROW_SCOPE, r.key) ? ROW_SCOPE[r.key].always : null;
        check(r.scope === want && (want === null || want === rowScope(r.key, meta)), `placeholder model, row ${r.key}: the line under the name is ${JSON.stringify(r.scope)}, expected ${JSON.stringify(want)}`);
        check(r.flag === null, `row ${r.key} is tagged "${r.flag}" before any image`);
      }
      const omi = idleRows.rows.find((r) => r.key === "omi");
      check(/^Calibrated to ECGs taken within 24 hours before angiography at one hospital/.test(omi?.scope ?? "") && /A low value excludes nothing\.$/.test(omi?.scope ?? ""), `the occlusion MI row does not say what it is calibrated to: ${omi?.scope}`);
      check(idleRows.rows.every((r) => !/test ECGs/.test(r.scope ?? "")), "a row quotes test results of the shipped model although the placeholder is loaded");
      // The "Type" line of an opened row. The occlusion MI label is a finding at angiography
      // after the ECG, so that row must not say "present at the time of the ECG".
      {
        const types = await page.evaluate(() =>
          [...document.querySelectorAll("#results-panel .rows .row[data-key]")].map((li) => {
            const term = [...li.querySelectorAll(".row-details dt")].find((node) => node.textContent === "Type");
            return [li.dataset.key, term?.nextElementSibling?.textContent ?? null];
          }),
        );
        const kindOf = Object.fromEntries(meta.tasks.map((t) => [t.key, t.kind]));
        const wantType = (key) => (key === "omi" ? "Finding at angiography within 24 hours after the ECG" : kindOf[key] === "risk" ? "Risk of a future event" : "Condition or finding present at the time of the ECG");
        check(types.length === expectedRows.length && types.some(([key]) => key === "omi"), `the rows with a "Type" line are ${JSON.stringify(types.map(([key]) => key))}`);
        for (const [key, text] of types) check(text === wantType(key), `the "Type" line of the opened row ${key} is ${JSON.stringify(text)}, expected ${JSON.stringify(wantType(key))}`);
      }
      check(!idle.previewsVisible && !idle.rotateVisible && idle.shapeNote === "" && !idle.forced, `before any image the page shows previews, the Rotate button, the shape note or the override mark: ${JSON.stringify(idle)}`);
      for (const [mode, target] of [["browser", page], ["server", serverPage]]) {
        const got = await renderedRows(target);
        check(JSON.stringify(got.rows.map((r) => [r.key, r.scope])) === JSON.stringify(idleRows.rows.map((r) => [r.key, r.scope])), `${mode} mode: the lines under the row names differ from browser mode`);
      }
    }

    // The same lines when the loaded metadata is the export that MEASURED_ON names: the test
    // results measured on that export are added. Checked with the placeholder's metadata under
    // that name and date, in which the two AF risk heads are marked as trained too, in browser
    // mode (model/model_meta.json) and in server mode (api/meta).
    {
      const named = structuredClone(meta);
      Object.assign(named, MEASURED_ON);
      const donor = named.tasks.find((t) => t.key === "paced");
      for (const t of named.tasks) {
        if (!Object.hasOwn(ROW_SCOPE, t.key) || t.trained) continue;
        // A head the placeholder does not have: marked as trained, with borrowed numbers (as reference.py does for the sinus rule).
        Object.assign(t, { trained: true, calibration: { a: 1.0, b: 0.0 }, metrics: structuredClone(donor.metrics), thresholds: structuredClone(donor.thresholds), train_sources: [...donor.train_sources] });
      }
      const keys = named.tasks.filter((t) => Object.hasOwn(ROW_SCOPE, t.key)).map((t) => t.key);
      check(keys.length === Object.keys(ROW_SCOPE).length, `the placeholder metadata does not hold every row with a fixed line: ${JSON.stringify(keys)}`);
      for (const [mode, url, pattern] of [["browser", `${base}/`, "**/model/model_meta.json"], ["server", `${base}/?server=1`, "**/api/meta"]]) {
        const namedPage = await openApp(context, url, (pg) => pg.route(pattern, (route) => route.fulfill({ json: named })));
        const rows = (await renderedRows(namedPage)).rows;
        for (const key of keys) {
          const got = rows.find((r) => r.key === key)?.scope;
          check(got === rowScope(key, named), `${mode} mode, metadata named like the shipped model: the line of ${key} is ${JSON.stringify(got)}`);
          if (ROW_SCOPE[key].shipped) check(got?.endsWith(` ${ROW_SCOPE[key].shipped}`) === true, `${mode} mode, metadata named like the shipped model: the line of ${key} lacks the measured part`);
        }
        check(rows.filter((r) => r.scope !== null).length === keys.length, `${mode} mode, metadata named like the shipped model: ${rows.filter((r) => r.scope !== null).length} rows carry a line, expected ${keys.length}`);
        // One day later, or another name: the measured part is gone.
        await namedPage.close();
      }
      const later = structuredClone(named);
      later.created_utc = "2031-01-01T00:00:00Z";
      const laterPage = await openApp(context, `${base}/`, (pg) => pg.route("**/model/model_meta.json", (route) => route.fulfill({ json: later })));
      const laterRows = (await renderedRows(laterPage)).rows;
      check(keys.every((key) => laterRows.find((r) => r.key === key)?.scope === ROW_SCOPE[key].always), "a later export under the same name still shows the test results of the earlier one");
      // "No band: too few examples." belongs to a row without cuts. The metadata above stores
      // cuts for every row, so each row with a number gets a band chip and no line may say
      // "No band". Without cuts for the two rare labels (as in the shipped model) their lines
      // start with that sentence and the rows get no chip.
      {
        const rare = keys.filter((key) => ROW_SCOPE[key].noBand);
        check(JSON.stringify(rare) === JSON.stringify(["acute_mi_pattern", "low_voltage"]), `rows that can say "No band": ${JSON.stringify(rare)}`);
        await chooseFile(laterPage, join(fixturesDir, "photo.jpg"));
        const withCuts = (await renderedRows(laterPage)).rows.filter((r) => rare.includes(r.key));
        check(
          withCuts.length === rare.length && withCuts.every((r) => r.band !== null && r.scope === ROW_SCOPE[r.key].always && !/No band/.test(r.scope)),
          `a model with cuts for the rare labels: the rows are ${JSON.stringify(withCuts.map((r) => [r.key, r.band, r.scope]))}`,
        );
        const bare = structuredClone(later);
        for (const t of bare.tasks) if (rare.includes(t.key)) t.thresholds = null;
        const barePage = await openApp(context, `${base}/`, (pg) => pg.route("**/model/model_meta.json", (route) => route.fulfill({ json: bare })));
        const idleBare = (await renderedRows(barePage)).rows.filter((r) => rare.includes(r.key));
        check(
          idleBare.length === rare.length && idleBare.every((r) => r.scope === `No band: too few examples. ${ROW_SCOPE[r.key].always}` && r.scope === rowScope(r.key, bare)),
          `a model without cuts for the rare labels: the idle lines are ${JSON.stringify(idleBare.map((r) => [r.key, r.scope]))}`,
        );
        await chooseFile(barePage, join(fixturesDir, "photo.jpg"));
        const shownBare = (await renderedRows(barePage)).rows.filter((r) => rare.includes(r.key));
        check(
          shownBare.length === rare.length && shownBare.every((r) => r.percent.endsWith("%") && r.band === null && r.scope.startsWith("No band: too few examples. ")),
          `a model without cuts for the rare labels: with a result the rows are ${JSON.stringify(shownBare.map((r) => [r.key, r.percent, r.band, r.scope]))}`,
        );
        await barePage.close();
      }
      await laterPage.close();
      console.log(`row lines: ${keys.length} rows carry a fixed line; the test results of "${MEASURED_ON.model_name}" (${MEASURED_ON.created_utc}) are added only for metadata with that name and date (browser and server mode)`);
    }
    {
      check(!(await page.isVisible("#rotate-button")), "the Rotate button is visible before any image");
    }

    const decodedRef = JSON.parse(readFileSync(join(work, "decoded.json"), "utf8"));

    // Every (color, alpha) pair: the decode and the composite on white must match PIL exactly.
    {
      const got = await decodeInPage(page, readFileSync(join(work, "alpha_all.png")), "image/png");
      const want = decodedRef["alpha_all.png"];
      check(got.sha256 === want.sha256 && got.width === want.width && got.height === want.height, "decoding 65536 (color, alpha) pairs differs from PIL");
      console.log(`transparency: 65536 (color, alpha) pairs decoded and composited on white ${got.sha256 === want.sha256 ? "identically to PIL" : "DIFFERENTLY from PIL"}`);
    }
    // An EXIF orientation chunk that comes after the image data in a PNG is ignored on both sides.
    {
      const got = await decodeInPage(page, readFileSync(join(work, "exif_late.png")), "image/png");
      const want = decodedRef["exif_late.png"];
      check(got.sha256 === want.sha256 && got.width === want.width && got.height === want.height, `a PNG with a late eXIf chunk decodes to ${got.width} x ${got.height} in the browser and ${want.width} x ${want.height} in Python`);
    }

    // EXIF orientation written in usual and unusual ways (web/tests/exif_variants.py): Chromium
    // must show every file turned exactly as ecgai.preprocess decodes it. The pictures have
    // four flat quadrants 60 gray levels apart, so a wrong turn cannot hide behind JPEG loss.
    {
      const variants = JSON.parse(readFileSync(join(work, "exif_variants.json"), "utf8"));
      const got = await decodeQuadrantsInPage(page, variants.map((v) => ({ bytes: readFileSync(join(work, "exif", v.name)), type: v.type })));
      const upright = variants.find((v) => v.name === "j_none.jpg") ?? variants[0];
      let same = 0;
      let turned = 0;
      variants.forEach((v, i) => {
        const g = got[i];
        const ok = !g.error && g.width === v.width && g.height === v.height && g.quadrants.every((q, k) => Math.abs(q - v.quadrants[k]) <= 6);
        check(ok, `${v.name}: Chromium decodes ${g.error ?? `${g.width} x ${g.height}, quadrants ${g.quadrants}`}, ecgai.preprocess ${v.width} x ${v.height}, quadrants ${v.quadrants}`);
        if (ok) same++;
        if (v.width !== upright.width || v.quadrants.some((q, k) => Math.abs(q - upright.quadrants[k]) > 6)) turned++;
        check(g.error || g.orientation === 1, `${v.name}: the page turned the picture itself (orientation ${g.orientation}) although this browser applies EXIF`);
      });
      for (const name of ["j_long6_le.jpg", "j_count2_le.jpg", "p_two_3_6.png", "j_subifd_only.jpg", "j_big_app2_before.jpg"]) {
        check(variants.some((v) => v.name === name), `the EXIF table has no file ${name}`);
      }
      check(variants.length >= 100 && turned >= 20 && turned <= variants.length - 20, `the EXIF table is not a mix of turned and unturned files (${turned} of ${variants.length} turned)`);
      console.log(`EXIF orientation: ${variants.length} hand-made JPEG and PNG files, ${same} decoded like ecgai.preprocess (${turned} turned, ${variants.length - turned} left as stored)`);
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
      if (fx.size) check(native.width === fx.size[0] && native.height === fx.size[1], `${fx.file}: decoded size ${native.width} x ${native.height}, expected ${fx.size[0]} x ${fx.size[1]}`);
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
      // The band chip and the sentence under the name follow the band of the result object.
      shown.rows.forEach((r, i) => {
        const p = bp[i];
        check(r.band === (p.band ? BAND_LABEL[p.band] : null), `${fx.file}: row ${r.key} shows the band "${r.band}" for ${p.band}`);
        check((r.note !== null) === (p.band !== null) && (p.band === null || r.note.startsWith(`${BAND_LABEL[p.band]}:`)), `${fx.file}: row ${r.key} has the note "${r.note}" for band ${p.band}`);
      });
      // The input object: a usable ECG page, the same in the browser, on the server, and in Python.
      check(JSON.stringify({ ...viaChooser.input, ecg_page_probability: 0 }) === JSON.stringify({ blank: false, ecg_page: true, ecg_page_probability: 0, usable: true }), `${fx.file}: input is ${JSON.stringify(viaChooser.input)}`);
      check(Math.abs(viaChooser.input.ecg_page_probability - apiResponse.input.ecg_page_probability) <= PROBABILITY_TOLERANCE, `${fx.file}: the input check probability differs from /api/predict`);
      check(viaChooser.localInput.blank === decodedRef[fx.file].blank, `${fx.file}: the blank rule gives ${viaChooser.localInput.blank} in the browser and ${decodedRef[fx.file].blank} in Python`);
      {
        const state = await panelState(page);
        check(!state.noteVisible && !state.hintVisible && !state.idle && !state.modelEmpty && /^Computed in your browser/.test(state.runInfo), `${fx.file}: unexpected page state ${JSON.stringify(state)}`);
      }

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
      check(JSON.stringify(viaServer.input) === JSON.stringify(apiResponse.input), `${fx.file}: server mode does not carry the server's input object`);
      {
        const state = await panelState(serverPage);
        // The local picture is shown as "what the model sees" only when the server built the same one.
        check(state.modelEmpty === !viaServer.inputMatchesServer, `${fx.file}: server mode preview shown=${!state.modelEmpty} although the pictures match=${viaServer.inputMatchesServer}`);
        check(!state.noteVisible, `${fx.file}: server mode shows an input note`);
      }
      if (fx.lossless) {
        const texts = (rows) => JSON.stringify(rows.map((r) => [r.key, r.percent, r.band, r.note]));
        check(texts(shownServer.rows) === texts(shown.rows), `${fx.file}: server mode shows different percentages, bands or notes`);
        check(viaServer.localInput?.hash === viaServer.inputHash && viaServer.inputMatchesServer === true, `${fx.file}: the preview in server mode is not the tensor the server used`);
      }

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
    let pictureOnScreen = (await panelState(page)).previewsVisible; // the last test image
    check(pictureOnScreen, "no picture is on screen before the truncated files");
    for (const fx of FIXTURES.filter((f) => ["large.png", "photo.jpg", "lossless.webp", "screen.gif", "screen.bmp"].includes(f.file))) {
      const bytes = readFileSync(join(fixturesDir, fx.file));
      const cut = bytes.subarray(0, Math.floor(bytes.length / 2));
      const before = await page.evaluate(() => window.__ecgLast.runId);
      await page.setInputFiles("#file-input", { name: fx.file, mimeType: fx.type, buffer: cut });
      await page.waitForFunction((b) => !document.getElementById("error").hidden || window.__ecgLast.runId > b, before, { timeout: 30000 });
      const got = await page.evaluate((b) => ({ ran: window.__ecgLast.runId > b, error: document.getElementById("error").hidden ? "" : document.getElementById("error").textContent, state: document.documentElement.dataset.state }), before);
      check(!got.ran && /could not be decoded/.test(got.error) && got.state === "ready", `${fx.file} cut in half: the browser did not reject it (${JSON.stringify(got)})`);
      // The numbers of the previous image must be gone: the page now shows the broken file.
      const after = await panelState(page);
      const rows = await renderedRows(page);
      check(rows.rows.every((r) => r.percent === "" && r.band === null && r.note === null && r.barWidth === "0%"), `${fx.file} cut in half: the rows still show the previous image's values`);
      check(after.idle && after.hintVisible && after.runInfo === "" && after.announcer === "" && after.modelEmpty && !after.noteVisible, `${fx.file} cut in half: the results were not reset (${JSON.stringify(after)})`);
      // No picture of the broken file and no Rotate button stay. The message says when an earlier picture was taken away.
      check(!after.previewsVisible && !after.rotateVisible, `${fx.file} cut in half: the previews or the Rotate button are still shown`);
      check(got.error.endsWith(EARLIER_GONE) === pictureOnScreen, `${fx.file} cut in half, ${pictureOnScreen ? "with" : "without"} an earlier picture: the message is "${got.error}"`);
      pictureOnScreen = false;
      const form = new FormData();
      form.append("image", new Blob([cut], { type: fx.type }), fx.file);
      const api = await fetch(`${base}/api/predict`, { method: "POST", body: form });
      check(api.status === 400, `${fx.file} cut in half: the server answered ${api.status}, expected 400`);
    }
    console.log("truncated files (PNG, JPEG, WebP, GIF, BMP): rejected by the browser and by the server; previous results, previews and Rotate button cleared");

    // A BMP with 16 bits per pixel: decoders widen its 5 and 6 bit channels in different ways,
    // so the page and the server both refuse it, with the same words.
    {
      const bytes = readFileSync(join(fixturesDir, "bmp16.bmp"));
      const form = new FormData();
      form.append("image", new Blob([bytes], { type: "image/bmp" }), "bmp16.bmp");
      const api = await fetch(`${base}/api/predict`, { method: "POST", body: form });
      const detail = (await api.json()).detail;
      check(api.status === 400 && detail === BMP16_ERROR, `16-bit BMP: the server answered ${api.status} ${JSON.stringify(detail)}`);
      // Server mode gets a page of its own: the 400 answer is a console message in Chromium,
      // and the shared server mode page must stay free of console errors.
      const refusedPage = await openApp(context, `${base}/?server=1`);
      for (const [mode, target] of [["browser", page], ["server", refusedPage]]) {
        await chooseFile(target, join(fixturesDir, "screen.bmp")); // a 24-bit BMP works, and leaves a result on screen
        const state = await giveRefused(target, join(fixturesDir, "bmp16.bmp"));
        const rows = await renderedRows(target);
        // The same words as the server, and one sentence more: the picture that was on screen is gone.
        check(!state.ran && state.error === `${BMP16_ERROR} ${EARLIER_GONE}` && state.state === "ready", `${mode} mode, 16-bit BMP: ${JSON.stringify([state.error, state.state])}`);
        check(rows.rows.every((r) => r.percent === "" && r.band === null) && state.idle && state.modelEmpty, `${mode} mode, 16-bit BMP: the previous image's values are still shown`);
        check(!state.previewsVisible && !state.rotateVisible, `${mode} mode, 16-bit BMP: the previews or the Rotate button are still shown`);
        // Once more, now without a picture on screen: the message is the server's, word for word.
        const again = await giveRefused(target, join(fixturesDir, "bmp16.bmp"));
        check(!again.ran && again.error === BMP16_ERROR && !again.previewsVisible && !again.rotateVisible, `${mode} mode, 16-bit BMP without an earlier picture: ${JSON.stringify([again.error, again.previewsVisible, again.rotateVisible])}`);
      }
      check(refusedPage.requests.some((r) => r.method === "POST" && r.url.includes("/api/predict")), "server mode, 16-bit BMP: the file was not sent to the server");
      await refusedPage.close();
      check(/16 bits per pixel/.test(BMP16_ERROR) && /PNG/.test(BMP16_ERROR), "the 16-bit BMP message does not say what to do");
      console.log("16-bit BMP: refused by the page (both modes) and by the server (400) with the same message; no picture and no Rotate button stay");
    }

    // A result on screen is cleared the moment a new image is accepted, before the new run has
    // finished (here the new run is held back until the page has been looked at).
    {
      await chooseFile(page, join(fixturesDir, "small.png"));
      const before = await currentRun(page);
      await page.evaluate(() => {
        window.__releaseDecode = null;
        const original = window.createImageBitmap;
        window.createImageBitmap = async (...a) => {
          await new Promise((release) => (window.__releaseDecode = release));
          window.createImageBitmap = original;
          return original(...a);
        };
      });
      await page.setInputFiles("#file-input", join(fixturesDir, "large.png"));
      await page.waitForFunction(() => typeof window.__releaseDecode === "function", null, { timeout: 30000 });
      const during = await panelState(page);
      const rows = await renderedRows(page);
      check((await currentRun(page)) === before, "the held-back run finished too early for this check");
      check(rows.rows.every((r) => r.percent === "" && r.band === null && r.note === null), "while a new image is analyzed, the rows still show the previous image's values");
      check(during.idle && during.runInfo === "" && during.announcer === "" && during.modelEmpty, `while a new image is analyzed, the old result is still on screen (${JSON.stringify(during)})`);
      await page.evaluate(() => window.__releaseDecode());
      const done = await nextResult(page, before);
      check(done.source.width === 3000 && (await renderedRows(page)).rows.every((r) => r.percent.endsWith("%")), "the held-back run did not finish with a result");
      console.log("new image: previous results cleared before the new run finished");
    }

    // Input check, state 1: a blank page. No percentages, no band chips, the reason, and no way to force them.
    for (const [mode, target] of [["browser", page], ["server", serverPage]]) {
      const blank = await chooseFile(target, join(fixturesDir, "blank.png"));
      const state = await panelState(target);
      const rows = await renderedRows(target);
      check(blank.input.blank === true && blank.input.usable === false, `${mode} mode: blank image, input is ${JSON.stringify(blank.input)}`);
      check(decodedRef["blank.png"].blank === true && (mode === "server" || blank.localInput.blank === true), `${mode} mode: the blank rule disagrees with Python`);
      check(state.noteVisible && state.noteTitle === "This image looks blank." && state.noteKind === "blank", `${mode} mode: blank image, the note is ${JSON.stringify(state.noteTitle)}`);
      check(!state.showAnywayVisible, `${mode} mode: a blank image offers "Show estimates anyway"`);
      check(rows.rows.length === expectedRows.length && rows.rows.every((r) => r.percent === "" && r.band === null && r.note === null && r.barWidth === "0%"), `${mode} mode: a blank image shows percentages or bands`);
      check(/No estimates are shown/.test(state.announcer), `${mode} mode: blank image, the announcement is "${state.announcer}"`);
      check(blank.response.predictions.length === expectedRows.length, `${mode} mode: the result object of a blank image lists no predictions`);
      // The note also covers pictures with very low contrast, and says what helps.
      check(
        /almost no contrast/.test(state.noteText) && /very low contrast/.test(state.noteText) && /thin colored lines on a dark screen/.test(state.noteText) && /tighter crop/.test(state.noteText) && /more contrast/.test(state.noteText),
        `${mode} mode: the blank note does not explain the low contrast case: ${state.noteText}`,
      );
    }
    console.log("blank image: no percentages and no bands, reason shown, no override (browser and server mode)");

    // Very low contrast: thin blue traces on a black screen are a few gray levels above the
    // screen after the downscale, so the blank rule applies, on both sides. What the note
    // promises holds: a tighter crop of the same picture, or brighter traces, are not blank.
    for (const [mode, target] of [["browser", page], ["server", serverPage]]) {
      const dark = await chooseFile(target, join(fixturesDir, "dark_screen.png"));
      const state = await panelState(target);
      const rows = await renderedRows(target);
      check(dark.input.blank === true && dark.input.usable === false && decodedRef["dark_screen.png"].blank === true, `${mode} mode: dark_screen.png, input is ${JSON.stringify(dark.input)} (Python: blank ${decodedRef["dark_screen.png"].blank})`);
      check(state.noteVisible && state.noteKind === "blank" && !state.showAnywayVisible && rows.rows.every((r) => r.percent === "" && r.band === null), `${mode} mode: dark_screen.png is not treated as blank on the page`);
      for (const name of ["dark_screen_crop.png", "dark_screen_bright.png"]) {
        const better = await chooseFile(target, join(fixturesDir, name));
        const after = await panelState(target);
        check(better.input.blank === false && decodedRef[name].blank === false, `${mode} mode: ${name} is called blank (${JSON.stringify(better.input)}, Python: blank ${decodedRef[name].blank})`);
        check(after.noteKind !== "blank", `${mode} mode: ${name} shows the blank note`);
      }
    }
    console.log("very low contrast: thin blue traces on a black screen count as blank; a tighter crop and brighter traces do not (browser, server, Python)");

    // Input check, state 2: a picture that is not an ECG. Same, plus "Show estimates anyway".
    for (const [mode, target] of [["browser", page], ["server", serverPage]]) {
      const other = await chooseFile(target, join(fixturesDir, "not_ecg.png"));
      let state = await panelState(target);
      let rows = await renderedRows(target);
      check(other.input.blank === false && other.input.ecg_page === false && other.input.usable === false, `${mode} mode: non-ECG image, input is ${JSON.stringify(other.input)}`);
      check(other.input.ecg_page_probability < meta.input_check.threshold, `${mode} mode: non-ECG image passed the check with ${other.input.ecg_page_probability}`);
      check(state.noteVisible && state.noteTitle === "This does not look like a full 12-lead ECG page." && state.noteKind === "notEcg", `${mode} mode: non-ECG image, the note is ${JSON.stringify(state.noteTitle)}`);
      check(/generated examples/.test(state.noteText) && /can be wrong/.test(state.noteText), `${mode} mode: the note does not say that the check can be wrong: ${state.noteText}`);
      check(/on its side or is upside down, turn it with the Rotate button/.test(state.noteText), `${mode} mode: the note does not point to the Rotate button for a turned page: ${state.noteText}`);
      check(state.showAnywayVisible, `${mode} mode: a non-ECG image does not offer "Show estimates anyway"`);
      check(rows.rows.every((r) => r.percent === "" && r.band === null && r.note === null && r.barWidth === "0%"), `${mode} mode: a non-ECG image shows percentages or bands`);
      check(!state.forced && rows.rows.every((r) => r.flag === null), `${mode} mode: a non-ECG image is marked as overridden before the button was used`);
      await target.click("#show-anyway");
      state = await panelState(target);
      rows = await renderedRows(target);
      check(rows.rows.every((r) => r.percent.endsWith("%")), `${mode} mode: "Show estimates anyway" did not show the percentages`);
      // The override stays visible on the rows themselves, for when the note has scrolled away:
      // every row with a number is tagged, and the chips and bars lose their band colors.
      {
        const marks = await bandColors(target);
        check(state.forced && rows.rows.every((r) => r.flag === OVERRIDE_TAG) && marks.tagsVisible, `${mode} mode: after the override the rows are tagged ${JSON.stringify(rows.rows.map((r) => r.flag))}`);
        check(marks.chips.length === 1 && marks.bars.length === 1, `${mode} mode: after the override the chips and bars still carry band colors (${JSON.stringify(marks)})`);
        const firstTag = await placeOf(target, { name: ".rows .row .row-name", tag: ".rows .row .row-flag", bar: ".rows .row .bar" });
        check(firstTag.stacked("name", "tag", "bar"), `${mode} mode: the override tag does not stand between the name and the bar (${JSON.stringify(firstTag.at)})`);
      }
      check(state.noteVisible && state.noteKind === "forced" && !state.showAnywayVisible && /because you asked/.test(state.noteText), `${mode} mode: after the override the note is ${JSON.stringify(state)}`);
      check(await target.evaluate(() => document.activeElement === document.getElementById("results-title")), `${mode} mode: keyboard focus was lost after the override`);
      // The override belongs to that result only: the next image is checked again.
      await chooseFile(target, join(fixturesDir, "not_ecg.png"));
      check((await renderedRows(target)).rows.every((r) => r.percent === "" && r.flag === null) && !(await panelState(target)).forced, `${mode} mode: the override carried over to the next image`);
      // A picture that passes the check is drawn as usual: no tag, and the chips have the colors of their bands.
      await chooseFile(target, join(fixturesDir, "photo.jpg"));
      const usual = await bandColors(target);
      const usualRows = (await renderedRows(target)).rows;
      check(usualRows.every((r) => r.percent.endsWith("%") && r.flag === null) && !(await panelState(target)).forced, `${mode} mode: a usable picture after an override is still marked`);
      check(usual.bands.length < 2 || usual.chips.length > 1, `${mode} mode: a usual result draws the bands ${JSON.stringify(usual.bands)} in one chip color`);
    }
    console.log("non-ECG image: no percentages until \"Show estimates anyway\" is used; then every row is tagged and the band colors are muted (browser and server mode)");

    // Rotate button, browser mode: each click turns the image 90 degrees clockwise and reruns.
    {
      const name = ROTATED[0];
      const upright = await chooseFile(page, join(fixturesDir, name));
      check(upright.rotation === 0 && (await page.isVisible("#rotate-button")), "the Rotate button is not shown with an image");
      for (const degrees of [90, 180, 270]) {
        const turned = await rotateOnce(page);
        const reference = new Uint8Array(readFileSync(join(work, `${name}.rot${degrees}.gray`)));
        const d = grayDiff(turned.inputGray, reference);
        const state = await panelState(page);
        check(turned.rotation === degrees && d.count === 0, `${name} rotated ${degrees}: ${d.count} model input pixels differ from Python (rotation reported: ${turned.rotation})`);
        check(state.rotate === String(degrees) && state.rotateState === `Turned ${degrees} degrees clockwise.`, `${name} rotated ${degrees}: the preview shows ${JSON.stringify([state.rotate, state.rotateState])}`);
      }
      const back = await rotateOnce(page);
      check(back.rotation === 0 && back.inputHash === upright.inputHash, `${name}: four quarter turns did not return to the first picture`);
      // A sideways page is repaired: the WebP whose EXIF rotation is ignored, turned once, equals
      // the PNG of the same page whose EXIF rotation is applied.
      const sideways = await chooseFile(page, join(fixturesDir, "exif6.webp"));
      const applied = decodedRef["exif6.png"];
      check(sideways.rotation === 0 && sideways.source.width === applied.height && sideways.source.height === applied.width, "a new image did not start without rotation, or exif6.webp is not stored sideways");
      const repaired = await rotateOnce(page);
      const want = new Uint8Array(readFileSync(join(work, "exif6.png.gray")));
      check(grayDiff(repaired.inputGray, want).count === 0, "exif6.webp turned by 90 degrees is not the upright page of exif6.png");
      console.log("rotate (browser mode): 90, 180, 270 identical to Python, four turns return to the start, a sideways page is repaired");
    }

    // Rotate button, server mode: the server gets rotate= and builds the same picture.
    {
      for (const name of ROTATED) {
        const fx = FIXTURES.find((f) => f.file === name);
        const bytes = readFileSync(join(fixturesDir, name));
        await chooseFile(serverPage, join(fixturesDir, name));
        const turned = await rotateOnce(serverPage);
        const api = await serverPredict(base, name, bytes, fx.type, 90);
        const reference = new Uint8Array(readFileSync(join(work, `${name}.rot90.gray`)));
        check(turned.rotation === 90 && turned.inputHash === api.debug.input_hash && api.debug.rotate === 90, `${name}: server mode after one turn used the picture ${turned.inputHash}, /api/predict?rotate=90 gives ${api.debug.input_hash}`);
        check(maxAbsDiff(turned.logits, api.debug.logits) === 0, `${name}: server mode after one turn has other logits than /api/predict?rotate=90`);
        if (fx.lossless) {
          check(turned.inputMatchesServer === true && grayDiff(turned.inputGray, reference).count === 0, `${name}: server mode after one turn, the local picture differs from the server's`);
        }
      }
      check(serverPage.requests.some((r) => r.method === "POST" && /[?&]rotate=90(&|$)/.test(r.url)), "server mode did not send rotate=90");
      check(serverPage.requests.filter((r) => r.method === "POST").every((r) => /[?&]rotate=(0|90|180|270)(&|$)/.test(r.url)), "server mode sent a request without a valid rotate parameter");
      console.log("rotate (server mode): the server receives rotate=90 and builds the same picture as Python");
    }

    // Missing metric values print "n/a", never 0.000.
    {
      const withHoles = meta.tasks.find((t) => t.trained && t.group !== "aux" && Object.values(t.metrics ?? {}).some((m) => m.auroc === null));
      check(Boolean(withHoles), "the placeholder metadata has no task with a missing metric value");
      if (withHoles) {
        await chooseFile(page, join(fixturesDir, "small.png"));
        const cells = await page.evaluate((key) => [...document.querySelectorAll(`li[data-key="${key}"] table tbody tr`)].map((tr) => [...tr.children].map((c) => c.textContent)), withHoles.key);
        const hole = Object.values(withHoles.metrics).findIndex((m) => m.auroc === null);
        check(cells[hole]?.[1] === "n/a" && cells[hole]?.[2] === "n/a", `${withHoles.key}: missing AUROC and AUPRC are shown as ${JSON.stringify(cells[hole])}`);
        check(!cells.flat().some((c) => /NaN|null|undefined/.test(c)) && !cells[hole].includes("0.000"), `${withHoles.key}: the metrics table shows ${JSON.stringify(cells)}`);
        console.log(`missing metric values: shown as "n/a" (${withHoles.key}: ${cells[hole].join(" | ")})`);
      }
    }

    // A percentage just under a cut: the usual rounding would print both as the same number
    // ("43%" in the intermediate band, "high at 43% or above"), so the row adds decimals.
    {
      const first = await chooseFile(page, join(fixturesDir, "small.png"));
      const target = first.response.predictions.find((q) => q.thresholds && q.probability > 0.12 && q.probability < 0.88) ?? first.response.predictions.find((q) => q.thresholds);
      const prob = target.probability;
      const delta = [0.0004, 0.00004, 0.000004].find((d) => Number.parseFloat(formatProbability(prob)) >= Number.parseFloat(formatCut(prob + d)));
      check(delta !== undefined, `could not build a cut that rounds like the probability ${prob}`);
      const cut = prob + (delta ?? 0.0004);
      const changed = structuredClone(meta);
      const task = changed.tasks.find((t) => t.key === target.key);
      task.thresholds.sens90.threshold = prob / 2;
      task.thresholds.spec90.threshold = cut;
      const cutPage = await openApp(context, `${base}/`, (pg) => pg.route("**/model/model_meta.json", (route) => route.fulfill({ json: changed })));
      const again = await chooseFile(cutPage, join(fixturesDir, "small.png"));
      const row = (await renderedRows(cutPage)).rows.find((r) => r.key === target.key);
      const shownCut = /and the ([\d.]+)% cut/.exec(row.note ?? "")?.[1];
      check(Math.abs(again.response.predictions.find((q) => q.key === target.key).probability - prob) < 1e-12, "the changed metadata changed a probability");
      check(row.band === "Intermediate", `${target.key}: ${prob} under the cut ${cut} is shown as ${row.band}`);
      check(shownCut !== undefined && Number.parseFloat(row.percent) < Number.parseFloat(shownCut), `${target.key}: the row shows ${row.percent} in the intermediate band next to a cut of ${shownCut}%`);
      check(row.percent !== formatProbability(prob), `${target.key}: the row did not add decimals (${row.percent})`);
      const cutsText = await cutPage.evaluate((key) => document.querySelector(`li[data-key="${key}"] .row-details`).textContent, target.key);
      check(cutsText.includes(`${shownCut}% or above`), `${target.key}: the opened row prints the cut differently from the row (${shownCut}%)`);
      console.log(`percentage next to a cut: ${target.key} shows ${row.percent} with the cut at ${shownCut}% (usual rounding: ${formatProbability(prob)} and ${formatCut(cut)})`);
      await cutPage.close();
    }

    // Estimates that apply only to sinus rhythm ECGs (ecgai.meta.sinus_only_rule_fires): when a
    // rhythm head (AF or flutter now, paced rhythm) is in its high band, the two AF risk rows
    // show no percentage, no band and no bar, and say why. In the placeholder the AF risk heads
    // are not trained, so reference.py writes copies of its metadata in which they are, and in
    // which the rhythm heads sit in a fixed band whatever the picture.
    {
      const ruleDir = join(work, "sinus_rule");
      const made = spawnSync(python, [join(here, "reference.py"), "sinus-rule", "--out", ruleDir, "--model-dir", modelDir], { cwd: root, encoding: "utf8" });
      if (made.status !== 0) throw new Error(`reference.py sinus-rule failed:\n${made.stderr}`);
      const ruleCases = JSON.parse(readFileSync(join(ruleDir, "cases.json"), "utf8"));
      const picture = join(fixturesDir, "small.png");
      const isRisk = (row) => SINUS_ONLY_TASKS.includes(row.key);

      /** Compare the rows and the summary of the result on screen with the rule. `last` is window.__ecgLast of that run. */
      const checkRule = async (target, label, last, fires) => {
        const rows = (await renderedRows(target)).rows;
        const state = await panelState(target);
        const predictions = last.response.predictions;
        const risk = rows.filter(isRisk);
        const riskResults = predictions.filter(isRisk);
        check(risk.length === SINUS_ONLY_TASKS.length && riskResults.length === SINUS_ONLY_TASKS.length, `${label}: expected ${SINUS_ONLY_TASKS.length} AF risk rows, the page shows ${risk.length}`);
        check(rows.filter((r) => !isRisk(r)).every((r) => r.percent.endsWith("%") && r.applies === "" && r.barVisible && r.note !== NOT_SHOWN_NOTE), `${label}: a row other than the AF risk rows is not shown as usual`);
        check(predictions.every((p) => p.applies === !(fires && isRisk(p))), `${label}: "applies" in the result is ${JSON.stringify(predictions.map((p) => [p.key, p.applies]))}`);
        check(predictions.every((p) => Object.hasOwn(p, "applies_note") === (p.applies === false)), `${label}: "applies_note" stands on a row that applies, or is missing on one that does not`);
        // The first AF risk head is fixed in its high band by the metadata of these cases.
        check(riskResults[0]?.band === "high", `${label}: ${riskResults[0]?.key} is not in its high band (${riskResults[0]?.band})`);
        const summaries = await target.evaluate((keys) => keys.map((key) => document.querySelector(`li[data-key="${key}"] summary`).textContent), SINUS_ONLY_TASKS);
        if (fires) {
          for (const r of risk) {
            check(r.percent === "" && r.band === null && !r.barVisible && r.barWidth === "0%", `${label}: ${r.key} does not apply, but the row shows ${JSON.stringify([r.percent, r.band, r.barVisible, r.barWidth])}`);
            check(r.note === NOT_SHOWN_NOTE && r.applies === "false" && r.scope === null && r.hiddenText === null, `${label}: ${r.key} does not apply, the row says ${JSON.stringify([r.note, r.applies, r.scope, r.hiddenText])}`);
          }
          check(summaries.every((text) => !/\d\s*%/.test(text) && !/High|Intermediate|Low/.test(text)), `${label}: a row that does not apply still prints a number or a band: ${JSON.stringify(summaries)}`);
          // The result object keeps the raw values; only the page leaves them out.
          check(riskResults.every((p) => typeof p.probability === "number" && p.band !== null && p.applies_note === APPLIES_NOTE), `${label}: the result dropped the raw values or the note of a row that does not apply`);
          check(
            state.announcer.includes(`Analysis complete, ${predictions.length - risk.length} estimates.`) && state.announcer.endsWith(" 2 estimates are not shown, because they do not apply to this ECG."),
            `${label}: the summary for screen readers is: ${state.announcer}`,
          );
          check(riskResults.every((p) => !state.announcer.includes(p.name)), `${label}: the summary for screen readers names a row that is not shown: ${state.announcer}`);
        } else {
          for (const r of risk) {
            check(r.percent.endsWith("%") && r.band !== null && r.barVisible && r.applies === "", `${label}: ${r.key} applies, but the row shows ${JSON.stringify([r.percent, r.band, r.barVisible, r.applies])}`);
            check(r.scope === ROW_SCOPE[r.key].always && r.note !== null && r.note !== NOT_SHOWN_NOTE, `${label}: ${r.key} applies, the row says ${JSON.stringify([r.scope, r.note])}`);
          }
          check(state.announcer.includes(`Analysis complete, ${predictions.length} estimates.`) && !/not shown/.test(state.announcer), `${label}: the summary for screen readers is: ${state.announcer}`);
          check(/High band: [^.]*/.exec(state.announcer)?.[0].includes(riskResults[0].name) === true, `${label}: the summary for screen readers does not name ${riskResults[0].key} in the high band: ${state.announcer}`);
        }
        return { rows, predictions };
      };

      // Browser mode, every case: the page gets the changed metadata in place of the placeholder's.
      const seen = {};
      for (const [name, { fires }] of Object.entries(ruleCases)) {
        const changed = JSON.parse(readFileSync(join(ruleDir, name, "model_meta.json"), "utf8"));
        const rulePage = await openApp(context, `${base}/`, (pg) => pg.route("**/model/model_meta.json", (route) => route.fulfill({ json: changed })));
        // Before any image the AF risk rows say whom they apply to, and nothing is marked.
        const idle = (await renderedRows(rulePage)).rows.filter(isRisk);
        check(idle.length === SINUS_ONLY_TASKS.length && idle.every((r) => r.scope === ROW_SCOPE[r.key].always && r.applies === "" && r.note === null && r.percent === ""), `sinus rule, case ${name}: the idle AF risk rows are ${JSON.stringify(idle)}`);
        // Each row has its own line: the two differ in the time span, and both say that the flag can miss.
        check(idle[0]?.scope !== idle[1]?.scope && idle.every((r) => /Check the rhythm yourself/.test(r.scope ?? "") && /that flag can miss/.test(r.scope ?? "")), `sinus rule, case ${name}: the lines of the AF risk rows are ${JSON.stringify(idle.map((r) => r.scope))}`);
        const last = await chooseFile(rulePage, picture);
        check(last.input.usable === true, `sinus rule, case ${name}: the test picture did not pass the input check`);
        seen[name] = await checkRule(rulePage, `sinus rule, case ${name} (browser mode)`, last, fires);
        if (name === "afib") {
          // An opened row that does not apply still explains the estimate, without the value of this ECG.
          await rulePage.click(`li[data-key="${SINUS_ONLY_TASKS[0]}"] summary`);
          const opened = await rulePage.evaluate((key) => {
            const li = document.querySelector(`li[data-key="${key}"]`);
            return { open: li.querySelector("details").open, details: li.querySelector(".row-details").textContent };
          }, SINUS_ONLY_TASKS[0]);
          check(opened.open && /Bands/.test(opened.details) && /Training data/.test(opened.details), `sinus rule: the opened row that does not apply shows ${JSON.stringify(opened).slice(0, 200)}`);
          if (screenshotsDir) await rulePage.screenshot({ path: join(screenshotsDir, "sinus_rule_not_shown.png"), fullPage: true });
          // A picture the input check turns away: nothing is shown at all, so no row is singled
          // out. After "Show estimates anyway" the rule holds as for a usable picture.
          const away = await chooseFile(rulePage, join(fixturesDir, "not_ecg.png"));
          const withheld = (await renderedRows(rulePage)).rows;
          check(away.input.usable === false && away.response.predictions.filter(isRisk).every((p) => p.applies === false), "sinus rule: the result of a picture that is not an ECG does not carry the rule");
          check(withheld.every((r) => r.percent === "" && r.band === null && r.note === null && r.applies === "" && r.hiddenText === "estimate not shown"), `sinus rule: a picture that is not an ECG shows ${JSON.stringify(withheld.filter(isRisk))}`);
          await rulePage.click("#show-anyway");
          await checkRule(rulePage, "sinus rule, case afib after \"Show estimates anyway\"", away, true);
          // The rule is applied to every new result: the same picture again, then turned once.
          await chooseFile(rulePage, picture);
          await checkRule(rulePage, "sinus rule, case afib, after a turn with the Rotate button", await rotateOnce(rulePage), true);
        }
        check(rulePage.consoleErrors.length === 0, `sinus rule, case ${name}: console errors ${JSON.stringify(rulePage.consoleErrors)}`);
        await rulePage.close();
      }
      // The same picture and the same weights in every case: the AF risk numbers are the same,
      // the rule alone decides whether they are shown.
      const riskNumbers = (name) => JSON.stringify(seen[name].predictions.filter(isRisk).map((p) => p.probability));
      check(Object.keys(seen).every((name) => riskNumbers(name) === riskNumbers("sinus")), "sinus rule: the AF risk numbers differ between the cases");
      const fired = Object.keys(ruleCases).filter((name) => ruleCases[name].fires);
      const quiet = Object.keys(ruleCases).filter((name) => !ruleCases[name].fires);
      check(fired.length >= 2 && quiet.length >= 3, `sinus rule: expected cases with and without the rule, got ${JSON.stringify(ruleCases)}`);

      // Server mode: a second server holds the model of the case "afib". Its answer carries
      // "applies", the page in server mode draws the same rows as the page in browser mode, and
      // the API answer for a client is the same object.
      const rulePort = await freePort();
      const ruleBase = `http://127.0.0.1:${rulePort}`;
      ruleServer = startProcess(python, ["-m", "ecgai.serve", "--host", "127.0.0.1", "--port", String(rulePort), "--model-dir", join(ruleDir, "afib"), "--web-dir", webDir]);
      await waitForHttp(`${ruleBase}/api/health`, ruleServer, "ecgai.serve (sinus rule model)");
      const api = await serverPredict(ruleBase, "small.png", readFileSync(picture), "image/png");
      const apiRisk = api.predictions.filter(isRisk);
      check(apiRisk.length === SINUS_ONLY_TASKS.length && apiRisk.every((p) => p.applies === false && p.applies_note === APPLIES_NOTE && typeof p.probability === "number" && p.band !== null), `sinus rule: /api/predict answers ${JSON.stringify(apiRisk.map((p) => [p.key, p.applies, p.applies_note, p.band]))}`);
      check(api.predictions.filter((p) => !isRisk(p)).every((p) => p.applies === true && !Object.hasOwn(p, "applies_note")), "sinus rule: /api/predict marks another row as not applicable");
      const appliesOf = (predictions) => JSON.stringify(predictions.map((p) => [p.key, p.applies, p.applies_note ?? null]));
      check(appliesOf(api.predictions) === appliesOf(seen.afib.predictions), "sinus rule: /api/predict and the browser disagree on which rows apply");
      const ruleServerPage = await openApp(context, `${ruleBase}/?server=1`);
      const viaServer = await chooseFile(ruleServerPage, picture);
      check(viaServer.mode === "server", "sinus rule: the second page is not in server mode");
      const serverSeen = await checkRule(ruleServerPage, "sinus rule, case afib (server mode)", viaServer, true);
      const shownAs = (rows) => JSON.stringify(rows.filter(isRisk).map((r) => [r.key, r.percent, r.band, r.note, r.barVisible, r.scope, r.applies]));
      check(shownAs(serverSeen.rows) === shownAs(seen.afib.rows), "sinus rule: server mode draws the AF risk rows differently from browser mode");
      check(ruleServerPage.consoleErrors.length === 0, `sinus rule, server mode: console errors ${JSON.stringify(ruleServerPage.consoleErrors)}`);
      await ruleServerPage.close();
      await stopProcess(ruleServer);
      ruleServer = null;
      console.log(
        `sinus rule: AF risk rows not shown (no percentage, band or bar, with the reason) in the cases ${fired.join(", ")}, in browser mode and server mode; ` +
          `shown with the line about sinus rhythm in the cases ${quiet.join(", ")}; /api/predict carries "applies" and "applies_note"`,
      );
    }

    // A phone-sized window: the result starts far below the button that was tapped, so the page
    // scrolls to it. With reduced motion the scroll is not animated. A turn with the Rotate
    // button does not scroll: the user is looking at the preview.
    for (const reducedMotion of ["reduce", "no-preference"]) {
      const phone = await browser.newContext({ viewport: { width: 390, height: 664 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true, reducedMotion });
      const phonePage = await openApp(phone, `${base}/`, (pg) =>
        pg.addInitScript(() => {
          window.__scrolls = [];
          const original = Element.prototype.scrollIntoView;
          Element.prototype.scrollIntoView = function (options) {
            window.__scrolls.push({ id: this.id, behavior: options?.behavior ?? null });
            return original.call(this, options);
          };
        }),
      );
      const place = () =>
        phonePage.evaluate(() => {
          const title = document.getElementById("results-title").getBoundingClientRect();
          return { top: title.top, bottom: title.bottom, height: window.innerHeight, scrollY: window.scrollY, scrolls: window.__scrolls, overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth };
        });
      const before = await place();
      check(before.top > before.height, `phone, ${reducedMotion}: the results heading is already in view before any image (top ${before.top})`);
      await chooseFile(phonePage, join(fixturesDir, "small.png"));
      await phonePage.waitForFunction(() => {
        const title = document.getElementById("results-title").getBoundingClientRect();
        return title.top >= 0 && title.bottom <= window.innerHeight;
      }, null, { timeout: 10000 }).catch(() => {});
      await settleScroll(phonePage); // an animated scroll is still under way when the heading comes into view
      const after = await place();
      check(after.top >= 0 && after.bottom <= after.height && after.scrollY > 0, `phone, ${reducedMotion}: after the run the results heading is at ${Math.round(after.top)} px in a window of ${after.height} px`);
      check(after.scrolls.length === 1 && after.scrolls[0].behavior === (reducedMotion === "reduce" ? "auto" : "smooth"), `phone, ${reducedMotion}: the scroll calls were ${JSON.stringify(after.scrolls)}`);
      check(after.overflow <= 0, `phone, ${reducedMotion}: the page is ${after.overflow} px wider than the window`);
      // The two previews and the Rotate button stand right under the heading, in the same window.
      {
        const at = await placeOf(phonePage, { previews: "#previews", rotate: "#rotate-button", model: "#model-figure" });
        check(after.scrolls[0]?.id === "results-panel" && at.inside("rotate") && at.inside("model"), `phone, ${reducedMotion}: after the run the previews and the Rotate button are at ${JSON.stringify(at.at)} in a window of ${at.height} px`);
      }
      await rotateOnce(phonePage);
      const turned = await place();
      check(turned.scrolls.length === after.scrolls.length, `phone, ${reducedMotion}: a turn with the Rotate button scrolled the page (${JSON.stringify(turned.scrolls)})`);
      // A file the page cannot use, given while the results fill the window: the page goes back
      // to the message under the buttons, so the refusal cannot be missed.
      {
        const refused = await giveRefused(phonePage, { name: "empty.png", mimeType: "image/png", buffer: Buffer.alloc(0) });
        const at = await placeOf(phonePage, { error: "#error", buttons: "#choose-button" });
        const scrolls = await phonePage.evaluate(() => window.__scrolls);
        check(refused.error === `The file is empty. ${EARLIER_GONE}` && !refused.ran, `phone, ${reducedMotion}: an empty file gave ${JSON.stringify([refused.error, refused.ran])}`);
        check(at.inside("error") && at.stacked("buttons", "error"), `phone, ${reducedMotion}: the message about a refused file is at ${JSON.stringify(at.at)} in a window of ${at.height} px`);
        check(scrolls.length === after.scrolls.length + 1 && scrolls.at(-1).id === "error" && scrolls.at(-1).behavior === (reducedMotion === "reduce" ? "auto" : "smooth"), `phone, ${reducedMotion}: the scroll calls after a refused file were ${JSON.stringify(scrolls)}`);
        check(!refused.previewsVisible && !refused.rotateVisible && refused.idle, `phone, ${reducedMotion}: after a refused file the page still shows ${JSON.stringify([refused.previewsVisible, refused.rotateVisible, refused.idle])}`);
      }
      if (reducedMotion === "reduce") {
        if (screenshotsDir) await phonePage.screenshot({ path: join(screenshotsDir, "phone_after_run.png") });
        console.log(`phone window (390 x 664): the results heading moves from ${Math.round(before.top)} px to ${Math.round(after.top)} px after a run, with the previews and the Rotate button in view; scroll "${after.scrolls[0]?.behavior}" with reduced motion, "smooth" without; the message about a refused file is scrolled into view`);
      }
      // "Show estimates anyway" on a phone: the page stays where the button was tapped. The
      // heading takes the keyboard focus, and it stands above the previews: a scroll to it would
      // push the note and the numbers that were asked for below the window.
      {
        await chooseFile(phonePage, join(fixturesDir, "not_ecg.png"));
        await settleScroll(phonePage);
        await phonePage.locator("#show-anyway").scrollIntoViewIfNeeded();
        await settleScroll(phonePage);
        const spots = { title: "#results-title", note: "#input-note", button: "#show-anyway", firstNumber: "#results-panel .rows .row .row-pct" };
        const asked = await placeOf(phonePage, spots);
        check(asked.inside("button") && !asked.inside("title"), `phone, ${reducedMotion}: the test expected the button "Show estimates anyway" in the window and the heading above it (${JSON.stringify(asked.at)})`);
        await phonePage.tap("#show-anyway");
        await settleScroll(phonePage);
        const shown = await placeOf(phonePage, spots);
        const state = await panelState(phonePage);
        check(state.noteKind === "forced" && (await phonePage.evaluate(() => document.activeElement === document.getElementById("results-title"))), `phone, ${reducedMotion}: after the override the note is "${state.noteKind}" or the keyboard focus is not on the heading`);
        check(
          shown.scrollY === asked.scrollY && shown.inside("note") && shown.at.note.top === asked.at.note.top,
          `phone, ${reducedMotion}: "Show estimates anyway" moved the page from ${asked.scrollY} px to ${shown.scrollY} px; the note is at ${JSON.stringify(shown.at.note)} and the first number at ${JSON.stringify(shown.at.firstNumber)} in a window of ${shown.height} px`,
        );
        if (reducedMotion === "reduce") console.log(`phone window (390 x 664): "Show estimates anyway" leaves the page in place (${shown.scrollY} px), with the note at ${shown.at.note?.top} px and the first number at ${shown.at.firstNumber?.top} px`);
      }
      await phone.close();
    }

    // Desktop window: nothing scrolls (the results are next to the upload box), and the metrics
    // table of an opened row fits its box. Before, long names of evaluation sets pushed the
    // columns "ECGs" and "Positives" out of sight.
    {
      const changed = structuredClone(meta);
      for (const t of changed.tasks) {
        if (t.trained && t.metrics?.test_clean) t.metrics = { ...t.metrics, test_varied: { ...t.metrics.test_clean } };
      }
      const widePage = await openApp(context, `${base}/`, (pg) =>
        pg.route("**/model/model_meta.json", (route) => route.fulfill({ json: changed })).then(() =>
          pg.addInitScript(() => {
            window.__scrolls = 0;
            const original = Element.prototype.scrollIntoView;
            Element.prototype.scrollIntoView = function (options) {
              window.__scrolls += 1;
              return original.call(this, options);
            };
          }),
        ),
      );
      await chooseFile(widePage, join(fixturesDir, "small.png"));
      const tables = await widePage.evaluate(() => {
        for (const details of document.querySelectorAll(".row details")) details.open = true;
        return {
          scrolls: window.__scrolls,
          scrollY: window.scrollY,
          tables: [...document.querySelectorAll(".row .table-wrap")].map((wrap) => {
            const box = wrap.getBoundingClientRect();
            const last = wrap.querySelector("thead th:last-child").getBoundingClientRect();
            return { key: wrap.closest("li").dataset.key, scrollWidth: wrap.scrollWidth, clientWidth: wrap.clientWidth, lastColumnInside: last.right <= box.right + 0.5, rows: wrap.querySelectorAll("tbody tr").length, names: [...wrap.querySelectorAll("tbody th")].map((th) => th.textContent) };
          }),
        };
      });
      check(tables.scrolls === 0 && tables.scrollY === 0, `desktop window: the page scrolled after a run (${tables.scrolls} calls, scrollY ${tables.scrollY})`);
      check(tables.tables.length > 0 && tables.tables.some((t) => t.names.includes("Test, varied pages (rare layouts, gains and speeds)")), "desktop window: no metrics table with the long evaluation set name was found");
      const cut = tables.tables.filter((t) => t.scrollWidth > t.clientWidth || !t.lastColumnInside);
      check(cut.length === 0, `desktop window: the metrics table is cut off in ${cut.length} rows, for example ${JSON.stringify(cut[0])}`);
      console.log(`desktop window (1280 x 900): ${tables.tables.length} metrics tables fit their box (widest content ${Math.max(...tables.tables.map((t) => t.scrollWidth))} px in ${tables.tables[0]?.clientWidth} px), no scroll after a run`);
      await widePage.close();
    }

    // A laptop window (1366 x 768). The user must see the model's picture before a number, so
    // after a sample the heading, both previews, the Rotate button and the first number stand
    // in the window together. A refused file shows its message inside the window. The input
    // panel, which stays in view while the results scroll, can be read to its end.
    {
      const laptop = await browser.newContext({ viewport: { width: 1366, height: 768 } });
      const lap = await openApp(laptop, `${base}/`);
      const sampleList = JSON.parse(readFileSync(join(webDir, "samples", "samples.json"), "utf8")).samples;
      const spots = {
        panel: ".input-panel",
        title: "#results-title",
        previews: "#previews",
        original: "#original-figure",
        model: "#model-figure",
        rotate: "#rotate-button",
        caveat: "#results-caveat",
        firstRow: "#results-panel .rows .row",
        firstNumber: "#results-panel .rows .row .row-pct",
        error: "#error",
        buttons: "#choose-button",
      };
      const shown = await clickSample(lap, sampleList[0].file);
      await settleScroll(lap);
      let at = await placeOf(lap, spots);
      check(shown.input.usable === true && (await renderedRows(lap)).rows[0].percent.endsWith("%"), `laptop window: the sample ${sampleList[0].file} shows no numbers with the placeholder model`);
      const together = ["title", "original", "model", "rotate", "firstNumber"];
      check(together.every((name) => at.inside(name)), `laptop window, after a sample: not all of ${together.join(", ")} are inside the window of ${at.height} px: ${JSON.stringify(at.at)}`);
      check(at.at.panel !== null && at.at.previews !== null && at.at.panel.right <= at.at.previews.left, `laptop window: the previews are not in the results column (${JSON.stringify([at.at.panel, at.at.previews])})`);
      check(at.stacked("previews", "caveat", "firstRow"), `laptop window: the paragraph about real pictures does not stand between the previews and the first row (${JSON.stringify(at.at)})`);
      const afterSample = at;

      // The input panel in its tallest state: a photo sample is named, and a message is shown
      // (a paste without an image keeps the picture). Wherever the page is scrolled to, a
      // panel that sticks to the top of the window ends inside the window, and its last line
      // can be reached by scrolling the panel itself.
      await clickSample(lap, sampleList.at(-1).file);
      await lap.evaluate(() => document.dispatchEvent(new ClipboardEvent("paste", { clipboardData: new DataTransfer(), bubbles: true, cancelable: true })));
      const kept = await panelState(lap);
      check(/clipboard does not hold an image/.test(kept.error) && kept.previewsVisible && kept.rotateVisible && !kept.idle, `a paste without an image: ${JSON.stringify([kept.error, kept.previewsVisible, kept.rotateVisible, kept.idle])}`);
      const reach = [];
      for (const size of [{ width: 1366, height: 768 }, { width: 1280, height: 900 }, { width: 1024, height: 768 }]) {
        await lap.setViewportSize(size);
        const got = await lap.evaluate(() => {
          const panel = document.querySelector(".input-panel");
          const max = document.documentElement.scrollHeight - window.innerHeight;
          const trapped = [];
          let stuck = 0;
          for (let y = 0; y <= max; y += 100) {
            window.scrollTo({ top: y, behavior: "instant" });
            const box = panel.getBoundingClientRect();
            if (box.top > 16.5) continue; // not at the top yet: scrolling the page on still moves the panel up
            if (box.top > 0) stuck++;
            if (box.bottom > window.innerHeight + 0.5) trapped.push({ y, top: Math.round(box.top), bottom: Math.round(box.bottom) });
          }
          panel.scrollTop = panel.scrollHeight;
          const end = panel.lastElementChild.getBoundingClientRect().bottom <= panel.getBoundingClientRect().bottom + 0.5;
          panel.scrollTop = 0;
          const start = panel.firstElementChild.getBoundingClientRect().top >= panel.getBoundingClientRect().top - 0.5;
          window.scrollTo({ top: 0, behavior: "instant" });
          return { columns: getComputedStyle(panel).position === "sticky", stuck, trapped, end, start, content: panel.scrollHeight, box: panel.clientHeight, window: window.innerHeight };
        });
        check(got.columns && got.stuck > 0, `${size.width} x ${size.height}: the input panel does not stay in view while the results scroll (${JSON.stringify(got)})`);
        check(got.trapped.length === 0 && got.end && got.start, `${size.width} x ${size.height}: a part of the input panel cannot be reached: ${JSON.stringify(got)}`);
        reach.push(`${size.width} x ${size.height}: content ${got.content} px in a box of ${got.box} px`);
      }
      await lap.setViewportSize({ width: 1366, height: 768 });

      // A file that is not an image, while a result is on screen: the message stands under the
      // buttons, inside the window, and nothing of the earlier picture stays.
      const refused = await giveRefused(lap, { name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("this is not an image") });
      at = await placeOf(lap, spots);
      check(/^Unsupported file type/.test(refused.error) && refused.error.endsWith(EARLIER_GONE) && !refused.ran, `laptop window, a text file: ${JSON.stringify([refused.error, refused.ran])}`);
      check(at.inside("error") && at.stacked("buttons", "error") && at.at.error.right <= at.at.panel.right, `laptop window: the message about a refused file is at ${JSON.stringify(at.at.error)} in a window of ${at.height} px`);
      check(!refused.previewsVisible && !refused.rotateVisible && refused.idle && refused.hintVisible, `laptop window: after a refused file the page still shows ${JSON.stringify([refused.previewsVisible, refused.rotateVisible, refused.idle, refused.hintVisible])}`);
      const picture = await lap.evaluate(() => {
        const img = document.getElementById("preview-original");
        return { drawn: img.getClientRects().length > 0, src: img.getAttribute("src"), sample: document.getElementById("samples-current").hidden };
      });
      check(!picture.drawn && picture.src === null && picture.sample, `laptop window: after a refused file "Your image" still holds ${JSON.stringify(picture)}`);
      // The file chooser works right after a refused file, and the message goes away.
      const next = await chooseFile(lap, join(fixturesDir, "small.png"));
      const recovered = await panelState(lap);
      check(next.source.width === 300 && recovered.error === "" && recovered.previewsVisible && recovered.rotateVisible, `laptop window: after a refused file the next picture gives ${JSON.stringify([next.source, recovered.error, recovered.previewsVisible])}`);
      // A picture the browser cannot draw (possible in server mode, where the server reads the
      // file itself): the frame of "Your image" stays empty. Shown here with the event the
      // browser sends in that case.
      const frame = await lap.evaluate(() => {
        const img = document.getElementById("preview-original");
        img.dispatchEvent(new Event("error"));
        const broken = { hidden: getComputedStyle(img).display === "none", marked: document.getElementById("original-frame").classList.contains("no-picture") };
        img.dispatchEvent(new Event("load"));
        return { broken, restored: getComputedStyle(img).display !== "none" && !document.getElementById("original-frame").classList.contains("no-picture") };
      });
      check(frame.broken.hidden && frame.broken.marked && frame.restored, `a picture the browser cannot draw: ${JSON.stringify(frame)}`);
      // A file over the size limit, while the result of small.png is on screen: refused with
      // its size and the limit, and nothing of the earlier picture stays. Then the same file
      // and an empty file again: no picture is on screen any more, so these messages do not
      // speak of an earlier picture.
      {
        const big = { name: "big.png", mimeType: "image/png", buffer: Buffer.alloc(16 * 1024 * 1024) };
        const tooLarge = "This file is 16.0 MB. The limit is 15.0 MB.";
        const first = await giveRefused(lap, big);
        const where = await placeOf(lap, spots);
        check(first.error === `${tooLarge} ${EARLIER_GONE}` && !first.ran, `laptop window, a file of 16 MB after a result: ${JSON.stringify([first.error, first.ran])}`);
        check(!first.previewsVisible && !first.rotateVisible && first.idle && (await renderedRows(lap)).rows.every((r) => r.percent === ""), `laptop window: after a file of 16 MB the page still shows ${JSON.stringify([first.previewsVisible, first.rotateVisible, first.idle])}`);
        check(where.inside("error") && where.stacked("buttons", "error"), `laptop window: the message about a file of 16 MB is at ${JSON.stringify(where.at.error)} in a window of ${where.height} px`);
        const second = await giveRefused(lap, big);
        check(second.error === tooLarge && !second.ran, `laptop window, a file of 16 MB with no picture on screen: ${JSON.stringify(second.error)}`);
        const empty = await giveRefused(lap, { name: "empty.png", mimeType: "image/png", buffer: Buffer.alloc(0) });
        check(empty.error === "The file is empty." && !empty.ran, `laptop window, an empty file with no picture on screen: ${JSON.stringify(empty.error)}`);
        const text = await giveRefused(lap, { name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("this is not an image") });
        check(/^Unsupported file type/.test(text.error) && !text.error.includes(EARLIER_GONE) && !text.ran, `laptop window, a text file with no picture on screen: ${JSON.stringify(text.error)}`);
      }
      check(lap.consoleErrors.length === 0, `laptop window: console errors ${JSON.stringify(lap.consoleErrors)}`);
      console.log(
        `laptop window (1366 x 768): after a sample the heading (${afterSample.at.title?.top} px), the previews (to ${afterSample.at.model?.bottom} px), the Rotate button (${afterSample.at.rotate?.top} to ${afterSample.at.rotate?.bottom} px) ` +
          `and the first number (${afterSample.at.firstNumber?.top} to ${afterSample.at.firstNumber?.bottom} px) are in view together; the message about a refused file is at ${at.at.error?.top} to ${at.at.error?.bottom} px`,
      );
      console.log(`input panel: reachable to its end at every scroll position (${reach.join("; ")})`);
      await laptop.close();
    }

    // A picture that is much wider or taller than one page: two pages side by side, or half a
    // page. The input check does not notice these, so the page adds a yellow note above the
    // rows. The note depends on the picture as the model sees it (after a turn with the Rotate
    // button), stands next to numbers only, and goes away with the next picture. Server mode
    // uses the size this browser decoded, as the server does not report it.
    {
      const sampleList = JSON.parse(readFileSync(join(webDir, "samples", "samples.json"), "utf8")).samples;
      const clean = sampleList.find((sample) => sample.file.endsWith(".png"));
      const cleanBytes = readFileSync(join(webDir, "samples", clean.file));
      const pair = await composePicture(page, cleanBytes, "image/png", "pair");
      const half = await composePicture(page, cleanBytes, "image/png", "half");
      const dark = await composePicture(page, null, "", "dark");
      const odd = (last) => {
        const ratio = [90, 270].includes(last.rotation) ? last.source.height / last.source.width : last.source.width / last.source.height;
        return ratio < PAGE_SHAPE.min || ratio > PAGE_SHAPE.max;
      };
      const seen = [];
      for (const [mode, target] of [["browser", page], ["server", serverPage]]) {
        const expectNote = async (what, last, want) => {
          const state = await panelState(target);
          check(odd(last) === want, `${mode} mode, ${what}: the picture is ${last.source.width} x ${last.source.height} turned ${last.rotation}, which the test expected to be ${want ? "outside" : "inside"} the limits`);
          check(last.input.usable === true, `${mode} mode, ${what}: the placeholder model turned the picture away, so the note could not be checked`);
          check(state.shapeNote === (want ? SHAPE_NOTE : ""), `${mode} mode, ${what}: the note about the shape is ${JSON.stringify(state.shapeNote)}`);
          return state;
        };
        // One sample page: no note. Two of them side by side: the note, above the first row and under the previews.
        await expectNote("one sample page", await clickSample(target, clean.file), false);
        const two = await giveBytes(target, "two_pages.png", pair, "image/png");
        await expectNote("two pages side by side", two, true);
        const at = await placeOf(target, { previews: "#previews", note: "#shape-note", caveat: "#results-caveat", firstRow: "#results-panel .rows .row" });
        check(at.stacked("previews", "note", "caveat", "firstRow"), `${mode} mode: the note about the shape is not between the previews and the first row (${JSON.stringify(at.at)})`);
        check((await renderedRows(target)).rows.every((r) => r.percent.endsWith("%")), `${mode} mode, two pages side by side: the numbers are not shown next to the note`);
        // The next picture clears it.
        await expectNote("a sample after two pages", await clickSample(target, clean.file), false);
        // It follows the Rotate button: an upright page turned on its side is taller than a page.
        await expectNote("a sample turned once", await rotateOnce(target), true);
        // Half a page is taller than a page; turned once it has the shape of a page; turned again it has not.
        await expectNote("the left half of a page", await giveBytes(target, "half_page.png", half, "image/png"), true);
        await expectNote("the left half, turned once", await rotateOnce(target), false);
        await expectNote("the left half, turned twice", await rotateOnce(target), true);
        // A picture the input check turns away shows no numbers, and no note about its shape
        // (the note about the input says what is wrong). With the numbers forced, the note comes.
        const away = await giveBytes(target, "dark_wide.png", dark, "image/png");
        let state = await panelState(target);
        check(away.input.usable === false && odd(away) && state.noteKind === "notEcg" && state.shapeNote === "", `${mode} mode, a wide picture that is not an ECG: ${JSON.stringify([away.input, state.noteKind, state.shapeNote])}`);
        await target.click("#show-anyway");
        state = await panelState(target);
        check(state.noteKind === "forced" && state.shapeNote === SHAPE_NOTE, `${mode} mode, a wide picture that is not an ECG, after "Show estimates anyway": ${JSON.stringify([state.noteKind, state.shapeNote])}`);
        // A file that cannot be used clears it too.
        await expectNote("two pages side by side, again", await giveBytes(target, "two_pages.png", pair, "image/png"), true);
        const gone = await giveRefused(target, { name: "empty.png", mimeType: "image/png", buffer: Buffer.alloc(0) });
        check(gone.shapeNote === "" && !gone.previewsVisible, `${mode} mode: after a refused file the note about the shape is ${JSON.stringify(gone.shapeNote)}`);
        // Leave the page with a usual picture on screen (not a sample: the checks of the sample row come later).
        await expectNote("a usual picture at the end", await chooseFile(target, join(fixturesDir, "small.png")), false);
        seen.push(`${mode} mode ${two.source.width} x ${two.source.height}`);
      }
      console.log(`shape note: shown for two pages side by side (${seen.join(", ")}), for half a page and for a page turned on its side; not for one page; follows Rotate; cleared by the next picture (browser and server mode)`);
    }

    // Server mode when the server builds another picture than this browser (here: its answer is
    // changed on the way back). The local picture must not be shown as what the model saw.
    {
      // The answer is changed inside the page: an intercepted upload cannot be sent on by
      // Playwright, because the file part of the form is not available to the test.
      const mismatchPage = await openApp(context, `${base}/?server=1`, (pg) =>
        pg.addInitScript(() => {
          const original = window.fetch;
          window.fetch = async (...args) => {
            const response = await original(...args);
            if (!String(args[0]).includes("api/predict")) return response;
            const body = await response.json();
            body.debug.input_hash = "00000000";
            return new Response(JSON.stringify(body), { status: response.status, headers: { "content-type": "application/json" } });
          };
        }),
      );
      const got = await chooseFile(mismatchPage, join(fixturesDir, "small.png"));
      const state = await panelState(mismatchPage);
      const painted = await mismatchPage.evaluate(() => {
        const canvas = document.getElementById("preview-model");
        return canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data.some((v) => v !== 0);
      });
      check(got.inputMatchesServer === false && got.localInput.hash !== got.inputHash, "the changed hash was not noticed");
      check(state.modelEmpty && !painted, "server mode shows the local picture although the server used another one");
      check(/server decoded this file differently/.test(state.modelInfo), `server mode does not say that the server decoded the file differently: "${state.modelInfo}"`);
      check((await renderedRows(mismatchPage)).rows.every((r) => r.percent.endsWith("%")), "server mode with a different picture dropped the server's result");
      console.log("server mode, different picture on the server: local preview withheld, with the reason");
      await mismatchPage.close();
    }

    // A model that returns a value that is not a number: the whole run is an error, with the
    // same words as the server (tests/test_serve.py checks the server side), and nothing is shown.
    {
      const nanModel = join(work, "nan_model.onnx");
      const made = spawnSync(python, [join(here, "reference.py"), "nan-model", "--out", nanModel, "--model-dir", modelDir], { cwd: root, encoding: "utf8" });
      if (made.status !== 0) throw new Error(`reference.py nan-model failed:\n${made.stderr}`);
      const nanPage = await openApp(context, `${base}/`, (pg) =>
        pg.route("**/model/model.onnx", (route) => route.fulfill({ body: readFileSync(nanModel), contentType: "application/octet-stream" })),
      );
      await nanPage.setInputFiles("#file-input", join(fixturesDir, "small.png"));
      await nanPage.waitForSelector("#error:not([hidden])", { timeout: 30000 });
      const state = await panelState(nanPage);
      const rows = await renderedRows(nanPage);
      check(state.error === NON_FINITE_ERROR, `a non-finite model output gave the message "${state.error}"`);
      check(rows.rows.every((r) => r.percent === "" && r.band === null) && state.idle && state.state === "ready", "a non-finite model output still shows estimates");
      check((await currentRun(nanPage)) === 0, "a non-finite model output was stored as a result");
      // This failure says nothing about the file: the picture and the Rotate button stay, so
      // the user can still see what was given.
      const kept = await nanPage.evaluate(() => {
        const img = document.getElementById("preview-original");
        return { drawn: img.getClientRects().length > 0 && img.naturalWidth > 0, src: img.getAttribute("src") !== null };
      });
      check(state.previewsVisible && state.rotateVisible && kept.drawn && kept.src, `after a non-finite model output the picture or the Rotate button is gone: ${JSON.stringify([state.previewsVisible, state.rotateVisible, kept])}`);
      check(nanPage.consoleErrors.length === 0, `console errors for a non-finite model output: ${nanPage.consoleErrors.join(" | ")}`);
      console.log("non-finite model output: the run fails with the server's message, no estimate is shown, the picture and the Rotate button stay");
      await nanPage.close();
    }

    // Server mode: an answer that says nothing about the file (here HTTP 503, a busy server)
    // keeps the picture and the Rotate button, and the message does not say that an earlier
    // picture was removed. The picture of the model input is withheld, because the server
    // confirmed nothing. (400 and 413 refuse the file itself: see the 16-bit BMP above.)
    {
      const busyPage = await openApp(context, `${base}/?server=1`);
      await chooseFile(busyPage, join(fixturesDir, "small.png"));
      await busyPage.route("**/api/predict**", (route) => route.fulfill({ status: 503, json: { detail: "The server is busy. Try again in a moment." } }));
      const busy = await giveRefused(busyPage, join(fixturesDir, "photo.jpg"));
      const rows = await renderedRows(busyPage);
      const picture = await busyPage.evaluate(() => {
        const img = document.getElementById("preview-original");
        return { drawn: img.getClientRects().length > 0 && img.naturalWidth > 0, src: img.getAttribute("src") !== null };
      });
      check(busy.error === "The server is busy. Try again in a moment." && !busy.ran, `server mode, HTTP 503: ${JSON.stringify([busy.error, busy.ran])}`);
      check(busy.previewsVisible && busy.rotateVisible && picture.drawn && picture.src, `server mode, HTTP 503: the picture or the Rotate button is gone: ${JSON.stringify([busy.previewsVisible, busy.rotateVisible, picture])}`);
      check(busy.modelEmpty && rows.rows.every((r) => r.percent === "" && r.band === null), `server mode, HTTP 503: the page shows a model input or estimates (${JSON.stringify([busy.modelEmpty, rows.rows.map((r) => r.percent)])})`);
      await busyPage.unroute("**/api/predict**");
      // The Rotate button sends the same picture again, and the server answers now.
      if (busy.rotateVisible) {
        const turned = await rotateOnce(busyPage);
        const again = await panelState(busyPage);
        check(again.error === "" && turned.rotation === 90 && again.rotate === "90" && !again.modelEmpty, `server mode, after HTTP 503: a turn with the Rotate button gives ${JSON.stringify([again.error, turned.rotation, again.rotate, again.modelEmpty])}`);
      }
      check(busyPage.consoleErrors.every((line) => /503/.test(line)), `server mode, HTTP 503: console errors ${JSON.stringify(busyPage.consoleErrors)}`);
      console.log("server mode, HTTP 503: the message is shown, the picture and the Rotate button stay, no estimate is shown; the next turn runs");
      await busyPage.close();
    }

    // Start failures say what is wrong instead of leaving the page at "Starting".
    {
      const blockRuntime = (pg) => pg.route("**/vendor/ort/ort.wasm.min.mjs", (route) => route.abort());
      const noRuntime = await openPage(context, `${base}/`, blockRuntime);
      let state = await panelState(noRuntime);
      check(noRuntime.startState === "error" && /model runtime .* could not be loaded/.test(state.error) && state.status === "Could not start", `missing runtime file: ${JSON.stringify([noRuntime.startState, state.error, state.status])}`);
      check((await renderedRows(noRuntime)).rows.length === expectedRows.length, "missing runtime file: the list of estimates is not shown");
      await noRuntime.close();
      // Server mode does not need the runtime and does not download it.
      const serverOnly = await openApp(context, `${base}/?server=1`, blockRuntime);
      await chooseFile(serverOnly, join(fixturesDir, "small.png"));
      check(!serverOnly.requests.some((r) => r.url.includes("/vendor/ort/")), "server mode downloaded the model runtime");
      await serverOnly.close();
      // A script of the app itself does not load: app.js never runs, the startup check speaks up.
      const t0 = Date.now();
      const noScript = await openPage(context, `${base}/`, (pg) => pg.route("**/format.js", (route) => route.abort()));
      state = await panelState(noScript);
      check(noScript.startState === "error" && /The app could not start/.test(state.error) && state.status === "Could not start", `missing app script: ${JSON.stringify([noScript.startState, state.error, state.status])}`);
      check((await noScript.evaluate(() => document.documentElement.dataset.app)) === undefined, "missing app script: app.js ran anyway");
      console.log(`start failures: missing runtime and missing app script both show a message (startup check after ${((Date.now() - t0) / 1000).toFixed(1)} s)`);
      await noScript.close();
    }

    // A script download that never ends. The load event never comes, so the grace period after
    // it never starts: the startup check must speak up by its own limit. It can only do that
    // when it does not have to wait for app.js (its tag stands first in index.html).
    {
      const look = (pg) =>
        pg.evaluate(() => ({
          state: document.documentElement.dataset.state,
          status: document.getElementById("status-text").textContent,
          error: document.getElementById("error").hidden ? "" : document.getElementById("error").textContent,
          app: document.documentElement.dataset.app ?? null,
          after: window.__startErrorAfterMs ?? null,
        }));
      const seconds = [];
      for (const [what, held] of [["app.js", hungApp], ["meta.js, an import of app.js,", hungImport]]) {
        check(held.held.length === 1, `${what}: ${held.held.length} requests are held open, expected 1`);
        const elapsed = Date.now() - held.openedAt;
        if (elapsed < STARTUP_HARD_LIMIT_MS - 2000) {
          const early = await look(held);
          check(early.state === "loading" && early.status === "Starting" && early.error === "", `${what} held open: after ${(elapsed / 1000).toFixed(0)} s the page shows ${JSON.stringify(early)}`);
        }
        let got = null;
        try {
          await held.waitForSelector('html[data-state="error"]', { timeout: Math.max(8000, STARTUP_HARD_LIMIT_MS + 15000 - elapsed) });
          got = await look(held);
        } catch {
          got = await look(held);
          fail(`${what} never finished downloading: ${((Date.now() - held.openedAt) / 1000).toFixed(0)} s later the page still shows ${JSON.stringify(got)}`);
          continue;
        }
        check(/^The app could not start/.test(got.error) && got.status === "Could not start" && got.app === null, `${what} held open: the page shows ${JSON.stringify(got)}`);
        // Not before the limit (the page must not give up on a slow connection too early), and soon after it.
        check(got.after >= STARTUP_HARD_LIMIT_MS - 500 && got.after <= STARTUP_HARD_LIMIT_MS + 10000, `${what} held open: the message came after ${got.after} ms, the limit is ${STARTUP_HARD_LIMIT_MS} ms`);
        seconds.push((got.after / 1000).toFixed(1));
      }
      // The file arrives after all: the app starts, takes the message away, and works.
      if (hungApp.held.length === 1) {
        await hungApp.held[0].continue();
        await hungApp.waitForSelector('html[data-state="ready"]', { timeout: 120000 });
        const late = await look(hungApp);
        check(late.error === "" && late.status === "Ready" && late.app === "started", `app.js arrived late: the page shows ${JSON.stringify(late)}`);
        const result = await chooseFile(hungApp, join(fixturesDir, "small.png"));
        check(result.inputGray.length === pixels && (await renderedRows(hungApp)).rows.every((r) => r.percent.endsWith("%")), "app.js arrived late: the app does not analyze an image");
        check(hungApp.consoleErrors.length === 0, `app.js arrived late: ${hungApp.consoleErrors.join(" | ")}`);
      }
      for (const route of hungImport.held) await route.abort();
      await hungApp.close();
      await hungImport.close();
      if (seconds.length === 2) {
        console.log(`start failures: a script download that never ends (app.js, and an import of it) shows the message after ${seconds.join(" s and ")} s; when app.js arrives late the app starts and removes the message`);
      }
    }

    // Sample ECGs: the row under the upload box, with one button per entry of samples.json. A
    // click must lead to exactly the state that dropping the same file gives: the same model
    // input, the same numbers, the same note. With the placeholder model the bright clean
    // pages pass its brightness rule and a photo on a dark desk can be turned away; both kinds
    // of state are compared.
    {
      const samplesDir = join(webDir, "samples");
      const index = JSON.parse(readFileSync(join(samplesDir, "samples.json"), "utf8"));
      const listed = index.samples;
      check(listed.length === 4 && index.attribution === SAMPLES_CREDIT, `samples.json lists ${listed.length} samples with the attribution "${index.attribution}"`);
      const states = new Set();
      for (const [mode, target] of [["browser", page], ["server", serverPage]]) {
        const row = await samplesRow(target);
        check(row.visible && row.title === "Try a sample ECG" && row.credit === SAMPLES_CREDIT, `${mode} mode: the sample row shows ${JSON.stringify([row.visible, row.title, row.credit])}`);
        check(JSON.stringify(row.buttons.map((b) => b.file)) === JSON.stringify(listed.map((s) => s.file)), `${mode} mode: the sample buttons are ${JSON.stringify(row.buttons)}`);
        // A page with generated photo effects is called a simulated photo on its button: no real photo is among the samples.
        check(
          row.buttons.every((b, i) => b.title === listed[i].caption && b.text === (/photo/i.test(listed[i].style) ? `${listed[i].label}, simulated photo` : listed[i].label)),
          `${mode} mode: the sample buttons do not carry the labels and captions of samples.json: ${JSON.stringify(row.buttons)}`,
        );
        check(listed.some((sample) => /photo/i.test(sample.style)), "no sample is a simulated photo, so that label was not checked");
        check(row.current === "", `${mode} mode: a sample is named as on screen before any click: "${row.current}"`);
        for (const sample of listed) {
          const path = join(samplesDir, sample.file);
          const type = SAMPLE_TYPES[sample.file.split(".").pop()];
          const clicked = await clickSample(target, sample.file);
          const afterClick = await shownResult(target);
          const named = (await samplesRow(target)).current;
          check(named.includes(sample.caption) && named.includes(sample.style), `${mode} mode, ${sample.file}: the page names the sample as "${named}"`);
          check((await panelState(target)).shapeNote === "", `${mode} mode, ${sample.file}: a sample shows the note about an unusual shape`);
          check(clicked.source?.width === sample.width && clicked.source?.height === sample.height, `${mode} mode, ${sample.file}: the picture is ${clicked.source?.width} x ${clicked.source?.height}, samples.json says ${sample.width} x ${sample.height}`);
          // The same file, handed to the page as a dropped file (browser mode) or through the file chooser (server mode).
          const given = mode === "browser" ? await sendTransferEvent(target, "drop", sample.file, readFileSync(path), type) : await chooseFile(target, path);
          const afterGiven = await shownResult(target);
          check(clicked.inputHash === given.inputHash && maxAbsDiff(clicked.logits, given.logits) === 0, `${mode} mode, ${sample.file}: the sample button and the same file given by hand reach the model as different pictures`);
          check(JSON.stringify(clicked.input) === JSON.stringify(given.input), `${mode} mode, ${sample.file}: input is ${JSON.stringify(clicked.input)} after the click and ${JSON.stringify(given.input)} for the same file given by hand`);
          check(afterClick === afterGiven, `${mode} mode, ${sample.file}: the page shows another result after the click than for the same file given by hand:\n${afterClick}\n${afterGiven}`);
          check(clicked.mode === mode && clicked.input.blank === false, `${mode} mode, ${sample.file}: mode ${clicked.mode}, input ${JSON.stringify(clicked.input)}`);
          check((await samplesRow(target)).current === "", `${mode} mode, ${sample.file}: the page still names the sample after another image was given`);
          states.add(clicked.input.usable ? "usable" : "turned away");
        }
        // The Rotate button works on a sample like on any image, and the sample stays named.
        const upright = await clickSample(target, listed[0].file);
        const turned = await rotateOnce(target);
        check(upright.rotation === 0 && turned.rotation === 90 && turned.inputHash !== upright.inputHash, `${mode} mode: Rotate did not turn the sample (${upright.rotation}, ${turned.rotation})`);
        check((await samplesRow(target)).current.includes(listed[0].caption), `${mode} mode: the sample is no longer named after Rotate`);
      }
      check(states.has("usable"), "no sample passed the input check of the placeholder model, so the usable state was not compared");
      check(serverPage.requests.some((r) => r.method === "GET" && r.url.endsWith(`/samples/${listed[0].file}`)), "server mode did not download the sample from this site");
      console.log(`sample ECGs: ${listed.length} buttons, a click gives the same result as the same file given by hand (browser and server mode; states seen: ${[...states].join(", ")})`);

      // No samples.json on the host, or one that cannot be used: the row is not shown, and the app works.
      const broken = [
        ["missing", (route) => route.fulfill({ status: 404, contentType: "text/plain", body: "not found" })],
        ["not JSON", (route) => route.fulfill({ status: 200, contentType: "application/json", body: "<!doctype html><title>index</title>" })],
        ["a file name that is a path", (route) => route.fulfill({ json: { attribution: "x", samples: [{ file: "../model/model.onnx", caption: "x" }, { file: "a/b.png", caption: "y" }, { file: "c.png" }] } })],
      ];
      for (const [what, answer] of broken) {
        let asked = 0;
        const bare = await openApp(context, `${base}/`, (pg) =>
          pg.route("**/samples/samples.json", (route) => {
            asked++;
            return answer(route);
          }),
        );
        await bare.waitForTimeout(150); // the row would be filled right after the answer; give it a moment
        const row = await samplesRow(bare);
        check(asked === 1 && !row.visible && row.buttons.length === 0, `samples.json ${what}: asked ${asked} times, the row shows ${JSON.stringify(row)}`);
        const result = await chooseFile(bare, join(fixturesDir, "small.png"));
        check(result.inputGray.length === pixels && (await renderedRows(bare)).rows.every((r) => r.percent.endsWith("%")), `samples.json ${what}: the app does not analyze an image`);
        await bare.close();
      }
      console.log("sample ECGs: the row is not shown when samples.json is missing, is not JSON, or lists unusable entries");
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
      const left = await panelState(page);
      check(!left.previewsVisible && !left.rotateVisible && left.idle, `a non-image file left the previews, the Rotate button or a result on screen: ${JSON.stringify([left.previewsVisible, left.rotateVisible, left.idle])}`);
      const again = await chooseFile(page, join(fixturesDir, FIXTURES[1].file));
      check(again.inputGray.length === pixels, "the app did not recover after a rejected file");
      console.log("non-image file: rejected with a visible message, no picture and no Rotate button left, app recovered");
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
        const ctx = await browser.newContext({ viewport, colorScheme: scheme, deviceScaleFactor: 1, isMobile: mobile, hasTouch: mobile });
        const shotPage = await openApp(ctx, `${base}/`);
        const shoot = async (state) => {
          await shotPage.waitForTimeout(300);
          const overflow = await shotPage.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
          check(overflow <= 0, `${name}, ${state}: the page scrolls horizontally by ${overflow} px`);
          await shotPage.screenshot({ path: join(screenshotsDir, `${name}-${state}-full.png`), fullPage: true });
          await shotPage.evaluate(() => document.getElementById("results-panel").scrollIntoView({ block: "start" }));
          await shotPage.screenshot({ path: join(screenshotsDir, `${name}-${state}-results.png`) });
          await shotPage.evaluate(() => window.scrollTo(0, 0));
        };
        // State 1: a usable ECG page, with one row opened.
        await chooseFile(shotPage, join(fixturesDir, "photo.jpg"));
        await shotPage.click('li[data-key="omi"] summary');
        await shotPage.screenshot({ path: join(screenshotsDir, `${name}-usable-top.png`) });
        await shoot("usable");
        await shotPage.click('li[data-key="omi"] summary');
        // State 2: a blank page.
        await chooseFile(shotPage, join(fixturesDir, "blank.png"));
        await shoot("blank");
        // State 3: not an ECG, before and after "Show estimates anyway".
        await chooseFile(shotPage, join(fixturesDir, "not_ecg.png"));
        await shoot("not-ecg");
        await shotPage.click("#show-anyway");
        await shoot("not-ecg-shown");
        // A sideways page, turned once with the Rotate button.
        await chooseFile(shotPage, join(fixturesDir, "exif6.webp"));
        await rotateOnce(shotPage);
        await shotPage.screenshot({ path: join(screenshotsDir, `${name}-rotated-top.png`) });
        await ctx.close();
      }
      console.log(`screenshots: ${screenshotsDir}`);
    }

    // Static hosting: no Python server, no cross-origin isolation, one thread. The folder is
    // built for this run: the app files of web/ and the placeholder as model/.
    const staticPort = await freePort();
    const staticDir = buildStaticDir(join(work, "static"), webDir, modelDir);
    staticServer = startProcess(python, ["-m", "http.server", String(staticPort), "--bind", "127.0.0.1", "--directory", staticDir]);
    await waitForHttp(`http://127.0.0.1:${staticPort}/index.html`, staticServer, "http.server");
    const staticPage = await openApp(context, `http://127.0.0.1:${staticPort}/`);
    const staticEnv = await staticPage.evaluate(() => self.crossOriginIsolated);
    await chooseFile(staticPage, join(fixturesDir, "large.png")); // warm-up run
    const viaStatic = await chooseFile(staticPage, join(fixturesDir, "large.png"));
    const viaIsolated = await chooseFile(page, join(fixturesDir, "large.png"));
    check(viaStatic.response.model.name === PLACEHOLDER_MODEL, `static hosting used the model "${viaStatic.response.model.name}", expected the placeholder`);
    check(viaIsolated.response.model.name === PLACEHOLDER_MODEL, `the page of ecgai.serve used the model "${viaIsolated.response.model.name}", expected the placeholder`);
    check(staticEnv === false && viaStatic.threads === 1, `static hosting should run single-threaded, got ${viaStatic.threads} threads (isolated: ${staticEnv})`);
    check(viaStatic.inputHash === viaIsolated.inputHash, "static hosting produced a different model input");
    check(maxAbsDiff(viaStatic.logits, viaIsolated.logits) <= 1e-4, "static hosting produced different logits");
    // The sample row on a static host: the folder is there, so the row is, and a click works.
    {
      const sample = JSON.parse(readFileSync(join(webDir, "samples", "samples.json"), "utf8")).samples[0];
      const row = await samplesRow(staticPage);
      check(row.visible && row.buttons.length === 4 && row.credit === SAMPLES_CREDIT, `static hosting: the sample row shows ${JSON.stringify(row)}`);
      const clicked = await clickSample(staticPage, sample.file);
      const afterClick = await shownResult(staticPage);
      const dropped = await sendTransferEvent(staticPage, "drop", sample.file, readFileSync(join(webDir, "samples", sample.file)), SAMPLE_TYPES[sample.file.split(".").pop()]);
      check(clicked.inputHash === dropped.inputHash && afterClick === (await shownResult(staticPage)), "static hosting: the sample button and the dropped file give different results");
    }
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
    await stopProcess(ruleServer);
    rmSync(work, { recursive: true, force: true });
  }
}

// An error outside the awaited flow (for example inside a request handler) ends Node at once,
// without the cleanup in main(). Stop the servers this script started before that happens.
for (const event of ["uncaughtException", "unhandledRejection"]) {
  process.on(event, (err) => {
    console.error(err?.stack ?? String(err));
    for (const child of started) child.kill("SIGTERM");
    process.exit(1);
  });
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
