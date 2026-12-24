/**
 * Real-model check, browser part. Gives a folder of pictures to the page in browser mode, one
 * after the other, and writes down what the page computed and what it shows for each.
 *
 *   node tests/real_model.mjs --base http://127.0.0.1:8000 --dir PICTURES --out browser.json
 *
 * Normally scripts/check_web_model.py calls this: it renders the pictures, starts the server
 * with the model to check, runs this script, and compares the output with Python and with the
 * server API. This script only reports; it does not judge the numbers.
 *
 *   --base URL     where ecgai.serve runs with the model to check (the page is opened there
 *                  without ?server=1, so the model runs in the browser)
 *   --dir DIR      the pictures and pictures.json: {"pictures": [{"file": "a.png"}, ...]}
 *   --out FILE     the result, as JSON (below)
 *   --start-timeout S   how long the page may take to load the model (default 600 seconds)
 *   --run-timeout S     how long one picture may take (default 300 seconds)
 *   --headed       show the browser window
 *
 * The pictures reach the page as a dropped file and as a pasted image, in turn, like a user
 * gives them. Nothing here depends on which model it is.
 *
 * Output: {
 *   "browser": "Chromium 1.2.3", "threads": 2, "crossOriginIsolated": true,
 *   "model": the model name the page loaded,
 *   "results": [{
 *     "file", "via": "drop" | "paste",
 *     "error": the message the page showed, or null,
 *     "mode": "browser", "input": the input object, "inputHash", "logits": [...],
 *     "predictions": [{"key", "probability", "band", "applies"}],
 *     "shown": {"note": "blank" | "notEcg" | "forced" | "",
 *               "rows": [{"key", "percent", "band", "applies", "bar", "text"}]},
 *       "applies" in a row is false when the page draws the row as not shown; "bar" says
 *       whether the bar is visible, and "text" is the sentence under the bar
 *     "ms": {"prepare", "model"}
 *   }],
 *   "uploads": requests that could carry a picture away (must be empty in browser mode),
 *   "otherOrigins": requests to another site (must be empty),
 *   "consoleErrors": [...]
 * }
 *
 * Exit code 0 when the page started and every picture was handled (with a result or with an
 * error message of the page), 1 otherwise.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join, resolve } from "node:path";

const TYPES = { png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", webp: "image/webp", gif: "image/gif", bmp: "image/bmp" };

function option(name, fallback = null) {
  const at = process.argv.indexOf(`--${name}`);
  return at > 0 && at + 1 < process.argv.length ? process.argv[at + 1] : fallback;
}

async function loadChromium() {
  let pw;
  try {
    pw = await import("playwright");
  } catch {
    try {
      pw = createRequire(import.meta.url)("playwright");
    } catch {
      throw new Error("Playwright is not installed. Install it with: npm install -g playwright && npx playwright install chromium");
    }
  }
  const chromium = pw.chromium ?? pw.default?.chromium;
  if (!chromium) throw new Error("Playwright is installed, but it does not offer Chromium.");
  return chromium;
}

/** Give one picture to the page as a dropped file or as a pasted image. */
function give(page, via, name, bytes, type) {
  return page.evaluate(
    ({ via, name, b64, type }) => {
      const bin = atob(b64);
      const data = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) data[i] = bin.charCodeAt(i);
      const transfer = new DataTransfer();
      transfer.items.add(new File([data], name, { type }));
      if (via === "paste") document.dispatchEvent(new ClipboardEvent("paste", { clipboardData: transfer, bubbles: true, cancelable: true }));
      else window.dispatchEvent(new DragEvent("drop", { dataTransfer: transfer, bubbles: true, cancelable: true }));
    },
    { via, name, b64: Buffer.from(bytes).toString("base64"), type },
  );
}

/** What the page computed for the picture on screen, and what it shows. */
function readResult(page) {
  return page.evaluate(() => {
    const last = window.__ecgLast;
    const note = document.getElementById("input-note");
    return {
      runId: last.runId,
      mode: last.mode,
      model: last.response?.model?.name ?? null,
      input: last.input,
      inputHash: last.inputHash,
      logits: Array.from(last.logits ?? []),
      // "applies": false for a row whose estimate does not apply to this ECG (ecgai/meta.py); null when the field is missing.
      predictions: (last.response?.predictions ?? []).map((p) => ({ key: p.key, probability: p.probability, band: p.band ?? null, applies: p.applies ?? null })),
      threads: last.threads,
      ms: { prepare: last.timing?.preprocessMs ?? null, model: last.timing?.inferenceMs ?? null },
      shown: {
        note: note.hidden ? "" : (note.dataset.kind ?? ""),
        rows: [...document.querySelectorAll("#rows-target .row[data-key], #rows-finding .row[data-key]")].map((li) => ({
          key: li.dataset.key,
          percent: li.querySelector(".row-pct").textContent,
          band: li.querySelector(".chip")?.textContent ?? null,
          // A row that the page draws as "not shown": no bar, and the text that says why.
          applies: li.dataset.applies !== "false",
          bar: li.querySelector(".bar").getClientRects().length > 0,
          text: li.querySelector(".row-note")?.textContent ?? "",
        })),
      },
    };
  });
}

async function main() {
  const base = (option("base") ?? "").replace(/\/+$/, "");
  const dir = option("dir");
  const out = option("out");
  if (!base || !dir || !out) {
    console.error("usage: node tests/real_model.mjs --base http://127.0.0.1:8000 --dir PICTURES --out browser.json");
    process.exit(2);
  }
  const startTimeout = Number(option("start-timeout", "600")) * 1000;
  const runTimeout = Number(option("run-timeout", "300")) * 1000;
  const pictures = JSON.parse(readFileSync(join(resolve(dir), "pictures.json"), "utf8")).pictures;

  const chromium = await loadChromium();
  const browser = await chromium.launch({ headless: !process.argv.includes("--headed") });
  const report = { browser: `Chromium ${browser.version()}`, threads: null, crossOriginIsolated: null, model: null, results: [], uploads: [], otherOrigins: [], consoleErrors: [] };
  let ok = true;
  try {
    const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
    const page = await context.newPage();
    page.on("console", (m) => {
      if (m.type() === "error") report.consoleErrors.push(m.text());
    });
    page.on("pageerror", (e) => report.consoleErrors.push(`pageerror: ${e.message}`));
    page.on("request", (r) => {
      const url = r.url();
      if (url.startsWith("blob:") || url.startsWith("data:")) return;
      if (!url.startsWith(`${base}/`)) report.otherOrigins.push(`${r.method()} ${url}`);
      else if (r.method() !== "GET" || url.includes("/api/")) report.uploads.push(`${r.method()} ${url}`);
    });

    await page.goto(`${base}/`, { waitUntil: "load" });
    await page.waitForSelector('html[data-state="ready"], html[data-state="error"]', { timeout: startTimeout });
    if ((await page.evaluate(() => document.documentElement.dataset.state)) !== "ready") {
      report.startError = await page.evaluate(() => document.getElementById("error").textContent);
      throw new Error(`the page did not start: ${report.startError}`);
    }
    report.crossOriginIsolated = await page.evaluate(() => self.crossOriginIsolated);

    for (const [i, picture] of pictures.entries()) {
      const name = picture.file;
      const via = i % 2 === 0 ? "drop" : "paste";
      const type = TYPES[name.split(".").pop().toLowerCase()] ?? "application/octet-stream";
      const previous = await page.evaluate(() => window.__ecgLast?.runId ?? 0);
      await give(page, via, name, readFileSync(join(resolve(dir), name)), type);
      await page.waitForFunction((prev) => (window.__ecgLast?.runId ?? 0) > prev || !document.getElementById("error").hidden, previous, { timeout: runTimeout });
      const error = await page.evaluate(() => (document.getElementById("error").hidden ? null : document.getElementById("error").textContent));
      if (error) {
        report.results.push({ file: name, via, error });
        continue;
      }
      const { runId, threads, model, ...result } = await readResult(page);
      report.threads = threads;
      report.model = model;
      report.results.push({ file: name, via, error: null, ...result });
    }
    await context.close();
  } catch (err) {
    ok = false;
    report.failure = String(err?.message ?? err);
    console.error(`real_model.mjs: ${report.failure}`);
  } finally {
    await browser.close();
    writeFileSync(resolve(out), JSON.stringify(report));
  }
  if (ok) console.log(`browser: ${report.results.length} pictures given to the page (${report.browser}, ${report.threads ?? "?"} threads, model "${report.model}")`);
  process.exit(ok ? 0 : 1);
}

main().catch((err) => {
  console.error(`real_model.mjs: ${err?.message ?? err}`);
  process.exit(1);
});
