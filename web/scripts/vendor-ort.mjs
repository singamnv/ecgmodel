/**
 * Copy the onnxruntime-web runtime files the app needs into web/vendor/ort/.
 *
 *   node web/scripts/vendor-ort.mjs
 *
 * The version is pinned in web/package.json (devDependencies["onnxruntime-web"]). The package
 * is fetched with "npm pack" into a temporary folder (nothing is installed, no node_modules),
 * and only the files for the WebAssembly execution provider are kept:
 *
 *   ort.wasm.min.mjs               JavaScript API, WASM backend only (no WebGL, WebGPU, WebNN)
 *   ort-wasm-simd-threaded.mjs     loader for the WebAssembly module
 *   ort-wasm-simd-threaded.wasm    the runtime itself (SIMD, optional threads)
 *
 * A manifest with sizes and SHA-256 digests is written next to them.
 */
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const FILES = ["ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"];

const MIT_LICENSE = `MIT License

Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
`;

const webDir = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const outDir = join(webDir, "vendor", "ort");
const pkg = JSON.parse(readFileSync(join(webDir, "package.json"), "utf8"));
const version = pkg.devDependencies["onnxruntime-web"];
if (!/^\d+\.\d+\.\d+$/.test(version)) {
  throw new Error(`web/package.json must pin an exact onnxruntime-web version, found "${version}"`);
}

const work = mkdtempSync(join(tmpdir(), "vendor-ort-"));
try {
  execFileSync("npm", ["pack", `onnxruntime-web@${version}`, "--silent", "--pack-destination", work], { stdio: ["ignore", "ignore", "inherit"] });
  const tarball = readdirSync(work).find((f) => f.endsWith(".tgz"));
  if (!tarball) throw new Error("npm pack produced no tarball");
  execFileSync("tar", ["xzf", join(work, tarball), "-C", work]);
  const packed = JSON.parse(readFileSync(join(work, "package", "package.json"), "utf8"));
  if (packed.version !== version || packed.license !== "MIT") {
    throw new Error(`unexpected package: version ${packed.version}, license ${packed.license}`);
  }

  mkdirSync(outDir, { recursive: true });
  for (const old of readdirSync(outDir)) rmSync(join(outDir, old), { recursive: true, force: true });
  const manifest = { package: "onnxruntime-web", version, license: "MIT", source: `https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-${version}.tgz`, files: {} };
  let total = 0;
  for (const name of FILES) {
    const dst = join(outDir, name);
    copyFileSync(join(work, "package", "dist", name), dst);
    const size = statSync(dst).size;
    total += size;
    manifest.files[name] = { bytes: size, sha256: createHash("sha256").update(readFileSync(dst)).digest("hex") };
    console.log(`${name.padEnd(32)} ${String(size).padStart(10)} bytes`);
  }
  writeFileSync(join(outDir, "LICENSE.txt"), MIT_LICENSE);
  writeFileSync(join(outDir, "manifest.json"), JSON.stringify(manifest, null, 2) + "\n");
  console.log(`${"total".padEnd(32)} ${String(total).padStart(10)} bytes  (onnxruntime-web ${version})`);
} finally {
  rmSync(work, { recursive: true, force: true });
}
