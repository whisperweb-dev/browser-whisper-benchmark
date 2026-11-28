import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { chromium, firefox, webkit } from "playwright";

const BROWSER_NAME = (process.env.BROWSER || "chromium").toLowerCase();
const RUNS = Number(process.env.BENCH_RUNS || 3);
const MODE = process.env.BENCH_MODE || "ci";
const PORT = Number(process.env.PORT || 4199);
const OUT_FILE = process.env.OUT_FILE || path.resolve(`data/ci-${os.platform()}-${os.arch()}-${BROWSER_NAME}.json`);

const launchers = { chromium, firefox, webkit };
if (!launchers[BROWSER_NAME]) {
  throw new Error(`Unsupported BROWSER=${BROWSER_NAME}. Use chromium, firefox, or webkit.`);
}

fs.mkdirSync(path.dirname(OUT_FILE), { recursive: true });
if (fs.existsSync(OUT_FILE)) fs.unlinkSync(OUT_FILE);

const server = spawn(process.execPath, [path.resolve("browser/server.mjs")], {
  env: { ...process.env, PORT: String(PORT), OUT_FILE },
  stdio: "inherit",
});

await new Promise((r) => setTimeout(r, 1500));

let browser;
try {
  browser = await launchers[BROWSER_NAME].launch({ headless: true });
  const context = await browser.newContext();
  const page = await context.newPage();
  page.on("pageerror", (err) => console.error("[PAGEERROR]", err));

  const url = `http://127.0.0.1:${PORT}/?runs=${RUNS}&mode=${MODE}`;
  console.log(`Launching ${BROWSER_NAME} -> ${url}`);
  await page.goto(url, { waitUntil: "domcontentloaded" });

  // Wait up to 18 minutes for full multi-model 3-run matrix on cloud CPUs
  const deadline = Date.now() + 18 * 60 * 1000;
  while (Date.now() < deadline) {
    if (fs.existsSync(OUT_FILE)) {
      const data = JSON.parse(fs.readFileSync(OUT_FILE, "utf8"));
      data.host = {
        platform: `${os.platform()} ${os.arch()} (${os.release()})`,
        cpu: os.cpus()[0]?.model || "unknown",
        cpuCores: os.cpus().length,
        totalMemoryGB: Number((os.totalmem() / 1024 ** 3).toFixed(1)),
        browserEngine: BROWSER_NAME,
        browserVersion: browser.version(),
      };
      fs.writeFileSync(OUT_FILE, JSON.stringify(data, null, 2) + "\n");
      console.log(`SUCCESS: wrote ${OUT_FILE}`);
      process.exit(0);
    }
    const err = await page.evaluate(() => window.__BENCH_ERROR__ || null).catch(() => null);
    if (err) throw new Error(`Worker failed: ${err}`);
    await new Promise((r) => setTimeout(r, 3000));
  }
  throw new Error("Timed out waiting for browser benchmark result");
} finally {
  if (browser) await browser.close().catch(() => {});
  server.kill("SIGTERM");
}
