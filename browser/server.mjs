import http from "node:http";
import fs from "node:fs";
import path from "node:path";

const PORT = Number(process.env.PORT || 4199);
const DIST_DIR = process.env.TRANSFORMERS_DIST || path.resolve("node_modules/@xenova/transformers/dist");
const AUDIO_DIR = process.env.AUDIO_DIR || path.resolve("audio");
const BROWSER_DIR = path.resolve("browser");
const SCRIPTS_DIR = path.resolve("scripts");
const DATA_DIR = path.resolve("data");
const OUT_FILE = process.env.OUT_FILE || path.join(DATA_DIR, "chrome-run-latest.json");

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".wav": "audio/wav",
  ".mp3": "audio/mpeg",
  ".json": "application/json",
};

const server = http.createServer((req, res) => {
  const urlPath = (req.url || "/").split("?")[0];
  if (req.method === "POST" && urlPath === "/result") {
    let body = "";
    req.on("data", (c) => (body += c));
    req.on("end", () => {
      fs.writeFileSync(OUT_FILE, body);
      console.log(`Saved browser benchmark results -> ${OUT_FILE}`);
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end('{"ok":true}');
    });
    return;
  }
  if (req.method === "POST" && urlPath === "/log") {
    let body = "";
    req.on("data", (c) => (body += c));
    req.on("end", () => {
      console.log("[BROWSER]", body);
      res.writeHead(200);
      res.end("ok");
    });
    return;
  }

  let filePath = null;
  if (urlPath === "/" || urlPath === "/index.html") filePath = path.join(BROWSER_DIR, "index.html");
  else if (urlPath === "/worker.mjs") filePath = path.join(BROWSER_DIR, "worker.mjs");
  else if (urlPath === "/wer.mjs") filePath = path.join(SCRIPTS_DIR, "wer.mjs");
  else if (urlPath === "/reference-transcripts.json") filePath = path.join(DATA_DIR, "reference-transcripts.json");
  else if (urlPath.startsWith("/dist/")) filePath = path.join(DIST_DIR, path.basename(urlPath));
  else if (urlPath.startsWith("/audio/")) filePath = path.join(AUDIO_DIR, path.basename(urlPath));

  if (!filePath || !fs.existsSync(filePath)) {
    res.writeHead(404);
    res.end("Not found");
    return;
  }
  const ext = path.extname(filePath);
  res.writeHead(200, { "Content-Type": MIME[ext] || "application/octet-stream" });
  fs.createReadStream(filePath).pipe(res);
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`Browser benchmark ready at http://127.0.0.1:${PORT}/`);
});
