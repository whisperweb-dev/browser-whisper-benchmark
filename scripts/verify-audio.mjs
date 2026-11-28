import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { execFileSync } from "node:child_process";

const refData = JSON.parse(fs.readFileSync(path.resolve("data/reference-transcripts.json"), "utf8"));
const audioDir = path.resolve("audio");
fs.mkdirSync(audioDir, { recursive: true });

function sha256File(filePath) {
  return crypto.createHash("sha256").update(fs.readFileSync(filePath)).digest("hex");
}

for (const clip of refData.clips) {
  const wav16k = path.join(audioDir, `${clip.id}_16k.wav`);
  if (clip.localPath) {
    const src = path.resolve(clip.localPath);
    if (!fs.existsSync(src)) throw new Error(`Missing bundled sample ${src}`);
    const actual = sha256File(src);
    if (actual !== clip.sha256) {
      throw new Error(`SHA-256 mismatch for ${clip.id}: expected ${clip.sha256}, got ${actual}`);
    }
    fs.copyFileSync(src, wav16k);
    console.log(`OK ${clip.id} (${clip.language}, bundled) SHA-256 = ${actual}`);
    continue;
  }

  const rawPath = path.join(audioDir, clip.filename);
  if (!fs.existsSync(rawPath)) {
    console.log(`Downloading ${clip.url} -> ${rawPath}`);
    const res = await fetch(clip.url);
    if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${clip.url}`);
    fs.writeFileSync(rawPath, Buffer.from(await res.arrayBuffer()));
  }
  const actual = sha256File(rawPath);
  if (actual !== clip.sha256) {
    throw new Error(`SHA-256 mismatch for ${clip.id}: expected ${clip.sha256}, got ${actual}`);
  }
  console.log(`OK ${clip.id} (${clip.language}, ${clip.filename}) SHA-256 = ${actual}`);

  if (!fs.existsSync(wav16k)) {
    execFileSync("ffmpeg", ["-v", "error", "-i", rawPath, "-f", "wav", "-ar", "16000", "-ac", "1", wav16k, "-y"]);
    console.log(`  Converted to 16 kHz mono WAV -> ${wav16k}`);
  }
}
