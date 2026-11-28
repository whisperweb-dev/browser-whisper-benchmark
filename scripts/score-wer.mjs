import fs from "node:fs";
import path from "node:path";
import { computeWer } from "./wer.mjs";

const refs = JSON.parse(fs.readFileSync(path.resolve("data/reference-transcripts.json"), "utf8"));
const results = JSON.parse(fs.readFileSync(path.resolve("data/results-2026-11.json"), "utf8"));
const refMap = Object.fromEntries(refs.clips.map((c) => [c.id, c.referenceTranscript]));

console.log("=== Recomputed WER from saved Chrome Web Worker WASM transcripts ===");
for (const row of results.chromeWasmResults) {
  const sampleWer = computeWer(refMap.sample_11s, row.sample11sTranscript);
  const tedWer = computeWer(refMap.ted_60s, row.ted60sTranscript);
  console.log(
    `${row.label.padEnd(36)} | 11s WER: ${String(sampleWer.werPct).padStart(4)}% (${sampleWer.edits}/${sampleWer.refWords}) | 60s WER: ${String(tedWer.werPct).padStart(4)}% (${tedWer.edits}/${tedWer.refWords})`
  );
  if (tedWer.werPct !== row.ted60sWerPct) {
    throw new Error(`WER mismatch on Chrome ${row.id}: recomputed ${tedWer.werPct}% vs stored ${row.ted60sWerPct}%`);
  }
}

console.log("\n=== Recomputed WER from saved Native Node ONNX transcripts ===");
for (const row of results.nativeOnnxResults) {
  const tedWer = computeWer(refMap.ted_60s, row.clips.ted_60s.text);
  console.log(
    `${row.label.padEnd(36)} | 60s WER: ${String(tedWer.werPct).padStart(4)}% (${tedWer.edits}/${tedWer.refWords})`
  );
  if (tedWer.werPct !== row.clips.ted_60s.wer.werPct) {
    throw new Error(`WER mismatch on Native ${row.modelId}: recomputed ${tedWer.werPct}% vs stored ${row.clips.ted_60s.wer.werPct}%`);
  }
}

console.log("\nAll stored WER metrics match independent recomputation from verbatim transcripts.");
