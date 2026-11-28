import fs from "node:fs";
import path from "node:path";
import { computeWer } from "./wer.mjs";

const refData = JSON.parse(fs.readFileSync(path.resolve("data/reference-transcripts.json"), "utf8"));
const clipById = new Map(refData.clips.map((c) => [c.id, c]));

let totalChecked = 0;
let mismatches = 0;

function checkEntry(scope, modelId, clipId, entry) {
  const clip = clipById.get(clipId);
  if (!clip) return;
  const text = entry.text ?? entry.transcript ?? "";
  const calc = computeWer(clip.referenceTranscript, text);
  const storedPct = entry.wer?.werPct ?? entry.werPct;
  totalChecked++;
  if (Math.abs(calc.werPct - storedPct) > 0.05) {
    mismatches++;
    console.error(`MISMATCH [${scope}] ${modelId} / ${clipId}: stored=${storedPct}% vs recomputed=${calc.werPct}%`);
  }
  if (Array.isArray(entry.perRun)) {
    for (let i = 0; i < entry.perRun.length; i++) {
      const run = entry.perRun[i];
      const runCalc = computeWer(clip.referenceTranscript, run.text || "");
      totalChecked++;
      if (Math.abs(runCalc.werPct - run.wer.werPct) > 0.05) {
        mismatches++;
        console.error(`MISMATCH [${scope} run#${i + 1}] ${modelId} / ${clipId}: stored=${run.wer.werPct}% vs recomputed=${runCalc.werPct}%`);
      }
    }
  }
}

// 1. Verify v1.1.0 multi-OS / multi-browser / multilingual dataset
const v11Path = path.resolve("data/results-2026-11-v1.1.json");
if (fs.existsSync(v11Path)) {
  const v11 = JSON.parse(fs.readFileSync(v11Path, "utf8"));
  for (const env of v11.ciEnvironments || []) {
    for (const model of env.results || []) {
      for (const [clipId, entry] of Object.entries(model.clips || {})) {
        checkEntry(env.envId, model.id, clipId, entry);
      }
    }
  }
}

// 2. Verify v1.0.0 Apple M3 Pro Chrome 156 reference dataset
const v10Path = path.resolve("data/results-2026-11.json");
if (fs.existsSync(v10Path)) {
  const v10 = JSON.parse(fs.readFileSync(v10Path, "utf8"));
  for (const model of v10.browserWasm?.results || []) {
    for (const [clipId, entry] of Object.entries(model.clips || {})) {
      checkEntry("local-m3pro-chrome156", model.id, clipId, entry);
    }
  }
  for (const model of v10.nodeNativeOnnx?.results || []) {
    for (const [clipId, entry] of Object.entries(model.clips || {})) {
      checkEntry("local-m3pro-node", model.id, clipId, entry);
    }
  }
}

// 3. Verify v1.2.0 NVIDIA A10G cloud + clean MLS multilingual dataset
const v12Path = path.resolve("data/results-2026-11-v1.2-cloud.json");
if (fs.existsSync(v12Path)) {
  const v12 = JSON.parse(fs.readFileSync(v12Path, "utf8"));
  for (const model of v12.cloudModels || []) {
    for (const [clipId, entry] of Object.entries(model.clips || {})) {
      checkEntry(`cloud-a10g-${model.id}`, model.id, clipId, entry);
    }
  }
  for (const [clipId, entry] of Object.entries(v12.localMlsBaseline?.clips || {})) {
    checkEntry("local-m3pro-mls", v12.localMlsBaseline.modelId, clipId, entry);
  }
}

console.log(`Verified ${totalChecked} transcript WER entries across v1.0.0 + v1.1.0 + v1.2.0 (${mismatches} mismatches).`);
if (mismatches > 0) process.exit(1);
