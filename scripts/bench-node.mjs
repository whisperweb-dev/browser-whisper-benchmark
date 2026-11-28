import { registerHooks } from "node:module";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { execSync } from "node:child_process";
import { computeWer, summarizeRuns } from "./wer.mjs";

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === "sharp") {
      return { url: "data:text/javascript,export default {}", shortCircuit: true };
    }
    return nextResolve(specifier, context);
  },
});

const { pipeline, env } = await import("@xenova/transformers");
env.allowLocalModels = false;
env.cacheDir = path.resolve(".cache/hf");

const RUNS = Number(process.env.BENCH_RUNS || 3);
const refs = JSON.parse(fs.readFileSync(path.resolve("data/reference-transcripts.json"), "utf8"));

function readWav16k(filePath) {
  const buf = fs.readFileSync(filePath);
  let offset = 12;
  while (offset < buf.length) {
    const id = buf.toString("ascii", offset, offset + 4);
    const size = buf.readUInt32LE(offset + 4);
    if (id === "data") {
      const samples = new Float32Array(size / 2);
      for (let i = 0; i < samples.length; i++) samples[i] = buf.readInt16LE(offset + 8 + i * 2) / 32768;
      return { samples, durationSec: samples.length / 16000 };
    }
    offset += 8 + size;
  }
  throw new Error(`No data chunk in ${filePath}`);
}

const MODELS = [
  { id: "tiny-en-int8", modelId: "Xenova/whisper-tiny.en", quantized: true, multilingual: false, label: "whisper-tiny.en (int8 quantized)" },
  { id: "tiny-en-fp32", modelId: "Xenova/whisper-tiny.en", quantized: false, multilingual: false, label: "whisper-tiny.en (fp32)" },
  { id: "tiny-multi-int8", modelId: "Xenova/whisper-tiny", quantized: true, multilingual: true, label: "whisper-tiny (multilingual int8)" },
  { id: "base-en-int8", modelId: "Xenova/whisper-base.en", quantized: true, multilingual: false, label: "whisper-base.en (int8 quantized)" },
  { id: "base-en-fp32", modelId: "Xenova/whisper-base.en", quantized: false, multilingual: false, label: "whisper-base.en (fp32)" },
  { id: "base-multi-int8", modelId: "Xenova/whisper-base", quantized: true, multilingual: true, label: "whisper-base (multilingual int8)" },
  { id: "small-en-int8", modelId: "Xenova/whisper-small.en", quantized: true, multilingual: false, label: "whisper-small.en (int8 quantized)" },
];

const clips = refs.clips.map((c) => ({
  ...c,
  ...readWav16k(path.resolve("audio", `${c.id}_16k.wav`)),
}));

const cpuModel = (() => {
  try { return execSync("sysctl -n machdep.cpu.brand_string", { encoding: "utf8" }).trim(); }
  catch { return os.cpus()[0]?.model || "unknown"; }
})();

const report = {
  measuredAt: new Date().toISOString(),
  runsPerClip: RUNS,
  environment: {
    cpu: cpuModel,
    cpuCores: os.cpus().length,
    totalMemoryGB: Number((os.totalmem() / 1024 ** 3).toFixed(1)),
    platform: `${os.platform()} ${os.arch()} (${os.release()})`,
    nodeVersion: process.version,
    transformersVersion: JSON.parse(fs.readFileSync(path.resolve("node_modules/@xenova/transformers/package.json"), "utf8")).version,
    workerParams: { top_k: 0, do_sample: false, chunk_length_s: 30, stride_length_s: 5, return_timestamps: true },
  },
  results: [],
};

for (const cfg of MODELS) {
  console.log(`\n=== Native ONNX: ${cfg.label} ===`);
  const tLoad0 = performance.now();
  const asr = await pipeline("automatic-speech-recognition", cfg.modelId, { quantized: cfg.quantized });
  const loadSec = Number(((performance.now() - tLoad0) / 1000).toFixed(2));

  const opts = {
    top_k: 0,
    do_sample: false,
    chunk_length_s: 30,
    stride_length_s: 5,
    language: cfg.multilingual ? "english" : undefined,
    task: cfg.multilingual ? "transcribe" : undefined,
    return_timestamps: true,
    force_full_sequences: false,
  };

  await asr(clips[0].samples.subarray(0, 16000 * 3), opts);

  const clipMetrics = {};
  for (const clip of clips) {
    const runTimes = [];
    let finalText = "";
    for (let r = 0; r < RUNS; r++) {
      const t0 = performance.now();
      const out = await asr(clip.samples, opts);
      runTimes.push(Number(((performance.now() - t0) / 1000).toFixed(2)));
      finalText = (out.text || "").trim();
    }
    const stats = summarizeRuns(runTimes);
    const wer = computeWer(clip.referenceTranscript, finalText);
    clipMetrics[clip.id] = {
      ...stats,
      speedX: Number((clip.durationSec / stats.median).toFixed(2)),
      rtf: Number((stats.median / clip.durationSec).toFixed(3)),
      wer,
      text: finalText,
    };
    console.log(`  ${clip.id}: median ${stats.median}s [${stats.min}s..${stats.max}s] (${clipMetrics[clip.id].speedX}x) | WER ${wer.werPct}%`);
  }

  await asr.dispose();
  report.results.push({ ...cfg, loadSec, clips: clipMetrics });
}

fs.writeFileSync(path.resolve("data/node-run-latest.json"), JSON.stringify(report, null, 2) + "\n");
console.log("\nSaved data/node-run-latest.json");
