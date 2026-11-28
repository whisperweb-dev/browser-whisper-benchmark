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
const OUT_FILE = process.env.OUT_FILE || path.resolve("data/node-run-latest.json");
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

const LANG_NAMES = { en: "english", es: "spanish", de: "german", fr: "french" };

const MODELS = [
  { id: "tiny-en-int8", modelId: "Xenova/whisper-tiny.en", quantized: true, multilingual: false, onnxMB: 39.0, label: "whisper-tiny.en (int8 quantized)" },
  { id: "tiny-en-fp32", modelId: "Xenova/whisper-tiny.en", quantized: false, multilingual: false, onnxMB: 144.5, label: "whisper-tiny.en (fp32)" },
  { id: "tiny-multi-int8", modelId: "Xenova/whisper-tiny", quantized: true, multilingual: true, onnxMB: 39.0, label: "whisper-tiny (multilingual int8)" },
  { id: "base-en-int8", modelId: "Xenova/whisper-base.en", quantized: true, multilingual: false, onnxMB: 73.3, label: "whisper-base.en (int8 quantized)" },
  { id: "base-en-fp32", modelId: "Xenova/whisper-base.en", quantized: false, multilingual: false, onnxMB: 277.6, label: "whisper-base.en (fp32)" },
  { id: "base-multi-int8", modelId: "Xenova/whisper-base", quantized: true, multilingual: true, onnxMB: 73.3, label: "whisper-base (multilingual int8)" },
  { id: "small-en-int8", modelId: "Xenova/whisper-small.en", quantized: true, multilingual: false, onnxMB: 237.6, label: "whisper-small.en (int8 quantized)" },
];

const clips = refs.clips.map((c) => ({
  ...c,
  ...readWav16k(path.resolve("audio", `${c.id}_16k.wav`)),
}));

const cpuModel = (() => {
  try {
    if (process.platform === "darwin") return execSync("sysctl -n machdep.cpu.brand_string", { encoding: "utf8" }).trim();
  } catch {}
  return os.cpus()[0]?.model || "unknown";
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
  console.log(`\n=== Native ONNX (${os.platform()}/${os.arch()}): ${cfg.label} ===`);
  const tLoad0 = performance.now();
  const asr = await pipeline("automatic-speech-recognition", cfg.modelId, { quantized: cfg.quantized });
  const loadSec = Number(((performance.now() - tLoad0) / 1000).toFixed(2));

  // Warm-up 3s (omit language/task to avoid forced_decoder_ids conflict in @xenova/transformers@2.17.2)
  await asr(clips[0].samples.subarray(0, 16000 * 3), {
    top_k: 0, do_sample: false, chunk_length_s: 30, stride_length_s: 5,
    return_timestamps: true, force_full_sequences: false,
  });

  const clipMetrics = {};
  const targetClips = cfg.multilingual ? clips : clips.filter((c) => c.language === "en");

  for (const clip of targetClips) {
    const opts = {
      top_k: 0,
      do_sample: false,
      chunk_length_s: 30,
      stride_length_s: 5,
      return_timestamps: true,
      force_full_sequences: false,
    };
    const perRun = [];
    for (let r = 0; r < RUNS; r++) {
      const t0 = performance.now();
      const out = await asr(clip.samples, opts);
      const elapsedSec = Number(((performance.now() - t0) / 1000).toFixed(2));
      const text = (out.text || "").trim();
      perRun.push({ elapsedSec, text, wer: computeWer(clip.referenceTranscript, text) });
    }
    const stats = summarizeRuns(perRun.map((x) => x.elapsedSec));
    const medianRun = perRun.find((x) => x.elapsedSec === stats.median) || perRun[0];
    clipMetrics[clip.id] = {
      language: clip.language,
      ...stats,
      speedX: Number((clip.durationSec / stats.median).toFixed(2)),
      rtf: Number((stats.median / clip.durationSec).toFixed(3)),
      wer: medianRun.wer,
      text: medianRun.text,
      perRun,
    };
    console.log(`  ${clip.id} (${clip.language}): med=${stats.median}s [${stats.min}..${stats.max}] (${clipMetrics[clip.id].speedX}x) | WER=${medianRun.wer.werPct}%`);
  }

  await asr.dispose();
  report.results.push({ ...cfg, loadSec, clips: clipMetrics });
}

fs.mkdirSync(path.dirname(OUT_FILE), { recursive: true });
fs.writeFileSync(OUT_FILE, JSON.stringify(report, null, 2) + "\n");
console.log(`\nSaved ${OUT_FILE}`);
