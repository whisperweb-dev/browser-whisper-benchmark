import { pipeline, env } from "/dist/transformers.min.js";
import { computeWer, summarizeRuns } from "/wer.mjs";

env.allowLocalModels = false;
env.backends.onnx.wasm.wasmPaths = "/dist/";

const log = (msg) => self.postMessage({ type: "log", msg });

async function loadWav16k(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
  const ab = await res.arrayBuffer();
  const dv = new DataView(ab);
  let offset = 12;
  while (offset < ab.byteLength) {
    const id = String.fromCharCode(
      dv.getUint8(offset),
      dv.getUint8(offset + 1),
      dv.getUint8(offset + 2),
      dv.getUint8(offset + 3)
    );
    const size = dv.getUint32(offset + 4, true);
    if (id === "data") {
      const n = size / 2;
      const samples = new Float32Array(n);
      for (let i = 0; i < n; i++) samples[i] = dv.getInt16(offset + 8 + i * 2, true) / 32768;
      return { samples, durationSec: n / 16000 };
    }
    offset += 8 + size;
  }
  throw new Error(`No data chunk in ${url}`);
}

const MODELS = [
  { id: "tiny-en-int8", modelId: "Xenova/whisper-tiny.en", quantized: true, onnxMB: 39.0, label: "whisper-tiny.en (int8 quantized)" },
  { id: "tiny-en-fp32", modelId: "Xenova/whisper-tiny.en", quantized: false, onnxMB: 144.5, label: "whisper-tiny.en (fp32)" },
  { id: "base-en-int8", modelId: "Xenova/whisper-base.en", quantized: true, onnxMB: 73.3, label: "whisper-base.en (int8 quantized)" },
  { id: "base-en-fp32", modelId: "Xenova/whisper-base.en", quantized: false, onnxMB: 277.6, label: "whisper-base.en (fp32)" },
  { id: "base-multi-int8", modelId: "Xenova/whisper-base", quantized: true, onnxMB: 73.3, label: "whisper-base (multilingual int8)" },
];

self.onmessage = async (event) => {
  try {
    const runs = Number(event.data?.runs || 3);
    const refData = await (await fetch("/reference-transcripts.json")).json();
    const refMap = Object.fromEntries(refData.clips.map((c) => [c.id, c.referenceTranscript]));
    const sample = await loadWav16k("/audio/sample_16k.wav");
    const ted = await loadWav16k("/audio/ted_60_16k.wav");
    const results = [];

    for (const cfg of MODELS) {
      log(`Loading ${cfg.label}...`);
      const tLoad0 = performance.now();
      const asr = await pipeline("automatic-speech-recognition", cfg.modelId, { quantized: cfg.quantized });
      const loadInitSec = Number(((performance.now() - tLoad0) / 1000).toFixed(2));
      log(`  Loaded ${cfg.id} in ${loadInitSec}s`);

      const opts = {
        top_k: 0,
        do_sample: false,
        chunk_length_s: 30,
        stride_length_s: 5,
        return_timestamps: true,
        force_full_sequences: false,
      };

      // Warm-up pass (3s)
      await asr(sample.samples.subarray(0, 16000 * 3), opts);

      const sampleRuns = [];
      let sampleText = "";
      for (let r = 0; r < runs; r++) {
        const t0 = performance.now();
        const out = await asr(sample.samples, opts);
        sampleRuns.push(Number(((performance.now() - t0) / 1000).toFixed(2)));
        sampleText = (out.text || "").trim();
      }
      const sampleStats = summarizeRuns(sampleRuns);
      const sampleWer = computeWer(refMap.sample_11s, sampleText);

      const tedRuns = [];
      let tedText = "";
      for (let r = 0; r < runs; r++) {
        const t0 = performance.now();
        const out = await asr(ted.samples, opts);
        tedRuns.push(Number(((performance.now() - t0) / 1000).toFixed(2)));
        tedText = (out.text || "").trim();
      }
      const tedStats = summarizeRuns(tedRuns);
      const tedWer = computeWer(refMap.ted_60s, tedText);

      const row = {
        id: cfg.id,
        modelId: cfg.modelId,
        label: cfg.label,
        quantized: cfg.quantized,
        onnxMB: cfg.onnxMB,
        loadInitSec,
        sample11sSec: sampleStats.median,
        sample11sRunsSec: sampleStats.runs,
        sample11sMinSec: sampleStats.min,
        sample11sMaxSec: sampleStats.max,
        sample11sSpeedX: Number((sample.durationSec / sampleStats.median).toFixed(2)),
        sample11sWerPct: sampleWer.werPct,
        sample11sTranscript: sampleText,
        ted60sSec: tedStats.median,
        ted60sRunsSec: tedStats.runs,
        ted60sMinSec: tedStats.min,
        ted60sMaxSec: tedStats.max,
        ted60sSpeedX: Number((ted.durationSec / tedStats.median).toFixed(2)),
        ted60sRtf: Number((tedStats.median / ted.durationSec).toFixed(3)),
        ted60sEdits: tedWer.edits,
        ted60sRefWords: tedWer.refWords,
        ted60sWerPct: tedWer.werPct,
        ted60sTranscript: tedText,
      };
      results.push(row);
      log(
        `  ${cfg.id}: 11s med=${row.sample11sSec}s [${row.sample11sMinSec}..${row.sample11sMaxSec}] | 60s med=${row.ted60sSec}s [${row.ted60sMinSec}..${row.ted60sMaxSec}] (${row.ted60sSpeedX}x) WER=${row.ted60sWerPct}%`
      );
      await asr.dispose();
    }

    self.postMessage({ type: "done", results });
  } catch (err) {
    self.postMessage({ type: "error", error: String(err?.stack || err) });
  }
};
