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

const ALL_MODELS = [
  { id: "tiny-en-int8", modelId: "Xenova/whisper-tiny.en", quantized: true, multilingual: false, onnxMB: 39.0, label: "whisper-tiny.en (int8 quantized)" },
  { id: "tiny-en-fp32", modelId: "Xenova/whisper-tiny.en", quantized: false, multilingual: false, onnxMB: 144.5, label: "whisper-tiny.en (fp32)" },
  { id: "base-en-int8", modelId: "Xenova/whisper-base.en", quantized: true, multilingual: false, onnxMB: 73.3, label: "whisper-base.en (int8 quantized)" },
  { id: "base-en-fp32", modelId: "Xenova/whisper-base.en", quantized: false, multilingual: false, onnxMB: 277.6, label: "whisper-base.en (fp32)" },
  { id: "base-multi-int8", modelId: "Xenova/whisper-base", quantized: true, multilingual: true, onnxMB: 73.3, label: "whisper-base (multilingual int8)" },
];

self.onmessage = async (event) => {
  try {
    const runs = Number(event.data?.runs || 3);
    const mode = event.data?.mode || "full"; // "ci" runs core 3 models (tiny-en-int8, tiny-en-fp32, base-multi-int8) for fast cross-OS CI
    const models =
      mode === "ci"
        ? ALL_MODELS.filter((m) => ["tiny-en-int8", "tiny-en-fp32", "base-en-fp32", "base-multi-int8"].includes(m.id))
        : ALL_MODELS;

    const refData = await (await fetch("/reference-transcripts.json")).json();
    const loadedClips = {};
    for (const c of refData.clips) {
      if (c.id === "jfk_11s") continue;
      loadedClips[c.id] = { ...c, ...(await loadWav16k(`/audio/${c.id}_16k.wav`)) };
    }

    const results = [];
    for (const cfg of models) {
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

      // Warm-up 3s
      await asr(loadedClips.sample_11s.samples.subarray(0, 16000 * 3), opts);

      const targetIds = cfg.multilingual
        ? ["sample_11s", "ted_60s", "minds14_es", "minds14_de", "minds14_fr"]
        : ["sample_11s", "ted_60s"];

      const clipResults = {};
      for (const cid of targetIds) {
        const clip = loadedClips[cid];
        const perRun = [];
        for (let r = 0; r < runs; r++) {
          const t0 = performance.now();
          const out = await asr(clip.samples, opts);
          const elapsedSec = Number(((performance.now() - t0) / 1000).toFixed(2));
          const text = (out.text || "").trim();
          perRun.push({ elapsedSec, text, wer: computeWer(clip.referenceTranscript, text) });
        }
        const stats = summarizeRuns(perRun.map((x) => x.elapsedSec));
        const medianRun = perRun.find((x) => x.elapsedSec === stats.median) || perRun[0];
        clipResults[cid] = {
          language: clip.language,
          medianSec: stats.median,
          minSec: stats.min,
          maxSec: stats.max,
          runsSec: stats.runs,
          speedX: Number((clip.durationSec / stats.median).toFixed(2)),
          rtf: Number((stats.median / clip.durationSec).toFixed(3)),
          wer: medianRun.wer,
          text: medianRun.text,
          perRun,
        };
        log(`  ${cfg.id} / ${cid} (${clip.language}): med=${stats.median}s [${stats.min}..${stats.max}] (${clipResults[cid].speedX}x) WER=${medianRun.wer.werPct}%`);
      }

      results.push({
        id: cfg.id,
        modelId: cfg.modelId,
        label: cfg.label,
        quantized: cfg.quantized,
        multilingual: cfg.multilingual,
        onnxMB: cfg.onnxMB,
        loadInitSec,
        clips: clipResults,
      });
      await asr.dispose();
    }

    self.postMessage({ type: "done", results });
  } catch (err) {
    self.postMessage({ type: "error", error: String(err?.stack || err) });
  }
};
