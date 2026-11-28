# Browser Whisper Benchmark (2026)

Reproducible benchmark harness, audio checksums, verbatim model transcripts, and Word Error Rate (WER) scoring code for local ONNX Whisper transcription in **Chrome Web Worker WASM SIMD** and **native Node ONNX CPU** using `@xenova/transformers@2.17.2`.

- **Readable analysis & recommendations:** [whisperweb.dev/blog/browser-whisper-speed-accuracy-benchmark-2026](https://whisperweb.dev/blog/browser-whisper-speed-accuracy-benchmark-2026)
- **Live 1-click browser demo (exact 11s clip used below):** [whisperweb.dev/audio-to-text](https://whisperweb.dev/audio-to-text)
- **Raw data:** [`data/results-2026-11.json`](data/results-2026-11.json) · [`data/results-2026-11.csv`](data/results-2026-11.csv)

---

## Measured Results (Nov 28, 2026 — Apple M3 Pro)

### 1. Chrome 156 Web Worker WASM SIMD (3 warm runs per model)

Measured in **Chromium 156** (`crossOriginIsolated=false`, single-threaded `onnxruntime-web` WASM SIMD inside a dedicated Web Worker, matching `whisperweb.dev` production headers) on an **Apple M3 Pro (11-core CPU, 18 GB RAM, macOS arm64)**. Each model completed a 3-second warm-up pass followed by **3 timed warm runs** per clip.

| Model configuration | ONNX size | Cached init | 11s studio clip median `[min–max]` | 60s TED talk median `[min–max]` | Speed | 60s WER | vs Native CPU |
| :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: |
| `Xenova/whisper-tiny.en` (`int8`) | 39.0 MB | 1.70s | 9.26s `[9.12–9.42]` | **35.21s** `[34.30–36.03]` | 1.70× RT | 3.7% (7/189) | 5.0× |
| `Xenova/whisper-tiny.en` (`fp32`) | 144.5 MB | 1.43s | 2.58s `[2.53–2.73]` | **10.76s** `[10.51–11.08]` | **5.58× RT** | 3.7% (7/189) | 2.4× |
| `Xenova/whisper-base.en` (`int8`) | 73.3 MB | 1.39s | 5.86s `[5.65–5.87]` | **24.08s** `[24.02–24.14]` | 2.49× RT | 3.2% (6/189) | 2.7× |
| `Xenova/whisper-base.en` (`fp32`) | 277.6 MB | 2.28s | 6.22s `[5.53–8.84]` | **17.70s** `[15.92–17.90]` | 3.39× RT | **2.6%** (5/189) | 3.2× |
| `Xenova/whisper-base` (`multilingual int8`) | 73.3 MB | 0.72s | 5.14s `[5.12–5.19]` | **20.94s** `[20.43–21.08]` | 2.87× RT | **2.1%** (4/189) | 2.3× |

All 5 Chrome WASM configurations scored **0.0% WER** on the 11-second studio interview clip. Complete verbatim transcripts for every Chrome and native run are stored in [`data/results-2026-11.json`](data/results-2026-11.json).

### 2. Native Node ONNX Runtime CPU Baseline (7 configurations × 3 clips)

Measured on the same **Apple M3 Pro** using `Node v24.18.0` and `@xenova/transformers@2.17.2` with `chunk_length_s=30, stride_length_s=5, top_k=0, do_sample=false, return_timestamps=true`.

| Model configuration | ONNX size | 11s studio | 11s JFK | 60s TED talk | 60s WER |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `Xenova/whisper-tiny.en` (`int8`) | 39.0 MB | 1.45s (7.6×) | 0.98s (11.2×) | 7.08s (8.5×) | 3.2% (6/189) |
| `Xenova/whisper-tiny.en` (`fp32`) | 144.5 MB | 0.94s (11.7×) | 0.62s (17.7×) | 4.44s (13.5×) | 3.7% (7/189) |
| `Xenova/whisper-tiny` (`multilingual int8`) | 39.0 MB | 1.36s (8.1×) | 0.92s (12.0×) | 8.24s (7.3×) | **58.7%** (chunk-seam loop) |
| `Xenova/whisper-base.en` (`int8`) | 73.3 MB | 2.03s (5.4×) | 1.33s (8.3×) | 9.03s (6.6×) | 3.7% (7/189) |
| `Xenova/whisper-base.en` (`fp32`) | 277.6 MB | 1.40s (7.9×) | 0.95s (11.6×) | 5.56s (10.8×) | **2.6%** (5/189) |
| `Xenova/whisper-base` (`multilingual int8`) | 73.3 MB | 1.90s (5.8×) | 1.29s (8.5×) | 9.12s (6.6×) | 3.2% (6/189) |
| `Xenova/whisper-small.en` (`int8`) | 237.6 MB | 4.10s (2.7×) | 3.07s (3.6×) | 22.36s (2.7×) | **33.9% raw** (0.0% pre-cutoff) |

---

## Independent Verification & Reproduction

### Prerequisites
- Node.js `>= 20`
- `ffmpeg` on `PATH` (for converting downloaded source audio to 16 kHz mono WAV)

### 1. Independently recompute every WER from saved verbatim transcripts (no download required)

```bash
npm run score:wer
```

### 2. Download test audio and verify exact SHA-256 checksums

```bash
npm install
npm run verify:audio
```

Verified checksums ([`data/reference-transcripts.json`](data/reference-transcripts.json)):
- `sample.mp3` (11.0s studio interview): `07b46d0b13eee3fc5099f0f47b9272406b75bbe8bc3bfb3c007797cfc35636e1`
- `jfk.wav` (11.0s 1961 broadcast): `aa81c2552465568567e670f3823117e633900d16bd6202346a72f3c8464c74c8`
- `ted_60_16k.wav` (60.0s conference talk): `c118a98686f286284bf8d69a9049ef48e3031338609d9db970fb00ec7ab04948`

### 3. Run the Chrome / Edge / Safari Web Worker WASM benchmark on your own machine

```bash
npm run bench:browser
# Then open http://127.0.0.1:4199/?runs=3 in your browser.
# Results are saved automatically to data/chrome-run-latest.json.
```

### 4. Run the native Node ONNX CPU baseline

```bash
BENCH_RUNS=3 npm run bench:node
# Results are saved to data/node-run-latest.json.
```

---

## Disclosed Limitations

- All three clips are English (82 seconds total) measured on a single Apple M3 Pro machine; the multilingual model's 2.1%–3.2% WER on English speech does not establish equivalent accuracy across all 99 languages.
- Browser measurements reflect single-threaded `onnxruntime-web` WASM SIMD (`crossOriginIsolated=false`) and do not yet include separate WebGPU or mobile Safari/Android runs.
- Small 1–2 word WER differences between native Node ONNX and Chrome WASM SIMD reflect runtime int8 kernel/numerical differences between `onnxruntime-node` and `onnxruntime-web`.

## License

MIT — see [`LICENSE`](LICENSE).
