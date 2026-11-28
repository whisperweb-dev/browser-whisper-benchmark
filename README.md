# Browser Whisper WASM Benchmark (`v1.2.0`)

Reproducible, open-source benchmark suite measuring **in-browser Whisper (`@xenova/transformers@2.17.2` + `onnxruntime-web` WASM SIMD in a dedicated Web Worker)** against **native multi-threaded `onnxruntime-node`** across **Linux x64, Windows x64, and macOS arm64** and **Chromium, WebKit (Safari engine), and Firefox (SpiderMonkey)** — plus **Free Local WASM vs Paid Cloud GPU (`faster-whisper-large-v3-turbo` & `large-v3` on NVIDIA A10G)** across clean English, human-verified multilingual speech (`Multilingual LibriSpeech`, CC-BY-4.0), telephony speech (`PolyAI/minds14`, CC-BY-4.0), and a 30-minute multi-speaker interview.

Published by **[Whisper Web](https://whisperweb.dev)** (`https://whisperweb.dev/blog/browser-whisper-benchmark-2026`).

---

## Key Findings (`v1.1.0` — November 2026, 3 Warm Runs per Clip)

1. **Bit-for-bit identical browser WASM accuracy across all OSes and engines**: Across Linux x64, Windows x64, and macOS arm64 in Chromium 136, WebKit 18.4, and Chrome 156, `ted_60s` (60.0s TED talk) produces identical WER: `base` multilingual `int8` **2.1%**, `base.en` `fp32` **2.6%**, `tiny.en` `fp32`/`int8` **3.7%**.
2. **Chromium & WebKit run 2.8×–8.6× faster than real time; Firefox SpiderMonkey is ~8× slower on single-threaded WASM**:
   - On identical AMD EPYC 9V74 x64 runners, Linux Chromium (`5.40× RT`) and Windows Chromium (`5.37× RT`) are within 1–3% of each other, and Linux WebKit (`4.99× RT`) trails by <10%.
   - On Apple Silicon (`macos-arm64`), **WebKit 18.4 actually beats Chromium 136 on `int8` quantized models** (`tiny.en int8`: `7.49×` vs `6.22× RT`; `base` multilingual `int8`: `4.08×` vs `3.85× RT`), while Chromium leads on `fp32` (`8.55×` vs `7.25× RT`).
   - On the same Linux x64 runner, **Firefox (SpiderMonkey WASM)** measured `0.64× RT` (`93.38s [93.11–93.54]`) on `tiny.en fp32` and `0.59× RT` (`102.46s [102.12–102.54]`) on `tiny.en int8`, timing out at 18 minutes during `base.en fp32`.
3. **Honest non-English telephony boundary (`PolyAI/minds14`, CC-BY-4.0, 8 kHz phone speech)**:
   - While free browser-local `whisper-base` achieves **2.1%–2.6% WER** on clean English speech, accuracy degrades sharply on real 8 kHz non-English phone audio: **26.9% WER** on German (`minds14_de`), **76.2% WER** on Spanish (`minds14_es`, partly affected by early reference truncation on the final spoken clause), and **104.3% WER** on French (`minds14_fr`), with `tiny` multilingual looping on French (`1921.7% WER`).
   - **Practical boundary**: Browser-local Whisper `tiny`/`base` is fast and accurate for clean English; noisy 8 kHz telephony and non-English production workloads benefit from larger cloud models such as Whisper `large-v3` (used in Whisper Web Unlimited Cloud).

---

## 1. Cross-OS & Cross-Browser Matrix (`ted_60s`, 60.0s Clean English, 3 Warm Runs)

All browser runs execute inside a dedicated Web Worker with single-threaded WASM SIMD (`crossOriginIsolated: false`, matching `https://whisperweb.dev` headers). All Node runs execute multi-threaded native `onnxruntime-node` on Node.js `v24.22.3`. Values show **median `[min–max]`**.

| Environment | CPU / Runner | Engine | `tiny.en (fp32)` | `tiny.en (int8)` | `base.en (fp32)` | `base` multi (`int8`) |
|---|---|---|---|---|---|---|
| **macOS arm64 (CI)** | Apple M2 Pro (5 vCPU) | Chromium 136 WASM | **7.02s** `[6.90–7.29]` (**8.55×**) | 9.64s `[8.71–10.02]` (6.22×) | **12.00s** `[11.76–12.11]` (**5.00×**) | 15.58s `[15.34–15.74]` (3.85×) |
| **macOS arm64 (CI)** | Apple M2 Pro (5 vCPU) | WebKit 18.4 WASM | 8.28s `[7.36–8.47]` (7.25×) | **8.01s** `[7.74–8.82]` (**7.49×**) | 14.09s `[12.58–14.23]` (4.26×) | **14.71s** `[14.22–15.62]` (**4.08×**) |
| **macOS arm64 (Local)** | Apple M3 Pro (11 cores) | Chrome 156 WASM | 10.76s `[10.51–11.08]` (5.58×) | 35.21s `[34.30–36.03]` (1.70×) | 17.70s `[15.92–17.90]` (3.39×) | 20.94s `[20.43–21.08]` (2.87×) |
| **Linux x64 (CI)** | AMD EPYC 9V74 (2 vCPU) | Chromium 136 WASM | 11.12s `[11.12–11.21]` (5.40×) | 11.13s `[11.06–11.17]` (5.39×) | 19.58s `[19.56–19.62]` (3.06×) | 19.19s `[19.18–19.23]` (3.13×) |
| **Windows x64 (CI)** | AMD EPYC 9V74 (2 vCPU) | Chromium 136 WASM | 11.18s `[11.06–11.87]` (5.37×) | 10.98s `[10.97–11.04]` (5.46×) | 20.19s `[19.43–20.20]` (2.97×) | 18.98s `[18.93–19.12]` (3.16×) |
| **Linux x64 (CI)** | AMD EPYC 9V74 (2 vCPU) | WebKit 18.4 WASM | 12.02s `[11.17–12.19]` (4.99×) | 11.43s `[11.24–11.44]` (5.25×) | 21.61s `[19.54–24.17]` (2.78×) | 20.49s `[20.27–20.61]` (2.93×) |
| **Linux x64 (CI)** | AMD EPYC 9V74 (2 vCPU) | Firefox WASM | 93.38s `[93.11–93.54]` (0.64×) | 102.46s `[102.12–102.54]` (0.59×) | Timed out (>18m; `11s` = 61.31s) | Not reached |
| **macOS arm64 (CI)** | Apple M2 Pro (5 vCPU) | Node 24 Native ONNX | **4.37s** `[4.31–4.39]` (**13.73×**) | 7.18s `[7.07–7.43]` (8.36×) | **6.23s** `[5.95–6.39]` (**9.63×**) | 10.93s `[9.41–11.71]` (5.49×) |
| **Windows x64 (CI)** | AMD EPYC 7763 (2 vCPU) | Node 24 Native ONNX | 8.83s `[8.77–9.09]` (6.80×) | 9.17s `[9.09–9.29]` (6.54×) | 12.19s `[12.01–12.23]` (4.92×) | 13.21s `[12.92–14.13]` (4.54×) |
| **Linux x64 (CI)** | AMD EPYC 7763 (2 vCPU) | Node 24 Native ONNX | 10.72s `[10.69–11.05]` (5.60×) | 11.27s `[11.26–11.34]` (5.32×) | 13.73s `[13.68–13.74]` (4.37×) | 15.28s `[15.25–17.44]` (3.93×) |

---

## 2. Multilingual Real Human Telephony Benchmark (`PolyAI/minds14`, CC-BY-4.0)

Evaluated with `Xenova/whisper-base` (`int8`, auto-detected language, 3 warm runs per clip) across all browser WASM environments (identical WER across Linux/Windows/macOS Chromium & WebKit):

| Clip ID | Language | Source & Audio Characteristics | Duration | Browser `base` (`int8`) WER | Linux Chromium Median | macOS Chromium Median |
|---|---|---|---|---|---|---|
| `ted_60s` | English (`en`) | Clean studio TED talk (16 kHz) | 60.00s | **2.1%** (4 / 189 words) | 19.19s (3.13×) | 15.58s (3.85×) |
| `minds14_de` | German (`de`) | `PolyAI/minds14` telephony speech (8 kHz → 16 kHz) | 13.31s | **26.9%** (7 / 26 words) | 4.38s (3.04×) | 3.58s (3.72×) |
| `minds14_es` | Spanish (`es`) | `PolyAI/minds14` telephony speech (8 kHz → 16 kHz)* | 17.07s | **76.2%** (16 / 21 words)* | 4.61s (3.70×) | 3.75s (4.55×) |
| `minds14_fr` | French (`fr`) | `PolyAI/minds14` telephony speech (8 kHz → 16 kHz) | 14.68s | **104.3%** (24 / 23 words) | 4.60s (3.19×) | 3.69s (3.98×) |

\* *Note on `minds14_es`: the verbatim hypothesis captures the speaker's closing clause (`"pero me da error la aplicación, a ver qué puede ser"`) which is omitted from the upstream `PolyAI/minds14` reference string; both full reference and verbatim hypothesis are preserved in `data/results-2026-11-v1.1.json` for transparent inspection.*

---

## 3. Free Local vs Paid Cloud GPU (`v1.2.0`, NVIDIA A10G `faster-whisper`)

Evaluated on **NVIDIA A10G (24 GB)** using Whisper Web Unlimited's exact production decoding configuration (`BatchedInferencePipeline`, `compute_type="float16"`, `batch_size=16`, `vad_filter=True`, `language=auto`). Model WER is independently reproducible on any CUDA GPU via [`scripts/bench-gpu-faster-whisper.py`](scripts/bench-gpu-faster-whisper.py); cold-start model load times (`8.16s` for `large-v3-turbo`, `13.53s` for full `large-v3`) are reported transparently alongside 3-run warm medians.

| Clip & Dataset (100% Human-Verified Ground Truth) | Free Local `whisper-base` (`int8`) | Paid Cloud `large-v3-turbo` (A10G, Default) | Paid Cloud `large-v3` (A10G, Full) |
|---|---|---|---|
| **English TED (`ted_60s`, 60.0s)** | `2.1% WER` (4/189) · 15.58s–20.94s (2.9–3.9×) | **`1.1% WER`** (2/189) · **0.740s (81.1× RT)** | **`1.1% WER`** (2/189) · 1.758s (34.1× RT) |
| **Spanish (`mls_es`, 14.96s, MLS CC-BY-4.0)** | `0.0% WER` (0/25) · 1.45s (10.3×) | **`0.0% WER`** (0/25) · **0.348s (43.0× RT)** | **`0.0% WER`** (0/25) · 0.646s (23.2× RT) |
| **German (`mls_de`, 14.35s, MLS CC-BY-4.0)** | `33.3% WER` (9/27) · 1.66s (8.6×) | **`0.0% WER`** (0/27) · **0.361s (39.8× RT)** | **`0.0% WER`** (0/27) · 0.719s (20.0× RT) |
| **French (`mls_fr`, 12.66s, MLS CC-BY-4.0)** | `32.4% WER` (12/37) · 1.97s (6.4×) | **`0.0% WER`** (0/37) · **0.367s (34.5× RT)** | **`0.0% WER`** (0/37) · 0.793s (16.0× RT) |
| **German 8 kHz Phone (`minds14_de`, 13.31s)** | `26.9% WER` (7/26) · 3.58s–4.38s | **`11.5% WER`** (3/26) · **0.352s (37.8× RT)** | **`11.5% WER`** (3/26) · 0.657s (20.3× RT) |
| **30:00 Multi-Speaker Interview (`interview_30m`, 1,800s, 4,147 words, CC BY-SA 4.0)** | Hits 30-min free limit (~6–10 min in browser) | **14.44s median (124.7× RT)** (`14.42s / 14.46s`) | 24.01s (75.0× RT) |

- **Key engineering takeaway**: `faster-whisper-large-v3-turbo` matches full `large-v3` accuracy across every tested language (`0.0% WER` on Spanish, German, and French MLS; `1.1%` on 60s English TED; `11.5%` on 8 kHz German telephony) while running **2.4× faster** (`124.7×` real-time on a 30-minute interview — **14.44 seconds total** on warm A10G).

---

## 4. Verified Audio Fixtures (SHA-256)

| Clip ID | Language | Duration | License / Attribution | SHA-256 |
|---|---|---|---|---|
| `sample_11s` | `en` | 11.00s | Whisper Web public sample | `07b46d0b13eee3fc5099f0f47b9272406b75bbe8bc3bfb3c007797cfc35636e1` |
| `jfk_11s` | `en` | 11.00s | Public domain (JFK 1961 inaugural excerpt) | `aa81c2552465568567e670f3823117e633900d16bd6202346a72f3c8464c74c8` |
| `ted_60s` | `en` | 60.00s | Whisper.cpp / TED public benchmark fixture | `c118a98686f286284bf8d69a9049ef48e3031338609d9db970fb00ec7ab04948` |
| `minds14_es` | `es` | 17.07s | `PolyAI/minds14` (`CC-BY-4.0`, bundled in `audio-samples/`) | `35974fb4c36d22187a8bc0edb5f62fb8f96eb246f47ec17c7d7dc5bff0fcb4e6` |
| `minds14_de` | `de` | 13.31s | `PolyAI/minds14` (`CC-BY-4.0`, bundled in `audio-samples/`) | `ece11b72118b6d967a913b3992337bc07a9275d5543ed28e9dfccd58495d3709` |
| `minds14_fr` | `fr` | 14.68s | `PolyAI/minds14` (`CC-BY-4.0`, bundled in `audio-samples/`) | `c14e0c4d0168912adeb423caf8c70ec03ceec02532e823cd486d5665d1811164` |
| `mls_es` | `es` | 14.96s | `facebook/multilingual_librispeech` (`CC-BY-4.0`, bundled in `audio-samples/`) | `d057f6b9e0f42f914b778575f001e0c7fe558553f2a3a2e7d10c656a30e9e0c1` |
| `mls_de` | `de` | 14.35s | `facebook/multilingual_librispeech` (`CC-BY-4.0`, bundled in `audio-samples/`) | `b6b9d6376a3d3555cd5612707f6eed3ac8450d95610b4d187f4aea6b25714c51` |
| `mls_fr` | `fr` | 12.66s | `facebook/multilingual_librispeech` (`CC-BY-4.0`, bundled in `audio-samples/`) | `8015c0448ec3a9d3e20400168e076f7bd34504d3b0d79d4e74a8f46d44eff1e0` |
| `interview_30m` | `en` | 1800.00s | Wikimedia Commons (`CC BY-SA 4.0`, first 30:00 mono 16kHz MP3) | `19b86bd26d840361a8b1ff3cbd048a3819220fa3ea3bbb1bd83be5f588b2eac9` |

---

## 4. Reproduce Locally or in CI

Requires **Node.js 22.15+ / 24+** and `ffmpeg`.

```bash
# 1. Install pinned dependencies (skip optional sharp native build)
npm ci --ignore-scripts

# 2. Download English fixtures & verify SHA-256 of all 6 English + Multilingual clips
npm run verify:audio

# 3. Independently recompute all 544 stored WER entries from verbatim transcripts
npm run score:wer

# 4. Run 3-run headless browser WASM benchmark (chromium | firefox | webkit)
npx playwright install chromium
BROWSER=chromium BENCH_RUNS=3 npm run bench:playwright

# 5. Run 3-run native Node ONNX benchmark
BENCH_RUNS=3 npm run bench:node
```

---

## 5. Repository Contents

- [`data/results-2026-11-v1.2-cloud.json`](data/results-2026-11-v1.2-cloud.json) & [`data/results-2026-11-v1.2-cloud.csv`](data/results-2026-11-v1.2-cloud.csv) — NVIDIA A10G cloud GPU (`large-v3-turbo` & `large-v3`), clean MLS ES/DE/FR local vs cloud comparison, and 30-minute interview throughput.
- [`scripts/bench-gpu-faster-whisper.py`](scripts/bench-gpu-faster-whisper.py) — Standalone open-source `faster-whisper` GPU reproduction script.
- [`data/results-2026-11-v1.1.json`](data/results-2026-11-v1.1.json) — Consolidated `v1.1.0` dataset (8 cloud CI environments + local M3 Pro reference + per-run timings + verbatim transcripts).
- [`data/results-2026-11-v1.1.csv`](data/results-2026-11-v1.1.csv) — Flat 136-row CSV for spreadsheet / pandas analysis.
- [`data/ci-runs/`](data/ci-runs/) — All 8 raw per-environment JSON artifacts (`ci-linux-x64-*`, `ci-windows-x64-*`, `ci-macos-arm64-*`).
- [`data/reference-transcripts.json`](data/reference-transcripts.json) — Ground-truth transcripts, SHA-256 hashes, and licenses.
- [`scripts/wer.mjs`](scripts/wer.mjs) & [`scripts/score-wer.mjs`](scripts/score-wer.mjs) — Unicode-aware WER implementation and independent 544-entry verifier.
- [`.github/workflows/benchmark.yml`](.github/workflows/benchmark.yml) — Cross-OS / cross-browser GitHub Actions workflow template (`workflow_dispatch`).

---

## License

Code and benchmark data are released under the **MIT License** ([`LICENSE`](LICENSE)).  
Bundled Spanish, German, and French speech samples in `audio-samples/` are derived from **[PolyAI/minds14](https://huggingface.co/datasets/PolyAI/minds14)** under **CC-BY-4.0**.
