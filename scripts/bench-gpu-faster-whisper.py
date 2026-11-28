#!/usr/bin/env python3
"""
Reproducible GPU Whisper benchmark using standard open-source faster-whisper.
Matches the decoding configuration used by Whisper Web Unlimited cloud GPU:
  - deepdml/faster-whisper-large-v3-turbo-ct2 (default fast model)
  - Systran/faster-whisper-large-v3 (full large-v3 reference)
  - BatchedInferencePipeline(batch_size=16, compute_type="float16", vad_filter=True)

Run on any NVIDIA CUDA GPU (e.g. A10G, L4, T4, RTX 3090/4090, or Google Colab):
  pip install faster-whisper
  python3 scripts/bench-gpu-faster-whisper.py --runs 3
"""
import argparse
import json
import statistics
import time
from pathlib import Path
from faster_whisper import WhisperModel, BatchedInferencePipeline

MODELS = [
    ("large-v3-turbo-fp16", "deepdml/faster-whisper-large-v3-turbo-ct2"),
    ("large-v3-fp16", "Systran/faster-whisper-large-v3"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out", default="data/gpu-run-latest.json")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    refs = json.loads(Path("data/reference-transcripts.json").read_text("utf8"))
    results = []
    for short_id, model_id in MODELS:
        t_load = time.perf_counter()
        model = WhisperModel(model_id, device="cuda", compute_type="float16")
        batched = BatchedInferencePipeline(model=model)
        load_sec = round(time.perf_counter() - t_load, 2)

        # Warm-up pass
        first_wav = Path("audio") / f"{refs['clips'][0]['id']}_16k.wav"
        if first_wav.exists():
            segs, _ = batched.transcribe(str(first_wav), batch_size=args.batch_size, vad_filter=True)
            _ = list(segs)

        clip_map = {}
        for clip in refs["clips"]:
            wav = Path("audio") / f"{clip['id']}_16k.wav"
            if not wav.exists():
                continue
            per_run = []
            det_lang = None
            for _ in range(args.runs):
                t0 = time.perf_counter()
                segs, info = batched.transcribe(str(wav), batch_size=args.batch_size, language=None, vad_filter=True)
                text = " ".join(s.text.strip() for s in segs).strip()
                elapsed = round(time.perf_counter() - t0, 3)
                det_lang = getattr(info, "language", None)
                per_run.append({"elapsedSec": elapsed, "text": text})
            times = sorted(r["elapsedSec"] for r in per_run)
            med = round(statistics.median(times), 3)
            med_run = min(per_run, key=lambda r: abs(r["elapsedSec"] - med))
            clip_map[clip["id"]] = {
                "language": clip["language"],
                "detectedLanguage": det_lang,
                "durationSec": clip["durationSec"],
                "medianSec": med,
                "minSec": times[0],
                "maxSec": times[-1],
                "speedX": round(clip["durationSec"] / max(med, 0.001), 2),
                "text": med_run["text"],
                "perRun": per_run,
            }
            print(f"[{short_id}] {clip['id']}: med={med}s ({clip_map[clip['id']]['speedX']}x RT)")
        results.append({"id": short_id, "modelId": model_id, "loadSec": load_sec, "clips": clip_map})
        del batched, model

    Path(args.out).write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
