"""Benchmark one warmed model. Keep audio and baseline/output JSON outside the repository."""

from __future__ import annotations

import argparse
import difflib
import json
import subprocess
import threading
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from hibiki_asr.pipeline.batch import BatchLimit, DecodeOptions
from hibiki_asr.pipeline.transcribe import PipelineOptions, run_pipeline
from hibiki_asr.worker.loaders import RealLoaders


class PeakMemory:
    """MLX allocator peak or sampled change in device memory on an otherwise idle CUDA GPU."""

    def __init__(self, device):
        self.device = device
        self.stop = threading.Event()
        self.peak = 0
        if device == "cuda":
            self.base = self.cuda_used()
            self.thread = threading.Thread(target=self.sample, daemon=True)
            self.thread.start()

    @staticmethod
    def cuda_used():
        return int(
            subprocess.check_output(
                ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
            )
        )

    def sample(self):
        while not self.stop.wait(0.25):
            self.peak = max(self.peak, self.cuda_used() - self.base)

    def start(self):
        if self.device == "mlx":
            import mlx.core as mx

            mx.clear_cache()
            mx.reset_peak_memory()

    def gb(self):
        if self.device == "mlx":
            import mlx.core as mx

            return mx.get_peak_memory() / 1e9
        return self.peak * 2**20 / 1e9


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="+", type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--device", choices=["mlx", "cuda"], required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline", type=Path, help="directory with dec1 or previous pipeline JSON")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    loaders = RealLoaders()
    peak = PeakMemory(args.device)
    model = loaders.load_model(args.models / "chickenrice/v2", args.device, "float16", 0)
    vad = loaders.load_vad(
        args.models / "vad-asr/1", args.models / "whisper-base-fe/1", args.device == "cuda", 0
    )
    model.decode_windows([np.zeros(80000, dtype=np.float32)], DecodeOptions("ja", "translate"))
    opts = PipelineOptions("ja", "translate", decode_batch_size=args.batch)
    limit = BatchLimit()
    elapsed = 0.0
    for path in args.audio:
        audio = loaders.decode(path)
        peak.start()
        report = measure(model, vad, opts, limit, audio)
        row = report["row"]
        row.update(file=path.name, peak_gb=peak.gb(), vad_device=vad.device)
        elapsed += row["seconds"]
        name = path.name + ".json"
        if args.baseline and (args.baseline / name).exists():
            base = json.loads((args.baseline / name).read_text(encoding="utf-8"))
            before = (
                [p["dec"]["text"] for p in base["pieces"]]
                if "pieces" in base
                else [s["text"] for s in base["segments"]]
            )
            after = [s["text"] for s in report["segments"]]
            report["diff"] = list(difflib.unified_diff(before, after, lineterm=""))
        (args.output / name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(row), flush=True)
    peak.stop.set()
    print(f"total {elapsed:.2f}s")


def measure(model, vad, opts, limit, audio):
    windows = []

    def record(window, decoded, accepted):
        windows.append(
            dict(
                start_ms=window.original_ms(0),
                limit_ms=window.original_ms(window.length),
                window_s=window.length,
                speech_s=window.speech_samples / 16000,
                raw=asdict(decoded),
                accepted=[asdict(s) for s in accepted],
            )
        )

    start = time.perf_counter()
    times = {}

    def progress(stage, _fraction, _message):
        if stage == "vad":
            times["vad_s"] = time.perf_counter() - start

    result = run_pipeline(
        model=model,
        vad=vad,
        audio=audio,
        options=opts,
        batch_limit=limit,
        on_window=record,
        on_progress=progress,
    )
    windows.sort(key=lambda win: win["start_ms"])
    row = dict(
        seconds=time.perf_counter() - start,
        **times,
        **asdict(result.pipeline),
        segments=len(result.segments),
        starts_in_padding=sum(s["start_ms"] >= win["limit_ms"] for win in windows for s in win["accepted"]),
        ends_past_speech=sum(s["end_ms"] > win["limit_ms"] for win in windows for s in win["accepted"]),
    )
    return dict(row=row, windows=windows, segments=[asdict(s) for s in result.segments])


if __name__ == "__main__":
    main()
