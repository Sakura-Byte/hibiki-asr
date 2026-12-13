"""The worker's per-job logic, with fake loaders: device choice, the one CPU retry, error mapping, cancel."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from helpers import RTX4090, hw, rt
from hibiki_asr.diagnostics.schema import GpuInfo, Severity
from hibiki_asr.pipeline.segments import RawSegment, WindowDecode
from hibiki_asr.pipeline.vad import VadInitError
from hibiki_asr.worker.protocol import Progress, RunCancelled, RunFailed, RunRequest, RunResult
from hibiki_asr.worker.session import WorkerSession

SR = 16_000


class FakeVad:
    def __init__(self, device: str = "cpu", speech: bool = True) -> None:
        self.device = device
        self.speech = speech

    def frame_probs(self, audio, *, check=lambda: None, on_window=None):
        check()
        if on_window:
            on_window(1, 1)
        return np.full(-(-len(audio) // 320), float(self.speech))


class FakeModel:
    def __init__(self, device: str, compute: str) -> None:
        self.device, self.compute = device, compute

    def decode_windows(self, windows, options):
        return [
            WindowDecode([RawSegment(0, len(a) / SR, " こんにちは ")], 0, 0, 1, 0, False) for a in windows
        ]


class FakeLoaders:
    def __init__(
        self,
        probe,
        runtime,
        *,
        gpu_error: str | None = None,
        cpu_error: str | None = None,
        vad_error: str | None = None,
        decode_error: str | None = None,
        speech: bool = True,
    ) -> None:
        self._probe, self._runtime = probe, runtime
        self.gpu_error, self.cpu_error, self.vad_error, self.decode_error, self.speech = (
            gpu_error,
            cpu_error,
            vad_error,
            decode_error,
            speech,
        )
        self.model_loads: list[tuple[str, str, str]] = []
        self.vad_loads = 0

    def hardware(self):
        return self._probe

    def runtime(self):
        return self._runtime

    def load_model(self, model_dir, device, compute_type, cpu_threads):
        self.model_loads.append((Path(model_dir).as_posix(), device, compute_type))
        error = self.gpu_error if device != "cpu" else self.cpu_error
        if error:
            raise RuntimeError(error)
        return FakeModel(device, compute_type)

    def load_vad(self, vad_dir, feature_dir, prefer_gpu, threads):
        self.vad_loads += 1
        if self.vad_error:
            raise VadInitError(self.vad_error)
        return FakeVad("cuda" if prefer_gpu else "cpu", self.speech)

    def decode(self, path):
        if self.decode_error:
            raise ValueError(self.decode_error)
        return np.zeros(3 * SR, dtype=np.float32)


def make_loaders(*args, **kwargs) -> FakeLoaders:
    return FakeLoaders(*args, **kwargs)


def request(**overrides) -> RunRequest:
    base = dict(
        job_id="j1",
        audio_path="/tmp/a.wav",
        model_ref="tiny@v1",
        model_dir="/models/tiny/v1",
        components={"vad-asr": "/models/vad-asr/1", "whisper-base-fe": "/models/whisper-base-fe/1"},
        language="ja",
        task="translate",
        device="auto",
        compute_type="auto",
        allow_cpu_fallback=True,
        vad={
            "threshold": 0.5,
            "min_speech_duration_ms": 300,
            "min_silence_duration_ms": 100,
            "speech_pad_ms": 200,
        },
        merge={"enabled": True, "max_gap_ms": 2000, "max_duration_ms": 20000},
        generation={},
        chunk_target_s=30.0,
        vad_threads=0,
        cpu_threads=0,
        variant="cuda12",
    )
    base.update(overrides)
    return RunRequest(**base)


def run(session: WorkerSession, req: RunRequest | None = None, *, cancelled=lambda: False):
    progress: list[Progress] = []
    return session.run(req or request(), cancelled, progress.append), progress


GPU_OK = dict(gpu_count=1, onnxruntime_providers=["CUDAExecutionProvider", "CPUExecutionProvider"])


def test_cpu_machine_transcribes_and_says_it_is_cpu_only() -> None:
    session = WorkerSession(make_loaders(hw(), rt(0)))
    result, progress = run(session, request(variant="cpu"))

    assert isinstance(result, RunResult)
    assert (result.device, result.compute_type, result.degraded) == ("cpu", "int8", False)
    assert result.segments == [(0, 3000, "こんにちは")]
    assert (result.duration_s, result.speech_s) == (3.0, 3.0)
    assert [f.code for f in result.findings] == ["CPU_ONLY"]
    assert [p.stage for p in progress][:2] == ["loading", "decoding"]
    fractions = [p.fraction for p in progress]
    assert fractions == sorted(fractions) and fractions[-1] <= 1.0


def test_a_working_gpu_is_used_and_the_model_stays_loaded_between_jobs() -> None:
    loaders = make_loaders(hw(RTX4090), rt(**GPU_OK))
    session = WorkerSession(loaders)

    first, _ = run(session)
    second, _ = run(session)

    assert isinstance(first, RunResult) and (first.device, first.compute_type, first.vad_device) == (
        "cuda",
        "bfloat16",
        "cuda",
    )
    assert not first.degraded and first.findings == []
    assert isinstance(second, RunResult)
    assert len(loaders.model_loads) == 1 and loaders.vad_loads == 1  # nothing was reloaded


def test_a_gpu_load_failure_falls_back_to_the_cpu_exactly_once_and_explains_why() -> None:
    loaders = make_loaders(hw(RTX4090), rt(**GPU_OK), gpu_error="CUDA failed with error out of memory")
    session = WorkerSession(loaders)

    first, _ = run(session)
    assert isinstance(first, RunResult)
    assert (first.device, first.degraded) == ("cpu", True)
    codes = [f.code for f in first.findings]
    assert codes[0] == "GPU_LOAD_FAILED_FALLBACK_CPU" and "DEGRADED_TO_CPU" in codes
    fallback = first.findings[0]
    assert fallback.severity is Severity.warning and "out of memory" in fallback.message
    assert "ran out of memory" in fallback.hint and "int8_float16" in fallback.hint
    assert [d for _, d, _ in loaders.model_loads] == ["cuda", "cpu"]

    second, _ = run(session)  # the GPU is not attempted again in this worker
    assert isinstance(second, RunResult) and second.degraded
    assert second.findings[0].code == "GPU_LOAD_FAILED_FALLBACK_CPU"
    assert [d for _, d, _ in loaders.model_loads] == ["cuda", "cpu"]


def test_a_non_memory_gpu_failure_points_at_doctor() -> None:
    session = WorkerSession(make_loaders(hw(RTX4090), rt(**GPU_OK), gpu_error="libcudnn_ops.so.9 not found"))
    result, _ = run(session)
    assert isinstance(result, RunResult)
    assert (
        "hibiki-asr doctor" in result.findings[0].hint
        and "ALLOW_CPU_FALLBACK=false" in result.findings[0].hint
    )


def test_with_cpu_fallback_disabled_a_gpu_failure_fails_the_job_with_a_hint() -> None:
    loaders = make_loaders(hw(RTX4090), rt(**GPU_OK), gpu_error="CUDA driver version is insufficient")
    result, _ = run(WorkerSession(loaders), request(allow_cpu_fallback=False))

    assert isinstance(result, RunFailed) and result.code == "GPU_LOAD_FAILED"
    assert "insufficient" in result.message and "HIBIKI_ASR_ALLOW_CPU_FALLBACK=true" in result.hint
    assert [d for _, d, _ in loaders.model_loads] == ["cuda"]  # no silent CPU attempt


def test_disabling_fallback_after_a_previous_failure_does_not_reuse_the_cpu() -> None:
    loaders = make_loaders(hw(RTX4090), rt(**GPU_OK), gpu_error="out of memory")
    session = WorkerSession(loaders)
    assert isinstance(run(session)[0], RunResult)
    failed, _ = run(session, request(allow_cpu_fallback=False))
    assert isinstance(failed, RunFailed) and failed.code == "GPU_LOAD_FAILED"


def test_a_missing_gpu_is_not_silently_replaced_when_fallback_is_disabled() -> None:
    loaders = make_loaders(hw(), rt(0))
    failed, _ = run(WorkerSession(loaders), request(device="cuda", allow_cpu_fallback=False))
    assert isinstance(failed, RunFailed) and failed.code == "GPU_UNAVAILABLE"
    assert loaders.model_loads == []


def test_changing_thread_counts_reloads_the_model_and_vad() -> None:
    loaders = make_loaders(hw(), rt(0))
    session = WorkerSession(loaders)
    run(session, request(variant="cpu"))
    run(session, request(variant="cpu", cpu_threads=2, vad_threads=2))
    assert len(loaders.model_loads) == 2 and loaders.vad_loads == 2


def test_asking_for_the_cpu_never_touches_the_gpu() -> None:
    loaders = make_loaders(hw(RTX4090), rt(**GPU_OK))
    result, _ = run(WorkerSession(loaders), request(device="cpu"))
    assert isinstance(result, RunResult) and (result.device, result.degraded) == ("cpu", False)
    assert [d for _, d, _ in loaders.model_loads] == ["cpu"]


def test_asking_for_cuda_on_a_machine_without_one_is_reported_as_degraded() -> None:
    result, _ = run(WorkerSession(make_loaders(hw(), rt(0))), request(device="cuda"))
    assert isinstance(result, RunResult) and result.degraded
    assert "DEGRADED_TO_CPU" in [f.code for f in result.findings]


def test_a_cpu_load_failure_is_a_model_error() -> None:
    result, _ = run(WorkerSession(make_loaders(hw(), rt(0), cpu_error="config.json not found")))
    assert isinstance(result, RunFailed) and result.code == "MODEL_LOAD_FAILED"
    assert "config.json" in result.message and "verify" in result.hint.lower()


def test_a_vad_failure_is_an_error_not_silence() -> None:
    result, _ = run(WorkerSession(make_loaders(hw(), rt(0), vad_error="cannot load VAD model model.onnx")))
    assert isinstance(result, RunFailed) and result.code == "VAD_INIT_FAILED"
    assert "model.onnx" in result.message


def test_an_undecodable_file_is_reported_with_advice() -> None:
    result, _ = run(WorkerSession(make_loaders(hw(), rt(0), decode_error="Invalid data found")))
    assert isinstance(result, RunFailed) and result.code == "AUDIO_DECODE_FAILED"
    assert "Invalid data" in result.message and "ffmpeg" in result.hint


def test_silence_yields_no_segments_and_says_so() -> None:
    result, _ = run(WorkerSession(make_loaders(hw(), rt(0), speech=False)))
    assert isinstance(result, RunResult) and result.segments == []
    assert "NO_SPEECH_DETECTED" in [f.code for f in result.findings]


@pytest.mark.parametrize("when", ["before", "during"])
def test_cancel_is_honoured(when: str) -> None:
    state = {"calls": 0}

    def cancelled() -> bool:
        state["calls"] += 1
        return when == "before" or state["calls"] > 3

    result, _ = run(WorkerSession(make_loaders(hw(), rt(0))), cancelled=cancelled)
    assert isinstance(result, RunCancelled)


def test_an_unexpected_error_still_produces_an_answer() -> None:
    class Exploding(FakeModel):
        def decode_windows(self, windows, options):
            raise RuntimeError("kaboom")

    loaders = make_loaders(hw(), rt(0))
    loaders.load_model = lambda *a, **k: Exploding("cpu", "int8")  # type: ignore[method-assign]
    result, _ = run(WorkerSession(loaders))
    assert isinstance(result, RunFailed) and result.code == "INTERNAL_ERROR" and "kaboom" in result.message


def test_only_one_model_stays_resident() -> None:
    loaders = make_loaders(hw(), rt(0))
    session = WorkerSession(loaders)
    run(session, request(model_dir="/models/a"))
    run(session, request(model_dir="/models/b"))
    run(session, request(model_dir="/models/a"))
    assert [m for m, _, _ in loaders.model_loads] == ["/models/a", "/models/b", "/models/a"]


def test_generation_overrides_reach_the_model() -> None:
    seen: dict = {}

    class Recording(FakeModel):
        def decode_windows(self, windows, options):
            seen.update(vars(options))
            return super().decode_windows(windows, options)

    loaders = make_loaders(hw(), rt(0))
    loaders.load_model = lambda *a, **k: Recording("cpu", "int8")  # type: ignore[method-assign]
    run(
        WorkerSession(loaders),
        request(generation={"beam_size": 5, "temperature": [0.0, 0.2]}, language="ja", task="translate"),
    )
    assert seen["beam_size"] == 5 and seen["temperature"] == 0.0
    assert seen["repetition_penalty"] == 1.1 and seen["language"] == "ja" and seen["task"] == "translate"
    assert Path(request().audio_path).name == "a.wav"


def test_an_apple_gpu_load_failure_falls_back_to_the_cpu_and_says_so() -> None:
    probe = hw(GpuInfo(vendor="apple", name="Apple M4 GPU", integrated=True), os="darwin")
    runtime = rt(mlx_version="0.29.3", mlx_gpu=True)
    runtime.compute_types["mlx"] = ["float16", "float32"]
    loaders = make_loaders(probe, runtime, gpu_error="[metal::malloc] Unable to allocate 3 GB: out of memory")
    session = WorkerSession(loaders)

    first, _ = run(session, request(variant="mlx"))
    assert isinstance(first, RunResult) and (first.device, first.compute_type, first.degraded) == (
        "cpu",
        "int8",
        True,
    )
    fallback = first.findings[0]
    assert fallback.code == "GPU_LOAD_FAILED_FALLBACK_CPU" and "Apple GPU" in fallback.message
    assert "Close other programs" in fallback.hint and "int8_float16" not in fallback.hint
    assert [(d, c) for _, d, c in loaders.model_loads] == [("mlx", "float16"), ("cpu", "int8")]

    run(session, request(variant="mlx"))
    assert [d for _, d, _ in loaders.model_loads] == [
        "mlx",
        "cpu",
    ]  # the GPU is not tried again for this model


def test_a_working_apple_gpu_runs_the_model_on_mlx_and_the_vad_on_the_cpu() -> None:
    probe = hw(GpuInfo(vendor="apple", name="Apple M4 GPU", integrated=True), os="darwin")
    runtime = rt(mlx_version="0.29.3", mlx_gpu=True)
    runtime.compute_types["mlx"] = ["float16", "float32"]
    result, _ = run(WorkerSession(make_loaders(probe, runtime)), request(variant="mlx"))
    assert isinstance(result, RunResult)
    assert (result.device, result.compute_type, result.vad_device, result.degraded) == (
        "mlx",
        "float16",
        "cpu",
        False,
    )
    assert result.findings == []


def test_oom_halves_batch_size_for_the_lifetime_of_worker():
    calls = []

    class Limited(FakeModel):
        def decode_windows(self, windows, options):
            calls.append(len(windows))
            if len(windows) > 1:
                raise RuntimeError("CUDA out of memory")
            return super().decode_windows(windows, options)

    loaders = make_loaders(hw(), rt(0))
    loaders.load_model = lambda *a: Limited("cpu", "int8")
    loaders.decode = lambda _: np.zeros(120 * SR)
    session = WorkerSession(loaders)
    for _ in range(2):
        result, _ = run(session)
        assert isinstance(result, RunResult)
    assert calls == [4, 2] + [1] * 8
    assert result.pipeline.batch_size == 1 and result.pipeline.windows == 4
