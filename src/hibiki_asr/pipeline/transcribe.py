"""The transcription pipeline: outer VAD -> smart chunks -> per-chunk VAD + Whisper -> merge.

Ported from Faster-Whisper-TransWithAI-ChickenRice v1.10 (MIT), see NOTICE. It is
written against two small protocols so it can be tested without a GPU or model.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from .cancel import CancelCheck, never_cancelled
from .chunking import create_contiguous_chunks, speech_spans_from_vad
from .merge import MergeOptions, enforce_timeline, merge_segments
from .segments import WindowDecode
from .speech_map import SpeechTimeMap, concat_speech
from .types import MAX_CHUNK_DURATION_S, WHISPER_SAMPLING_RATE, Segment
from .vad import VadOptions

logger = logging.getLogger(__name__)

ProgressFn = Callable[[str, float, str], None]

DEFAULT_GENERATION: dict[str, Any] = {
    "beam_size": 1,
    "repetition_penalty": 1.1,
    "temperature": (0.0, 0.2),
}

# Share of the progress bar taken by the whole-file VAD pass.
_VAD_SHARE = 0.15


class SpeechDetector(Protocol):
    device: str

    def speech_chunks(
        self,
        audio: np.ndarray,
        options: VadOptions,
        *,
        check: CancelCheck = ...,
        on_window: Callable[[int, int], None] | None = ...,
    ) -> list[dict[str, int]]: ...


@dataclass(frozen=True)
class DecodeOptions:
    language: str
    task: str
    temperature: float = 0.0
    max_initial_timestamp: float = 1.0
    repetition_penalty: float = 1.1
    beam_size: int = 1
    initial_prompt: str | None = None
    max_new_tokens: int = 224


class WindowDecoder(Protocol):
    device: str

    def decode_windows(self, windows: Sequence[np.ndarray], options: DecodeOptions) -> list[WindowDecode]: ...


@dataclass(frozen=True)
class Window:
    audio: np.ndarray
    mapping: SpeechTimeMap
    origin: int
    offset: int = 0
    refills: int = 0

    @property
    def length(self) -> float:
        return len(self.audio) / WHISPER_SAMPLING_RATE

    def original_ms(self, seconds: float, *, is_end: bool = False) -> int:
        sr = WHISPER_SAMPLING_RATE
        local = (self.offset + round(seconds * sr)) / sr
        return _ms(self.origin / sr + self.mapping.original_time(local, is_end=is_end))

    def remainder(self, end: float) -> Window | None:
        cut = round(end * WHISPER_SAMPLING_RATE)
        if self.refills >= 2 or cut <= 0 or len(self.audio) - cut <= WHISPER_SAMPLING_RATE:
            return None
        return Window(self.audio[cut:], self.mapping, self.origin, self.offset + cut, self.refills + 1)


@dataclass(frozen=True)
class PipelineOptions:
    language: str
    task: str  # "transcribe" | "translate"
    vad: VadOptions = field(default_factory=VadOptions)
    merge: MergeOptions = field(default_factory=MergeOptions)
    generation: Mapping[str, Any] = field(default_factory=lambda: dict(DEFAULT_GENERATION))
    chunk_target_s: float = MAX_CHUNK_DURATION_S
    split_window_factor: float = 0.4


@dataclass(frozen=True)
class PipelineResult:
    segments: list[Segment]
    duration_s: float
    speech_s: float
    chunk_count: int


def _ms(seconds: float) -> int:
    return round(seconds * 1000)


def _noop_progress(stage: str, fraction: float, message: str) -> None:
    return None


def run_pipeline(
    *,
    model: WindowDecoder,
    vad: SpeechDetector,
    audio: np.ndarray,
    options: PipelineOptions,
    check: CancelCheck = never_cancelled,
    on_progress: ProgressFn = _noop_progress,
) -> PipelineResult:
    """Transcribe ``audio`` (float32 mono, 16 kHz) into cleaned-up segments.

    ``check`` is called between VAD windows and between decoded segments and
    raises ``JobCancelled`` when the job was cancelled.
    """
    if options.chunk_target_s <= 0:
        raise ValueError("chunk_target_s must be greater than 0")

    sr = WHISPER_SAMPLING_RATE
    duration = len(audio) / sr

    def vad_window(done: int, total: int) -> None:
        on_progress("vad", _VAD_SHARE * done / total, f"detecting speech {done}/{total}")

    outer = vad.speech_chunks(audio, options.vad, check=check, on_window=vad_window)
    speech_s = sum(c["end"] - c["start"] for c in outer) / sr
    if not outer:
        logger.info("no speech detected in %.1fs of audio", duration)
        return PipelineResult([], duration, 0.0, 0)

    chunks = create_contiguous_chunks(
        speech_spans_from_vad(outer, sr),
        min(options.chunk_target_s, MAX_CHUNK_DURATION_S),
        duration,
        options.split_window_factor,
    )
    logger.info("planned %d chunk(s) for %.1fs of audio (%.1fs speech)", len(chunks), duration, speech_s)

    segments: list[Segment] = []
    for chunk in chunks:
        check()
        start = max(0, min(len(audio), round(chunk.start * sr)))
        end = max(start, min(len(audio), round(chunk.end * sr)))
        if end <= start:
            continue

        inner = vad.speech_chunks(audio[start:end], options.vad, check=check)
        if inner:
            window: Window | None = Window(
                concat_speech(audio[start:end], inner), SpeechTimeMap(inner, sr), start
            )
            while window:
                check()
                params = decode_options(options, window, 0.0)
                (decoded,) = model.decode_windows([window.audio], params)
                produced, window = restore(window, decoded, check)
                segments.extend(produced)
        fraction = _VAD_SHARE + (1 - _VAD_SHARE) * (chunk.end / duration if duration else 1.0)
        on_progress("transcribing", min(fraction, 1.0), f"transcribed chunk {chunk.index + 1}/{len(chunks)}")

    merged = merge_segments(segments, options.merge)
    final = enforce_timeline(merged, options.merge.max_duration_ms if options.merge.enabled else None)
    return PipelineResult(final, duration, speech_s, len(chunks))


def decode_options(options: PipelineOptions, window: Window, temperature: float) -> DecodeOptions:
    generation = dict(options.generation)
    generation.pop("temperature", None)
    return DecodeOptions(options.language, options.task, temperature, min(1.0, window.length), **generation)


def restore(window: Window, decoded: WindowDecode, check: CancelCheck) -> tuple[list[Segment], Window | None]:
    produced = []
    last = 0.0
    for raw in decoded.segments:
        check()
        if raw.start >= window.length - 0.05:
            continue
        end = min(raw.end, window.length)
        if not 0 <= raw.start < end:
            continue
        last = max(last, end)
        start_ms = window.original_ms(raw.start)
        end_ms = window.original_ms(end, is_end=True)
        text = raw.text.strip()
        if text and end_ms > start_ms:
            produced.append(Segment(start_ms, end_ms, text))
    return produced, window.remainder(last) if decoded.exhausted else None
