"""The transcription pipeline: one VAD pass -> speech windows -> batched Whisper -> verify -> merge.

Ported from Faster-Whisper-TransWithAI-ChickenRice v1.10 (MIT), see NOTICE. It is
written against two small protocols so it can be tested without a GPU or model.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from ..settings import VerifySettings
from .batch import BatchLimit, WindowDecoder, decode_batch
from .cancel import CancelCheck, never_cancelled
from .chunking import create_contiguous_chunks, speech_spans_from_vad
from .merge import MergeOptions, enforce_timeline, merge_segments
from .segments import WindowDecode
from .speech_map import SpeechTimeMap, concat_speech
from .types import MAX_CHUNK_DURATION_S, WHISPER_SAMPLING_RATE, PipelineStats, Segment
from .vad import VadOptions, speech_ranges
from .verify import SpeechEvidence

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

    def frame_probs(
        self,
        audio: np.ndarray,
        *,
        check: CancelCheck = ...,
        on_window: Callable[[int, int], None] | None = ...,
    ) -> np.ndarray: ...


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
    verify: VerifySettings = field(default_factory=VerifySettings)
    merge: MergeOptions = field(default_factory=MergeOptions)
    generation: Mapping[str, Any] = field(default_factory=lambda: dict(DEFAULT_GENERATION))
    chunk_target_s: float = MAX_CHUNK_DURATION_S
    split_window_factor: float = 0.4
    decode_batch_size: int = 4


@dataclass(frozen=True)
class PipelineResult:
    segments: list[Segment]
    duration_s: float
    speech_s: float
    chunk_count: int
    pipeline: PipelineStats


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
    batch_limit: BatchLimit | None = None,
    on_window: Callable[[Window, WindowDecode, list[Segment]], None] | None = None,
) -> PipelineResult:
    """Transcribe ``audio`` (float32 mono, 16 kHz) into cleaned-up segments.

    ``check`` is called between VAD windows and between decoded segments and
    raises ``JobCancelled`` when the job was cancelled.
    """
    if options.chunk_target_s <= 0:
        raise ValueError("chunk_target_s must be greater than 0")

    if not 1 <= options.decode_batch_size <= 32:
        raise ValueError("decode_batch_size must be between 1 and 32")
    limit = batch_limit or BatchLimit()
    stats = PipelineStats(batch_size=min(options.decode_batch_size, limit.size))
    sr = WHISPER_SAMPLING_RATE
    duration = len(audio) / sr

    def vad_window(done: int, total: int) -> None:
        on_progress("vad", _VAD_SHARE * done / total, f"detecting speech {done}/{total}")

    probs = vad.frame_probs(audio, check=check, on_window=vad_window)
    evidence = SpeechEvidence(probs, options.vad, options.verify, stats)
    outer = speech_ranges(probs, options.vad, 0, len(audio))
    speech_s = sum(c["end"] - c["start"] for c in outer) / sr
    if not outer:
        logger.info("no speech detected in %.1fs of audio", duration)
        return PipelineResult([], duration, 0.0, 0, stats)

    chunks = create_contiguous_chunks(
        speech_spans_from_vad(outer, sr),
        min(options.chunk_target_s, MAX_CHUNK_DURATION_S),
        duration,
        options.split_window_factor,
    )
    logger.info("planned %d chunk(s) for %.1fs of audio (%.1fs speech)", len(chunks), duration, speech_s)

    segments: list[Segment] = []
    pending: list[Window] = []

    def flush(done: int) -> None:
        while pending:
            batch = pending[: stats.batch_size]
            del pending[: len(batch)]
            results = decode_batch(
                model,
                [win.audio for win in batch],
                options.language,
                options.task,
                options.generation,
                limit,
                stats,
                check,
            )
            for win, decoded in zip(batch, results, strict=True):
                if evidence.reject_window(
                    win.original_ms(0), win.original_ms(win.length, is_end=True), decoded.no_speech_prob
                ):
                    stats.dropped_no_speech += len(decoded.segments)
                    continue
                produced, tail = restore(win, decoded, check, stats)
                before = len(segments)
                for segment in produced:
                    verified = evidence.verify(segment)
                    if verified is not None:
                        segments.append(verified)
                if on_window:
                    on_window(win, decoded, segments[before:])
                if tail is not None:
                    stats.refills += 1
                    pending.append(tail)
        fraction = _VAD_SHARE + (1 - _VAD_SHARE) * done / len(chunks)
        on_progress("transcribing", fraction, f"transcribed chunk {done}/{len(chunks)}")

    for chunk in chunks:
        check()
        start = max(0, min(len(audio), round(chunk.start * sr)))
        end = max(start, min(len(audio), round(chunk.end * sr)))
        if end <= start:
            continue

        inner = speech_ranges(probs, options.vad, start, end)
        if inner:
            stats.windows += 1
            pending.append(Window(concat_speech(audio[start:end], inner), SpeechTimeMap(inner, sr), start))
        if len(pending) >= stats.batch_size or chunk.index + 1 == len(chunks):
            flush(chunk.index + 1)

    merged = merge_segments(segments, options.merge)
    final = enforce_timeline(merged, options.merge.max_duration_ms if options.merge.enabled else None)
    return PipelineResult(final, duration, speech_s, len(chunks), stats)


def restore(
    window: Window, decoded: WindowDecode, check: CancelCheck, stats: PipelineStats
) -> tuple[list[Segment], Window | None]:
    produced = []
    last = 0.0
    for raw in decoded.segments:
        check()
        if raw.start >= window.length - 0.05:
            stats.dropped_padding += 1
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
