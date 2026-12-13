"""Batched, independent Whisper windows. Only retry failed windows."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from .cancel import CancelCheck
from .segments import WindowDecode
from .types import WHISPER_SAMPLING_RATE, PipelineStats

logger = logging.getLogger(__name__)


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


_OOM_MARKERS = (
    "out of memory",
    "cudaerrormemoryallocation",
    "hiperroroutofmemory",
    "kiogpucommandbuffercallbackerroroutofmemory",
    "[metal] command buffer execution failed: insufficient memory",
)


def _looks_like_oom(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _OOM_MARKERS)


@dataclass
class BatchLimit:
    """A memory ceiling shared by every job of one worker."""

    size: int = 32


def decode_batch(
    model: WindowDecoder,
    windows: list[np.ndarray],
    language: str,
    task: str,
    generation: Mapping[str, Any],
    limit: BatchLimit,
    stats: PipelineStats,
    check: CancelCheck,
) -> list[WindowDecode]:
    arguments = dict(generation)
    temperatures = arguments.pop("temperature", (0.0, 0.2))
    if isinstance(temperatures, (float, int)):
        temperatures = (temperatures,)
    results: dict[int, WindowDecode] = {}
    pending = list(range(len(windows)))
    for attempt, temperature in enumerate(temperatures):
        if not pending:
            break
        if attempt:
            stats.fallbacks += len(pending)
        # Both backends take one timestamp limit for an entire batch. Separate short clips.
        groups: dict[float, list[int]] = {}
        for index in pending:
            initial = min(1.0, len(windows[index]) / WHISPER_SAMPLING_RATE)
            groups.setdefault(initial, []).append(index)
        pending = []
        for initial, indices in groups.items():
            params = DecodeOptions(language, task, temperature, initial, **arguments)
            while indices:
                check()
                batch = indices[: stats.batch_size]
                try:
                    decoded = model.decode_windows([windows[i] for i in batch], params)
                except (RuntimeError, MemoryError) as exc:
                    if len(batch) == 1 or not (isinstance(exc, MemoryError) or _looks_like_oom(str(exc))):
                        raise
                    stats.batch_size = limit.size = len(batch) // 2
                    logger.warning("out of memory; reducing decode batch size to %d", limit.size)
                    continue
                stats.batches += 1
                del indices[: len(batch)]
                for i, result in zip(batch, decoded, strict=True):
                    results[i] = result
                    if result.avg_logprob < -1.0 and result.no_speech_prob <= 0.6:
                        pending.append(i)
    return [results[i] for i in range(len(windows))]
