"""Measure acoustic support on the original timeline, including partial frames."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from ..settings import VerifySettings
from .types import PipelineStats, Segment
from .vad import FRAME_MS, FRAME_SAMPLES, VadOptions

logger = logging.getLogger(__name__)


# A translation cannot reliably be split by character count after decoding.
# Split the source instead, before Whisper sees unrelated phrases in one cue.
PAUSE_MS = 2000


@dataclass
class SpeechEvidence:
    probs: np.ndarray
    vad: VadOptions
    options: VerifySettings
    stats: PipelineStats

    def groups(self, start: int, end: int) -> Iterator[tuple[int, int, int]]:
        """Yield original sample ranges, with padding, and the active sample count."""
        base = start // FRAME_SAMPLES
        frames = np.flatnonzero(self.probs[base : -(-end // FRAME_SAMPLES)] >= self.vad.threshold) + base
        if not len(frames):
            return
        splits = np.flatnonzero((np.diff(frames) - 1) * FRAME_MS >= PAUSE_MS) + 1
        pad = min(self.vad.speech_pad_ms, PAUSE_MS // 2) * FRAME_SAMPLES // FRAME_MS
        for group in np.split(frames, splits):
            if self.options.enabled and len(group) * FRAME_MS < self.options.min_speech_ms:
                continue
            left = max(start, int(group[0]) * FRAME_SAMPLES - pad)
            right = min(end, (int(group[-1]) + 1) * FRAME_SAMPLES + pad)
            yield left, right, len(group) * FRAME_SAMPLES

    def support_ms(self, start: int, end: int) -> int:
        return self._support(start, end)[0]

    def can_join(self, previous: Segment, current: Segment) -> bool:
        """A merge must never undo a split across a sustained pause."""
        if current.end_ms - previous.start_ms < PAUSE_MS:
            return True
        i, j = previous.start_ms // FRAME_MS, -(-current.end_ms // FRAME_MS)
        frames = np.flatnonzero(self.probs[i:j] >= self.vad.threshold)
        return not np.any((np.diff(frames) - 1) * FRAME_MS >= PAUSE_MS)

    def _support(self, start: int, end: int) -> tuple[int, int, int]:
        base = start // FRAME_MS
        frames = np.flatnonzero(self.probs[base : -(-end // FRAME_MS)] >= self.vad.threshold)
        if not len(frames):
            return 0, start, end
        first = (base + int(frames[0])) * FRAME_MS
        last = (base + int(frames[-1]) + 1) * FRAME_MS
        duration = len(frames) * FRAME_MS - max(0, start - first) - max(0, last - end)
        return duration, first, last

    def weak(self, support: int, duration: int) -> bool:
        return not support or support < max(
            self.options.min_speech_ms, duration * self.options.min_speech_ratio
        )

    def reject_window(self, start: int, end: int, no_speech_prob: float) -> bool:
        if not self.options.enabled or no_speech_prob <= 0.6:
            return False
        return self.weak(self._support(start, end)[0], end - start)

    def verify(self, segment: Segment) -> Segment | None:
        if not self.options.enabled:
            return segment
        start, end = segment.start_ms, segment.end_ms
        support, first, last = self._support(start, end)
        if self.weak(support, end - start):
            self.stats.dropped_no_speech += 1
            logger.debug("insufficient speech at %d-%d ms (%d ms)", start, end, support)
            return None
        if last - first <= 1000:
            i, j = first // FRAME_MS, last // FRAME_MS
            radius = 3000 // FRAME_MS
            if (
                self.probs[i:j].max() < self.vad.threshold + 0.1
                and not (self.probs[max(0, i - radius) : i] >= self.vad.threshold).any()
                and not (self.probs[j : j + radius] >= self.vad.threshold).any()
            ):
                self.stats.isolated_low_confidence += 1
                logger.debug("isolated weak speech at %d-%d ms", first, last)
        if len(segment.text) * 1000 > support * self.options.max_chars_per_speech_s:
            self.stats.dropped_rate += 1
            logger.debug("excessive speech rate at %d-%d ms (%d ms)", start, end, support)
            return None
        clipped = Segment(
            max(start, first - self.vad.speech_pad_ms), min(end, last + self.vad.speech_pad_ms), segment.text
        )
        if clipped != segment:
            self.stats.trimmed += 1
        return clipped
