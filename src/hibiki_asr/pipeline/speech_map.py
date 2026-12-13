"""Concatenate speech-only audio and map timestamps back to the original timeline.

Whisper hallucinates on long silences, so each chunk is reduced to just its
speech before decoding. Decoding then reports times on the shortened audio;
``SpeechTimeMap`` translates them back. This mirrors what faster-whisper does
internally for ``vad_filter=True`` (SYSTRAN/faster-whisper, MIT, see NOTICE), but
it lives here so the pipeline does not depend on faster-whisper's private helpers.
"""

from __future__ import annotations

import bisect
from collections.abc import Mapping, Sequence

import numpy as np


def concat_speech(audio: np.ndarray, chunks: Sequence[Mapping[str, int]]) -> np.ndarray:
    """Join the ``[start, end)`` sample ranges of ``chunks`` into one array."""
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate([audio[c["start"] : c["end"]] for c in chunks])


class SpeechTimeMap:
    """Translate times on the concatenated speech audio to times on the original audio."""

    def __init__(self, chunks: Sequence[Mapping[str, int]], sampling_rate: int) -> None:
        self.sampling_rate = sampling_rate
        self._chunk_end_sample: list[int] = []
        self._silence_before_s: list[float] = []

        previous_end = 0
        silent_samples = 0
        for chunk in chunks:
            silent_samples += chunk["start"] - previous_end
            previous_end = chunk["end"]
            self._chunk_end_sample.append(chunk["end"] - silent_samples)
            self._silence_before_s.append(silent_samples / sampling_rate)

    def original_time(self, time: float, *, is_end: bool = False) -> float:
        if not self._chunk_end_sample or not 0 <= time <= self._chunk_end_sample[-1] / self.sampling_rate:
            raise ValueError("timestamp outside concatenated speech")
        sample = round(time * self.sampling_rate)
        search = bisect.bisect_left if is_end else bisect.bisect_right
        index = min(search(self._chunk_end_sample, sample), len(self._chunk_end_sample) - 1)
        return self._silence_before_s[index] + sample / self.sampling_rate
