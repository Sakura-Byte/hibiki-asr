"""Whisper timestamp tokens and the result of a single decoder pass."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class RawSegment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class WindowDecode:
    segments: list[RawSegment]
    avg_logprob: float
    no_speech_prob: float
    compression_ratio: float
    temperature: float
    exhausted: bool


def decode_segments(
    tokens: Sequence[int],
    timestamp_begin: int,
    decode: Callable[[list[int]], str],
    *,
    token_limit: int,
    avg_logprob: float,
    no_speech_prob: float,
    compression_ratio: float,
    temperature: float,
) -> WindowDecode:
    """Only a pair of timestamps can delimit text. Never invent an end for a trailing fragment."""
    segments = []
    start: int | None = None
    text: list[int] = []
    for token in tokens:
        if token < timestamp_begin:
            if start is not None:
                text.append(token)
            continue
        stamp = token - timestamp_begin
        if start is None or not text:
            start = stamp
            continue
        if stamp > start:
            segments.append(RawSegment(start / 50, stamp / 50, decode(text)))
        text = []
        start = None
    return WindowDecode(
        segments,
        avg_logprob,
        no_speech_prob,
        compression_ratio,
        temperature,
        len(tokens) >= token_limit and start is not None,
    )
