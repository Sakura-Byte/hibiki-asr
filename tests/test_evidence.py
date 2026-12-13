"""Acoustic evidence and frame boundaries, without ONNX."""

from types import SimpleNamespace

import numpy as np
import pytest

from hibiki_asr.pipeline.types import PipelineStats, Segment
from hibiki_asr.pipeline.vad import AsmrVad, VadOptions, speech_ranges
from hibiki_asr.pipeline.verify import SpeechEvidence
from hibiki_asr.settings import VerifySettings


@pytest.mark.parametrize("samples", [1, 479999, 480000, 480001, 800000, 960003, 1600000])
def test_overlapping_windows_use_real_tail_and_keep_every_frame(samples):
    vad = AsmrVad.__new__(AsmrVad)
    vad.sampling_rate, vad.frame_samples, vad.window_samples = 16000, 320, 480000
    windows = []

    def extract(audio):
        windows.append(audio)
        return np.zeros((80, 3000))

    vad.extractor = extract
    vad._input, vad._outputs = "a", ["b"]
    vad.session = SimpleNamespace(run=lambda *_: [np.full((1, 1500), len(windows), dtype=float)])
    audio = np.arange(samples, dtype=np.float32)
    result = vad.frame_probs(audio)
    assert len(result) == -(-samples // 320)
    assert np.all(np.diff(result) >= 0)
    assert windows[-1][-1] == samples - 1
    assert all(len(w) == min(samples, 480000) for w in windows)
    if samples > 800000:
        assert windows[1][0] == 320000
        assert result[1249] < result[1250]


def test_slice_clips_partial_frames_to_real_samples():
    probs = np.zeros(200)
    probs[50:100] = 1
    assert speech_ranges(probs, VadOptions(speech_pad_ms=0), 8001, 30001) == [{"start": 7999, "end": 22000}]


def test_verification_rejects_effects_and_counts_quiet_isolated_speech():
    probs = np.full(400, 0.02)
    probs[180:210] = 0.51
    stats = PipelineStats()
    evidence = SpeechEvidence(probs, VadOptions(), VerifySettings(), stats)
    assert evidence.verify(Segment(0, 2000, "noise")) is None
    assert evidence.verify(Segment(2800, 5000, "soft")) == Segment(3400, 4400, "soft")
    assert evidence.verify(Segment(3600, 4200, "a" * 10)) is None
    assert evidence.verify(Segment(3601, 3800, "a")) is None
    assert stats.dropped_no_speech == 2 and stats.trimmed == 1 and stats.dropped_rate == 1
    assert stats.isolated_low_confidence == 2
    assert evidence.reject_window(0, 8000, 0.8)
    assert not evidence.reject_window(3000, 5000, 0.8)
    assert not evidence.reject_window(0, 8000, 0.6)


def test_groups_split_long_pauses_and_skip_tiny_blips():
    probs = np.zeros(400)
    probs[10:25] = 0.8  # 200-500 ms (300 ms)
    probs[150:155] = 0.8  # 3000-3100 ms (100 ms blip, >2s gap)
    probs[300:320] = 0.8  # 6000-6400 ms (400 ms, >2s gap)

    ev_enabled = SpeechEvidence(
        probs, VadOptions(speech_pad_ms=100), VerifySettings(enabled=True, min_speech_ms=200), PipelineStats()
    )
    groups_enabled = list(ev_enabled.groups(1600, 8 * 16000))
    assert groups_enabled == [
        (1600, 500 * 16 + 100 * 16, 15 * 320),
        (6000 * 16 - 100 * 16, 6400 * 16 + 100 * 16, 20 * 320),
    ]

    ev_disabled = SpeechEvidence(
        probs,
        VadOptions(speech_pad_ms=100),
        VerifySettings(enabled=False, min_speech_ms=200),
        PipelineStats(),
    )
    groups_disabled = list(ev_disabled.groups(1600, 8 * 16000))
    assert len(groups_disabled) == 3
    assert groups_disabled[1] == (3000 * 16 - 100 * 16, 3100 * 16 + 100 * 16, 5 * 320)


def test_can_join_blocks_merges_across_sustained_pauses():
    probs = np.zeros(300)
    probs[10:50] = 0.8  # 200-1000 ms
    probs[200:250] = 0.8  # 4000-5000 ms (3000 ms gap >= PAUSE_MS)
    evidence = SpeechEvidence(probs, VadOptions(), VerifySettings(), PipelineStats())
    assert not evidence.can_join(Segment(200, 1000, "a"), Segment(4000, 5000, "b"))

    probs_short_gap = np.zeros(300)
    probs_short_gap[10:50] = 0.8  # 200-1000 ms
    probs_short_gap[100:150] = 0.8  # 2000-3000 ms (1000 ms gap < PAUSE_MS)
    evidence_short = SpeechEvidence(probs_short_gap, VadOptions(), VerifySettings(), PipelineStats())
    assert evidence_short.can_join(Segment(200, 1000, "a"), Segment(2000, 3000, "b"))
