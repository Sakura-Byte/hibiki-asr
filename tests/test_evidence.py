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
