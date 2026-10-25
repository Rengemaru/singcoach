"""音域テストのテスト（UT-RG-01〜03）。"""

from __future__ import annotations

import numpy as np
import pytest

from singcoach.config import load_config
from singcoach.diagnose.range import analyze_range
from singcoach.errors import NoStableNotesError
from singcoach.features.pitch import extract_pitch
from singcoach.types import Audio
from tests.fixtures import synth

SR = 22050


def _track(sig: np.ndarray):
    cfg = load_config()
    audio = Audio(samples=sig.astype(np.float32), sr=SR, source=None)
    return extract_pitch(audio, cfg.pitch), cfg


def test_range_basic() -> None:
    """UT-RG-01: 最低 A2・最高 A4（±20c）、幅 24±0.3 半音、安定音 8 件。"""
    sig = synth.steps([50, 48, 47, 45, 57, 62, 67, 69])
    track, cfg = _track(sig)
    result = analyze_range(track, cfg.diagnose_range)

    assert len(result.stable_notes) == 8
    assert abs(result.lowest.median_midi - 45.0) < 0.2  # A2
    assert abs(result.highest.median_midi - 69.0) < 0.2  # A4
    assert abs(result.span_semitones - 24.0) < 0.3


def test_range_too_short_raises() -> None:
    """UT-RG-02: 各音 0.2 秒だと安定音 0 件で NoStableNotesError。"""
    sig = synth.steps([50, 48, 47, 45], dur=0.2)
    track, cfg = _track(sig)
    with pytest.raises(NoStableNotesError):
        analyze_range(track, cfg.diagnose_range)


def test_range_vibrato_single_note() -> None:
    """UT-RG-03: ビブラートで区間が割れず、安定音 1 件。"""
    sig = synth.vibrato(57.0, rate_hz=6.0, extent_cents=40.0, sec=1.5)
    track, cfg = _track(sig)
    result = analyze_range(track, cfg.diagnose_range)

    assert len(result.stable_notes) == 1
