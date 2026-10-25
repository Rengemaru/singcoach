"""extract_pitch のテスト（UT-PT-01, 02）。"""

from __future__ import annotations

import numpy as np

from singcoach.config import load_config
from singcoach.features.pitch import extract_pitch
from singcoach.types import Audio
from tests.fixtures import synth

SR = 22050


def _audio(sig: np.ndarray) -> Audio:
    return Audio(samples=sig.astype(np.float32), sr=SR, source=None)


def test_pitch_sustained_tone() -> None:
    """UT-PT-01: A3（MIDI 57）の持続音で、有声の中央値が 57.0±0.1。"""
    cfg = load_config().pitch
    sig = synth.tone(np.full(int(1.0 * SR), 57.0))
    track = extract_pitch(_audio(sig), cfg)

    voiced = track.midi[~np.isnan(track.midi)]
    assert voiced.size > 0
    assert abs(float(np.median(voiced)) - 57.0) < 0.1


def test_pitch_silence_all_nan() -> None:
    """UT-PT-02: 無音は全フレーム NaN。"""
    cfg = load_config().pitch
    sig = np.zeros(int(1.0 * SR), dtype=np.float32)
    track = extract_pitch(_audio(sig), cfg)

    assert np.all(np.isnan(track.midi))
