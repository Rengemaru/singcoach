"""オクターブ補正のテスト（UT-OCT-01 / UT-OCT-02）。"""

from __future__ import annotations

import numpy as np

from singcoach.config import load_config
from singcoach.features.pitch import extract_pitch
from singcoach.preprocess.octave import correct_octave, estimate_key_offset_semitones
from singcoach.types import Audio, PitchTrack
from tests.fixtures import synth

NOTES = [57, 60, 64]  # A3 / C4 / E4


def _track(signal: synth.Signal) -> PitchTrack:
    cfg = load_config().pitch
    return extract_pitch(Audio(samples=signal, sr=synth.SR, source=None), cfg)


def _median_abs_cents(user: PitchTrack, ref: PitchTrack) -> float:
    n = min(len(user.midi), len(ref.midi))
    u, r = user.midi[:n], ref.midi[:n]
    both = ~np.isnan(u) & ~np.isnan(r)
    return float(np.median(np.abs(u[both] - r[both]) * 100.0))


def test_octave_down_is_detected_and_corrected() -> None:
    """UT-OCT-01: オクターブ下歌唱を -12 半音と判定し、補正後の中央セント差が 0 近傍。"""
    ref_sig, take = synth.reference_pair(NOTES)
    lowered = synth.octave_down(take)
    ref, user = _track(ref_sig), _track(lowered)

    offset = estimate_key_offset_semitones(user, ref)
    assert offset == -12

    corrected = correct_octave(user, offset)
    assert _median_abs_cents(corrected, ref) < 20.0  # 位相ボコーダ由来の誤差込み


def test_same_octave_has_zero_offset() -> None:
    """UT-OCT-02: 同オクターブなら補正量 0。"""
    ref_sig, take = synth.reference_pair(NOTES)
    ref, user = _track(ref_sig), _track(take)

    assert estimate_key_offset_semitones(user, ref) == 0
