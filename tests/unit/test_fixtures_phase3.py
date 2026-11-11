"""フェーズ3の合成音フィクスチャの性質検証（#30）。

基準あり評価のテスト素材が決定的に生成され、既知のセント差・ms ずれ・尺を
持つことを確認する（NFR-02）。
"""

from __future__ import annotations

import numpy as np

from singcoach.config import load_config
from singcoach.features.pitch import extract_pitch
from singcoach.types import Audio
from tests.fixtures import synth

NOTES = [57, 60, 64]  # A3 / C4 / E4


def _median_midi(signal: synth.Signal) -> float:
    """有声フレームの MIDI の中央値。"""
    cfg = load_config().pitch
    midi = extract_pitch(Audio(samples=signal, sr=synth.SR, source=None), cfg).midi
    voiced = midi[~np.isnan(midi)]
    return float(np.median(voiced))


def test_reference_pair_is_deterministic_and_identical() -> None:
    """原曲／歌唱ペアは決定的に生成され、既定では完全に一致する。"""
    ref1, take1 = synth.reference_pair(NOTES)
    ref2, take2 = synth.reference_pair(NOTES)

    np.testing.assert_array_equal(ref1, ref2)  # 再生成で同一（NFR-02）
    np.testing.assert_array_equal(take1, take2)
    np.testing.assert_array_equal(ref1, take1)  # 差分は変換で与える前提


def test_shift_cents_applies_known_offset() -> None:
    """shift_cents は既知のセント差を与える（pyin で復元できる）。"""
    _, take = synth.reference_pair(NOTES)
    shifted = synth.shift_cents(take, +50.0)

    diff_cents = (_median_midi(shifted) - _median_midi(take)) * 100.0
    assert abs(diff_cents - 50.0) < 15.0  # 位相ボコーダ由来の誤差を見込む


def test_octave_down_is_minus_twelve_semitones() -> None:
    """octave_down は 1 オクターブ（12 半音）下げる。"""
    _, take = synth.reference_pair(NOTES)
    lowered = synth.octave_down(take)

    diff_semitones = _median_midi(lowered) - _median_midi(take)
    assert abs(diff_semitones - (-12.0)) < 0.3


def test_delay_onsets_prepends_silence() -> None:
    """delay_onsets は先頭に指定 ms の無音を足し、その分だけ尺が伸びる。"""
    _, take = synth.reference_pair(NOTES)
    delayed = synth.delay_onsets(take, 120.0)

    pad = int(0.120 * synth.SR)
    assert len(delayed) == len(take) + pad
    assert np.max(np.abs(delayed[:pad])) == 0.0  # 先頭は無音
    np.testing.assert_array_equal(delayed[pad:], take)


def test_insert_interlude_changes_length_and_keeps_head() -> None:
    """insert_interlude は尺を sec だけ伸ばし、挿入位置より前は元のまま。"""
    _, take = synth.reference_pair(NOTES)
    at_s, sec = 0.5, 0.4
    out = synth.insert_interlude(take, at_s, sec)

    idx = int(at_s * synth.SR)
    extra = int(sec * synth.SR)
    assert len(out) == len(take) + extra
    np.testing.assert_array_equal(out[:idx], take[:idx])  # 挿入前は不変
    np.testing.assert_array_equal(out[idx + extra :], take[idx:])  # 挿入後は元の続き
