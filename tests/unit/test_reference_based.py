"""基準あり評価のテスト（UT-RB-01 / 02 / 03）。

Reference は登録を介さず合成原曲から直接組み立てる（分離は評価ロジックに無関係）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from singcoach.config import load_config
from singcoach.evaluate.reference_based import evaluate_reference_based
from singcoach.features.metrics import onset_times
from singcoach.features.pitch import extract_pitch
from singcoach.preprocess.align import align
from singcoach.preprocess.octave import estimate_key_offset_semitones
from singcoach.reference.register import notes_from_pitch
from singcoach.types import Audio, Reference
from tests.fixtures import synth

CFG = load_config()
DUR, GAP = 0.6, 0.2


def _audio(sig: synth.Signal) -> Audio:
    return Audio(samples=sig, sr=synth.SR, source=None)


def _render(midis: list[float]) -> synth.Signal:
    """float MIDI の音を順に伸ばし、間に無音を挟む（音域別テスト用）。"""
    parts: list[synth.Signal] = []
    for m in midis:
        parts.append(synth.tone(np.full(int(DUR * synth.SR), float(m))))
        parts.append(np.zeros(int(GAP * synth.SR), dtype=np.float32))
    return np.concatenate(parts)


def _reference(ref_sig: synth.Signal) -> Reference:
    track = extract_pitch(_audio(ref_sig), CFG.pitch)
    notes = notes_from_pitch(track, CFG.reference)
    rb = CFG.reference_based
    onsets = onset_times(
        _audio(ref_sig), rb.onset_rms_frame_length, rb.onset_rms_floor_ratio, CFG.audio.hop
    )
    return Reference(
        song_id="t",
        title="t",
        artist="t",
        pitch=track,
        notes=notes,
        onsets_s=onsets,
        chroma_path=Path("x"),
    )


def _evaluate(ref_sig: synth.Signal, user_sig: synth.Signal):  # noqa: ANN202
    reference = _reference(ref_sig)
    user = extract_pitch(_audio(user_sig), CFG.pitch)
    a = align(_audio(ref_sig), _audio(user_sig), CFG.align)
    offset = estimate_key_offset_semitones(user, reference.pitch)
    return evaluate_reference_based(_audio(user_sig), user, reference, a, offset, CFG)


def test_constant_cent_offset() -> None:
    """UT-RB-01: 全体 -30c の歌唱 → median_signed ≈ -30、mean_abs ≈ 30。"""
    _, take = synth.reference_pair([57, 60, 64], dur=DUR, gap=GAP)
    res = _evaluate(take, synth.shift_cents(take, -30.0))

    assert res.median_signed_cents is not None
    assert abs(res.median_signed_cents - (-30.0)) < 8.0
    assert abs(res.mean_abs_cents - 30.0) < 8.0


def test_high_register_flat() -> None:
    """UT-RB-02: 高音域だけ -50c → by_register 高音域の median が他域より低い。"""
    low, high = [48, 52, 55], [72, 76, 79]
    ref_sig = _render([*low, *high])
    user_sig = _render([*low, *(m - 0.5 for m in high)])  # 高音のみ 50c 下げ

    res = _evaluate(ref_sig, user_sig)

    regs = {r.range: r.median_signed_cents for r in res.by_register}
    low_med = regs["C3-B3"]
    high_med = regs["C5-B5"]
    assert high_med < low_med - 25.0  # 高音域が明確に低い
    assert abs(high_med - (-50.0)) < 12.0


def test_onset_delay_tendency() -> None:
    """UT-RB-03: +40ms 遅らせた歌唱 → onset_dev_ms_mean ≈ +40、tendency が遅れ。"""
    _, take = synth.reference_pair([57, 60, 64], dur=DUR, gap=GAP)
    res = _evaluate(take, synth.delay_onsets(take, 40.0))

    assert res.onset_dev_ms_mean is not None
    assert abs(res.onset_dev_ms_mean - 40.0) < 15.0
    assert res.onset_tendency == "遅れ"
