"""換声点テストのテスト（UT-BR-01〜10）。"""

from __future__ import annotations

import numpy as np

from singcoach.config import load_config
from singcoach.diagnose.breaks import analyze_break, roughness_cents
from singcoach.features.pitch import extract_pitch
from singcoach.types import Audio
from tests.fixtures import synth

SR = 22050


def _run(sig: np.ndarray):
    cfg = load_config()
    audio = Audio(samples=sig.astype(np.float32), sr=SR, source=None)
    track = extract_pitch(audio, cfg.pitch)
    return analyze_break(audio, track, cfg.diagnose_break), track


def test_clean_glide_no_events() -> None:
    """UT-BR-01: 素直なグライドはイベント 0 件。"""
    result, _ = _run(synth.glide(45, 69, 4.0))
    assert len(result.events) == 0


def test_jump_detected() -> None:
    """UT-BR-02: D4 で +3 半音の跳び 1 件。時刻 ±0.05、up、200〜350c。"""
    result, _ = _run(synth.glide_with_jump(45, 69, 4.0, at_midi=62, jump=3))
    assert len(result.events) == 1
    e = result.events[0]
    assert e.type == "jump"
    assert e.direction == "up"
    assert 200 <= e.jump_cents <= 350


def test_gap_detected() -> None:
    """UT-BR-03: 80ms の途切れ 1 件。gap_ms 40〜100。"""
    result, _ = _run(synth.glide_with_gap(45, 69, 4.0, at=2.0, gap_ms=80))
    gaps = [e for e in result.events if e.type == "gap"]
    assert len(gaps) == 1
    assert 40 <= (gaps[0].gap_ms or 0) <= 100


def test_short_gap_not_detected() -> None:
    """UT-BR-04: 20ms の途切れは gap_min_sec 未満で 0 件。"""
    result, _ = _run(synth.glide_with_gap(45, 69, 4.0, at=2.0, gap_ms=20))
    assert len([e for e in result.events if e.type == "gap"]) == 0


def test_jump_and_gap_both() -> None:
    """UT-BR-05: 跳びと途切れを 1 秒以上離して含むと 2 件、種類が正しい。"""
    sig = synth.glide_with_jump_and_gap(
        45, 69, 5.0, jump_at_midi=52, jump=3, gap_at_sec=3.5, gap_ms=80
    )
    result, _ = _run(sig)
    types = sorted(e.type for e in result.events)
    assert types == ["gap", "jump"]


def test_close_jumps_merged() -> None:
    """UT-BR-06: 0.1 秒以内の跳び 2 回は 1 件に統合される。"""
    sig = synth.glide_with_two_jumps(
        45, 69, 4.0, at_sec=2.0, delta1=3.0, delta2=3.0, spacing_sec=0.08
    )
    result, _ = _run(sig)
    assert len(result.events) == 1


def test_downward_jump() -> None:
    """UT-BR-07: 下降方向の跳びは direction=down、jump_cents が負。"""
    result, _ = _run(synth.glide_with_jump(45, 69, 4.0, at_midi=60, jump=-3))
    assert len(result.events) == 1
    e = result.events[0]
    assert e.direction == "down"
    assert e.jump_cents < 0


def test_octave_jump_flagged() -> None:
    """UT-BR-08: +12 半音（オクターブ）の跳躍は octave_error_suspected=True。

    オクターブ跳躍は声の切れ目を伴い、途切れ（gap）として検出される。
    前後の音高差 1200c がそのまま jump_cents になり、フラグが立つ。
    """
    result, _ = _run(synth.octave_leap_with_gap(57, 69))
    assert any(e.octave_error_suspected for e in result.events)


def test_hnr_drops_after_jump() -> None:
    """UT-BR-09: 跳び後に雑音を増やすと hnr_after < hnr_before。"""
    result, _ = _run(synth.glide_with_jump(45, 69, 4.0, at_midi=62, jump=3, noise_after=0.3))
    jumps = [e for e in result.events if e.type == "jump"]
    assert jumps
    e = jumps[0]
    assert e.hnr_before_db is not None and e.hnr_after_db is not None
    assert e.hnr_after_db < e.hnr_before_db


def test_roughness_increases_with_jitter() -> None:
    """UT-BR-10: ±30 セントの乱れを加えると粗さが大きくなる。"""
    cfg = load_config()

    def rough(sig: np.ndarray) -> float:
        audio = Audio(samples=sig.astype(np.float32), sr=SR, source=None)
        track = extract_pitch(audio, cfg.pitch)
        frame_sec = float(np.median(np.diff(track.times)))
        value = roughness_cents(track.midi, frame_sec)
        assert value is not None
        return value

    clean = rough(synth.glide(45, 69, 4.0))
    noisy = rough(synth.glide(45, 69, 4.0, jitter_cents=30))
    assert noisy > clean
