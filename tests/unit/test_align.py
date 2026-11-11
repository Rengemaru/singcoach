"""時間合わせのテスト（UT-AL-01 / 02 / 03）。"""

from __future__ import annotations

import librosa
import numpy as np

from singcoach.config import load_config
from singcoach.preprocess.align import align, map_ref_to_user
from singcoach.types import Audio
from tests.fixtures import synth

NOTES = [57, 60, 62, 64, 65]  # A3 C4 D4 E4 F4（和声変化で DTW が節目を掴める）


def _audio(sig: synth.Signal) -> Audio:
    return Audio(samples=sig, sr=synth.SR, source=None)


def _frame_sec(hop: int) -> float:
    return hop / synth.SR


def test_interlude_stretch_is_monotonic_and_within_cost() -> None:
    """UT-AL-01: 間奏挿入の尺違いペアで、単調・コスト内・節目の時刻誤差が小さい。"""
    cfg = load_config().align
    ref_sig, take = synth.reference_pair(NOTES)
    user_sig = synth.insert_interlude(take, at_s=0.5, sec=0.4)

    a = align(_audio(ref_sig), _audio(user_sig), cfg)

    assert np.all(np.diff(a.warp_ref_s) >= 0)  # 単調非減少
    assert np.all(np.diff(a.warp_user_s) >= 0)
    assert a.reliable
    assert a.cost_normalized <= cfg.cost_threshold

    # 間奏より後の音の立ち上がり（和声変化点）は +0.4s ずれて対応するはず。
    onset_ref = 3 * (0.6 + 0.2)  # 4 番目の音の入り = 2.4s
    mapped = float(map_ref_to_user(a, onset_ref))
    assert abs(mapped - (onset_ref + 0.4)) <= _frame_sec(cfg.hop)


def test_mismatched_structure_is_unreliable() -> None:
    """UT-AL-02: 構成が大きく食い違うと reliable=False（評価対象外へ回す根拠）。"""
    cfg = load_config().align
    ref_sig = synth.steps(NOTES, dur=0.6, gap=0.2)
    # 和声も長さも無関係な別構成。
    user_sig = synth.steps([48, 49, 50, 51], dur=0.9, gap=0.1, seed=3)

    a = align(_audio(ref_sig), _audio(user_sig), cfg)

    assert not a.reliable


def test_linear_stretch_is_recovered() -> None:
    """UT-AL-03: 既知の線形ストレッチを節目の時刻で復元できる。"""
    cfg = load_config().align
    ref_sig, take = synth.reference_pair(NOTES)
    rate = 0.8  # <1 で伸びる（利用者が遅い）
    user_sig = librosa.effects.time_stretch(take.astype(np.float64), rate=rate).astype(np.float32)

    a = align(_audio(ref_sig), _audio(user_sig), cfg)

    assert a.reliable
    onset_ref = 3 * (0.6 + 0.2)  # 2.4s
    mapped = float(map_ref_to_user(a, onset_ref))
    # 線形伸張は時刻に比例して誤差が累積し、2.4s 地点で実測 ≈1.7 フレーム。
    # 間奏ケース（局所シフト）は ±1 フレームで収まるが、全体ストレッチは ±2 とする。
    assert abs(mapped - onset_ref / rate) <= 2 * _frame_sec(cfg.hop)
