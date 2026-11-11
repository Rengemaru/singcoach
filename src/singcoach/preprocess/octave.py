"""オクターブ補正（詳細設計書 §5 preprocess.octave / FR-AN-03）。

利用者が原曲に対してオクターブ下（または上）で歌っている場合を自動判定し、
音ごとのセント差を計算する前に補正する。

判定: 利用者と基準のピッチ差（MIDI）の中央値を求め、それに最も近い 1200 セント
（= 12 半音）の整数倍を「キーのオクターブずれ」とする。利用者がオクターブ下なら
中央値は約 -12 半音になり、`key_offset_semitones = -12` と判定する。
補正は利用者のピッチから `key_offset_semitones` を引いて基準の高さへ揃える。
"""

from __future__ import annotations

import numpy as np

from singcoach.types import PitchTrack


def estimate_key_offset_semitones(user: PitchTrack, ref: PitchTrack) -> int:
    """利用者が基準に対して何オクターブずれて歌っているかを半音（12 の倍数）で返す。

    両方が有声なフレームでの (利用者 - 基準) の中央値を 12 半音単位に丸める。
    同オクターブなら 0、1 オクターブ下なら -12。有声の重なりが無ければ 0。
    """
    diff = _voiced_median_diff(user.midi, ref.midi)
    if diff is None:
        return 0
    return int(round(diff / 12.0)) * 12


def correct_octave(user: PitchTrack, key_offset_semitones: int) -> PitchTrack:
    """利用者のピッチから key_offset_semitones を引いて基準の高さへ揃える。

    無声（NaN）はそのまま保つ。補正量 0 なら実質そのまま。
    """
    corrected = user.midi - float(key_offset_semitones)
    return PitchTrack(
        times=user.times,
        midi=corrected,
        voiced_prob=user.voiced_prob,
        hop=user.hop,
        method=user.method,
    )


def _voiced_median_diff(
    user_midi: np.ndarray,
    ref_midi: np.ndarray,
) -> float | None:
    """両方が有声なフレームでの (利用者 - 基準) の中央値。重なりが無ければ None。

    時間合わせ前は長さが揃わないことがあるため、短い方に切り詰めて比較する。
    """
    n = min(len(user_midi), len(ref_midi))
    u = user_midi[:n]
    r = ref_midi[:n]
    both = ~np.isnan(u) & ~np.isnan(r)
    if not both.any():
        return None
    return float(np.median(u[both] - r[both]))
