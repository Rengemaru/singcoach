"""区間分割と信頼度算出（詳細設計書 §4.1, FR-AN-09）。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from singcoach.config import EvaluateConfig
from singcoach.types import Audio, PitchTrack


@dataclass(frozen=True)
class Phrase:
    start_s: float
    end_s: float
    start_frame: int
    end_frame: int   # 最後の有声フレーム（含む）


def _frame_sec(track: PitchTrack) -> float:
    if track.times.size < 2:
        return 0.0
    return float(np.median(np.diff(track.times)))


def split_phrases(track: PitchTrack, cfg: EvaluateConfig) -> list[Phrase]:
    """0.4 秒以上の無声でフレーズに分ける。各フレーズは有声フレームを含む。"""
    midi = track.midi
    times = track.times
    voiced = ~np.isnan(midi)
    n = len(midi)
    if not bool(voiced.any()):
        return []

    frame_sec = _frame_sec(track)
    gap_frames = max(1, int(cfg.phrase_gap_sec / frame_sec)) if frame_sec > 0 else 1

    phrases: list[Phrase] = []
    i = 0
    while i < n and not voiced[i]:
        i += 1
    start = i
    while i < n:
        if voiced[i]:
            i += 1
            continue
        j = i
        while j < n and not voiced[j]:
            j += 1
        if (j - i) >= gap_frames:  # フレーズを閉じる
            end = i - 1
            while end >= start and not voiced[end]:
                end -= 1
            if end >= start:
                phrases.append(Phrase(float(times[start]), float(times[end]), start, end))
            start = j
        i = j
    if start < n:  # 最後のフレーズ
        end = n - 1
        while end >= start and not voiced[end]:
            end -= 1
        if end >= start:
            phrases.append(Phrase(float(times[start]), float(times[end]), start, end))
    return phrases


def confidence(track: PitchTrack, audio: Audio, phrase: Phrase, cfg: EvaluateConfig) -> float:
    """confidence = 有声率 × クリッピングなし率 × (1 - 推定オクターブ誤り率)。0〜1。

    被覆項には pyin の voiced_prob 平均ではなく「有声率（F0 が取れたフレームの割合）」を使う。
    pyin の voiced_prob は実声（特に分離後のボーカル）で絶対値が系統的に低く
    （実測: 中央値 0.035 / 平均 0.18、有声率は 0.80）、そのまま使うと信頼できる区間まで
    min_confidence 未満に沈めて全除外してしまうため（ADR 0001 の注記・実声検証で判明。
    research/experiment_realvoice_results.md）。有声率は解釈も明快で、録音品質の悪化
    （無声化・オクターブ誤り・クリップ）で素直に下がる。
    """
    fr = slice(phrase.start_frame, phrase.end_frame + 1)

    m = track.midi[fr]
    voiced_ratio = float(np.mean(~np.isnan(m))) if m.size else 0.0

    s0 = int(phrase.start_s * audio.sr)
    s1 = int(phrase.end_s * audio.sr) + 1
    seg = audio.samples[s0:s1]
    clip_free = 1.0 - float(np.mean(np.abs(seg) >= cfg.clip_threshold)) if seg.size else 0.0

    mv = m[~np.isnan(m)]
    if mv.size >= 2:
        d = np.abs(np.diff(mv)) * 100.0
        oct_rate = float(np.mean(np.abs(d - 1200.0) <= cfg.octave_tol_cents))
    else:
        oct_rate = 0.0

    c = voiced_ratio * clip_free * (1.0 - oct_rate)
    return round(min(1.0, max(0.0, c)), 3)
