"""声質指標（詳細設計書 §3.3）。フェーズ1は HNR のみ。"""

from __future__ import annotations

import numpy as np
import parselmouth

from singcoach.types import Audio

# これより短い区間は HNR を計算しない（詳細設計書 §3.3）。
MIN_WINDOW_SEC = 0.05


def hnr_mean(audio: Audio, t0: float, t1: float) -> float | None:
    """区間 [t0, t1] の平均 HNR（dB）。無声（-100 以下）は除外。短すぎる区間は None。"""
    t0 = max(0.0, t0)
    t1 = min(audio.duration_s, t1)
    if t1 - t0 < MIN_WINDOW_SEC:
        return None
    snd = parselmouth.Sound(audio.samples, sampling_frequency=audio.sr)
    part = snd.extract_part(from_time=t0, to_time=t1)
    vals = np.asarray(part.to_harmonicity().values, dtype=np.float64)
    vals = vals[vals > -100]
    return round(float(np.mean(vals)), 1) if vals.size else None
