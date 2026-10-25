"""ピッチ曲線の抽出（詳細設計書 §3.2）。

フェーズ1は librosa.pyin。`method` 設定で差し替えられるよう Protocol で抽象化する。
無声フレームは NaN にする。
"""

from __future__ import annotations

from typing import Protocol

import librosa
import numpy as np
import numpy.typing as npt

from singcoach.config import PitchConfig
from singcoach.types import Audio, PitchTrack


class PitchExtractor(Protocol):
    def __call__(self, audio: Audio, cfg: PitchConfig) -> PitchTrack: ...


def extract_pitch(audio: Audio, cfg: PitchConfig) -> PitchTrack:
    """pyin でピッチ（MIDI）を推定する。無声フレームは NaN。"""
    f0, voiced_flag, voiced_prob = librosa.pyin(
        audio.samples,
        fmin=librosa.note_to_hz(cfg.fmin_note),
        fmax=librosa.note_to_hz(cfg.fmax_note),
        sr=audio.sr,
        frame_length=cfg.frame_length,
        hop_length=cfg.hop,
    )
    midi: npt.NDArray[np.float64] = librosa.hz_to_midi(f0)
    midi[~voiced_flag] = np.nan
    times: npt.NDArray[np.float64] = librosa.times_like(f0, sr=audio.sr, hop_length=cfg.hop)
    return PitchTrack(
        times=times,
        midi=midi,
        voiced_prob=np.asarray(voiced_prob, dtype=np.float64),
        hop=cfg.hop,
        method=cfg.method,
    )
