"""基準なし指標（詳細設計書 §4.2）。しゃくり・入り・安定性・ビブラート・音量起伏。

ビブラートだけは本線のピッチ（frame_length=2048）だと振幅が減衰するため、
対象区間を短窓で再解析する（実装で判明。設計 §4.2 の注参照）。
"""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np
import numpy.typing as npt

from singcoach.config import PitchConfig, ReferenceFreeConfig
from singcoach.types import Audio


def onset_times(audio: Audio, frame_length: int, floor_ratio: float, hop: int) -> tuple[float, ...]:
    """短窓 RMS の立ち上がりで発音 onset（秒）を検出する。

    pyin の分析窓（約93ms）は先頭の短い無音を埋め、ピッチ由来の onset をずらすため、
    リズム評価では途切れ検出と同じ短窓 RMS のエネルギー立ち上がりを onset とする。
    基準側・利用者側を同じ関数で揃えることで方式差のバイアスを無くす。
    """
    rms = librosa.feature.rms(y=audio.samples, frame_length=frame_length, hop_length=hop)[0]
    times = librosa.times_like(rms, sr=audio.sr, hop_length=hop)
    peak = float(rms.max()) if rms.size else 0.0
    above = rms >= floor_ratio * peak
    onsets: list[float] = []
    for i in range(len(above)):
        if above[i] and (i == 0 or not above[i - 1]):
            onsets.append(float(times[i]))
    return tuple(onsets)


@dataclass(frozen=True)
class Vibrato:
    rate_hz: float
    extent_cents: float


@dataclass(frozen=True)
class NoteMetrics:
    attack_cents: float  # 入り直後のずれ（マイナス=低く入った）
    settle_ms: float | None  # 安定部の ±tol に入るまでの時間
    stability_std_cents: float  # 安定部の標準偏差（セント）


def note_metrics(
    times: npt.NDArray[np.float64],
    midi: npt.NDArray[np.float64],
    cfg: ReferenceFreeConfig,
) -> NoteMetrics:
    """1 音（有声フレームのみ）の入り・安定性を求める。times/midi は NaN を含まない前提。"""
    rel = times - times[0]
    stable = midi[rel >= cfg.stability_skip_ms / 1000.0]
    if stable.size == 0:
        stable = midi
    stable_midi = float(np.median(stable))

    onset = midi[rel < cfg.attack_onset_ms / 1000.0]
    if onset.size == 0:
        onset = midi[:1]
    devs = (onset - stable_midi) * 100.0
    attack_cents = float(devs[int(np.argmax(np.abs(devs)))])  # 入りで最も外れた量

    within = np.abs((midi - stable_midi) * 100.0) <= cfg.settle_tol_cents
    settle_ms = float(rel[int(np.argmax(within))] * 1000.0) if bool(within.any()) else None

    return NoteMetrics(
        attack_cents=round(attack_cents, 1),
        settle_ms=round(settle_ms, 1) if settle_ms is not None else None,
        stability_std_cents=round(float(np.std(stable) * 100.0), 1),
    )


def is_scooped(attack_cents: float, note_sec: float, cfg: ReferenceFreeConfig) -> bool:
    """しゃくり判定: 一定以上の長さで、入りが閾値以上低い。"""
    return note_sec >= cfg.scoop_min_note_sec and attack_cents <= -cfg.scoop_threshold_cents


def detect_vibrato(
    audio: Audio,
    t0: float,
    t1: float,
    pitch_cfg: PitchConfig,
    cfg: ReferenceFreeConfig,
) -> Vibrato | None:
    """区間 [t0, t1] のビブラートを短窓 pyin の再解析で検出する。無ければ None。"""
    if t1 - t0 < cfg.vibrato_min_note_sec:
        return None
    seg = audio.samples[int(t0 * audio.sr) : int(t1 * audio.sr)]
    f0, voiced_flag, _ = librosa.pyin(
        seg,
        fmin=librosa.note_to_hz(pitch_cfg.fmin_note),
        fmax=librosa.note_to_hz(pitch_cfg.fmax_note),
        sr=audio.sr,
        frame_length=cfg.vibrato_frame_length,
        hop_length=pitch_cfg.hop,
    )
    midi = librosa.hz_to_midi(f0)
    v = midi[voiced_flag & ~np.isnan(midi)]
    if v.size < 16:
        return None

    fs = pitch_cfg.hop / audio.sr
    res = v - np.median(v)
    spec = np.abs(np.fft.rfft(res))
    freqs = np.fft.rfftfreq(len(res), d=fs)
    band = (freqs >= cfg.vibrato_rate_min_hz) & (freqs <= cfg.vibrato_rate_max_hz)
    if not bool(band.any()):
        return None
    pk = int(np.argmax(np.where(band, spec, 0.0)))
    rate_hz = float(freqs[pk])
    extent_cents = float((np.percentile(res, 95) - np.percentile(res, 5)) / 2.0 * 100.0)
    if extent_cents < cfg.vibrato_min_extent_cents:
        return None
    return Vibrato(rate_hz=round(rate_hz, 2), extent_cents=round(extent_cents, 1))


def dynamics_range_db(audio: Audio, cfg: ReferenceFreeConfig, hop: int) -> float:
    """音量の起伏: RMS(dB) の 95 − 5 パーセンタイル。

    無音・休符（ピーク比で floor 未満）は除外する。歌声のラウド差を測りたいのに、
    曲間の無音まで含めると差が過大になるため（例: 73.9dB）。
    """
    rms = librosa.feature.rms(
        y=audio.samples, frame_length=cfg.dynamics_frame_length, hop_length=hop
    )[0]
    db = librosa.amplitude_to_db(rms, ref=np.max)
    voiced = db[db >= cfg.dynamics_floor_db]
    if voiced.size < 2:
        return 0.0
    return round(float(np.percentile(voiced, 95) - np.percentile(voiced, 5)), 1)
