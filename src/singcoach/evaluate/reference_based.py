"""基準あり評価（詳細設計書 §5 / specs/phase3_reference.md / FR-AN-06, FR-AN-07）。

原曲（基準）と比較して、音ごとのピッチずれ（セント）・音域別の傾向・発音タイミングの
ずれ（ms）を算出する。

- ピッチ: 時間合わせ（align）で基準音符の時刻を利用者側へ写し、その窓の利用者ピッチ
  中央値をオクターブ補正して基準音高と比べる。符号はマイナス＝低い（§1.2）。
- リズム: 利用者の発音 onset を検出し、基準音符の onset と絶対時刻で比較する（プラス＝遅れ）。
  テンポ差の大局対応は align が担い、ここは「基準の拍に対してどれだけ遅れ／早いか」を見る。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from singcoach.config import Config
from singcoach.features.metrics import onset_times
from singcoach.preprocess.align import map_ref_to_user
from singcoach.types import Alignment, Audio, PitchTrack, Reference


@dataclass(frozen=True)
class RegisterStat:
    range: str
    median_signed_cents: float
    mean_abs_cents: float
    n_notes: int


@dataclass(frozen=True)
class NoteComparison:
    ref_onset_s: float
    ref_midi: float
    signed_cents: float | None  # 利用者 - 基準（オクターブ補正後）。無声なら None
    user_onset_s: float | None
    onset_dev_ms: float | None  # プラス = 遅れ


@dataclass(frozen=True)
class ReferenceEvaluation:
    median_signed_cents: float | None
    mean_abs_cents: float | None
    within_25c_ratio: float | None
    within_50c_ratio: float | None
    by_register: tuple[RegisterStat, ...]
    onset_dev_ms_mean: float | None
    onset_tendency: str  # "遅れ" | "早め" | "ほぼ合っている"
    comparisons: tuple[NoteComparison, ...]


def _register(midi: int) -> str:
    octave = midi // 12 - 1
    return f"C{octave}-B{octave}"


def _median_user_midi(user: PitchTrack, t0: float, t1: float) -> float | None:
    """利用者ピッチの [t0, t1] 区間の有声中央値（MIDI）。無声だけなら None。"""
    lo, hi = np.searchsorted(user.times, [t0, t1])
    seg = user.midi[lo : max(hi, lo + 1)]
    voiced = seg[~np.isnan(seg)]
    return float(np.median(voiced)) if voiced.size else None


def _nearest_onset(onsets: tuple[float, ...], target: float, window_s: float) -> float | None:
    """target に最も近い onset を window 内で探す。無ければ None。"""
    if not onsets:
        return None
    arr = np.asarray(onsets)
    idx = int(np.argmin(np.abs(arr - target)))
    return float(arr[idx]) if abs(arr[idx] - target) <= window_s else None


def evaluate_reference_based(
    user_audio: Audio,
    user: PitchTrack,
    reference: Reference,
    alignment: Alignment,
    key_offset_semitones: int,
    cfg: Config,
) -> ReferenceEvaluation:
    """基準音符列と比較した評価を返す。"""
    rb = cfg.reference_based
    window_s = rb.onset_match_window_ms / 1000.0
    # 基準・利用者ともに同じ RMS onset 検出器で揃える（方式差のバイアスを無くす）。
    user_onsets = onset_times(
        user_audio, rb.onset_rms_frame_length, rb.onset_rms_floor_ratio, cfg.audio.hop
    )

    comps: list[NoteComparison] = []
    for note in reference.notes:
        # ピッチ: 基準音符の時刻を利用者側へ写し、その窓の利用者中央値と比べる。
        u0 = float(map_ref_to_user(alignment, note.onset_s))
        u1 = float(map_ref_to_user(alignment, note.offset_s))
        um = _median_user_midi(user, u0, u1)
        signed = (
            round((um - key_offset_semitones - note.midi) * 100.0, 1) if um is not None else None
        )

        # リズム: 音符に最も近い基準 RMS onset を基準拍とし、同方式の利用者 onset と比べる。
        ref_onset = _nearest_onset(reference.onsets_s, note.onset_s, window_s)
        u_onset = (
            _nearest_onset(user_onsets, ref_onset, window_s) if ref_onset is not None else None
        )
        dev = (
            round((u_onset - ref_onset) * 1000.0, 1)
            if (u_onset is not None and ref_onset is not None)
            else None
        )

        comps.append(
            NoteComparison(
                ref_onset_s=note.onset_s,
                ref_midi=note.midi,
                signed_cents=signed,
                user_onset_s=u_onset,
                onset_dev_ms=dev,
            )
        )

    return _aggregate(comps, cfg)


def _aggregate(comps: list[NoteComparison], cfg: Config) -> ReferenceEvaluation:
    signed = [c.signed_cents for c in comps if c.signed_cents is not None]
    abs_cents = [abs(s) for s in signed]
    devs = [c.onset_dev_ms for c in comps if c.onset_dev_ms is not None]

    by_register: list[RegisterStat] = []
    groups: dict[str, list[float]] = {}
    for c in comps:
        if c.signed_cents is not None:
            groups.setdefault(_register(int(round(c.ref_midi))), []).append(c.signed_cents)
    for reg, vals in sorted(groups.items()):
        by_register.append(
            RegisterStat(
                range=reg,
                median_signed_cents=round(float(np.median(vals)), 1),
                mean_abs_cents=round(float(np.mean([abs(v) for v in vals])), 1),
                n_notes=len(vals),
            )
        )

    mean_dev = round(float(np.mean(devs)), 1) if devs else None
    tol = cfg.reference_based.onset_tendency_tol_ms
    if mean_dev is None:
        tendency = "ほぼ合っている"
    elif mean_dev > tol:
        tendency = "遅れ"
    elif mean_dev < -tol:
        tendency = "早め"
    else:
        tendency = "ほぼ合っている"

    return ReferenceEvaluation(
        median_signed_cents=round(float(np.median(signed)), 1) if signed else None,
        mean_abs_cents=round(float(np.mean(abs_cents)), 1) if abs_cents else None,
        within_25c_ratio=round(float(np.mean([c <= 25 for c in abs_cents])), 2)
        if abs_cents
        else None,
        within_50c_ratio=round(float(np.mean([c <= 50 for c in abs_cents])), 2)
        if abs_cents
        else None,
        by_register=tuple(by_register),
        onset_dev_ms_mean=mean_dev,
        onset_tendency=tendency,
        comparisons=tuple(comps),
    )
