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
from typing import Any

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
    signed_cents: float | None  # 利用者 - 基準（オクターブ補正後）。無声/対象外なら None
    user_onset_s: float | None
    onset_dev_ms: float | None  # プラス = 遅れ
    excluded: str | None = None  # 対象外の理由（"stall" | "octave" | None）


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
    n_excluded_stall: int = 0  # 間奏などで対応窓が潰れ対象外にした音数
    n_excluded_octave: int = 0  # オクターブ曖昧で対象外にした音数


def _octave_artifact(signed: float, tol: float) -> bool:
    """セント差が 1200 の整数倍（±tol）に近いか（オクターブ誤り/倍音誤りの疑い）。"""
    k = round(abs(signed) / 1200.0)
    return k >= 1 and abs(abs(signed) - 1200.0 * k) <= tol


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
        ref_dur = note.offset_s - note.onset_s
        um = _median_user_midi(user, u0, u1)
        signed = (
            round((um - key_offset_semitones - note.midi) * 100.0, 1) if um is not None else None
        )

        # 対象外判定（NFR-05）:
        #  stall  = 間奏などで対応窓が潰れた（利用者がその音を歌っていない）
        #  octave = セント差が 1200 の整数倍近傍（オクターブ/倍音の誤り。音程誤差として扱わない）
        excluded: str | None = None
        window = u1 - u0
        # 窓が潰れる=間奏で利用者停止 / 窓が過大=基準側停止。どちらも対象外。
        too_small = window < rb.min_user_window_ratio * ref_dur
        too_large = window > rb.max_user_window_ratio * ref_dur
        if ref_dur > 0 and (too_small or too_large):
            excluded = "stall"
        elif signed is not None and _octave_artifact(signed, rb.octave_artifact_tol_cents):
            excluded = "octave"
        if excluded is not None:
            signed = None  # 集計に含めない

        # リズム: 音符に最も近い基準 RMS onset を基準拍とし、同方式の利用者 onset と比べる。
        ref_onset = _nearest_onset(reference.onsets_s, note.onset_s, window_s)
        u_onset = (
            _nearest_onset(user_onsets, ref_onset, window_s) if ref_onset is not None else None
        )
        dev = (
            round((u_onset - ref_onset) * 1000.0, 1)
            if (u_onset is not None and ref_onset is not None and excluded != "stall")
            else None
        )

        comps.append(
            NoteComparison(
                ref_onset_s=note.onset_s,
                ref_midi=note.midi,
                signed_cents=signed,
                user_onset_s=u_onset,
                onset_dev_ms=dev,
                excluded=excluded,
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
        n_excluded_stall=sum(1 for c in comps if c.excluded == "stall"),
        n_excluded_octave=sum(1 for c in comps if c.excluded == "octave"),
    )


def _tempo_ratio(alignment: Alignment) -> float | None:
    """利用者／原曲の全体尺の比（1.0 で同テンポ、>1 で利用者が長い=遅い）。"""
    if alignment.warp_ref_s.size == 0 or alignment.warp_ref_s[-1] <= 0:
        return None
    return round(float(alignment.warp_user_s[-1] / alignment.warp_ref_s[-1]), 3)


def integrate_reference(
    evaluation: dict[str, Any],
    ref_eval: ReferenceEvaluation,
    reference: Reference,
    alignment: Alignment,
    key_offset_semitones: int,
    *,
    separation_applied: bool,
) -> dict[str, Any]:
    """基準なし評価 JSON に基準ありの計測値を埋めて返す（FR-AN-06, FR-AN-07）。

    原曲比較のある項目（pitch の基準比較・by_register・rhythm）を実値にし、
    session.song と recording.separation、整合失敗の警告（NFR-05）を記録する。
    基準なし評価との後方互換のため、呼ばれなければ各フィールドは null のまま。
    """
    pitch = evaluation["summary"]["pitch"]
    pitch["mean_abs_cents"] = ref_eval.mean_abs_cents
    pitch["median_signed_cents"] = ref_eval.median_signed_cents
    pitch["within_25c_ratio"] = ref_eval.within_25c_ratio
    pitch["within_50c_ratio"] = ref_eval.within_50c_ratio
    pitch["by_register"] = [
        {
            "range": r.range,
            "median_signed_cents": r.median_signed_cents,
            "mean_abs_cents": r.mean_abs_cents,
            "n_notes": r.n_notes,
        }
        for r in ref_eval.by_register
    ]

    evaluation["summary"]["rhythm"] = {
        "onset_dev_ms_mean": ref_eval.onset_dev_ms_mean,
        "tendency": ref_eval.onset_tendency,
    }

    evaluation["session"]["song"] = {
        "song_id": reference.song_id,
        "title": reference.title,
        "artist": reference.artist,
        "key_offset_semitones": key_offset_semitones,
        "key_offset_source": "auto",
        "tempo_ratio": _tempo_ratio(alignment),
    }
    evaluation["session"]["recording"]["separation"] = {"applied": separation_applied}

    if not alignment.reliable:
        # 整合に失敗した録音は評価対象外である旨を必ず出す（NFR-05）。
        evaluation["reliability"]["warnings"].append(
            "時間合わせの信頼度が低く、基準ありの音程・リズムは参考値です"
        )
    # 対象外にした音を理由付きで必ず出す（NFR-05）。
    if ref_eval.n_excluded_stall:
        evaluation["reliability"]["warnings"].append(
            f"{ref_eval.n_excluded_stall}音を評価対象外（間奏など利用者が歌っていない区間）"
        )
    if ref_eval.n_excluded_octave:
        evaluation["reliability"]["warnings"].append(
            f"{ref_eval.n_excluded_octave}音を評価対象外（オクターブ/倍音の曖昧さ）"
        )

    return evaluation
