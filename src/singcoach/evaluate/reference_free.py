"""基準なし評価の集約と評価JSON生成（詳細設計書 §4.2, §4.3, FR-AN-05, FR-FB-01）。

基準（原曲）が無いので、音程は「最寄り半音からのズレ（自己音程）」として測る。
原曲との比較が要るフィールド（ref_*, dynamics_contour_corr, rhythm, key比較）は null。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from singcoach.config import Config
from singcoach.evaluate.segment import Phrase, confidence, split_phrases
from singcoach.features.metrics import (
    Vibrato,
    detect_vibrato,
    dynamics_range_db,
    is_scooped,
    note_metrics,
)
from singcoach.features.voice import hnr_mean
from singcoach.notes import note_label
from singcoach.types import Audio, PitchTrack

SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class Note:
    start_s: float
    end_s: float
    median_midi: float
    nearest_midi: int
    mean_cents: float        # 最寄り半音からの符号つきズレ
    attack_cents: float
    settle_ms: float | None
    stability_std_cents: float
    vibrato: Vibrato | None
    phrase_index: int

    @property
    def dur_s(self) -> float:
        return self.end_s - self.start_s


def _frame_sec(track: PitchTrack) -> float:
    if track.times.size < 2:
        return 0.0
    return float(np.median(np.diff(track.times)))


def _stable_runs(
    midi: npt.NDArray[np.float64], tol: float, min_frames: int
) -> list[tuple[int, int]]:
    """中央値から tol を超えたら区切る安定区間（range と同じ走査）。"""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, m in enumerate(midi):
        if np.isnan(m):
            if start is not None:
                runs.append((start, i))
                start = None
            continue
        if start is None:
            start = i
        elif abs(m - float(np.nanmedian(midi[start:i]))) > tol:
            runs.append((start, i))
            start = i
    if start is not None:
        runs.append((start, len(midi)))
    return [(s, e) for s, e in runs if (e - s) >= min_frames]


def _phrase_of(start_frame: int, phrases: list[Phrase]) -> int:
    for idx, p in enumerate(phrases):
        if p.start_frame <= start_frame <= p.end_frame:
            return idx
    return -1


def extract_notes(
    audio: Audio, track: PitchTrack, phrases: list[Phrase], cfg: Config
) -> list[Note]:
    """安定音を抽出し、最寄り半音からのズレと入り・ビブラートを付ける。"""
    rf = cfg.reference_free
    frame_sec = _frame_sec(track)
    min_frames = max(1, int(rf.note_min_sec / frame_sec)) if frame_sec > 0 else 1
    runs = _stable_runs(track.midi, rf.note_tol_semitones, min_frames)

    notes: list[Note] = []
    for s, e in runs:
        times = track.times[s:e]
        midi = track.midi[s:e]
        voiced = midi[~np.isnan(midi)]
        if voiced.size == 0:
            continue
        median_midi = float(np.median(voiced))
        nearest = int(round(median_midi))
        nm = note_metrics(times[~np.isnan(midi)], voiced, rf)
        start_s = float(times[0])
        end_s = float(times[-1])
        vib = detect_vibrato(audio, start_s, end_s, cfg.pitch, rf)
        notes.append(
            Note(
                start_s=round(start_s, 2),
                end_s=round(end_s, 2),
                median_midi=median_midi,
                nearest_midi=nearest,
                mean_cents=round((median_midi - nearest) * 100.0, 1),
                attack_cents=nm.attack_cents,
                settle_ms=nm.settle_ms,
                stability_std_cents=nm.stability_std_cents,
                vibrato=vib,
                phrase_index=_phrase_of(s, phrases),
            )
        )
    return notes


def _register(midi: int) -> str:
    octave = midi // 12 - 1
    return f"C{octave}-B{octave}"


def _summary(audio: Audio, notes: list[Note], cfg: Config) -> dict[str, Any]:
    rf = cfg.reference_free
    abs_cents = [abs(n.mean_cents) for n in notes]
    signed = [n.mean_cents for n in notes]

    by_register: list[dict[str, Any]] = []
    regs: dict[str, list[Note]] = {}
    for n in notes:
        regs.setdefault(_register(n.nearest_midi), []).append(n)
    for reg, ns in sorted(regs.items()):
        by_register.append(
            {
                "range": reg,
                "median_signed_cents": round(float(np.median([x.mean_cents for x in ns])), 1),
                "mean_abs_cents": round(float(np.mean([abs(x.mean_cents) for x in ns])), 1),
                "n_notes": len(ns),
            }
        )

    long_notes = [n for n in notes if n.dur_s >= rf.vibrato_min_note_sec]
    with_vib = [n for n in long_notes if n.vibrato is not None]
    vib_rates = [n.vibrato.rate_hz for n in notes if n.vibrato is not None]
    vib_extents = [n.vibrato.extent_cents for n in notes if n.vibrato is not None]

    scoops = [n for n in notes if is_scooped(n.attack_cents, n.dur_s, rf)]

    # HNR はノートごとに測って平均（無声除外で None のものは除く）
    hnrs = [h for n in notes if (h := hnr_mean(audio, n.start_s, n.end_s)) is not None]

    return {
        "pitch": {
            "mean_abs_cents": round(float(np.mean(abs_cents)), 1) if abs_cents else None,
            "median_signed_cents": round(float(np.median(signed)), 1) if signed else None,
            "within_25c_ratio": round(float(np.mean([c <= 25 for c in abs_cents])), 2)
            if abs_cents
            else None,
            "within_50c_ratio": round(float(np.mean([c <= 50 for c in abs_cents])), 2)
            if abs_cents
            else None,
            "scoop_ratio": round(len(scoops) / len(notes), 2) if notes else None,
            "by_register": by_register,
        },
        "expression": {
            "vibrato_on_long_notes_ratio": round(len(with_vib) / len(long_notes), 2)
            if long_notes
            else None,
            "ref_vibrato_on_long_notes_ratio": None,     # 基準あり評価で埋める
            "vibrato_rate_hz_mean": round(float(np.mean(vib_rates)), 1) if vib_rates else None,
            "vibrato_extent_cents_mean": round(float(np.mean(vib_extents)), 1)
            if vib_extents
            else None,
            "dynamics_range_db": dynamics_range_db(audio, rf, cfg.audio.hop),
            "ref_dynamics_range_db": None,
            "dynamics_contour_corr": None,
        },
        "rhythm": None,            # 基準なしでは発音タイミングのずれは測れない
        "voice_quality": {
            "hnr_db_mean": round(float(np.mean(hnrs)), 1) if hnrs else None,
            "jitter_local_pct": None,           # フェーズ5
            "shimmer_local_pct": None,
            "singer_formant_band_ratio_db": None,
            "comparable_baseline": None,        # CLI が録音環境を入れる
        },
    }


def _segments(
    track: PitchTrack, audio: Audio, phrases: list[Phrase], notes: list[Note], cfg: Config
) -> tuple[list[dict[str, Any]], list[str]]:
    segs: list[dict[str, Any]] = []
    low_conf: list[str] = []
    for idx, p in enumerate(phrases):
        seg_id = f"seg_{idx:02d}"
        conf = confidence(track, audio, p, cfg.evaluate)
        if conf < cfg.evaluate.min_confidence:
            low_conf.append(seg_id)
        p_notes = [n for n in notes if n.phrase_index == idx]
        p_abs = [abs(n.mean_cents) for n in p_notes]
        notable = sorted(p_notes, key=lambda n: abs(n.mean_cents), reverse=True)[
            : cfg.evaluate.notable_notes_per_segment
        ]
        segs.append(
            {
                "id": seg_id,
                "label": None,
                "start_s": round(p.start_s, 2),
                "end_s": round(p.end_s, 2),
                "lyric": None,
                "confidence": conf,
                "pitch_mean_abs_cents": round(float(np.mean(p_abs)), 1) if p_abs else None,
                "notable_notes": [_notable_json(n) for n in notable],
            }
        )
    return segs, low_conf


def _notable_json(n: Note) -> dict[str, Any]:
    return {
        "t": n.start_s,
        "target": note_label(float(n.nearest_midi)),
        "dur_s": round(n.dur_s, 2),
        "mean_cents": n.mean_cents,
        "attack_cents": n.attack_cents,
        "settle_ms": n.settle_ms,
        "stability_std_cents": n.stability_std_cents,
        "onset_dev_ms": None,       # 基準なしでは測れない
        "vibrato": {"rate_hz": n.vibrato.rate_hz, "extent_cents": n.vibrato.extent_cents}
        if n.vibrato
        else None,
    }


def _reliability(
    track: PitchTrack, audio: Audio, phrases: list[Phrase], low_conf: list[str], cfg: Config
) -> dict[str, Any]:
    voiced = ~np.isnan(track.midi)
    coverage = round(float(np.mean(voiced)), 2) if voiced.size else 0.0
    confs = [confidence(track, audio, p, cfg.evaluate) for p in phrases]
    overall = round(float(np.mean(confs)) * coverage, 2) if confs else 0.0
    warnings = [f"{s}: 信頼度が低い区間（評価対象外）" for s in low_conf]
    return {
        "overall": overall,
        "voiced_frame_coverage": coverage,
        "low_confidence_segments": low_conf,
        "warnings": warnings,
    }


def build_evaluation(
    audio: Audio,
    track: PitchTrack,
    cfg: Config,
    *,
    session: dict[str, Any],
    history: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """基準なし評価の完全な評価JSON（dict）を組み立てる。スキーマ検証は呼び出し側で行う。"""
    phrases = split_phrases(track, cfg.evaluate)
    notes = extract_notes(audio, track, phrases, cfg)

    summary = _summary(audio, notes, cfg)
    # comparable_baseline に録音環境を入れる
    env = session.get("recording", {}).get("environment")
    summary["voice_quality"]["comparable_baseline"] = env

    segs, low_conf = _segments(track, audio, phrases, notes, cfg)
    reliability = _reliability(track, audio, phrases, low_conf, cfg)

    return {
        "schema_version": SCHEMA_VERSION,
        "session": session,
        "reliability": reliability,
        "summary": summary,
        "segments": segs,
        "history": history or {"same_environment_sessions": 0, "trend": {}},
    }
