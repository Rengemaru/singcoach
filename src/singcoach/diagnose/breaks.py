"""換声点テスト（詳細設計書 §3.5）。グライド中の跳び・途切れ・声質変化を検出する。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import librosa
import numpy as np
import numpy.typing as npt

from singcoach.config import BreakConfig
from singcoach.features.voice import hnr_mean
from singcoach.notes import note_label
from singcoach.types import Audio, BreakEvent, BreakResult, PitchTrack

OCTAVE_CENTS = 1200
ROUGHNESS_MIN_VOICED = 30  # 滑らかさを出すのに必要な最小有声フレーム数
ROUGHNESS_WINDOW_SEC = 0.25  # 滑らかさ算出の移動中央値窓


@dataclass
class _Candidate:
    """統合前の跳び・途切れ候補。i は代表フレーム番号。"""

    i: int
    type: Literal["jump", "gap"]
    from_midi: float
    to_midi: float
    gap_ms: int | None


def _frame_sec(track: PitchTrack) -> float:
    if track.times.size < 2:
        return 0.0
    return float(np.median(np.diff(track.times)))


def _detect_jumps(midi: npt.NDArray[np.float64], cfg: BreakConfig) -> list[_Candidate]:
    """連続する有声フレーム間の急な跳びを候補にする。"""
    out: list[_Candidate] = []
    for i in range(1, len(midi)):
        a, b = midi[i - 1], midi[i]
        if np.isnan(a) or np.isnan(b):
            continue
        if abs(b - a) >= cfg.jump_semitones_per_frame:
            out.append(
                _Candidate(i=i, type="jump", from_midi=float(a), to_midi=float(b), gap_ms=None)
            )
    return out


def _detect_gaps(
    midi: npt.NDArray[np.float64],
    audio: Audio,
    hop: int,
    frame_sec: float,
    cfg: BreakConfig,
) -> list[_Candidate]:
    """短い途切れを音量の落ち込みで検出する（pyin は短い無音を補間するため）。"""
    rms = librosa.feature.rms(y=audio.samples, frame_length=cfg.rms_frame_length, hop_length=hop)[
        0
    ][: len(midi)]
    db = librosa.amplitude_to_db(rms, ref=np.max)

    voiced_idx = np.where(~np.isnan(midi))[0]
    if voiced_idx.size == 0:
        return []
    lo_i, hi_i = int(voiced_idx[0]), int(voiced_idx[-1])

    win = int(cfg.local_window_sec / frame_sec)
    local = np.array([np.median(db[max(0, k - win) : k + win]) for k in range(len(db))])
    dip = db < local - cfg.drop_db
    dip[:lo_i] = False
    dip[hi_i:] = False

    out: list[_Candidate] = []
    k = lo_i
    while k < hi_i:
        if not dip[k]:
            k += 1
            continue
        j = k
        while j < hi_i and dip[j]:
            j += 1
        gap_sec = (j - k) * frame_sec
        if cfg.gap_min_sec <= gap_sec <= cfg.gap_max_sec:
            before = midi[max(lo_i, k - 5) : k]
            after = midi[j : j + 5]
            a = float(np.nanmedian(before)) if np.any(~np.isnan(before)) else np.nan
            b = float(np.nanmedian(after)) if np.any(~np.isnan(after)) else np.nan
            if not (np.isnan(a) or np.isnan(b)):
                out.append(
                    _Candidate(
                        i=j, type="gap", from_midi=a, to_midi=b, gap_ms=round(gap_sec * 1000)
                    )
                )
        k = j
    return out


def _merge(cands: list[_Candidate], frame_sec: float, cfg: BreakConfig) -> list[_Candidate]:
    """時刻順に並べ、merge_within_sec 以内の候補は先頭 1 件に統合する。"""
    cands.sort(key=lambda c: c.i)
    merged: list[_Candidate] = []
    for c in cands:
        if merged and (c.i - merged[-1].i) * frame_sec < cfg.merge_within_sec:
            continue
        merged.append(c)
    return merged


def roughness_cents(midi: npt.NDArray[np.float64], frame_sec: float) -> float | None:
    """グライドの滑らかさ: 約 0.25 秒の移動中央値からの残差の標準偏差（セント）。"""
    v = midi[~np.isnan(midi)]
    if v.size < ROUGHNESS_MIN_VOICED:
        return None
    k = max(3, int(ROUGHNESS_WINDOW_SEC / frame_sec) | 1)  # 奇数にする
    pad = k // 2
    padded = np.pad(v, pad, mode="edge")
    smooth = np.array([np.median(padded[i : i + k]) for i in range(v.size)])
    return round(float(np.std(v - smooth) * 100), 1)


def analyze_break(audio: Audio, track: PitchTrack, cfg: BreakConfig) -> BreakResult:
    """跳び・途切れイベントとグライドの滑らかさを求める。"""
    midi = track.midi
    frame_sec = _frame_sec(track)

    cands = _detect_jumps(midi, cfg) + _detect_gaps(midi, audio, track.hop, frame_sec, cfg)
    merged = _merge(cands, frame_sec, cfg)

    tol = cfg.octave_error_tolerance_cents
    events: list[BreakEvent] = []
    for c in merged:
        t = float(track.times[c.i])
        jump_cents = round((c.to_midi - c.from_midi) * 100)
        events.append(
            BreakEvent(
                time_s=round(t, 2),
                type=c.type,
                direction="up" if c.to_midi > c.from_midi else "down",
                from_midi=c.from_midi,
                to_midi=c.to_midi,
                jump_cents=jump_cents,
                gap_ms=c.gap_ms,
                hnr_before_db=hnr_mean(audio, t - cfg.hnr_window_sec, t),
                hnr_after_db=hnr_mean(audio, t, t + cfg.hnr_window_sec),
                octave_error_suspected=abs(abs(jump_cents) - OCTAVE_CENTS) <= tol,
            )
        )

    return BreakResult(roughness_cents=roughness_cents(midi, frame_sec), events=tuple(events))


def _event_json(e: BreakEvent) -> dict[str, Any]:
    return {
        "time_s": e.time_s,
        "type": e.type,
        "direction": e.direction,
        "from_note": note_label(e.from_midi),
        "to_note": note_label(e.to_midi),
        "jump_cents": e.jump_cents,
        "gap_ms": e.gap_ms,
        "hnr_before_db": e.hnr_before_db,
        "hnr_after_db": e.hnr_after_db,
        "octave_error_suspected": e.octave_error_suspected,
    }


def result_to_json(result: BreakResult) -> dict[str, Any]:
    """評価結果を出力用 JSON（スキーマ準拠）に変換する。"""
    return {
        "test": "break",
        "roughness_cents": result.roughness_cents,
        "events": [_event_json(e) for e in result.events],
    }
