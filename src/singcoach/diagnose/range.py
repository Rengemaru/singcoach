"""音域テスト（詳細設計書 §3.4）。安定して伸ばせた音から音域を求める。"""

from __future__ import annotations

from typing import Any

import numpy as np

from singcoach.config import RangeConfig
from singcoach.errors import NoStableNotesError
from singcoach.notes import note_label
from singcoach.types import PitchTrack, RangeResult, StableSegment


def _frame_sec(track: PitchTrack) -> float:
    """フレーム間隔（秒）。times の差分から求める（hop/sr に一致）。"""
    if track.times.size < 2:
        return 0.0
    return float(np.median(np.diff(track.times)))


def analyze_range(track: PitchTrack, cfg: RangeConfig) -> RangeResult:
    """安定区間を抽出し、最低音・最高音・音域幅を返す。安定音 0 件なら例外。"""
    midi = track.midi
    times = track.times

    # 1) 有声フレームを走査し、中央値から tol を超えたら区間を切る。無声でも切る。
    raw: list[tuple[int, int]] = []
    start: int | None = None
    for i, m in enumerate(midi):
        if np.isnan(m):
            if start is not None:
                raw.append((start, i))
                start = None
            continue
        if start is None:
            start = i
        elif abs(m - float(np.nanmedian(midi[start:i]))) > cfg.stable_tol_semitones:
            raw.append((start, i))
            start = i
    if start is not None:
        raw.append((start, len(midi)))

    # 2) stable_min_sec 以上の区間だけ採用する。
    frame_sec = _frame_sec(track)
    segments: list[StableSegment] = []
    for s, e in raw:
        if (e - s) * frame_sec >= cfg.stable_min_sec:
            seg = midi[s:e]
            segments.append(
                StableSegment(
                    start_s=round(float(times[s]), 2),
                    end_s=round(float(times[e - 1]), 2),
                    median_midi=float(np.nanmedian(seg)),
                    std_cents=round(float(np.nanstd(seg) * 100), 1),
                )
            )

    if not segments:
        raise NoStableNotesError(
            "安定して伸ばした音が見つかりませんでした。各音を0.5秒以上伸ばしてください。"
        )

    lowest = min(segments, key=lambda s: s.median_midi)
    highest = max(segments, key=lambda s: s.median_midi)
    span = round(highest.median_midi - lowest.median_midi, 1)
    return RangeResult(
        lowest=lowest,
        highest=highest,
        span_semitones=span,
        stable_notes=tuple(segments),
    )


def _segment_json(seg: StableSegment) -> dict[str, Any]:
    return {
        "start_s": seg.start_s,
        "end_s": seg.end_s,
        "median_midi": round(seg.median_midi, 2),
        "std_cents": seg.std_cents,
        "note": note_label(seg.median_midi),
    }


def result_to_json(result: RangeResult) -> dict[str, Any]:
    """評価結果を出力用 JSON（スキーマ準拠）に変換する。"""
    return {
        "test": "range",
        "lowest_stable": _segment_json(result.lowest),
        "highest_stable": _segment_json(result.highest),
        "span_semitones": result.span_semitones,
        "stable_notes": [_segment_json(s) for s in result.stable_notes],
    }
