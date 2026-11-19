"""モジュール間でやり取りするデータ型（詳細設計書 §1.3）。

すべて frozen dataclass。ピッチは MIDI ノート番号（float、無声は NaN）、
音程差はセント、タイミングは ms（プラス＝遅れ）で統一する。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt

# numpy 配列を含む dataclass は eq=False にする。
# frozen の既定（eq=True）だと __eq__ が要素ごとに == を取り、
# 配列比較が bool にならずエラーになるため。


@dataclass(frozen=True, eq=False)
class Audio:
    samples: npt.NDArray[np.float32]  # shape (n,), -1.0〜1.0
    sr: int
    source: Path | None

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sr


@dataclass(frozen=True, eq=False)
class PitchTrack:
    times: npt.NDArray[np.float64]  # 秒
    midi: npt.NDArray[np.float64]  # NaN = 無声
    voiced_prob: npt.NDArray[np.float64]
    hop: int
    method: str  # "pyin" | "torchcrepe" | "rmvpe"


@dataclass(frozen=True)
class StableSegment:
    start_s: float
    end_s: float
    median_midi: float
    std_cents: float


@dataclass(frozen=True)
class BreakEvent:
    time_s: float
    type: Literal["jump", "gap"]
    direction: Literal["up", "down"]
    from_midi: float
    to_midi: float
    jump_cents: int
    gap_ms: int | None
    hnr_before_db: float | None
    hnr_after_db: float | None
    octave_error_suspected: bool  # |jump_cents| が 1200±許容 のとき True


@dataclass(frozen=True)
class RangeResult:
    lowest: StableSegment
    highest: StableSegment
    span_semitones: float
    stable_notes: tuple[StableSegment, ...]


@dataclass(frozen=True)
class BreakResult:
    roughness_cents: float | None
    events: tuple[BreakEvent, ...]


@dataclass(frozen=True, eq=False)
class Alignment:
    """原曲と利用者録音の時間対応（詳細設計書 §5 preprocess.align）。

    warp_ref_s / warp_user_s は昇順のワープパス上の対応時刻（秒）。
    `np.interp(t, warp_ref_s, warp_user_s)` で原曲時刻→利用者時刻の単調写像になる。
    """

    warp_ref_s: npt.NDArray[np.float64]  # 昇順の原曲時刻
    warp_user_s: npt.NDArray[np.float64]  # 対応する利用者時刻
    cost_normalized: float  # パス長で正規化した整合コスト
    reliable: bool  # 失敗検知の結果


@dataclass(frozen=True)
class NoteEvent:
    """基準（原曲）の音符。音符化したピッチ曲線の 1 音（詳細設計書 §5 reference）。"""

    onset_s: float
    offset_s: float
    midi: float  # 基準の音高（MIDI）


@dataclass(frozen=True)
class LyricLine:
    """歌詞の 1 行（LRC 由来）。time_s は原曲タイムラインの行開始時刻（FR-IN-06）。"""

    time_s: float
    text: str


@dataclass(frozen=True, eq=False)
class Reference:
    """曲ごとの基準データ（詳細設計書 §5 reference / FR-IN-03）。"""

    song_id: str  # "タイトル_アーティスト" のスラッグ
    title: str
    artist: str
    pitch: PitchTrack
    notes: tuple[NoteEvent, ...]
    onsets_s: tuple[float, ...]  # RMS 由来の発音 onset（リズム評価用。NoteEvent と同方式で揃える）
    chroma_path: Path  # 事前計算クロマ（.npy）の保存先
