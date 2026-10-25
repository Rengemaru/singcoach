"""ピッチ曲線のグラフ出力（詳細設計書 §3.6）。"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence
from pathlib import Path

import librosa
import matplotlib
import numpy as np

from singcoach.types import BreakEvent, PitchTrack, StableSegment

matplotlib.use("Agg")  # 画面を使わずファイル出力する
import matplotlib.pyplot as plt  # noqa: E402

# 日本語はヒラギノを指定する（既知の落とし穴）。
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message="Glyph .* missing")
plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "sans-serif"]

_LINE = "#378ADD"
_STABLE = "#1D9E75"
_EVENT = "#E24B4A"
_OCTAVE_WARN = "#E89B3B"  # octave_error_suspected は橙


def plot_pitch(
    track: PitchTrack,
    path: Path,
    title: str,
    segments: Sequence[StableSegment] | None = None,
    events: Sequence[BreakEvent] | None = None,
) -> None:
    """ピッチ曲線に安定区間（緑帯）・イベント（赤/橙の破線）を重ねて保存する。"""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(track.times, track.midi, lw=1.2, color=_LINE)

    for s in segments or []:
        ax.axvspan(s.start_s, s.end_s, color=_STABLE, alpha=0.15)
    for e in events or []:
        color = _OCTAVE_WARN if e.octave_error_suspected else _EVENT
        ax.axvline(e.time_s, color=color, lw=1, ls="--")

    voiced = track.midi[~np.isnan(track.midi)]
    if voiced.size:
        lo = int(np.floor(voiced.min())) - 1
        hi = int(np.ceil(voiced.max())) + 1
        ticks = [m for m in range(lo, hi + 1) if m % 12 in (0, 4, 7)]  # C・E・G
        ax.set_yticks(ticks)
        ax.set_yticklabels([librosa.midi_to_note(m, unicode=False) for m in ticks])
        ax.set_ylim(lo, hi)

    ax.grid(alpha=0.3)
    ax.set_xlabel("時間 (秒)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
