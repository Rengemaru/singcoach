"""MIDI ノート番号から音名ラベルへの変換（出力とグラフで共用する葉モジュール）。"""

from __future__ import annotations

import librosa


def note_label(midi: float) -> str:
    """MIDI 値を「最寄り半音 + セント」のラベルにする。例: 57.5 → "A3(+50c)"。"""
    nearest = int(round(midi))
    cents = (midi - nearest) * 100
    name = librosa.midi_to_note(nearest, unicode=False)
    return f"{name}({cents:+.0f}c)"
