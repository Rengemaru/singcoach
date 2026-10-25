"""io.load のテスト（UT-IO-01〜03）。"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from singcoach.errors import AudioLoadError
from singcoach.io import load
from tests.fixtures import synth

SR = 22050


def test_load_resamples_to_22050(tmp_path: Path) -> None:
    """UT-IO-01: 22.05kHz 以外の wav が 22.05kHz モノラルに変換される。"""
    src = tmp_path / "a.wav"
    # 44.1kHz で A3 の持続音を書き出す
    t = np.arange(int(1.0 * 44100)) / 44100
    sig = 0.5 * np.sin(2 * np.pi * 220.0 * t).astype(np.float32)
    sf.write(src, sig, 44100)

    audio = load(src, SR)

    assert audio.sr == SR
    assert audio.samples.ndim == 1
    assert abs(audio.duration_s - 1.0) < 0.05


def test_load_missing_path_raises(tmp_path: Path) -> None:
    """UT-IO-02: 存在しないパスは AudioLoadError。"""
    with pytest.raises(AudioLoadError):
        load(tmp_path / "does_not_exist.wav", SR)


def test_load_m4a(tmp_path: Path) -> None:
    """UT-IO-03: m4a を読み込める（ffmpeg が無ければ skip）。"""
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg が無い環境ではスキップ")
    wav = tmp_path / "a.wav"
    m4a = tmp_path / "a.m4a"
    sf.write(wav, synth.tone(np.full(int(1.0 * SR), 57.0)), SR)
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav), str(m4a)],
        check=True,
        capture_output=True,
    )

    audio = load(m4a, SR)

    assert audio.sr == SR
    assert audio.samples.size > 0
