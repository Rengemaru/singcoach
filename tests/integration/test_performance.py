"""性能テスト（PT-01）。既定では除外（@pytest.mark.slow）。"""

from __future__ import annotations

import time

import numpy as np
import pytest

from singcoach.config import load_config
from singcoach.diagnose.breaks import analyze_break
from singcoach.features.pitch import extract_pitch
from singcoach.types import Audio
from tests.fixtures import synth

SR = 22050


@pytest.mark.slow
def test_break_5min_under_60s() -> None:
    """PT-01: 5 分の合成音の break 解析が M5 で 60 秒以内。"""
    cfg = load_config()
    sig = synth.glide(45, 69, 300.0)
    audio = Audio(samples=np.asarray(sig, dtype=np.float32), sr=SR, source=None)

    t0 = time.perf_counter()
    track = extract_pitch(audio, cfg.pitch)
    analyze_break(audio, track, cfg.diagnose_break)
    elapsed = time.perf_counter() - t0

    assert elapsed < 60.0, f"{elapsed:.1f}s かかった"
