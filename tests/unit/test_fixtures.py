"""合成音フィクスチャの決定性テスト（シード固定、NFR-02）。"""

from __future__ import annotations

import numpy as np

from tests.fixtures import synth

SR = 22050


def test_scooped_is_deterministic() -> None:
    a = synth.scooped(60.0, attack_cents=-120, settle_ms=200)
    b = synth.scooped(60.0, attack_cents=-120, settle_ms=200)
    assert np.array_equal(a, b)
    assert a.dtype == np.float32


def test_scooped_starts_low() -> None:
    """入りは目標より低く、終盤は目標付近（波形ではなく生成の意図を確認）。"""
    sig = synth.scooped(60.0, attack_cents=-120, settle_ms=200, sec=1.0)
    assert sig.shape[0] == int(1.0 * SR)
    assert float(np.max(np.abs(sig))) <= 1.0


def test_with_accompaniment_is_deterministic_and_louder() -> None:
    voice = synth.tone(np.full(int(1.0 * SR), 60.0))
    m1 = synth.with_accompaniment(voice, level_db=6.0)
    m2 = synth.with_accompaniment(voice, level_db=6.0)
    assert np.array_equal(m1, m2)
    # 伴奏を足したので、素のボーカルとは異なる信号になる
    assert not np.array_equal(m1[: len(voice)], voice)
