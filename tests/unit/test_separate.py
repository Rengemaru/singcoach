"""音源分離のテスト（UT-SEP-01 / UT-SEP-02）。

UT-SEP-02（キャッシュによる決定性）は分離バックエンドを注入して torch 無しで検証する。
UT-SEP-01（実分離でピッチが原曲曲線に近づく）は Demucs を実行するため @slow。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from singcoach.config import SeparateConfig, load_config
from singcoach.features.pitch import extract_pitch
from singcoach.preprocess.separate import separate_vocals
from singcoach.types import Audio
from tests.fixtures import synth


def _separate_cfg(cache_dir: Path) -> SeparateConfig:
    base = load_config().separate
    # 既定値を使いつつキャッシュ先だけテスト用の一時ディレクトリに向ける。
    return SeparateConfig(
        model=base.model,
        two_stems=base.two_stems,
        shifts=base.shifts,
        overlap=base.overlap,
        segment_sec=base.segment_sec,
        device=base.device,
        cache_dir=str(cache_dir),
    )


def test_cache_returns_identical_output_without_reseparation(tmp_path: Path) -> None:
    """UT-SEP-02: 同入力・同設定の 2 回目はキャッシュを返し、分離を再実行しない。"""
    voice = synth.tone(np.full(int(synth.SR * 1.0), 60.0))
    audio = Audio(samples=voice, sr=synth.SR, source=None)
    cfg = _separate_cfg(tmp_path / "cache")

    calls = {"n": 0}

    def fake_separator(a: Audio, c: SeparateConfig) -> npt.NDArray[np.float32]:
        calls["n"] += 1
        # 入力をそのまま返す（内容は本質的でない。再実行の有無だけを見る）。
        return a.samples.copy()

    first = separate_vocals(audio, cfg, separator=fake_separator)
    second = separate_vocals(audio, cfg, separator=fake_separator)

    assert calls["n"] == 1  # 2 回目はキャッシュを使い、分離を呼ばない
    np.testing.assert_array_equal(first.samples, second.samples)
    assert second.source is not None and second.source.exists()


def test_cache_key_differs_by_config(tmp_path: Path) -> None:
    """設定が変われば別キャッシュになり、分離が再実行される。"""
    audio = Audio(samples=synth.tone(np.full(int(synth.SR * 0.5), 60.0)), sr=synth.SR, source=None)
    cfg = _separate_cfg(tmp_path / "cache")
    other = SeparateConfig(**{**cfg.__dict__, "shifts": cfg.shifts + 1})

    calls = {"n": 0}

    def fake_separator(a: Audio, c: SeparateConfig) -> npt.NDArray[np.float32]:
        calls["n"] += 1
        return a.samples.copy()

    separate_vocals(audio, cfg, separator=fake_separator)
    separate_vocals(audio, other, separator=fake_separator)

    assert calls["n"] == 2  # 設定が違えばキャッシュは共有しない


@pytest.mark.slow
def test_separation_brings_pitch_closer_to_voice(tmp_path: Path) -> None:
    """UT-SEP-01: 伴奏入りを分離すると、ピッチ推定が原曲（ボーカル）曲線に近づく。"""
    cfg_all = load_config()
    curve = synth.glide(55.0, 67.0, sec=4.0)
    voice = Audio(samples=curve, sr=synth.SR, source=None)
    mixed = Audio(
        samples=synth.with_accompaniment(curve, level_db=6.0),
        sr=synth.SR,
        source=None,
    )

    separated = separate_vocals(mixed, _separate_cfg(tmp_path / "cache"))

    ref = extract_pitch(voice, cfg_all.pitch).midi
    mix_err = _median_abs_cents(extract_pitch(mixed, cfg_all.pitch).midi, ref)
    sep_err = _median_abs_cents(extract_pitch(separated, cfg_all.pitch).midi, ref)

    assert sep_err < mix_err  # 分離後のほうが原曲曲線に近い


def _median_abs_cents(est: npt.NDArray[np.float64], ref: npt.NDArray[np.float64]) -> float:
    """両方が有声なフレームでの、MIDI 差の絶対値（セント）の中央値。"""
    both = ~np.isnan(est) & ~np.isnan(ref)
    if not both.any():
        return float("inf")
    return float(np.median(np.abs(est[both] - ref[both]) * 100.0))
