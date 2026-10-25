"""区間分割と信頼度のテスト（UT-CN-01 ほか）。"""

from __future__ import annotations

import numpy as np

from singcoach.config import load_config
from singcoach.evaluate.segment import confidence, split_phrases
from singcoach.features.pitch import extract_pitch
from singcoach.types import Audio
from tests.fixtures import synth

SR = 22050


def _track(sig: np.ndarray):
    cfg = load_config()
    audio = Audio(samples=sig.astype(np.float32), sr=SR, source=None)
    return extract_pitch(audio, cfg.pitch), audio, cfg


def test_split_phrases_counts_gaps() -> None:
    """0.5 秒の無音で区切られた 3 音は 3 フレーズになる。"""
    sig = synth.steps([60, 62, 64], dur=0.8, gap=0.5)
    track, _, cfg = _track(sig)
    phrases = split_phrases(track, cfg.evaluate)
    assert len(phrases) == 3


def test_short_gap_keeps_one_phrase() -> None:
    """0.1 秒の短い無音ではフレーズは割れない（1 つ）。"""
    sig = synth.steps([60, 62], dur=0.8, gap=0.1)
    track, _, cfg = _track(sig)
    phrases = split_phrases(track, cfg.evaluate)
    assert len(phrases) == 1


def test_accompaniment_lowers_confidence() -> None:
    """UT-CN-01: 伴奏を +6dB で混ぜた区間の信頼度 < 伴奏なし。"""
    voice = synth.tone(np.full(int(1.2 * SR), 60.0))

    track_c, audio_c, cfg = _track(voice)
    clean = confidence(track_c, audio_c, split_phrases(track_c, cfg.evaluate)[0], cfg.evaluate)

    mixed = synth.with_accompaniment(voice, level_db=6.0)
    track_m, audio_m, _ = _track(mixed)
    ph_m = split_phrases(track_m, cfg.evaluate)
    assert ph_m, "伴奏入りでも有声区間はあるはず"
    noisy = confidence(track_m, audio_m, ph_m[0], cfg.evaluate)

    assert noisy < clean
