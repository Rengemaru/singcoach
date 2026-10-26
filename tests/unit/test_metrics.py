"""基準なし指標のテスト（UT-RF-01, UT-RF-02）。"""

from __future__ import annotations

import numpy as np

from singcoach.config import load_config
from singcoach.features.metrics import detect_vibrato, dynamics_range_db, note_metrics
from singcoach.features.pitch import extract_pitch
from singcoach.types import Audio
from tests.fixtures import synth

SR = 22050


def _voiced(sig: np.ndarray):
    cfg = load_config()
    track = extract_pitch(Audio(samples=sig.astype(np.float32), sr=SR, source=None), cfg.pitch)
    mask = ~np.isnan(track.midi)
    return track.times[mask], track.midi[mask], cfg


def test_scoop_attack_and_settle() -> None:
    """UT-RF-01: scooped(attack=-120c, settle=200ms) → attack -120±20, settle 200±40。"""
    times, midi, cfg = _voiced(synth.scooped(60.0, attack_cents=-120, settle_ms=200, sec=1.0))
    nm = note_metrics(times, midi, cfg.reference_free)

    assert -140 <= nm.attack_cents <= -100
    assert nm.settle_ms is not None
    assert 160 <= nm.settle_ms <= 240


def test_vibrato_rate_and_extent() -> None:
    """UT-RF-02: vibrato(6Hz, 40c) → rate 6±0.5, extent 40±8。"""
    cfg = load_config()
    audio = Audio(samples=synth.vibrato(60.0, 6.0, 40.0, 1.5), sr=SR, source=None)
    vib = detect_vibrato(audio, 0.0, 1.5, cfg.pitch, cfg.reference_free)

    assert vib is not None
    assert 5.5 <= vib.rate_hz <= 6.5
    assert 32 <= vib.extent_cents <= 48


def test_steady_note_has_no_vibrato() -> None:
    """定常音ではビブラート検出なし（誤検出しない）。"""
    cfg = load_config()
    audio = Audio(samples=synth.tone(np.full(int(1.5 * SR), 60.0)), sr=SR, source=None)
    assert detect_vibrato(audio, 0.0, 1.5, cfg.pitch, cfg.reference_free) is None


def test_dynamics_range_positive() -> None:
    """音量に起伏のある信号は dynamics_range_db > 0。"""
    cfg = load_config()
    quiet = 0.2 * synth.tone(np.full(int(0.5 * SR), 60.0))
    loud = synth.tone(np.full(int(0.5 * SR), 60.0))
    sig = np.concatenate([quiet, loud]).astype(np.float32)
    audio = Audio(samples=sig, sr=SR, source=None)
    assert dynamics_range_db(audio, cfg.reference_free, cfg.audio.hop) > 0


def test_dynamics_excludes_silence() -> None:
    """#24: 無音・休符を挟んでも dynamics が過大にならない（声のラウド差のみ）。"""
    cfg = load_config()
    loud = synth.tone(np.full(int(0.5 * SR), 60.0))
    silence = np.zeros(int(0.5 * SR), dtype=np.float32)
    quiet = 0.3 * synth.tone(np.full(int(0.5 * SR), 60.0))
    sig = np.concatenate([loud, silence, quiet]).astype(np.float32)
    audio = Audio(samples=sig, sr=SR, source=None)

    dr = dynamics_range_db(audio, cfg.reference_free, cfg.audio.hop)
    # 無音(-inf dB)に引っ張られず、ラウド差（約10dB台）に収まる
    assert 0 < dr < 30
