"""評価JSONの組み上げとスキーマ検証（FR-FB-01, IT）。"""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import numpy as np

from singcoach.config import load_config
from singcoach.evaluate.reference_free import build_evaluation
from singcoach.features.pitch import extract_pitch
from singcoach.types import Audio
from tests.fixtures import synth

SR = 22050
SCHEMA = json.loads(
    (Path(__file__).resolve().parents[2] / "schemas" / "evaluation.schema.json").read_text()
)


def _multi_note_signal() -> np.ndarray:
    """しゃくり・ビブラート・素直な音を含む、無音区切りの歌唱風信号。"""
    parts = [
        synth.scooped(60.0, attack_cents=-120, settle_ms=200, sec=1.0),
        np.zeros(int(0.5 * SR), dtype=np.float32),
        synth.vibrato(64.0, 6.0, 40.0, 1.0),
        np.zeros(int(0.5 * SR), dtype=np.float32),
        synth.tone(np.full(int(0.8 * SR), 67.0)),
    ]
    return np.concatenate(parts).astype(np.float32)


def _build() -> dict:
    cfg = load_config()
    audio = Audio(samples=_multi_note_signal(), sr=SR, source=None)
    track = extract_pitch(audio, cfg.pitch)
    session = {
        "id": "2026-10-26_001",
        "recorded_at": "2026-10-26T20:00:00+09:00",
        "mode": "free",
        "song": None,
        "recording": {"environment": "car", "mic": "phone", "separation": {"applied": False}},
    }
    return build_evaluation(audio, track, cfg, session=session)


def test_evaluation_matches_schema() -> None:
    """IT: 組み上げた評価JSONがスキーマ検証に通る。"""
    jsonschema.validate(_build(), SCHEMA)  # 例外が出なければ合格


def test_reference_fields_are_null() -> None:
    """基準なし評価では比較系・リズムが null。"""
    data = _build()
    assert data["summary"]["rhythm"] is None
    assert data["summary"]["expression"]["ref_dynamics_range_db"] is None
    assert data["summary"]["expression"]["dynamics_contour_corr"] is None
    assert data["summary"]["voice_quality"]["jitter_local_pct"] is None


def test_self_intonation_and_segments_present() -> None:
    """自己音程（最寄り半音からのズレ）と区間が得られている。"""
    data = _build()
    assert data["summary"]["pitch"]["mean_abs_cents"] is not None
    assert len(data["segments"]) >= 2
    assert data["summary"]["voice_quality"]["comparable_baseline"] == "car"
    # 録音環境が comparable_baseline に入っている
