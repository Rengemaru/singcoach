"""基準あり評価の JSON 統合（#36）。IT-RB-01 のうちスキーマ適合＋実値化を単体で検証。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np

from singcoach.config import load_config
from singcoach.evaluate.reference_based import (
    evaluate_reference_based,
    integrate_reference,
)
from singcoach.evaluate.reference_free import build_evaluation
from singcoach.features.metrics import onset_times
from singcoach.features.pitch import extract_pitch
from singcoach.preprocess.align import align
from singcoach.preprocess.octave import estimate_key_offset_semitones
from singcoach.reference.register import notes_from_pitch
from singcoach.types import Audio, Reference
from tests.fixtures import synth

CFG = load_config()
SCHEMA = json.loads(
    (Path(__file__).resolve().parents[2] / "schemas" / "evaluation.schema.json").read_text()
)
NOTES = [57, 60, 64]


def _audio(sig: synth.Signal) -> Audio:
    return Audio(samples=sig, sr=synth.SR, source=None)


def _session() -> dict[str, Any]:
    return {
        "id": "t",
        "recorded_at": "2026-11-11T00:00:00",
        "mode": "cover",
        "song": None,
        "recording": {"environment": "home", "mic": None, "separation": {"applied": False}},
    }


def _reference(ref_sig: synth.Signal) -> Reference:
    track = extract_pitch(_audio(ref_sig), CFG.pitch)
    rb = CFG.reference_based
    onsets = onset_times(
        _audio(ref_sig), rb.onset_rms_frame_length, rb.onset_rms_floor_ratio, CFG.audio.hop
    )
    return Reference(
        song_id="t_t",
        title="テスト曲",
        artist="歌手",
        pitch=track,
        notes=notes_from_pitch(track, CFG.reference),
        onsets_s=onsets,
        chroma_path=Path("x"),
    )


def test_reference_free_is_schema_valid_and_null() -> None:
    """後方互換: --song なし相当の評価は song/rhythm が null でもスキーマ適合。"""
    _, take = synth.reference_pair(NOTES, dur=0.6, gap=0.2)
    track = extract_pitch(_audio(take), CFG.pitch)
    ev = build_evaluation(_audio(take), track, CFG, session=_session())

    jsonschema.validate(ev, SCHEMA)
    assert ev["session"]["song"] is None
    assert ev["summary"]["rhythm"] is None


def test_integrated_evaluation_fills_reference_fields() -> None:
    """基準ありの統合でフィールドが実値になり、スキーマにも適合する。"""
    _, take = synth.reference_pair(NOTES, dur=0.6, gap=0.2)
    user_sig = synth.shift_cents(take, -30.0)

    reference = _reference(take)
    user = extract_pitch(_audio(user_sig), CFG.pitch)
    a = align(_audio(take), _audio(user_sig), CFG.align)
    offset = estimate_key_offset_semitones(user, reference.pitch)
    ref_eval = evaluate_reference_based(_audio(user_sig), user, reference, a, offset, CFG)

    ev = build_evaluation(_audio(user_sig), user, CFG, session=_session())
    ev = integrate_reference(ev, ref_eval, reference, a, offset, separation_applied=True)

    jsonschema.validate(ev, SCHEMA)
    assert ev["session"]["song"]["title"] == "テスト曲"
    assert ev["session"]["song"]["key_offset_semitones"] == 0
    assert ev["session"]["recording"]["separation"]["applied"] is True
    assert ev["summary"]["rhythm"]["tendency"] in {"遅れ", "早め", "ほぼ合っている"}
    assert abs(ev["summary"]["pitch"]["median_signed_cents"] - (-30.0)) < 8.0
    assert len(ev["summary"]["pitch"]["by_register"]) >= 1
    assert all(np.isfinite(r["median_signed_cents"]) for r in ev["summary"]["pitch"]["by_register"])
