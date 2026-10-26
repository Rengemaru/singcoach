"""評価JSONの間引き（compact_for_llm）のテスト（#22）。"""

from __future__ import annotations

import json

from singcoach.llm import compact_for_llm

EVAL = {
    "schema_version": "1.0",
    "session": {
        "id": "s1",
        "recorded_at": "2026-10-26T20:00:00",
        "mode": "free",
        "recording": {"environment": "car", "mic": "phone"},
    },
    "reliability": {"overall": 0.5},
    "summary": {"pitch": {"mean_abs_cents": 24.0}},
    "segments": [
        {"id": "seg_00", "confidence": 0.9, "notable_notes": [{"t": 1}, {"t": 2}, {"t": 3}]},
        {"id": "seg_01", "confidence": 0.3, "notable_notes": [{"t": 4}, {"t": 5}]},
    ],
    "history": {"same_environment_sessions": 0, "trend": {}},
}


def test_compact_drops_low_confidence_and_caps_notable() -> None:
    c = compact_for_llm(EVAL, max_notable_per_segment=2, min_confidence=0.6)

    # 高信頼の区間だけ残る
    assert [s["id"] for s in c["segments"]] == ["seg_00"]
    # notable_notes は上限まで
    assert len(c["segments"][0]["notable_notes"]) == 2
    # 全体/低信頼の件数は保持
    assert c["segments_total"] == 2
    assert c["segments_low_confidence"] == 1


def test_compact_keeps_summary_and_slims_session() -> None:
    c = compact_for_llm(EVAL, max_notable_per_segment=2, min_confidence=0.6)
    assert c["summary"]["pitch"]["mean_abs_cents"] == 24.0
    assert c["session"]["environment"] == "car"
    assert "recording" not in c["session"]        # 重い入れ子は落とす


def test_compact_is_smaller() -> None:
    full = len(json.dumps(EVAL))
    small = len(json.dumps(compact_for_llm(EVAL, max_notable_per_segment=1, min_confidence=0.6)))
    assert small < full
