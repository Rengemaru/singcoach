"""Markdown レポートのテスト。"""

from __future__ import annotations

from singcoach.llm import FeedbackResult
from singcoach.report.markdown import render_fallback, render_feedback

EVAL = {
    "session": {"id": "s1", "recording": {"environment": "car"}},
    "reliability": {"overall": 0.8},
    "summary": {
        "pitch": {
            "mean_abs_cents": 31.5,
            "median_signed_cents": -12.0,
            "within_25c_ratio": 0.58,
            "scoop_ratio": 0.4,
        }
    },
}


def test_render_feedback_includes_text_and_warnings() -> None:
    result = FeedbackResult(text="総評: よい", warnings=("根拠不明の数値: 999 Hz",))
    md = render_feedback(EVAL, result)
    assert "総評: よい" in md
    assert "999 Hz" in md
    assert "car" in md


def test_render_fallback_lists_metrics() -> None:
    md = render_fallback(EVAL)
    assert "LLM を利用できなかった" in md
    assert "31.5" in md
