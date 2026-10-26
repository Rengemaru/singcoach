"""履歴DBのテスト（UT-ST-01 ほか）。"""

from __future__ import annotations

from pathlib import Path

from singcoach.store import SessionRecord, connect, flatten_metrics, save_session, trend


def _rec(sid: str, env: str, at: str) -> SessionRecord:
    return SessionRecord(
        id=sid,
        recorded_at=at,
        mode="free",
        environment=env,
        song_title=None,
        evaluation_path=f"sessions/{sid}/evaluation.json",
        reliability=0.8,
    )


def test_trend_excludes_other_environments(tmp_path: Path) -> None:
    """UT-ST-01: 環境の異なるセッションが推移集計に混ざらない。"""
    conn = connect(tmp_path / "h.sqlite")
    save_session(conn, _rec("s1", "car", "2026-10-01T10:00:00"), {"pitch.mean_abs_cents": 40.0})
    save_session(conn, _rec("s2", "car", "2026-10-08T10:00:00"), {"pitch.mean_abs_cents": 35.0})
    save_session(conn, _rec("s3", "karaoke", "2026-10-05T10:00:00"), {"pitch.mean_abs_cents": 99.0})

    car = trend(conn, "pitch.mean_abs_cents", "car")

    assert [v for _, v in car] == [40.0, 35.0]        # car のみ、古い順
    assert all("karaoke" not in sid for sid, _ in car)


def test_save_is_idempotent(tmp_path: Path) -> None:
    """同じ id で再保存すると上書きされる（重複しない）。"""
    conn = connect(tmp_path / "h.sqlite")
    save_session(conn, _rec("s1", "car", "2026-10-01T10:00:00"), {"pitch.mean_abs_cents": 40.0})
    save_session(conn, _rec("s1", "car", "2026-10-01T10:00:00"), {"pitch.mean_abs_cents": 30.0})

    assert [v for _, v in trend(conn, "pitch.mean_abs_cents", "car")] == [30.0]


def test_flatten_metrics_drops_nulls() -> None:
    evaluation = {
        "summary": {
            "pitch": {"mean_abs_cents": 31.5, "median_signed_cents": None, "scoop_ratio": 0.4},
            "expression": {"dynamics_range_db": 9.5},
            "voice_quality": {"hnr_db_mean": None},
        }
    }
    m = flatten_metrics(evaluation)
    assert m["pitch.mean_abs_cents"] == 31.5
    assert m["expression.dynamics_range_db"] == 9.5
    assert "pitch.median_signed_cents" not in m   # null は除外
    assert "voice_quality.hnr_db_mean" not in m
