"""SQLite 履歴DB（詳細設計書 §4.4, FR-HS-01/02）。

推移は録音環境（environment）が同じセッションだけで集計する。
声質指標は絶対評価できず、同一環境の自己比較にのみ使うため。
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
DEFAULT_DB_PATH = Path("db/history.sqlite")

_DDL = """
CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY,
  recorded_at TEXT NOT NULL,
  mode TEXT NOT NULL,
  environment TEXT NOT NULL,
  song_title TEXT,
  evaluation_path TEXT NOT NULL,
  reliability REAL
);
CREATE TABLE IF NOT EXISTS metrics (
  session_id TEXT REFERENCES sessions(id),
  name TEXT NOT NULL,
  value REAL,
  PRIMARY KEY (session_id, name)
);
CREATE INDEX IF NOT EXISTS idx_metrics_name ON metrics(name);
"""


@dataclass(frozen=True)
class SessionRecord:
    id: str
    recorded_at: str
    mode: str
    environment: str
    song_title: str | None
    evaluation_path: str
    reliability: float | None


def connect(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """DB に接続し、必要ならスキーマを作る（PRAGMA user_version で管理）。"""
    if str(db_path) != ":memory:":
        db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    _migrate(conn)
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if version < SCHEMA_VERSION:
        conn.executescript(_DDL)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        conn.commit()


def save_session(
    conn: sqlite3.Connection, record: SessionRecord, metrics: dict[str, float]
) -> None:
    """セッションと指標を保存する（再実行時は上書き）。"""
    conn.execute(
        "INSERT OR REPLACE INTO sessions "
        "(id, recorded_at, mode, environment, song_title, evaluation_path, reliability) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            record.id,
            record.recorded_at,
            record.mode,
            record.environment,
            record.song_title,
            record.evaluation_path,
            record.reliability,
        ),
    )
    conn.executemany(
        "INSERT OR REPLACE INTO metrics (session_id, name, value) VALUES (?, ?, ?)",
        [(record.id, name, value) for name, value in metrics.items()],
    )
    conn.commit()


def trend(
    conn: sqlite3.Connection, metric_name: str, environment: str
) -> list[tuple[str, float]]:
    """指定指標の推移を (recorded_at, value) で古い順に返す。環境が同じものだけ。"""
    rows = conn.execute(
        "SELECT s.recorded_at, m.value FROM metrics m "
        "JOIN sessions s ON s.id = m.session_id "
        "WHERE m.name = ? AND s.environment = ? "
        "ORDER BY s.recorded_at",
        (metric_name, environment),
    ).fetchall()
    return [(str(r[0]), float(r[1])) for r in rows]


# 履歴に残す指標（評価JSONの summary からフラットに抜く）
_SUMMARY_KEYS = {
    "pitch": (
        "mean_abs_cents",
        "median_signed_cents",
        "within_25c_ratio",
        "within_50c_ratio",
        "scoop_ratio",
    ),
    "expression": (
        "dynamics_range_db",
        "vibrato_on_long_notes_ratio",
        "vibrato_rate_hz_mean",
        "vibrato_extent_cents_mean",
    ),
    "voice_quality": ("hnr_db_mean",),
}


def flatten_metrics(evaluation: dict[str, Any]) -> dict[str, float]:
    """評価JSONの summary から数値指標を "section.name" 形式で抜く（null は除外）。"""
    out: dict[str, float] = {}
    summary = evaluation.get("summary", {})
    for section, keys in _SUMMARY_KEYS.items():
        block = summary.get(section) or {}
        for key in keys:
            value = block.get(key)
            if value is not None:
                out[f"{section}.{key}"] = float(value)
    return out
