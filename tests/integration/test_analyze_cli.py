"""analyze / history CLI の結合テスト。LLM は叩かない。"""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import numpy as np
import soundfile as sf
from typer.testing import CliRunner

from singcoach.cli import app
from tests.fixtures import synth

SR = 22050
SCHEMA_DIR = Path(__file__).resolve().parents[2] / "schemas"
runner = CliRunner()


def _song_wav(tmp_path: Path) -> Path:
    parts = [
        synth.scooped(60.0, attack_cents=-120, settle_ms=200, sec=1.0),
        np.zeros(int(0.5 * SR), dtype=np.float32),
        synth.vibrato(64.0, 6.0, 40.0, 1.0),
        np.zeros(int(0.5 * SR), dtype=np.float32),
        synth.tone(np.full(int(0.8 * SR), 67.0)),
    ]
    p = tmp_path / "vocal.wav"
    sf.write(p, np.concatenate(parts).astype(np.float32), SR)
    return p


def test_analyze_creates_outputs_and_db(tmp_path: Path) -> None:
    out = tmp_path / "sessions"
    db = tmp_path / "h.sqlite"
    result = runner.invoke(
        app,
        ["analyze", str(_song_wav(tmp_path)), "--env", "car", "--out", str(out), "--db", str(db)],
    )
    assert result.exit_code == 0, result.output

    session = next(d for d in out.iterdir() if d.is_dir())
    assert (session / "evaluation.json").exists()
    assert (session / "pitch.png").exists()
    assert db.exists()

    data = json.loads((session / "evaluation.json").read_text())
    schema = json.loads((SCHEMA_DIR / "evaluation.schema.json").read_text())
    jsonschema.validate(data, schema)
    assert data["session"]["recording"]["environment"] == "car"


def test_history_shows_saved_session(tmp_path: Path) -> None:
    out = tmp_path / "sessions"
    db = tmp_path / "h.sqlite"
    runner.invoke(
        app,
        ["analyze", str(_song_wav(tmp_path)), "--env", "car", "--out", str(out), "--db", str(db)],
    )
    res = runner.invoke(
        app, ["history", "--metric", "pitch.mean_abs_cents", "--env", "car", "--db", str(db)]
    )
    assert res.exit_code == 0, res.output
    assert "推移" in res.output
    # car のデータがあるので「データがありません」にはならない
    assert "データがありません" not in res.output
