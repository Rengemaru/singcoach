"""CLI の結合テスト（IT-01〜05）。"""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import soundfile as sf
from typer.testing import CliRunner

from singcoach.cli import app
from tests.fixtures import synth

SR = 22050
SCHEMA_DIR = Path(__file__).resolve().parents[2] / "schemas"
runner = CliRunner()


def _range_wav(tmp_path: Path) -> Path:
    p = tmp_path / "range.wav"
    sf.write(p, synth.steps([50, 48, 47, 45, 57, 62, 67, 69]), SR)
    return p


def _break_wav(tmp_path: Path) -> Path:
    p = tmp_path / "break.wav"
    sf.write(p, synth.glide_with_jump(45, 69, 4.0, at_midi=62, jump=3), SR)
    return p


def _session_dir(out: Path) -> Path:
    dirs = [d for d in out.iterdir() if d.is_dir()]
    assert len(dirs) == 1
    return dirs[0]


def test_cli_range(tmp_path: Path) -> None:
    """IT-01: diagnose range で終了コード 0、range.json/png/meta.json が生成される。"""
    out = tmp_path / "sessions"
    result = runner.invoke(
        app, ["diagnose", "range", "--file", str(_range_wav(tmp_path)), "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    session = _session_dir(out)
    assert (session / "range.json").exists()
    assert (session / "range.png").exists()
    assert (session / "meta.json").exists()


def test_cli_break(tmp_path: Path) -> None:
    """IT-02: diagnose break で同様に生成される。"""
    out = tmp_path / "sessions"
    result = runner.invoke(
        app, ["diagnose", "break", "--file", str(_break_wav(tmp_path)), "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    session = _session_dir(out)
    assert (session / "break.json").exists()
    assert (session / "break.png").exists()
    assert (session / "meta.json").exists()


def test_cli_deterministic(tmp_path: Path) -> None:
    """IT-03: 同じ入力で 2 回実行すると計測値 JSON が完全一致する。"""
    wav = _break_wav(tmp_path)
    outputs = []
    for i in range(2):
        out = tmp_path / f"sessions{i}"
        result = runner.invoke(app, ["diagnose", "break", "--file", str(wav), "--out", str(out)])
        assert result.exit_code == 0, result.output
        outputs.append((_session_dir(out) / "break.json").read_text())
    assert outputs[0] == outputs[1]


def test_cli_output_matches_schema(tmp_path: Path) -> None:
    """IT-04: 出力 JSON がスキーマ検証に通る。"""
    out = tmp_path / "sessions"
    runner.invoke(
        app, ["diagnose", "range", "--file", str(_range_wav(tmp_path)), "--out", str(out)]
    )
    data = json.loads((_session_dir(out) / "range.json").read_text())
    schema = json.loads((SCHEMA_DIR / "diagnose_range.schema.json").read_text())
    jsonschema.validate(data, schema)  # 例外が出なければ合格


def test_meta_json_contents(tmp_path: Path) -> None:
    """IT-05: meta.json が設定スナップショット・入力ハッシュ・ライブラリ版を含む。"""
    out = tmp_path / "sessions"
    wav = _range_wav(tmp_path)
    runner.invoke(app, ["diagnose", "range", "--file", str(wav), "--out", str(out)])
    meta = json.loads((_session_dir(out) / "meta.json").read_text())

    assert meta["config"]["audio"]["sr"] == SR
    assert len(meta["input"]["sha256"]) == 64
    assert "librosa" in meta["libraries"]
    assert "numpy" in meta["libraries"]
