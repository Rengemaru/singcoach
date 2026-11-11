"""基準あり評価の CLI 結合テスト（IT-RB-01 / IT-RB-02）。"""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import numpy as np
import numpy.typing as npt
import pytest
import soundfile as sf
from typer.testing import CliRunner

from singcoach.cli import app
from singcoach.config import SeparateConfig, load_config
from singcoach.reference import register_reference
from singcoach.types import Audio
from tests.fixtures import synth

SR = 22050
SCHEMA_DIR = Path(__file__).resolve().parents[2] / "schemas"
runner = CliRunner()
NOTES = [57, 60, 64]


def _config(tmp_path: Path) -> Path:
    cfg = tmp_path / "user.toml"
    cfg.write_text(
        f'[separate]\ncache_dir = "{tmp_path / "cache"}"\n'
        f'[reference]\ndir = "{tmp_path / "refs"}"\n'
    )
    return cfg


def _identity(a: Audio, c: SeparateConfig) -> npt.NDArray[np.float32]:
    return a.samples.copy()


def test_reference_add_then_analyze_song(tmp_path: Path) -> None:
    """IT-RB-01: 基準登録 → analyze --song が終了コード0・スキーマ適合・基準あり実値。"""
    cfg_path = _config(tmp_path)
    cfg = load_config(cfg_path)

    # 原曲を登録（分離は注入して高速化。CLI の analyze は --no-separate で分離を回避）。
    original = synth.steps(NOTES, dur=0.6, gap=0.2)
    sf.write(tmp_path / "orig.wav", original, SR)
    ref = register_reference(tmp_path / "orig.wav", "テスト曲", "歌手", cfg, separator=_identity)

    user = synth.shift_cents(synth.steps(NOTES, dur=0.6, gap=0.2), -30.0)
    user_path = tmp_path / "user.wav"
    sf.write(user_path, user, SR)

    out, db = tmp_path / "sessions", tmp_path / "h.sqlite"
    result = runner.invoke(
        app,
        [
            "analyze",
            str(user_path),
            "--song",
            ref.song_id,
            "--mode",
            "cover",
            "--no-separate",
            "--out",
            str(out),
            "--db",
            str(db),
            "--config",
            str(cfg_path),
        ],
    )

    assert result.exit_code == 0, result.output
    ev_path = next(out.glob("*/evaluation.json"))
    ev = json.loads(ev_path.read_text())
    jsonschema.validate(ev, json.loads((SCHEMA_DIR / "evaluation.schema.json").read_text()))
    assert ev["session"]["song"]["song_id"] == ref.song_id
    assert ev["summary"]["pitch"]["median_signed_cents"] is not None
    assert ev["summary"]["rhythm"] is not None
    assert len(ev["summary"]["pitch"]["by_register"]) >= 1


def test_analyze_song_is_deterministic(tmp_path: Path) -> None:
    """IT-RB-02 相当（分離なし版）: 同入力・同設定で 2 回 → 計測値が完全一致。

    分離キャッシュの決定性は UT-SEP-02 で担保済み。ここは基準あり経路全体の決定性を見る。
    """
    cfg_path = _config(tmp_path)
    cfg = load_config(cfg_path)
    original = synth.steps(NOTES, dur=0.6, gap=0.2)
    sf.write(tmp_path / "orig.wav", original, SR)
    ref = register_reference(tmp_path / "orig.wav", "曲", "歌手", cfg, separator=_identity)

    user_path = tmp_path / "user.wav"
    sf.write(user_path, synth.shift_cents(synth.steps(NOTES, dur=0.6, gap=0.2), -20.0), SR)

    def run_once(tag: str) -> dict:  # noqa: ANN401
        out = tmp_path / tag
        res = runner.invoke(
            app,
            [
                "analyze",
                str(user_path),
                "--song",
                ref.song_id,
                "--no-separate",
                "--out",
                str(out),
                "--db",
                str(tmp_path / f"{tag}.sqlite"),
                "--config",
                str(cfg_path),
            ],
        )
        assert res.exit_code == 0, res.output
        return json.loads(next(out.glob("*/evaluation.json")).read_text())

    a, b = run_once("run1"), run_once("run2")
    assert a["summary"]["pitch"] == b["summary"]["pitch"]
    assert a["summary"]["rhythm"] == b["summary"]["rhythm"]


@pytest.mark.slow
def test_reference_cli_with_real_separation(tmp_path: Path) -> None:
    """IT-RB-02 本番: 実分離＋キャッシュで 2 回 analyze → 計測値一致（NFR-02）。"""
    cfg_path = _config(tmp_path)
    original = synth.with_accompaniment(synth.steps(NOTES, dur=0.6, gap=0.2), level_db=0.0)
    sf.write(tmp_path / "orig.wav", original, SR)
    add = runner.invoke(
        app,
        [
            "reference",
            "add",
            str(tmp_path / "orig.wav"),
            "--title",
            "曲",
            "--artist",
            "歌手",
            "--config",
            str(cfg_path),
        ],
    )
    assert add.exit_code == 0, add.output

    user_path = tmp_path / "user.wav"
    sf.write(user_path, synth.with_accompaniment(synth.steps(NOTES, dur=0.6, gap=0.2), 0.0), SR)

    def run_once(tag: str) -> dict:  # noqa: ANN401
        out = tmp_path / tag
        res = runner.invoke(
            app,
            [
                "analyze",
                str(user_path),
                "--song",
                "曲_歌手",
                "--separate",
                "--out",
                str(out),
                "--db",
                str(tmp_path / f"{tag}.sqlite"),
                "--config",
                str(cfg_path),
            ],
        )
        assert res.exit_code == 0, res.output
        return json.loads(next(out.glob("*/evaluation.json")).read_text())

    a, b = run_once("r1"), run_once("r2")
    assert a["summary"] == b["summary"]
