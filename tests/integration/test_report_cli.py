"""歌詞PDF レポートの結合テスト（IT-LY-01）。

日本語フォントが無い環境では PDF 生成をスキップする。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from singcoach.cli import app
from singcoach.config import load_config

runner = CliRunner()


def _has_font() -> bool:
    # font_path 空なら reportlab 組み込みの CID フォント（常に利用可）。
    fp = load_config().report.font_path
    return (not fp) or Path(fp).exists()


def _session(tmp_path: Path) -> Path:
    d = tmp_path / "20261119_000000_analyze"
    d.mkdir(parents=True)
    ev = {
        "schema_version": "1.0",
        "session": {
            "id": "x",
            "recorded_at": "t",
            "mode": "cover",
            "song": {"title": "テスト曲", "artist": "歌手"},
            "recording": {"environment": "karaoke", "mic": None, "separation": {"applied": True}},
        },
        "reliability": {
            "overall": 0.7,
            "voiced_frame_coverage": 0.8,
            "low_confidence_segments": [],
            "warnings": [],
        },
        "summary": {"pitch": {}, "expression": {}, "rhythm": None, "voice_quality": {}},
        "segments": [],
        "history": {},
    }
    (d / "evaluation.json").write_text(json.dumps(ev, ensure_ascii=False))
    (d / "basis_notes.json").write_text(
        json.dumps(
            [
                {"t": 0.5, "cents": -40.0, "onset_dev_ms": 2.0, "excluded": None},
                {"t": 10.5, "cents": 2.0, "onset_dev_ms": 3.0, "excluded": None},
            ]
        )
    )
    return d


def test_report_missing_basis_errors(tmp_path: Path) -> None:
    """basis_notes.json が無い（基準なし解析）と、分かりやすいエラーで止まる。"""
    d = tmp_path / "sess"
    d.mkdir()
    (d / "evaluation.json").write_text("{}")
    lrc = tmp_path / "s.lrc"
    lrc.write_text("[00:00.50]あ\n", encoding="utf-8")
    res = runner.invoke(app, ["report", str(d), "--lrc", str(lrc)])
    assert res.exit_code != 0


@pytest.mark.skipif(not _has_font(), reason="日本語フォントが無い環境ではPDF生成をスキップ")
def test_report_generates_pdf(tmp_path: Path) -> None:
    """IT-LY-01: report が歌詞PDFを生成し終了コード0。"""
    d = _session(tmp_path)
    lrc = tmp_path / "s.lrc"
    lrc.write_text("[00:00.50]低い行\n[00:10.50]ばっちり行\n", encoding="utf-8")

    res = runner.invoke(app, ["report", str(d), "--lrc", str(lrc)])
    assert res.exit_code == 0, res.output
    pdf = d / "lyrics_feedback.pdf"
    assert pdf.exists() and pdf.stat().st_size > 0
    assert pdf.read_bytes()[:4] == b"%PDF"
