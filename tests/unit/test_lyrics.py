"""LRC 解析と歌詞行への指摘生成のテスト（UT-LRC-01 / UT-LY-01）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from singcoach.config import load_config
from singcoach.lyrics import LyricParseError, parse_lrc
from singcoach.report.pdf import build_line_advice

CFG = load_config()


def test_parse_lrc_basic(tmp_path: Path) -> None:
    """UT-LRC-01: [mm:ss.xx] を時刻昇順の行に変換する。"""
    p = tmp_path / "s.lrc"
    p.write_text(
        "[ti:かくれんぼ]\n[00:12.30]かくれんぼ\n[00:15.80]見つけて\n[01:05.00]最後の行\n",
        encoding="utf-8",
    )
    lines = parse_lrc(p)
    assert [round(x.time_s, 2) for x in lines] == [12.3, 15.8, 65.0]
    assert lines[0].text == "かくれんぼ"
    assert lines[2].time_s == 65.0  # 分→秒換算


def test_parse_lrc_no_tags_errors(tmp_path: Path) -> None:
    p = tmp_path / "bad.lrc"
    p.write_text("時刻タグのない歌詞\nもう一行\n", encoding="utf-8")
    with pytest.raises(LyricParseError):
        parse_lrc(p)


def test_build_line_advice_selects_relevant(tmp_path: Path) -> None:
    """UT-LY-01: 行区間の音から、低め/遅れ/対象外/問題なしを正しく出し分ける。"""
    from singcoach.types import LyricLine

    lines = (
        LyricLine(0.0, "低い行"),
        LyricLine(10.0, "遅れ行"),
        LyricLine(20.0, "対象外行"),
        LyricLine(30.0, "ばっちり行"),
    )
    basis = [
        {"t": 0.5, "cents": -40.0, "onset_dev_ms": 2.0, "excluded": None},
        {"t": 1.0, "cents": -45.0, "onset_dev_ms": 1.0, "excluded": None},
        {"t": 10.5, "cents": 3.0, "onset_dev_ms": 60.0, "excluded": None},
        {"t": 11.0, "cents": -2.0, "onset_dev_ms": 55.0, "excluded": None},
        {"t": 20.5, "cents": None, "onset_dev_ms": None, "excluded": "stall"},
        {"t": 30.5, "cents": 2.0, "onset_dev_ms": 3.0, "excluded": None},
    ]
    adv = build_line_advice(lines, basis, CFG)

    assert "低め" in adv[0].advice[0]
    assert any("遅れ" in a for a in adv[1].advice)
    assert adv[2].advice == ("（この行は評価対象外）",)
    assert "ばっちり" in adv[3].advice[0]
    assert all(len(a.advice) <= CFG.report.max_advice_per_line for a in adv)

    # マーカー（歌詞下の色線）の種類も正しく出る
    kinds = [{k for k, _ in a.marks} for a in adv]
    assert kinds[0] == {"pitch"}  # 低め行 → 音程マーカー
    assert kinds[1] == {"rhythm"}  # 遅れ行 → リズムマーカー
    assert kinds[2] == {"excluded"}  # 対象外行
    assert kinds[3] == set()  # ばっちり行はマーカーなし
    # 深刻度は 0..1
    assert all(0.0 <= sev <= 1.0 for a in adv for _, sev in a.marks)
