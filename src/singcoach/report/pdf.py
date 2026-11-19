"""歌詞PDFへの指摘書き込み（詳細設計書 §5 report.pdf / FR-FB-05）。

基準あり評価の音ごと比較（basis_notes）を LRC の各行へ対応づけ、行の下に
「どこをどう直せば上手くなるか」を 1〜2 件、計測値から決定的に書き込む（LLM 不使用）。
評価対象外（整合失敗・オクターブ曖昧）の音は使わない（NFR-05）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from singcoach.config import Config
from singcoach.errors import SingcoachError
from singcoach.types import LyricLine

# 直し方テンプレート（計測の種類 → 具体的な身体操作のヒント）
_FIX = {
    "flat": "少し上から当てる／喉を開けて息で支える",
    "sharp": "力みを抜いて、気持ち下から当てる",
    "unstable": "ロングトーンは息の支えを一定に、語尾まで保つ",
    "rush": "走らず、拍の頭をひと呼吸待つ",
    "drag": "食い気味に、子音を少し前に置く",
}


class ReportError(SingcoachError):
    """レポート（PDF）生成に失敗した。"""


@dataclass(frozen=True)
class LineAdvice:
    time_s: float
    text: str
    advice: tuple[str, ...]


def build_line_advice(
    lines: tuple[LyricLine, ...],
    basis_notes: list[dict[str, Any]],
    cfg: Config,
) -> list[LineAdvice]:
    """各歌詞行に、その区間の音から生成した指摘（1〜2件）を付ける。

    basis_notes の各要素: {"t": 原曲秒, "cents": 符号つきセント差|None, "onset_dev_ms": float|None,
    "excluded": "stall"|"octave"|None}。行区間は [line.time_s, 次行.time_s)。
    """
    rc = cfg.report
    rb_tol = cfg.reference_based.onset_tendency_tol_ms
    out: list[LineAdvice] = []

    for i, line in enumerate(lines):
        t0 = line.time_s
        t1 = lines[i + 1].time_s if i + 1 < len(lines) else float("inf")
        # 評価に使える音（対象外でなく、音程が取れた）
        cents = [
            n["cents"]
            for n in basis_notes
            if n.get("excluded") is None and n.get("cents") is not None and t0 <= n["t"] < t1
        ]
        devs = [
            n["onset_dev_ms"]
            for n in basis_notes
            if n.get("excluded") is None and n.get("onset_dev_ms") is not None and t0 <= n["t"] < t1
        ]

        if not line.text:
            out.append(LineAdvice(t0, line.text, ()))  # 間奏マーカー等は空行
            continue
        if not cents:
            out.append(LineAdvice(t0, line.text, ("（この行は評価対象外）",)))
            continue

        candidates: list[tuple[float, str]] = []  # (重大度, 指摘文)

        median = float(np.median(cents))
        if abs(median) >= rc.line_flat_cents:
            key = "flat" if median < 0 else "sharp"
            word = "低め" if median < 0 else "高め"
            candidates.append((abs(median), f"全体に{word}（中央値 {median:+.0f}c）。{_FIX[key]}"))

        unstable = float(np.mean([abs(c) > 50.0 for c in cents]))
        if unstable >= rc.line_unstable_ratio:
            candidates.append(
                (
                    unstable * 100.0,
                    f"音程が不安定（{unstable:.0%}が半音の半分以上ずれ）。{_FIX['unstable']}",
                )
            )

        if devs:
            md = float(np.mean(devs))
            if abs(md) > rb_tol:
                key = "drag" if md > 0 else "rush"
                word = "遅れ気味" if md > 0 else "走り気味"
                candidates.append((abs(md), f"リズムが{word}（{md:+.0f}ms）。{_FIX[key]}"))

        if not candidates:
            out.append(LineAdvice(t0, line.text, ("ばっちり（大きな問題なし）",)))
            continue

        candidates.sort(key=lambda x: x[0], reverse=True)
        advice = tuple(c[1] for c in candidates[: rc.max_advice_per_line])
        out.append(LineAdvice(t0, line.text, advice))

    return out


def write_lyrics_pdf(
    line_advices: list[LineAdvice], out_path: Path, title: str, cfg: Config
) -> Path:
    """歌詞の各行とその下に指摘を書いた PDF を出力する。日本語フォントを埋め込む。"""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.pdfgen import canvas
    except ImportError as e:  # pragma: no cover - 依存未導入
        raise ReportError("reportlab が見つかりません。`uv sync` で導入してください。") from e

    # font_path 指定時は TrueType を埋め込む。空なら組み込み日本語 CID フォント
    # （ファイル不要・macOS Preview 等で表示可。Hiragino は CFF のため TTFont では読めない）。
    try:
        if cfg.report.font_path:
            font = "JP"
            pdfmetrics.registerFont(
                TTFont(font, cfg.report.font_path, subfontIndex=cfg.report.font_index)
            )
        else:
            font = cfg.report.font_cid
            pdfmetrics.registerFont(UnicodeCIDFont(font))
    except Exception as e:  # pragma: no cover - フォント環境依存
        raise ReportError(
            f"日本語フォントを読み込めませんでした（font_cid={cfg.report.font_cid} / "
            f"font_path={cfg.report.font_path!r}）。config [report] を見直してください。"
        ) from e

    width, height = A4
    margin = 20 * mm_to_pt()
    line_h = 7 * mm_to_pt()
    advice_h = 5.2 * mm_to_pt()
    c = canvas.Canvas(str(out_path), pagesize=A4)

    y = height - margin
    c.setFont(font, 16)
    c.drawString(margin, y, title)
    y -= line_h * 1.6

    for la in line_advices:
        # 改ページ
        need = line_h + advice_h * (len(la.advice) + 1)
        if y - need < margin:
            c.showPage()
            y = height - margin
        # 歌詞行
        c.setFont(font, 13)
        c.drawString(margin, y, f"{_mmss(la.time_s)}  {la.text}" if la.text else _mmss(la.time_s))
        y -= line_h
        # 指摘（インデント・灰色）
        c.setFont(font, 10)
        c.setFillGray(0.35)
        for a in la.advice:
            c.drawString(margin + 10 * mm_to_pt(), y, f"→ {a}")
            y -= advice_h
        c.setFillGray(0.0)
        y -= advice_h * 0.4

    c.showPage()
    c.save()
    return out_path


def mm_to_pt() -> float:
    return 72.0 / 25.4


def _mmss(t: float) -> str:
    return f"[{int(t) // 60:02d}:{int(t) % 60:02d}]"
