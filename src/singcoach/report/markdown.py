"""フィードバックの Markdown レポート（FR-FB-05 相当の簡易版 / FR-FB-06）。"""

from __future__ import annotations

from typing import Any

from singcoach.llm import FeedbackResult


def _header(evaluation: dict[str, Any]) -> list[str]:
    session = evaluation.get("session", {})
    rel = evaluation.get("reliability", {})
    env = session.get("recording", {}).get("environment")
    return [
        "# 歌唱フィードバック",
        "",
        f"- セッション: {session.get('id', '-')}",
        f"- 録音環境: {env}",
        f"- 総合信頼度: {rel.get('overall', '-')}",
        "",
    ]


def render_feedback(evaluation: dict[str, Any], result: FeedbackResult) -> str:
    """LLM 応答を使ったレポート。根拠不明の数値があれば末尾に警告を付ける。"""
    lines = _header(evaluation)
    lines.append(result.text.rstrip())
    if result.warnings:
        lines += [
            "",
            "## ⚠ 検証メモ（評価JSONに根拠を確認できなかった数値）",
            *[f"- {w}" for w in result.warnings],
        ]
    lines.append("")
    return "\n".join(lines)


def render_fallback(evaluation: dict[str, Any]) -> str:
    """LLM が使えなかったときの、計測値だけのレポート。"""
    lines = _header(evaluation)
    lines += ["LLM を利用できなかったため、計測値のみ掲載します。", ""]
    pitch = evaluation.get("summary", {}).get("pitch", {})
    lines += [
        "## 音程（最寄り半音からのズレ）",
        f"- 平均絶対: {pitch.get('mean_abs_cents')} セント",
        f"- 中央値(符号): {pitch.get('median_signed_cents')} セント",
        f"- 25セント以内: {pitch.get('within_25c_ratio')}",
        f"- しゃくり率: {pitch.get('scoop_ratio')}",
        "",
    ]
    return "\n".join(lines)
