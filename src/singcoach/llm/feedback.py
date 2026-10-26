"""フィードバック生成の司令塔（詳細設計書 §4.5, FR-FB-02/03）。

プロンプト構築 → （監査用に送信内容を保存）→ 再試行つきで LLM 呼び出し
→ 応答中の数値を評価JSONと照合して警告を付ける。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from singcoach.config import LLMConfig
from singcoach.errors import LLMUnavailableError
from singcoach.llm.clients import FeedbackClient, make_client

PROMPT_PATH = Path(__file__).resolve().parents[3] / "prompts" / "feedback_system.md"
MAX_ATTEMPTS = 3

# 単位つきの数値（c/セント/ms/dB/Hz）。応答の数値を評価JSONと照合するため。
_NUM_UNIT = re.compile(r"(-?\d+(?:\.\d+)?)\s*(c|セント|ms|dB|Hz)")
_MATCH_TOL = 0.5

# 応答がこの見出しを含まなければ、規定フォーマットを外したとみなす。
# 「改善した点」は履歴がある時だけなので必須にしない。
_REQUIRED_HEADINGS = ("総評", "優先課題", "評価対象外")


def has_expected_format(text: str) -> bool:
    """応答が規定の見出し構成を含むか。"""
    return all(h in text for h in _REQUIRED_HEADINGS)


@dataclass(frozen=True)
class FeedbackResult:
    text: str
    warnings: tuple[str, ...]
    used_llm: bool = True


def _collect_numbers(obj: Any, out: set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, int | float):
        out.add(round(float(obj), 1))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _collect_numbers(v, out)


def validate_numbers(text: str, evaluation: dict[str, Any]) -> list[str]:
    """応答中の単位つき数値のうち、評価JSONに根拠が見つからないものを警告にする。"""
    known: set[float] = set()
    _collect_numbers(evaluation, known)
    known_abs = {abs(k) for k in known}

    warnings: list[str] = []
    seen: set[str] = set()
    for match in _NUM_UNIT.finditer(text):
        value = abs(float(match.group(1)))
        if any(abs(value - k) <= _MATCH_TOL for k in known_abs):
            continue
        token = match.group(0)
        if token not in seen:
            seen.add(token)
            warnings.append(f"根拠不明の数値: {token}（評価JSONに該当なし）")
    return warnings


def compact_for_llm(
    evaluation: dict[str, Any],
    *,
    max_notable_per_segment: int,
    min_confidence: float,
) -> dict[str, Any]:
    """LLM に渡す軽量版。要点（summary/reliability/history）は残し、区間は信頼できる
    ものだけ、notable_notes は上限まで。低信頼の区間は件数だけ伝える（入力を小さく保つ）。"""
    session = evaluation.get("session", {})
    segments = evaluation.get("segments", [])
    kept = [
        {**seg, "notable_notes": seg.get("notable_notes", [])[:max_notable_per_segment]}
        for seg in segments
        if seg.get("confidence", 0.0) >= min_confidence
    ]
    return {
        "schema_version": evaluation.get("schema_version"),
        "session": {
            "id": session.get("id"),
            "recorded_at": session.get("recorded_at"),
            "mode": session.get("mode"),
            "environment": session.get("recording", {}).get("environment"),
        },
        "reliability": evaluation.get("reliability"),
        "summary": evaluation.get("summary"),
        "history": evaluation.get("history"),
        "segments": kept,
        "segments_total": len(segments),
        "segments_low_confidence": sum(
            1 for s in segments if s.get("confidence", 0.0) < min_confidence
        ),
    }


def build_user_message(evaluation: dict[str, Any], history_summary: str) -> str:
    return (
        "# 評価JSON\n```json\n"
        + json.dumps(evaluation, ensure_ascii=False, indent=2)
        + "\n```\n\n# 履歴要約\n"
        + (history_summary or "（履歴なし）")
    )


def _save_request(path: Path, system: str, user: str, cfg: LLMConfig) -> None:
    """送信内容を保存する（NFR-01 の監査用。音声が含まれないことを確認できる）。"""
    path.write_text(
        json.dumps(
            {"provider": cfg.provider, "model": cfg.model, "system": system, "user": user},
            ensure_ascii=False,
            indent=2,
        )
    )


def _call_with_retry(client: FeedbackClient, system: str, user: str, retry_base_sec: float) -> str:
    last: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            return client.generate(system, user)
        except Exception as exc:  # ネットワーク等。指数バックオフで再試行
            last = exc
            if attempt < MAX_ATTEMPTS - 1:
                time.sleep(retry_base_sec * (2**attempt))
    raise LLMUnavailableError(f"LLM 呼び出しに{MAX_ATTEMPTS}回失敗しました: {last}") from last


def generate_feedback(
    evaluation: dict[str, Any],
    history_summary: str,
    cfg: LLMConfig,
    *,
    client: FeedbackClient | None = None,
    request_path: Path | None = None,
    retry_base_sec: float = 0.5,
    min_confidence: float = 0.6,
    format_retry: bool = True,
) -> FeedbackResult:
    """評価JSON＋履歴要約からフィードバック文を生成する。失敗時は LLMUnavailableError。

    LLM へは間引いた軽量版を渡す（小型モデルの書式崩れ対策）。数値照合は元のフル版で行う。
    通常は 1 回の呼び出し（NFR-06）。規定フォーマットを外したときのみ最大 1 回だけ再生成する。
    """
    client = client or make_client(cfg)
    system = PROMPT_PATH.read_text()
    compact = compact_for_llm(
        evaluation,
        max_notable_per_segment=cfg.max_notable_per_segment,
        min_confidence=min_confidence,
    )
    user = build_user_message(compact, history_summary)

    if request_path is not None:
        _save_request(request_path, system, user, cfg)

    text = _call_with_retry(client, system, user, retry_base_sec)

    if format_retry and not has_expected_format(text):
        # 見出し構成を明示してもう一度だけ生成を試す
        retry_user = (
            user
            + "\n\n注意: 必ず「### 総評」「### 優先課題（最大3つ）」「### 評価対象外」"
            "の見出しを含む構成で出力してください。"
        )
        try:
            candidate = client.generate(system, retry_user)
            if has_expected_format(candidate):
                text = candidate
        except Exception:  # 再生成の失敗は致命的ではない。元の応答を使う
            pass

    warnings = validate_numbers(text, evaluation)   # 根拠はフル版と照合
    if format_retry and not has_expected_format(text):
        warnings.append("出力が規定フォーマットを外しています（内容は参考程度に）")
    return FeedbackResult(text=text, warnings=tuple(warnings))
