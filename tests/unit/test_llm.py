"""LLM フィードバックのテスト（UT-LLM-01/02/03）。モックで実APIは叩かない。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from singcoach.config import load_config
from singcoach.errors import LLMUnavailableError
from singcoach.llm import generate_feedback, validate_numbers

EVAL = {
    "summary": {
        "pitch": {"mean_abs_cents": 31.5, "median_signed_cents": -12.0},
        "expression": {"vibrato_rate_hz_mean": 6.5},
    }
}


class _FixedClient:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    def generate(self, system: str, user: str) -> str:
        self.calls += 1
        return self.text


class _FailingClient:
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, system: str, user: str) -> str:
        self.calls += 1
        raise RuntimeError("接続失敗")


def test_validate_numbers_flags_unknown() -> None:
    """UT-LLM-01: 評価JSONに無い数値を含む応答 → 警告が付く。"""
    text = "音程は平均 31.5 セントずれ。ビブラートは 999 Hz でした。"
    warnings = validate_numbers(text, EVAL)

    assert any("999" in w for w in warnings)      # JSON に無い → 警告
    assert not any("31.5" in w for w in warnings)  # JSON にある → 警告しない


def test_generate_feedback_attaches_warnings() -> None:
    """generate_feedback の経路でも、根拠不明の数値に警告が付く。"""
    cfg = load_config().llm
    client = _FixedClient("平均 31.5 セント。謎の 12345 Hz。")
    result = generate_feedback(EVAL, "", cfg, client=client)

    assert result.used_llm
    assert any("12345" in w for w in result.warnings)


def test_api_failure_retries_three_times(tmp_path: Path) -> None:
    """UT-LLM-02: API 失敗は 3 回再試行してから LLMUnavailableError。"""
    cfg = load_config().llm
    client = _FailingClient()
    with pytest.raises(LLMUnavailableError):
        generate_feedback(EVAL, "", cfg, client=client, retry_base_sec=0.0)
    assert client.calls == 3


def test_request_json_has_no_audio(tmp_path: Path) -> None:
    """UT-LLM-03: llm_request.json に音声データ（samples/base64）が含まれない。"""
    cfg = load_config().llm
    req = tmp_path / "llm_request.json"
    client = _FixedClient("OK")
    generate_feedback(EVAL, "履歴なし", cfg, client=client, request_path=req)

    raw = req.read_text()
    data = json.loads(raw)
    assert "samples" not in raw          # 音声サンプル配列が無い
    assert "base64" not in raw.lower()
    assert "31.5" in data["user"]        # 数値（評価JSON）は入っている


@pytest.mark.live
def test_local_client_live() -> None:
    """実機（Ollama）でフィードバックが返る。既定では除外（要 ollama + model）。"""
    cfg = load_config().llm
    result = generate_feedback(EVAL, "", cfg)
    assert len(result.text) > 0
