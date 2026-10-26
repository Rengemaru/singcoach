"""LLM クライアント（詳細設計書 §4.5）。

ローカル（Ollama の OpenAI 互換 API）とクラウド（Anthropic）に対応。
新規依存を避けるため HTTP は標準ライブラリ（urllib）で行う。
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Protocol

from singcoach.config import LLMConfig
from singcoach.errors import LLMUnavailableError

HTTP_TIMEOUT_SEC = 120


class FeedbackClient(Protocol):
    def generate(self, system: str, user: str) -> str: ...


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={**headers, "Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SEC) as resp:  # noqa: S310 (localhost/API)
        result: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
    return result


class LocalClient:
    """Ollama などの OpenAI 互換 /v1/chat/completions を叩く。"""

    def __init__(self, cfg: LLMConfig) -> None:
        self._cfg = cfg

    def generate(self, system: str, user: str) -> str:
        payload = {
            "model": self._cfg.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": self._cfg.max_tokens,
            "temperature": self._cfg.temperature,
            "stream": False,
        }
        resp = _post_json(f"{self._cfg.base_url}/chat/completions", payload, {})
        content: str = resp["choices"][0]["message"]["content"]
        return content


class AnthropicClient:
    """Anthropic Messages API。API キーは環境変数 ANTHROPIC_API_KEY から読む。"""

    ENDPOINT = "https://api.anthropic.com/v1/messages"
    VERSION = "2023-06-01"

    def __init__(self, cfg: LLMConfig) -> None:
        self._cfg = cfg

    def generate(self, system: str, user: str) -> str:
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise LLMUnavailableError("ANTHROPIC_API_KEY が設定されていません。")
        payload = {
            "model": self._cfg.model,
            "max_tokens": self._cfg.max_tokens,
            "temperature": self._cfg.temperature,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        headers = {"x-api-key": key, "anthropic-version": self.VERSION}
        resp = _post_json(self.ENDPOINT, payload, headers)
        text: str = resp["content"][0]["text"]
        return text


def make_client(cfg: LLMConfig) -> FeedbackClient:
    """設定の provider に応じてクライアントを作る。"""
    if cfg.provider == "ollama":
        return LocalClient(cfg)
    if cfg.provider == "anthropic":
        return AnthropicClient(cfg)
    raise LLMUnavailableError(f"未知の LLM provider: {cfg.provider}")
