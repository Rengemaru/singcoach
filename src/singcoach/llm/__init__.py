"""LLM フィードバック（プロンプト構築・API 呼び出し・応答検証）。

計測はしない。評価JSONと履歴要約のテキストだけを LLM に渡す（音声は渡さない）。
"""

from singcoach.llm.clients import AnthropicClient, FeedbackClient, LocalClient, make_client
from singcoach.llm.feedback import (
    FeedbackResult,
    compact_for_llm,
    generate_feedback,
    has_expected_format,
    validate_numbers,
)

__all__ = [
    "AnthropicClient",
    "FeedbackClient",
    "FeedbackResult",
    "LocalClient",
    "compact_for_llm",
    "generate_feedback",
    "has_expected_format",
    "make_client",
    "validate_numbers",
]
