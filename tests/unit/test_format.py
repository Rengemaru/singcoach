"""出力フォーマット検査と再生成のテスト（#23）。"""

from __future__ import annotations

from singcoach.config import load_config
from singcoach.llm import generate_feedback, has_expected_format

EVAL = {"summary": {"pitch": {"mean_abs_cents": 24.0}}}


def test_has_expected_format() -> None:
    good = "### 総評\nよい\n### 優先課題\n...\n### 評価対象外\nなし"
    bad = "このデータは次の通りです: ユーザーID 123, 曲ID 456"
    assert has_expected_format(good)
    assert not has_expected_format(bad)


class _SequenceClient:
    """呼ばれるたびに用意した応答を順に返すモック。"""

    def __init__(self, *responses: str) -> None:
        self.responses = list(responses)
        self.calls = 0

    def generate(self, system: str, user: str) -> str:
        r = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return r


def test_format_retry_recovers() -> None:
    """崩れた応答は1回だけ再生成し、整った方を採用する。"""
    cfg = load_config().llm
    client = _SequenceClient(
        "データ要約: ID 123",                                   # 崩れ
        "### 総評\nOK\n### 優先課題\n...\n### 評価対象外\nなし",   # 整形
    )
    result = generate_feedback(EVAL, "", cfg, client=client)

    assert client.calls == 2
    assert has_expected_format(result.text)


def test_format_retry_gives_up_with_warning() -> None:
    """再生成しても崩れたままなら、警告を付けて返す（2回で止める）。"""
    cfg = load_config().llm
    client = _SequenceClient("崩れ1", "崩れ2")
    result = generate_feedback(EVAL, "", cfg, client=client)

    assert client.calls == 2
    assert any("フォーマット" in w for w in result.warnings)
