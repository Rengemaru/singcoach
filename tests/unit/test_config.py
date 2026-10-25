"""設定の上書きテスト（UT-CF-01）。"""

from __future__ import annotations

from pathlib import Path

from singcoach.config import load_config


def test_user_override_changes_only_one_item(tmp_path: Path) -> None:
    """UT-CF-01: 1 項目だけ上書きすると、その項目だけ変わり他は既定値のまま。"""
    base = load_config()
    override = tmp_path / "user.toml"
    override.write_text("[diagnose.break]\ndrop_db = 15.0\n")

    cfg = load_config(override)

    assert cfg.diagnose_break.drop_db == 15.0  # 上書きされた
    # 同じセクションの他項目も、別セクションも既定値のまま
    assert cfg.diagnose_break.gap_min_sec == base.diagnose_break.gap_min_sec
    assert cfg.audio.sr == base.audio.sr
    assert cfg.pitch.method == base.pitch.method


def test_llm_defaults_are_local() -> None:
    """既定の LLM はローカル（Ollama + qwen2.5:14b）。"""
    llm = load_config().llm
    assert llm.provider == "ollama"
    assert llm.model == "qwen2.5:14b"
    assert llm.base_url.startswith("http")


def test_llm_provider_override(tmp_path: Path) -> None:
    """provider だけ anthropic に上書きしても、他項目は既定値のまま。"""
    base = load_config()
    override = tmp_path / "user.toml"
    override.write_text('[llm]\nprovider = "anthropic"\nmodel = "claude-sonnet-5-5"\n')

    cfg = load_config(override)

    assert cfg.llm.provider == "anthropic"
    assert cfg.llm.model == "claude-sonnet-5-5"
    assert cfg.llm.base_url == base.llm.base_url       # 触っていない項目は既定値
    assert cfg.llm.history_sessions == base.llm.history_sessions
