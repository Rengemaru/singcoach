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


def test_phase3_sections_have_defaults() -> None:
    """フェーズ3の設定（分離・時間合わせ・原曲登録）が既定値で読み込める。"""
    cfg = load_config()
    assert cfg.separate.model == "htdemucs"
    assert cfg.separate.shifts == 0            # 決定性のため乱数シフトは無効
    assert cfg.align.feature == "chroma_cqt"
    assert cfg.align.chroma_source in {"vocals", "mix"}
    assert cfg.reference.dir == "references"


def test_align_override_changes_only_one_item(tmp_path: Path) -> None:
    """[align] の 1 項目だけ上書きしても、他項目・他セクションは既定値のまま。"""
    base = load_config()
    override = tmp_path / "user.toml"
    override.write_text("[align]\nband_rad = 0.1\n")

    cfg = load_config(override)

    assert cfg.align.band_rad == 0.1
    assert cfg.align.feature == base.align.feature     # 同セクションの他項目は不変
    assert cfg.separate.model == base.separate.model   # 別セクションも不変
