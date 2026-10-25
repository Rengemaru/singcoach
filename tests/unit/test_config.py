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
