"""原曲登録のテスト（UT-REF-01）。

実分離を避けるため separator を注入し、ボーカル = 入力（合成原曲）として登録する。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import soundfile as sf

from singcoach.config import Config, SeparateConfig, load_config
from singcoach.reference import (
    list_references,
    load_reference,
    register_reference,
    song_id,
)
from singcoach.types import Audio
from tests.fixtures import synth

NOTES = [57, 60, 64]  # A3 / C4 / E4


def _cfg(tmp_path: Path) -> Config:
    override = tmp_path / "user.toml"
    override.write_text(
        f'[separate]\ncache_dir = "{tmp_path / "cache"}"\n'
        f'[reference]\ndir = "{tmp_path / "refs"}"\n'
    )
    return load_config(override)


def _identity_separator(a: Audio, c: SeparateConfig) -> npt.NDArray[np.float32]:
    return a.samples.copy()


def test_song_id_slug() -> None:
    assert song_id("かくれんぼ", "AliA") == "かくれんぼ_AliA"
    assert song_id("My Song", "The/Band") == "My_Song_The_Band"


def test_register_saves_all_and_overwrites(tmp_path: Path) -> None:
    """UT-REF-01: 合成原曲を登録 → 一式保存、音符が取れる、再登録で上書き。"""
    cfg = _cfg(tmp_path)
    original = synth.steps(NOTES, dur=0.6, gap=0.2)
    src = tmp_path / "original.wav"
    sf.write(src, original, synth.SR)

    ref = register_reference(src, "テスト曲", "歌手", cfg, separator=_identity_separator)

    out_dir = Path(cfg.reference.dir) / ref.song_id
    for name in ("pitch.npz", "notes.json", "chroma.npy", "meta.json"):
        assert (out_dir / name).exists(), name
    assert len(ref.notes) == len(NOTES)  # 音符が音数どおり取れる
    recovered = [round(n.midi) for n in ref.notes]
    assert recovered == NOTES
    assert list_references(cfg.reference) == [ref.song_id]

    # 再登録は上書き（ディレクトリが重複せず、読み戻せる）。
    ref2 = register_reference(src, "テスト曲", "歌手", cfg, separator=_identity_separator)
    assert ref2.song_id == ref.song_id
    assert list_references(cfg.reference) == [ref.song_id]

    loaded = load_reference(ref.song_id, cfg.reference)
    assert loaded.title == "テスト曲"
    assert [round(n.midi) for n in loaded.notes] == NOTES
    np.testing.assert_array_equal(loaded.pitch.midi, ref.pitch.midi)
