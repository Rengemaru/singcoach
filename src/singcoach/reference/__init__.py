"""原曲登録（曲ごとの基準データの作成・保存・読み込み）。フェーズ3 / FR-IN-03。"""

from singcoach.reference.register import (
    list_references,
    load_reference,
    notes_from_pitch,
    register_reference,
    song_id,
)

__all__ = [
    "list_references",
    "load_reference",
    "notes_from_pitch",
    "register_reference",
    "song_id",
]
