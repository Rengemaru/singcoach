"""LRC 歌詞の解析（葉モジュール。FR-IN-06）。

LRC 形式: 行頭に `[mm:ss.xx]`（複数可）と歌詞本文。時刻は原曲タイムライン。
歌詞本文は利用者提供のファイルを読むだけで、取得・配布はしない（制約）。
"""

from __future__ import annotations

import re
from pathlib import Path

from singcoach.errors import SingcoachError
from singcoach.types import LyricLine

# [mm:ss.xx] / [mm:ss] / [mm:ss.xxx] を許容
_TAG = re.compile(r"\[(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?\]")


class LyricParseError(SingcoachError):
    """LRC の解析に失敗した（時刻タグ付きの行が無いなど）。"""


def parse_lrc(path: Path) -> tuple[LyricLine, ...]:
    """LRC ファイルを時刻昇順の歌詞行に変換する。

    - 1 行に複数の時刻タグがある場合は、それぞれを同じ本文の別行として展開する。
    - 時刻タグの無い行（メタ情報・空行）は無視する。
    - 本文が空の時刻タグ（間奏マーカー等）は本文 "" の行として残す（PDF では空行扱い）。
    """
    text = path.read_text(encoding="utf-8")
    lines: list[LyricLine] = []
    for raw in text.splitlines():
        tags = list(_TAG.finditer(raw))
        if not tags:
            continue
        body = _TAG.sub("", raw).strip()
        for m in tags:
            mm, ss, frac = m.group(1), m.group(2), m.group(3)
            t = int(mm) * 60 + int(ss)
            if frac is not None:
                t += int(frac) / (10 ** len(frac))
            lines.append(LyricLine(time_s=round(t, 3), text=body))

    if not lines:
        raise LyricParseError(
            f"LRC に時刻タグ付きの行が見つかりません: {path}（[mm:ss.xx] 形式が必要です）"
        )
    lines.sort(key=lambda ln: ln.time_s)
    return tuple(lines)
