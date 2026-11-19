# lyrics/ — 歌詞（LRC）の置き場

歌詞PDFの指摘書き込みに使う **LRC ファイル**（行＋時刻）をここに置く。

> **歌詞本文はコミットされない**（`*.lrc` は .gitignore 済み）。歌詞は利用者が用意する
> （システムは取得・配布しない）。このディレクトリ構成だけが git 管理される。

## LRC の形式（原曲タイムライン）

```
[00:12.30]かくれんぼ
[00:15.80]見つけて
[00:19.10]...
```
- 1 行＝1 フレーズ。時刻 `[mm:ss.xx]` は**原曲**での行開始時刻（基準データと同じ時間軸）。
- 曲 ID ごとに `lyrics/<曲ID>.lrc` と置くと分かりやすい（例 `lyrics/かくれんぼ_AliA.lrc`）。

## 使い方

```bash
# 1) analyze --song で基準あり評価（basis_notes.json も出力される）
uv run singcoach analyze audio/takes/<歌唱>.m4a --song "かくれんぼ_AliA" --env karaoke --mode cover
# 2) その session に歌詞PDFの指摘を書き込む
uv run singcoach report sessions/<日時>_analyze --lrc lyrics/かくれんぼ_AliA.lrc
# → sessions/<日時>_analyze/lyrics_feedback.pdf
```
