# audio/ — 実音声の置き場

実声での検証・評価に使う音声ファイルをここに置く。

> **音声はコミットされない。** `*.wav / *.m4a / *.mp3 / *.flac / *.aac` は `.gitignore`
> 済みで、リポジトリには入らない（原曲・歌唱録音を外に出さない方針＝NFR-01）。
> このディレクトリ構成（README と `.gitkeep`）だけが git 管理される。

## どこに何を置くか

| フォルダ | 置くもの | 例 |
|---|---|---|
| `audio/originals/` | **原曲音源**（基準データの作成元） | `kakurenbo.m4a` |
| `audio/takes/` | **自分の歌唱録音**（評価したいテイク） | `kakurenbo_karaoke_20261118.m4a` |

対応形式: m4a / wav / mp3 / flac（m4a は ffmpeg 経由で読む。`brew install ffmpeg` 済み前提）。

## 使い方

### 1) 原曲を登録して基準データを作る
```bash
uv run singcoach reference add audio/originals/kakurenbo.m4a \
    --title "かくれんぼ" --artist "AliA"
uv run singcoach reference list        # 登録済みの曲ID を確認
```
基準データは `references/<曲ID>/`（これも git 管理外）に保存される。

### 2) 歌唱を基準あり評価する
```bash
# カラオケ録音（伴奏入り）は --env karaoke で分離が既定 ON
uv run singcoach analyze audio/takes/kakurenbo_karaoke_20261118.m4a \
    --song "かくれんぼ_AliA" --env karaoke --mode cover
```
結果は `sessions/<日時>_analyze/`（git 管理外）に評価JSON・グラフ付きで出る。

### 3) 検証実験（表現の誤指摘率・分離有無のブレ）を実声で回す
現状の `research/experiment_validation.py` は合成音で動く。実声版は、原曲・歌唱の wav を
読み込む関数を足して同じ指標（`evaluate_reference_based` の signed_cents / mean_abs）で
比較する（原曲＝基準、歌唱＝テイク）。実ファイルを置いてもらえたらこの対応を実装する。

## ファイル名の目安（任意）
- 原曲: `<曲名>.m4a`
- 歌唱: `<曲名>_<環境>_<日付>.m4a`（環境 = karaoke / car / home）

録音のコツ（`README.md` 参照）: ピンマイクで声の比率を上げる、録音時は AirPods を切る。
