# singcoach

歌唱を録音から計測し、数値に基づいたフィードバックを返す個人用ツール。
フェーズ1は**診断モジュール**（音域テスト・換声点テスト）を提供する。

計測はローカルの信号処理で行い、音声データを Mac の外に送信しない（設計原則は [CLAUDE.md](CLAUDE.md) 参照）。

## セットアップ

前提: macOS、[uv](https://docs.astral.sh/uv/)、ffmpeg（m4a の読み込みに必要）。

```bash
brew install ffmpeg
uv sync
```

`uv sync` で Python 3.12 の仮想環境と依存が用意される。

## 使い方

```bash
# 音域テスト（安定して伸ばせた最低音〜最高音）
uv run singcoach diagnose range --file path/to/take.m4a
uv run singcoach diagnose range --record 30          # マイクから30秒録音

# 換声点テスト（グライド中の跳び・途切れ・声質変化）
uv run singcoach diagnose break --file path/to/siren.m4a
uv run singcoach diagnose break --record 20

# 任意: 出力先・追加設定
uv run singcoach diagnose break --file take.m4a --out sessions --config my.toml
```

出力は `sessions/<日時>_<テスト>/` に保存される:

| ファイル | 内容 |
|---|---|
| `<test>.json` | 計測結果（スキーマ検証済み） |
| `<test>.png` | ピッチ曲線グラフ（安定区間=緑帯、イベント=赤/橙の破線） |
| `meta.json` | 設定スナップショット・入力ハッシュ・ライブラリ版（再現性の確認用） |
| `take.wav` | 録音した音声（`--record` のときのみ） |

### 録り方のヒント

- **音域テスト**: 各音を 0.5 秒以上、まっすぐ伸ばす。無音を挟んで次の音へ。
- **換声点テスト**: サイレンのように低→高→低となめらかにグライドする。
- 録音時は AirPods の接続を切る（入力が切り替わることがある）。

## 設定

しきい値はすべて [`config/default.toml`](config/default.toml) にある。
変更は `~/.config/singcoach/config.toml` か `--config` で上書きする（深いマージ）。

## 開発

```bash
uv run pytest                      # テスト（slow / live は除外）
uv run pytest -m slow              # 性能テスト
uv run ruff check . && uv run ruff format .
uv run mypy --strict src/
```
