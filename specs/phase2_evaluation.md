# Spec: フェーズ2 — 基準なし評価・評価JSON・LLMフィードバック・履歴

- ステータス: Ready
- 対応要件: FR-AN-05, FR-AN-09, FR-FB-01, FR-FB-02, FR-FB-03, FR-FB-06, FR-HS-01, FR-HS-02, NFR-01, NFR-02, NFR-04, NFR-06
- 参照: [詳細設計書 §4](../docs/03_detailed_design.md) / [テスト仕様書 §4](../docs/04_test_spec.md) / `prompts/feedback_system.md` / `schemas/examples/evaluation_example.json`

---

## 目的

録音（分離済みボーカルを含む）から、基準（原曲）なしで歌唱の指標を計測し、**定められた評価 JSON** に落とし、履歴に蓄積する。評価 JSON と履歴要約を **LLM に渡して日本語フィードバック文**を生成する。計測はローカルで決定的に行い、LLM は数値の解釈と言語化だけを担う。

フェーズ1の診断（単発テスト）に対し、フェーズ2は**曲全体（1録音）を通した評価**を初めて成立させる。

## 前提・方針

- **LLM はローカル先行。** 既定は Ollama 上の `qwen2.5:14b`（OpenAI 互換 API）。`FeedbackClient` プロトコルでクラウド（Anthropic）に差し替え可能にする（設計書 §4.5）。
- **測ると話すの分離を厳守。** LLM に渡すのは評価 JSON と履歴要約のテキストのみ。音声は渡さない（NFR-01）。
- **根拠のない評価を出さない。** 応答中の数値を評価 JSON と照合し、一致しない数値には警告を付ける（破棄はしない）。
- ピッチ推定は当面 `pyin` を継続する（torchcrepe / RMVPE は保留。必要になった時点で ADR で判断）。
- しきい値はすべて `config/default.toml`（NFR-04）。集計は Python 側で行い、LLM に計算させない。

## 成果物

1. `config` 拡張: `[llm]` に `provider`（"ollama" | "anthropic"）と `base_url` を追加（#3）
2. 合成音フィクスチャ追加: `vibrato` / `scooped` / `with_accompaniment`（#4）
3. `features` 拡張: 基準なし指標（しゃくり・attack/settle・安定性・ビブラート・音量起伏）（#5）
4. `src/singcoach/evaluate/segment.py`: 区間分割・信頼度算出（#6）
5. `src/singcoach/evaluate/reference_free.py`: 基準なし指標の集計と `notable_notes`（#5, #7）
6. `schemas/evaluation.schema.json` と評価 JSON の生成・検証（#7）
7. `src/singcoach/store/`: SQLite 履歴（sessions / metrics）と環境別の推移集計（#8）
8. `src/singcoach/llm/`: `FeedbackClient` プロトコル、`LocalClient`（Ollama）、`AnthropicClient`、応答検証、監査保存（#9）
9. `src/singcoach/report/markdown.py`: フィードバックの Markdown レポートと推移比較（#10）
10. CLI: `analyze` / `feedback` / `history`（#10）
11. テスト仕様書 §4 のテスト（UT-RF-*, UT-CN-01, UT-ST-01, UT-LLM-*）

## 実装手順（Issue と対応）

各ステップ完了時にテスト・ruff・`mypy --strict src/` を通してから次へ進む。

1. **#3 config 拡張** — `[llm]` に provider / base_url。既定はローカル。
2. **#4 合成音** — `scooped(note, attack_cents, settle_ms)`, `with_accompaniment(voice, level_db)`（`vibrato` は既存を利用）。
3. **#5 基準なし指標**（詳細設計 §4.2）:
   - `scoop_ratio`: 0.3 秒以上の音のうち、入り 100ms の平均が安定部より 50 セント以上低い割合
   - `attack_cents` / `settle_ms`: 入り直後のずれ / 安定部の ±25 セントに入るまでの時間
   - `stability_std_cents`: 安定部（入り 100ms を除く）の標準偏差（ビブラート区間は除外）
   - ビブラート: 0.5 秒以上の音でピッチ残差の 4〜8Hz 帯にピーク → `rate_hz`, `extent_cents`
   - `dynamics_range_db`: フレーズ RMS(dB) の 95 − 5 パーセンタイル
4. **#6 区間分割・信頼度**（詳細設計 §4.1）:
   - 0.4 秒以上の無声でフレーズ分割
   - `confidence = 有声確率平均 × クリッピングなし率 × (1 − 推定オクターブ誤り率)`、0〜1 に丸め
5. **#7 評価 JSON**（詳細設計 §4.3）:
   - `schemas/evaluation.schema.json`。構造は `schemas/examples/evaluation_example.json` に準拠
   - `notable_notes` はずれ絶対値の降順で最大 `notable_notes_per_segment` 件
   - 基準なし評価では比較系フィールド（`*ref*`, `median_signed_cents` の基準差など）を `null`
   - 出力時にスキーマ検証（不一致は `SchemaValidationError`）
6. **#8 履歴 DB**（詳細設計 §4.4）:
   - `sessions` / `metrics` テーブル、`PRAGMA user_version` でマイグレーション
   - 推移は `environment` が同じセッションだけで集計
7. **#9 LLM**（詳細設計 §4.5）:
   - `FeedbackClient` プロトコル、`LocalClient`（Ollama `/v1`）、`AnthropicClient`
   - 応答中の数値（`-?\d+(\.\d+)?` に c/セント/ms/dB/Hz が続くもの）を評価 JSON と照合 → 不一致は警告
   - API 失敗は 3 回指数バックオフ、失敗時は LLM なしでレポート
   - 送信内容を `sessions/<id>/llm_request.json` に保存（音声非含有の監査）
8. **#10 CLI・レポート**:
   - `analyze` → 評価 JSON → DB 保存、`feedback` → LLM → Markdown、`history` → 推移表示

## CLI 仕様

```
singcoach analyze  <file> [--env karaoke|car|home] [--mode cover|free] [--out DIR] [--config PATH]
singcoach feedback <session> [--provider ollama|anthropic] [--config PATH]
singcoach history  [--metric NAME] [--env ENV]
```

- `analyze`: 基準なし評価のみ（基準あり・分離はフェーズ3）。評価 JSON とグラフを `sessions/<id>/` に出力し、履歴 DB に保存。
- `feedback`: 既存セッションの評価 JSON ＋ 履歴要約を LLM に渡し、Markdown レポートを出力。LLM が落ちても JSON とグラフでレポートを出す。
- `history`: 同一 `environment` の推移を表示。

## 受け入れ条件

- [ ] テスト仕様書 §4 の UT（UT-RF-01/02, UT-CN-01, UT-ST-01, UT-LLM-01/02/03）が通る（実 API は `@pytest.mark.live` で既定除外）
- [ ] `ruff check` と `mypy --strict src/` がエラーなし
- [ ] しきい値がコードに直書きされていない（`config/default.toml` のみ）
- [ ] 同じ入力・同じ設定で 2 回 `analyze` して、評価 JSON の計測値が完全一致する（NFR-02）
- [ ] 評価 JSON が `schemas/evaluation.schema.json` に適合する（FR-FB-01）
- [ ] `llm_request.json` に音声データ（base64 等）が含まれない（NFR-01）
- [ ] 分離済みボーカル mp3 を `analyze` → `feedback` まで通せる
- [ ] LLM 呼び出しは 1 解析につき 1 回（NFR-06）

## 対象外（後続フェーズ）

- 基準あり評価、音源分離、オクターブ補正、DTW 時間合わせ（フェーズ3）
- 歌詞 PDF レポート、リアルタイム表示（フェーズ4）
- jitter / shimmer / 歌手フォルマント帯域比、参照歌手比較（フェーズ5）
- torchcrepe / RMVPE への切り替え（保留。必要時に ADR）
