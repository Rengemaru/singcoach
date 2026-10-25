# テスト仕様書 — singcoach

- バージョン: 0.1
- 最終更新: 2026-10-26
- 関連文書: [要件定義書](01_requirements.md) / [詳細設計書](03_detailed_design.md)

---

## 1. テスト方針

本システムのテストには、通常のソフトウェアとは違う難しさがある。「正解の歌声」が存在しないため、実際の録音だけでは計測が正しいかを判定できない。そこで、検証を3層に分ける。

| 層 | 目的 | 入力 | 自動化 |
|---|---|---|---|
| **A. 合成音テスト** | 計測ロジックが正しいか | 正解が既知の合成音 | pytest で全自動 |
| **B. 実声キャリブレーション** | 実際の声でしきい値が妥当か | 利用者の実録音 | 手動（記録表に記入） |
| **C. 評価の妥当性確認** | 指摘が利用者の実感と合うか | 解析結果と利用者の耳 | 手動 |

**A が通らない変更はマージしない。** B・C は、しきい値やプロンプトを変更したときに実施する。

カバレッジ目標: `features`・`diagnose`・`evaluate` は行カバレッジ 85% 以上。`cli`・`realtime` は対象外。

---

## 2. 合成音フィクスチャ（`tests/fixtures/synth.py`）

すべての合成音はシードを固定して生成する（NFR-02）。

| 関数 | 生成内容 | 主な用途 |
|---|---|---|
| `tone(midi_curve, harmonics=7, noise=0.01)` | 任意のピッチ曲線の倍音豊かな音 | 共通部品 |
| `steps(notes, dur=0.8, gap=0.3, jitter_semitones=0.1)` | 指定した音を順に伸ばし、間に無音 | 音域テスト |
| `glide(start, end, sec)` | 線形グライド | 換声点テストの基準 |
| `glide_with_jump(start, end, sec, at, jump)` | 途中で `jump` 半音跳ぶグライド | 跳び検出 |
| `glide_with_gap(start, end, sec, at, gap_ms)` | 途中に無音を挿入したグライド | 途切れ検出 |
| `vibrato(note, rate_hz, extent_cents, sec)` | ビブラート付きの持続音 | フェーズ2 |
| `scooped(note, attack_cents, settle_ms)` | 低く入って合わせる音 | フェーズ2 |
| `with_accompaniment(voice, level_db)` | 伴奏代わりの和音を混ぜる | 信頼度・分離 |

---

## 3. テストケース（フェーズ1）

### 3.1 単体テスト

| ID | 対象 | 入力 | 期待結果 | 要件 |
|---|---|---|---|---|
| UT-IO-01 | `io.load` | wav（22.05kHz 以外のレート） | 22.05kHz モノラルに変換される | FR-IN-01 |
| UT-IO-02 | `io.load` | 存在しないパス | `AudioLoadError` | FR-IN-01 |
| UT-IO-03 | `io.load` | m4a（ffmpeg で生成） | 読み込める（ffmpeg がない環境では skip） | FR-IN-01 |
| UT-PT-01 | `extract_pitch` | `tone` で A3 の持続音 | 有声フレームの中央値が 57.0±0.1 | FR-AN-01 |
| UT-PT-02 | `extract_pitch` | 無音 | 全フレーム `NaN` | FR-AN-01 |
| UT-RG-01 | `analyze_range` | `steps([50,48,47,45,57,62,67,69])` | 最低 A2・最高 A4（±20 セント）、幅 24±0.3 半音、安定音 8 件 | FR-DG-01 |
| UT-RG-02 | `analyze_range` | 各音 0.2 秒の `steps` | 安定音 0 件 → `NoStableNotesError` | FR-DG-01 |
| UT-RG-03 | `analyze_range` | `vibrato(A3, 6Hz, 40c)` | 安定音として 1 件検出（ビブラートで区間が割れない） | FR-DG-01 |
| UT-BR-01 | `analyze_break` | `glide(A2, A4, 4s)` | イベント 0 件 | FR-DG-02 |
| UT-BR-02 | `analyze_break` | `glide_with_jump(at=D4, jump=+3)` | jump 1 件、時刻誤差 ±0.05 秒、方向 up、jump_cents 200〜350 | FR-DG-02 |
| UT-BR-03 | `analyze_break` | `glide_with_gap(gap_ms=80)` | gap 1 件、時刻誤差 ±0.05 秒、gap_ms 40〜100 | FR-DG-02 |
| UT-BR-04 | `analyze_break` | `glide_with_gap(gap_ms=20)` | gap 0 件（`gap_min_sec` 未満） | FR-DG-02 |
| UT-BR-05 | `analyze_break` | 跳びと途切れの両方を 1 秒以上離して含む | 2 件、種類が正しい | FR-DG-02 |
| UT-BR-06 | `analyze_break` | 0.1 秒以内に跳び 2 回 | 1 件に統合される | FR-DG-02 |
| UT-BR-07 | `analyze_break` | 下降方向の跳び | 方向 down、jump_cents が負 | FR-DG-02 |
| UT-BR-08 | `analyze_break` | +12 半音の跳び | `octave_error_suspected = True` | FR-DG-02 |
| UT-BR-09 | `analyze_break` | 跳びの後で倍音を減らした合成音 | `hnr_after_db < hnr_before_db` | FR-DG-03 |
| UT-BR-10 | `roughness` | `glide` と、±30 セントの乱れを加えた `glide` | 後者の値が前者より大きい | FR-DG-04 |
| UT-CF-01 | `config` | ユーザー設定で 1 項目だけ上書き | その項目だけ変わり、他は既定値 | NFR-04 |

### 3.2 結合テスト

| ID | 内容 | 期待結果 | 要件 |
|---|---|---|---|
| IT-01 | CLI `diagnose range --file <合成音>` | 終了コード 0、`range.json`・`range.png`・`meta.json` が生成される | FR-DG-01, FR-FB-04 |
| IT-02 | CLI `diagnose break --file <合成音>` | 同上（break） | FR-DG-02 |
| IT-03 | 同じ入力で 2 回実行 | 2 つの JSON の計測値が完全一致 | NFR-02 |
| IT-04 | 出力 JSON | スキーマ検証に通る | FR-FB-01 |
| IT-05 | `meta.json` | 設定スナップショット・入力ハッシュ・ライブラリのバージョンを含む | NFR-02 |

### 3.3 性能テスト
| ID | 内容 | 期待結果 |
|---|---|---|
| PT-01 | 5 分の合成音で `diagnose break` | M5 Mac で 60 秒以内（`@pytest.mark.slow`、CI では skip） |

---

## 4. テストケース（フェーズ2・概要）

| ID | 内容 | 要件 |
|---|---|---|
| UT-RF-01 | `scooped(attack=-120c, settle=200ms)` → `attack_cents` -120±20、`settle_ms` 200±40 | FR-AN-05 |
| UT-RF-02 | `vibrato(6Hz, 40c)` → `rate_hz` 6±0.5、`extent_cents` 40±8 | FR-AN-05 |
| UT-CN-01 | 伴奏を +6dB で混ぜた区間の信頼度 < 伴奏なしの区間 | FR-AN-09 |
| UT-ST-01 | 環境の異なるセッションが推移集計に混ざらない | FR-HS-02 |
| UT-LLM-01 | モッククライアントで、評価 JSON にない数値を含む応答 → 警告が付く | FR-FB-02 |
| UT-LLM-02 | API 失敗 → 3 回再試行後、LLM なしのレポートが出る | FR-FB-02 |
| UT-LLM-03 | `llm_request.json` に音声データ（base64 等）が含まれない | NFR-01 |

LLM の実 API を叩くテストは `@pytest.mark.live` を付け、既定では実行しない。

---

## 5. 実声キャリブレーション（層 B）

しきい値の調整前後に実施し、`docs/calibration_log.md` に記録する。

| ID | 手順 | 確認すること |
|---|---|---|
| CAL-01 | 車で音域テストを 3 回録る | 最低・最高音のばらつきが ±1 半音以内か |
| CAL-02 | 車でサイレンを 3 回録る | 跳びの位置が毎回ほぼ同じ音域に出るか（換声点の再現性） |
| CAL-03 | 裏声だけのサイレン | `octave_error_suspected` の誤検出がどれくらい出るか |
| CAL-04 | 同じ曲を車とカラオケで録る（フェーズ3以降） | 指標の差＝カラオケ録音の計測誤差（OPEN-05） |
| CAL-05 | 録音を聴いて「跳んだ」と感じた箇所を先に書き出し、検出結果と照合 | 一致率。乖離した箇所は録音を聴き直して原因を分類 |

---

## 6. 評価の妥当性確認（層 C）

| ID | 手順 | 合格の目安 |
|---|---|---|
| VAL-01 | 解析を見る前に「ずれていたと思う箇所」を書き出し、結果と照合する | 一致・不一致を記録（合否は付けない。耳とツールの両方の校正に使う） |
| VAL-02 | LLM フィードバックの各指摘に、根拠の数値があるか確認 | 根拠のない指摘 0 件 |
| VAL-03 | 精密採点の項目（音程正確率など）と本システムの指標を並べて記録 | 傾向が逆転していないか |

---

## 7. 要件とテストの対応

| 要件 | テスト |
|---|---|
| FR-IN-01 | UT-IO-01〜03 |
| FR-AN-01 | UT-PT-01, 02 |
| FR-DG-01 | UT-RG-01〜03, IT-01 |
| FR-DG-02 | UT-BR-01〜08, IT-02 |
| FR-DG-03 | UT-BR-09 |
| FR-DG-04 | UT-BR-10 |
| FR-FB-01 | IT-04 |
| NFR-02 | IT-03, IT-05 |
| NFR-04 | UT-CF-01 |
