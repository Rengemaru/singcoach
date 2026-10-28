# Spec: フェーズ3 — 原曲基準の登録・音源分離・時間合わせ・基準あり評価

- ステータス: Draft（調査反映済み・レビュー待ち）
- 対応要件: FR-IN-03, FR-AN-02, FR-AN-03, FR-AN-04, FR-AN-06, FR-AN-07, NFR-01, NFR-02, NFR-04, NFR-05
- 参照: [詳細設計書 §5](../docs/03_detailed_design.md) / [要件定義 §FR-IN/FR-AN](../docs/01_requirements.md) / [テスト仕様書 §4](../docs/04_test_spec.md) / `schemas/evaluation.schema.json` / `schemas/examples/evaluation_example.json`

---

## 目的

重点曲について、**原曲という基準**と比較した評価を成立させる。フェーズ2の基準なし評価（しゃくり・安定性・ビブラート・音量・換声点）に、**音ごとのピッチずれ（セント）・音域別の傾向・発音タイミングのずれ（ms）**を加える。

そのために必要な前処理を揃える:
1. 原曲音源を登録して基準データ（ピッチ曲線・音符列・クロマ）を作る（FR-IN-03）
2. 伴奏入り録音からボーカルを分離する（FR-AN-02）
3. 利用者がオクターブ下で歌っている場合を自動判定・補正する（FR-AN-03）
4. カラオケ版と原曲の尺・構成差を DTW で吸収して時間を合わせる（FR-AN-04）

評価 JSON（`schemas/evaluation.schema.json`）は既に基準あり用のフィールド（`pitch.median_signed_cents` / `by_register` / `summary.rhythm` / `expression.ref_*` / `session.song.key_offset_semitones` / `recording.separation`）を備えている。フェーズ3は**それらの `null` を実値で埋める**実装になる。

## 前提・方針

- **測ると話すの分離を厳守する。** 分離・整合・比較はすべてローカルの信号処理で決定的に行う。LLM には従来どおり評価 JSON とテキストだけを渡す（NFR-01）。
- **決定性はキャッシュで担保する（重要）。** 音源分離（PyTorch/MPS）は bit-exact 再現が保証されない。そこで分離結果（ボーカル wav）を**入力ハッシュ＋モデル名＋設定ハッシュをキーに保存**し、同じ入力・同じ設定なら再分離せずキャッシュを再利用する。分離の下流（ピッチ抽出・整合・比較）は決定的なので、分離出力さえ固定できればパイプライン全体で NFR-02 を満たせる。原曲側は `references/<曲ID>/` に、利用者録音側はローカルキャッシュに置く（どちらもコミット禁止）。
- **分離の採否は ADR で決める。** 第一候補は **Demucs（`htdemucs`, `--two-stems=vocals`, `shifts=0`）**。依存が軽く非決定要素を潰しやすい。品質がピッチ推定精度を律速すると実測で判明した場合に限り、第二候補 **audio-separator（BS-Roformer / Mel-Band RoFormer）** へ切替。比較結果を `docs/adr/` に記録してから採用を確定する。
- **アラインメントは追加依存なしで始める。** `librosa.feature.chroma_cqt` + `librosa.sequence.dtw` + numpy/scipy で実装する。精度不足が実測で出たら synctoolbox（MrMsDTW）を ADR 付きで提案する。
- ピッチ推定は当面 `pyin` を継続（torchcrepe / RMVPE は保留）。
- しきい値はすべて `config/default.toml`（NFR-04）。集計は Python 側（LLM に計算させない）。
- 評価対象外にした区間は理由とともに必ず出力する（NFR-05）。整合に失敗した区間・分離が信頼できない区間はここに回す。

## 技術方針（調査に基づく決定）

### 音源分離（`preprocess.separate`）
- 既定モデル `htdemucs`、`two_stems="vocals"`、`shifts=0`（乱数平均を無効化）、`overlap` / `segment` を config 固定、`device="mps"`（CPU フォールバック可）。
- 原曲・利用者録音の両方に適用する。結果は wav でキャッシュ。
- **要検証:** M5 + 最新 PyTorch での MPS 安定性、5分曲の処理時間（NFR-03 は分離を性能目標から除外済み）。モデル重みのライセンス（個人利用・外部送信なしだが記載前に確認）。

### 時間合わせ（`preprocess.align`）
- 特徴量: `chroma_cqt`（`metric="cosine"`）。DTW: `librosa.sequence.dtw`、`global_constraints` / `band_rad`（サコエ・チバ バンド）・`subseq` を config 化。
- **実装注意:** librosa の `wp`（ワープパス）は**終端→始端の逆順**で返るので `wp[::-1]` で昇順化してから使う（なぜ: librosa ギャラリーの慣例。実装時に実データで始端/終端を必ず確認する）。
- フレーム対応 → 時刻対応は `librosa.frames_to_time`（HOP を明示）→ `np.interp` で単調写像を作る。
- **ms 精度は二段構え:** DTW の素の分解能は 1 フレーム ≈ 11.6ms（HOP=256）が下限。各音の発音タイミングずれは、DTW の大局対応の上で **onset 検出（`librosa.onset.onset_detect` / RMS 立ち上がり）**を使って精密化する。
- **整合失敗の検知:** ①パス長で正規化した整合コストが閾値超、②ワープパスの局所勾配が極端（片方が停止）、③バンド縁への長い張り付き。該当区間は `confidence` を下げて `notable_notes` から除外し、`low_confidence_segments` に記録。

### オクターブ補正（`preprocess.octave`）
- 利用者と基準のピッチ差の中央値を求め、1200 の整数倍に最も近い値を補正量とする（詳細設計 §5）。補正量は評価 JSON（`song.key_offset_semitones`）とレポートに明示する。
- 音ごとのセント差計算の前に適用する。

## 未決事項（要検証・OPEN）

- **OPEN-P3-01（最重要）:** クロマを「原曲ミックス」で取るか「分離ボーカル」で取るか。利用者側が分離ボーカル・原曲側がミックスだと和声情報が食い違い誤対応しうる。**両系列を同種に揃える**のが安全（両方ボーカル or 両方ミックス）。どちらに揃えるかは実素材で比較して決める。
- **OPEN-P3-02:** 整合コスト閾値・`band_rad`・勾配異常の閾値は素材依存。実声キャリブレーションで調整する。
- **OPEN-P3-03:** リズムずれの ms 精度が HOP=256 で十分か。不足ならアラインメント専用に別ホップを使う。
- **OPEN-P3-04:** 分離モデル（Demucs vs audio-separator）の最終採用は ADR の実測比較後に確定。
- **OPEN-P3-05:** 原曲の音符化（ピッチ曲線 → note onset 列）の手法と、歌詞 LRC（FR-IN-06 はフェーズ4）との対応づけはフェーズ3では最小限（音符列のみ。LRC 連携はフェーズ4）。

## 成果物

1. `config` 拡張: `[separate]`（model / two_stems / shifts / overlap / segment / device / cache_dir）、`[align]`（feature / metric / band_rad / global_constraints / subseq / cost_threshold / slope 異常閾値）、`[reference]`（保存先・音符化パラメータ）
2. 依存追加: `demucs>=4.1,<5`（`torch` / `torchaudio` を推移的に導入）。`ffmpeg` は既存前提と共用。audio-separator は ADR 採用時に追加
3. `src/singcoach/preprocess/separate.py`: 分離とキャッシュ（FR-AN-02）
4. `src/singcoach/preprocess/align.py`: クロマ DTW・時刻写像・失敗検知（FR-AN-04）
5. `src/singcoach/preprocess/octave.py`: オクターブ補正量の算出と適用（FR-AN-03）
6. `src/singcoach/reference/`: 原曲登録（分離 → ピッチ抽出 → 音符化 → `references/<曲ID>/` 保存）、曲 ID 解決（FR-IN-03）
7. `src/singcoach/evaluate/reference_based.py`: 音ごとのセント差・`by_register`・`median_signed_cents`・リズム（`onset_dev_ms`）・`expression.ref_*`（FR-AN-06, FR-AN-07）
8. `src/singcoach/types.py` 追加: `NoteEvent`, `Reference`, `Alignment`（下記）
9. 合成音フィクスチャ追加: 原曲／ずらした歌唱のペア、尺違い（間奏挿入）ペア、オクターブ下歌唱
10. テスト仕様書 §4 への追加（UT-SEP-*, UT-AL-*, UT-OCT-*, UT-RB-*, IT-RB-*）
11. CLI: `reference add|list`、`analyze --song <id>` の基準あり経路
12. ADR: `docs/adr/0001-source-separation.md`（Demucs vs audio-separator の比較結果）

## 型の追加（`src/singcoach/types.py`）

```python
@dataclass(frozen=True)
class NoteEvent:
    onset_s: float
    offset_s: float
    midi: float          # 基準の音高（MIDI）

@dataclass(frozen=True)
class Reference:
    song_id: str         # "タイトル_アーティスト" のスラッグ
    title: str
    artist: str
    pitch: PitchTrack
    notes: tuple[NoteEvent, ...]
    chroma_path: Path    # 事前計算クロマの保存先

@dataclass(frozen=True)
class Alignment:
    warp_ref_s: np.ndarray    # 昇順の原曲時刻
    warp_user_s: np.ndarray   # 対応する利用者時刻
    cost_normalized: float    # パス長で正規化した整合コスト
    reliable: bool            # 失敗検知の結果
```

## 実装手順

各ステップ完了時にテスト・`ruff check`・`mypy --strict src/` を通してから次へ進む。着手時に対応する GitHub Issue を作る。

1. **config 拡張** — `[separate]` / `[align]` / `[reference]` を追加。既定値を置く。
2. **合成音フィクスチャ** — 原曲／歌唱ペア（既知のセント差・ms ずれ）、尺違いペア（間奏挿入）、オクターブ下歌唱。シード固定。
3. **`preprocess.separate`（FR-AN-02）** — Demucs ラッパ＋キャッシュ（ハッシュキー）。ADR 用に audio-separator でも分離できる口を残す。
4. **`preprocess.octave`（FR-AN-03）** — ピッチ差中央値 → 1200 の整数倍補正。合成音のオクターブ下ケースで検証。
5. **`preprocess.align`（FR-AN-04）** — chroma_cqt → `sequence.dtw` → 時刻写像 → 失敗検知。`wp` 逆順の扱いをコメントで明記。尺違い合成音で検証。
6. **`reference`（FR-IN-03）** — 原曲を分離 → ピッチ → 音符化 → `references/<曲ID>/` に保存。再登録は上書き。
7. **`evaluate.reference_based`（FR-AN-06, FR-AN-07）** — アラインメント後、原曲音符列へ逆写像して音ごとのセント差・`by_register`・`median_signed_cents` を算出。onset 検出で `onset_dev_ms` とリズム傾向を算出。`expression.ref_*`（基準のビブラート率・音量起伏・contour 相関）を埋める。
8. **評価 JSON の統合** — `--song` 指定時は基準ありフィールドを実値で埋め、`session.song` / `recording.separation` を記録。スキーマ検証を通す。
9. **CLI・ADR** — `reference add|list`、`analyze --song`。ADR に分離比較を記録。

## CLI 仕様

```
singcoach reference add <original_audio> --title TITLE --artist ARTIST [--lrc PATH] [--config PATH]
singcoach reference list
singcoach analyze <file> --song <song_id> [--env karaoke|car|home] [--mode cover]
                         [--separate/--no-separate] [--out DIR] [--config PATH]
```

- `reference add`: 原曲音源を分離 → ピッチ抽出 → 音符化し、`references/<曲ID>/`（ピッチ・音符列・クロマ・メタ）に保存。曲 ID は「タイトル_アーティスト」のスラッグ。
- `analyze --song <id>`: 基準あり評価。録音を（必要なら分離して）基準と時間合わせ・オクターブ補正し、音ごとのずれ・音域別・リズムを評価 JSON に書く。`--song` 省略時はフェーズ2の基準なし評価のまま（後方互換）。
- `--separate` は既定で `--env karaoke` のとき ON。`--no-separate` で明示 OFF。

コンソール出力の例（抜粋）:
```
=== 基準あり評価: かくれんぼ / AliA ===
オクターブ補正: -12 セント×... → キー -1 オクターブと判定（補正済み）
時間合わせ: 整合コスト 0.18（良好）
ピッチ: 平均絶対ずれ 31.5c / 中央値 -12.0c（低め傾向）
  音域別: C3-B3 -3.1c / C4-B4 -9.8c / C5- -38.6c（高音でぶら下がり）
リズム: 平均 +18ms（わずかに遅れ）
⚠ seg_04 は分離の信頼度が低く評価対象外
結果: sessions/20261027_xxxx_analyze/
```

## 受け入れ条件

- [ ] テスト仕様書 §4 追加分の UT（UT-SEP-*, UT-AL-*, UT-OCT-*, UT-RB-*）と IT-RB-* が通る（実分離を伴うものは `@pytest.mark.slow`）
- [ ] `ruff check` と `mypy --strict src/` がエラーなし
- [ ] しきい値がコードに直書きされていない（`config/default.toml` のみ）
- [ ] **分離結果をキャッシュした状態で**、同じ入力・同じ設定で 2 回 `analyze --song` して評価 JSON の計測値が完全一致する（NFR-02）
- [ ] 評価 JSON が `schemas/evaluation.schema.json` に適合し、基準ありフィールドが実値で埋まる（FR-AN-06）
- [ ] 合成音の既知セント差・既知 ms ずれを、許容誤差内で復元できる
- [ ] オクターブ下歌唱を自動補正して比較できる（FR-AN-03）
- [ ] 尺・構成が違う（間奏挿入）合成音ペアで時間合わせが破綻せず、破綻時は該当区間を評価対象外として報告する（NFR-05）
- [ ] `llm_request.json` に音声データが含まれない（NFR-01）
- [ ] ADR に Demucs / audio-separator の比較と採用判断が記録されている

## 対象外（後続フェーズ）

- 歌詞 PDF レポート（FR-FB-05）・LRC 行対応・リアルタイム表示（フェーズ4）
- jitter / shimmer / 歌手フォルマント帯域比・参照歌手比較（フェーズ5）
- DAM★とも録音の入力対応（FR-IN-05、検証後に確定）
- torchcrepe / RMVPE への切り替え（保留。必要時に ADR）
- synctoolbox（MrMsDTW）への移行（librosa で精度不足が実測で出た場合のみ ADR）

## 完了後に行うこと

- 実声で重点曲を録り、基準あり評価の妥当性をテスト仕様書 層C（CAL・評価妥当性）で確認する
- OPEN-P3-01〜05 を実データで判断し、`config` のしきい値と ADR を更新する
- 詳細設計書 §5 の該当モジュール（骨子）を、確定した仕様で本文化する
- フェーズ4（PDF レポート・LRC・リアルタイム）の Spec を作成する
