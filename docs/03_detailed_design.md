# 詳細設計書 — singcoach

- バージョン: 0.1
- 最終更新: 2026-10-26
- 関連文書: [基本設計書](02_design.md) / [テスト仕様書](04_test_spec.md)

本書はフェーズ1・2を詳細に、フェーズ3以降を骨子のみ定義する。後続フェーズは着手時に本書を更新する。

---

## 1. 共通定義

### 1.1 音声の内部表現
| 項目 | 値 |
|---|---|
| サンプリングレート | 22,050 Hz（`SR`） |
| チャンネル | モノラル（float32、-1.0〜1.0） |
| ホップ長 | 256 サンプル（約 11.6 ms、`HOP`） |
| ピッチの単位 | MIDI ノート番号（float）。無声フレームは `NaN` |
| 音程差の単位 | セント（100 セント = 半音） |

### 1.2 符号の規約（全モジュール・JSON・プロンプトで統一）
- セント: **マイナス = 基準より低い**、プラス = 高い
- タイミング (ms): **プラス = 遅れ**、マイナス = 早い

### 1.3 主要データ型（`src/singcoach/types.py`）
```python
@dataclass(frozen=True)
class Audio:
    samples: np.ndarray  # shape (n,), float32
    sr: int
    source: Path | None


@dataclass(frozen=True)
class PitchTrack:
    times: np.ndarray  # 秒
    midi: np.ndarray  # NaN = 無声
    voiced_prob: np.ndarray
    hop: int
    method: str  # "pyin" | "torchcrepe" | "rmvpe"


@dataclass(frozen=True)
class StableSegment:
    start_s: float
    end_s: float
    median_midi: float
    std_cents: float


@dataclass(frozen=True)
class BreakEvent:
    time_s: float
    type: Literal["jump", "gap"]
    direction: Literal["up", "down"]
    from_midi: float
    to_midi: float
    jump_cents: int
    gap_ms: int | None
    hnr_before_db: float | None
    hnr_after_db: float | None
    octave_error_suspected: bool  # |jump_cents| が 1200±150 のとき True
```

---

## 2. 設定（`config/default.toml`）

すべてのしきい値をここに置く（NFR-04）。コード内に数値を直書きしない。

```toml
[audio]
sr = 22050
hop = 256

[pitch]
method = "pyin"          # フェーズ2以降 "torchcrepe" / "rmvpe"
fmin_note = "C2"
fmax_note = "C6"
frame_length = 2048

[diagnose.range]
stable_tol_semitones = 0.5   # ±50 セント
stable_min_sec = 0.3

[diagnose.break]
jump_semitones_per_frame = 0.8
gap_min_sec = 0.03
gap_max_sec = 0.5
drop_db = 20.0               # 周囲の中央値からの音量低下
rms_frame_length = 512       # 途切れ検出用の短窓（約23ms）
local_window_sec = 0.5
merge_within_sec = 0.15
hnr_window_sec = 0.2
octave_error_tolerance_cents = 150

[evaluate]
min_confidence = 0.6
pitch_bands_cents = [10, 25, 50]   # 暫定。OPEN-04
notable_notes_per_segment = 5

# --- フェーズ3（基準あり評価の前処理）。詳細は §5 と specs/phase3_reference.md ---
[separate]                         # 音源分離（FR-AN-02）
model = "htdemucs"                 # 第一候補。採否は ADR で確定
two_stems = "vocals"
shifts = 0                         # 決定性のため乱数シフト平均なし（NFR-02）
overlap = 0.25
segment_sec = 0                    # 0 = モデル既定
device = "mps"                     # 利用不可なら "cpu"
cache_dir = "references/.separate_cache"  # 分離結果をキャッシュして再分離を避ける

[align]                            # 時間合わせ（FR-AN-04）
feature = "chroma_cqt"
metric = "cosine"
chroma_source = "vocals"           # "vocals" | "mix"。両系列を揃える（OPEN-P3-01）
global_constraints = true
band_rad = 0.25
subseq = false
hop = 256                          # ms 精度に影響（OPEN-P3-03）
cost_threshold = 0.5               # 整合失敗の判定（暫定。OPEN-P3-02）
max_slope_frames = 50

[reference]                        # 原曲登録（FR-IN-03）
dir = "references"
note_min_sec = 0.1
note_tol_semitones = 0.5

[llm]
provider = "ollama"               # "ollama"（ローカル）/ "anthropic"（クラウド）
model = "qwen2.5:14b"             # anthropic のときは "claude-sonnet-5-5" など
base_url = "http://localhost:11434/v1"   # ollama の OpenAI 互換エンドポイント
max_tokens = 4000
temperature = 0.3
history_sessions = 5
```

> フェーズ2は LLM をローカル先行にする（Ollama + qwen2.5:14b）。`FeedbackClient` でクラウド（Anthropic）に差し替え可能（§4.5）。

ユーザー上書きは `~/.config/singcoach/config.toml` を読み、`default.toml` に深いマージをする。

---

## 3. モジュール詳細（フェーズ1）

### 3.1 `io`
| 関数 | 入出力 | 仕様 |
|---|---|---|
| `load(path, sr) -> Audio` | ファイル → Audio | まず `librosa.load(sr=SR, mono=True)`。失敗する形式（m4a など。librosa 1.0 は audioread を廃止し libsndfile は AAC 非対応）は `ffmpeg` で一時 wav に変換してから読む。ffmpeg も失敗なら `AudioLoadError`（ffmpeg 未導入の可能性をメッセージに含める）。io を設定から独立させるため `sr` は引数で渡す |
| `record(seconds, out_path, sr) -> Path` | マイク → wav | 3 秒カウントダウン後に録音。ピーク < 0.01 なら「マイク権限を確認」の警告を出す（例外にはしない） |

### 3.2 `features.pitch`
`extract_pitch(audio, cfg) -> PitchTrack`
- フェーズ1は `librosa.pyin`。`voiced_flag == False` のフレームを `NaN` にする
- 実装は `PitchExtractor` プロトコルで抽象化し、`method` 設定で差し替え可能にする

```python
class PitchExtractor(Protocol):
    def __call__(self, audio: Audio, cfg: PitchConfig) -> PitchTrack: ...
```

### 3.3 `features.voice`
`hnr_mean(audio, t0, t1) -> float | None`
- parselmouth で区間を切り出し `to_harmonicity()`。-100 以下（無声）を除外して平均
- 区間が 0.05 秒未満なら `None`

### 3.4 `diagnose.range`
`analyze_range(track, cfg) -> RangeResult`

**安定区間の抽出アルゴリズム**
1. 有声フレームを先頭から走査し、区間を伸ばす
2. 現フレームの値が、区間内の中央値から `stable_tol_semitones` を超えて離れたら区間を閉じ、新区間を開始
3. 無声フレームで区間を閉じる
4. 長さ `stable_min_sec` 以上の区間だけ採用し、中央値・標準偏差（セント）を記録

**出力:** 最低・最高の安定音（音名＋最寄り半音からのセント）、音域幅（半音）、全安定音のリスト。安定音が 0 件なら `NoStableNotesError`（CLI で「各音を 0.5 秒以上伸ばしてください」と表示）

### 3.5 `diagnose.breaks`
`analyze_break(audio, track, cfg) -> BreakResult`

**跳びの検出:** 連続する有声フレーム間で `|Δmidi| >= jump_semitones_per_frame` のとき候補にする。

**途切れの検出:** pyin は短い無音を補間するため、ピッチではなく音量で検出する。
1. `rms_frame_length`（512）で RMS を計算し dB 化
2. 各フレームの周囲 ±`local_window_sec` の中央値を求める
3. 中央値より `drop_db` 以上低いフレームを「落ち込み」とする
4. 最初と最後の有声フレームの間にある、長さ `gap_min_sec`〜`gap_max_sec` の落ち込み連続区間を途切れとする
5. 前後 5 フレームの有声ピッチの中央値を from / to とする。どちらかが取れなければ除外

**統合:** 時刻順に並べ、`merge_within_sec` 以内の候補は先頭の 1 件に統合。

**付加情報:** 各イベントの前後 `hnr_window_sec` の HNR。`|jump_cents|` が 1200±`octave_error_tolerance_cents` なら `octave_error_suspected = True`。

> 注（実装で判明）: オクターブ跳躍は、下の音の第2倍音が上の音の基本波と重なるため、pyin が連続する有声フレームの「跳び」としては拾わない（遷移フレームが無声化する）。実際のオクターブ跳躍は声の切れ目を伴うことが多く、途切れ（gap）として検出され、前後の中央値の差がそのまま `jump_cents`（≈1200）になる。`octave_error_suspected` は jump・gap のどちらのイベントでも立ちうる。

**滑らかさ（roughness）:** 有声フレームのみを連結し、約 0.25 秒の移動中央値からの残差の標準偏差（セント）。有声フレームが 30 未満なら `None`。

> 注: 有声フレームのみを連結するため、途切れの前後をまたいで平滑化される。途切れ自体はイベントとして別途報告されるので許容する。

### 3.6 `report.plot`
`plot_pitch(track, path, title, segments=None, events=None)`
- 縦軸は MIDI、目盛りは C・E・G の音名
- 安定区間は緑の帯、イベントは赤の破線、`octave_error_suspected` は橙の破線
- フォントは `["Hiragino Sans", "Hiragino Kaku Gothic ProN", "sans-serif"]`

### 3.7 出力先
`sessions/<YYYYMMDD_HHMMSS>_<test>/` に `take.wav`（録音時のみ）、`<test>.json`、`<test>.png`、`meta.json`（設定のスナップショット、ライブラリのバージョン、入力ファイルのハッシュ）を保存する。`meta.json` は再現性（NFR-02）の確認に使う。

---

## 4. モジュール詳細（フェーズ2）

### 4.1 `evaluate.segment`
- 区間分割: 0.4 秒以上の無声区間でフレーズに分ける
- 信頼度: `confidence = 有声率 × クリッピングなし率 × (1 - 推定オクターブ誤り率)`。0〜1 に丸める。
  被覆項は pyin の voiced_prob 平均ではなく**有声率（F0 が取れたフレームの割合）**を使う。
  実声検証で voiced_prob の絶対値が系統的に低く（中央値 0.035／平均 0.18、有声率は 0.80）、
  voiced_prob 平均だと信頼できる区間まで min_confidence 未満に沈め全除外したため
  （`research/experiment_realvoice_results.md`、ADR 0001 の注記）。有声率は無声化・オクターブ誤り・
  クリップで素直に下がり解釈も明快。

### 4.2 `evaluate.reference_free`（FR-AN-05）
| 指標 | 定義 |
|---|---|
| `scoop_ratio` | 0.3 秒以上の音のうち、入りの 100ms の平均が安定部より 50 セント以上低い割合 |
| `attack_cents` / `settle_ms` | 入り直後のずれ / 安定部の ±25 セントに入るまでの時間 |
| `stability_std_cents` | 安定部（入り 100ms を除く）の標準偏差。ビブラート区間は除外 |
| ビブラート | 0.5 秒以上の音で、ピッチ残差の 4〜8Hz 帯にピークがあれば検出。`rate_hz`、`extent_cents`（ピーク間の半分） |

> 注（実装で判明）: 本線のピッチ（frame_length=2048）は約93msの窓で、6Hz前後のビブラートの振幅を半分近くまで減衰させる（40c→約20c）。そのため `extent_cents` は対象区間を短窓（`vibrato_frame_length=1024`）で**再解析**して求める。rate は本線でも正確。torchcrepe/RMVPE は引き続き保留。
| `dynamics_range_db` | フレーズごとの RMS（dB）の 95 パーセンタイル − 5 パーセンタイル |
| 換声点の挙動 | 3.5 の跳び・途切れ検出を曲全体に適用 |

### 4.3 評価 JSON（`schemas/evaluation.schema.json`）
構造は以下。完全なスキーマは JSON Schema で定義し、出力時に検証する（不一致なら例外）。

```
schema_version, session{id, recorded_at, mode, song, recording{environment, mic, separation}},
reliability{overall, voiced_frame_coverage, low_confidence_segments, warnings},
summary{pitch{...,by_register[]}, expression{...}, rhythm{...}, voice_quality{...}},
segments[{id, label, start_s, end_s, lyric, confidence, notable_notes[]}],
history{same_environment_sessions, trend{}}
```
- `notable_notes` は区間ごとにずれの絶対値の大きい順に最大 `notable_notes_per_segment` 件
- 基準なし評価では `pitch` の基準比較フィールドを `null` にする

### 4.4 `store`（SQLite）
```sql
CREATE TABLE sessions (
  id TEXT PRIMARY KEY,            -- 20261025_201500_analyze
  recorded_at TEXT NOT NULL,
  mode TEXT NOT NULL,             -- diagnose_range | diagnose_break | cover | free
  environment TEXT NOT NULL,      -- karaoke | car | home
  song_title TEXT,
  evaluation_path TEXT NOT NULL,  -- 評価 JSON のパス
  reliability REAL
);
CREATE TABLE metrics (
  session_id TEXT REFERENCES sessions(id),
  name TEXT NOT NULL,             -- 例: pitch.mean_abs_cents
  value REAL,
  PRIMARY KEY (session_id, name)
);
CREATE INDEX idx_metrics_name ON metrics(name);
```
- 推移は `environment` が同じセッションだけで集計する（声質指標の相対比較のため）
- マイグレーションは `PRAGMA user_version` で管理する

### 4.5 `llm`
- `FeedbackClient` プロトコルで抽象化し、`LocalClient`（Ollama の OpenAI 互換）と `AnthropicClient` を実装する（provider 設定で切替。Gemini は後で追加可能）
- 入力: システムプロンプト（`prompts/feedback_system.md`）＋ ユーザーメッセージ（評価 JSON ＋ 履歴要約）
- **入力の間引き（実装で追加）:** 小型ローカルモデルの書式崩れ対策として、LLM へは `compact_for_llm` で軽量化した評価 JSON を渡す（要点の summary / reliability / history は残し、区間は信頼できるものだけ・`notable_notes` を上限まで）。数値照合は元のフル評価 JSON と行う
- **応答の検証:** 応答中の数値（`-?\d+(\.\d+)?` に単位 c / セント / ms / dB / Hz が続くもの）を抽出し、評価 JSON 内の値と照合する。一致しない数値があれば警告をレポート末尾に付ける（応答は破棄しない）
- **フォーマットの担保（実装で追加）:** 応答が規定の見出し（総評 / 優先課題 / 評価対象外）を欠く場合は最大 1 回だけ再生成する。NFR-06 は「通常 1 回、形式を外したときのみ +1 回まで」と運用する
- API エラーは 3 回まで指数バックオフで再試行。失敗時は評価 JSON とグラフだけでレポートを出す
- 送信内容を `sessions/<id>/llm_request.json` に保存する（NFR-01 の監査用。音声が含まれていないことを確認できる）

---

## 5. フェーズ3以降（骨子）

| モジュール | 方針 |
|---|---|
| `preprocess.separate` | Demucs と audio-separator を同じ素材で比較し、ADR に結果を記録してから採用 |
| `preprocess.octave` | 利用者と基準のピッチ差の中央値を求め、1200 の整数倍に最も近い値をオクターブ補正量とする。補正量はレポートに明示 |
| `preprocess.align` | クロマ特徴とピッチで DTW。カラオケ版の構成差を吸収 |
| `reference` | 原曲を分離 → ピッチ抽出 → 音符化して `references/<曲ID>/` に保存。曲 ID は「タイトル_アーティスト」のスラッグ |
| `report.pdf` | LRC の行ごとに区間を対応付け、行の下に指摘を書き込む。歌詞本文は利用者提供のファイルを読むだけ（下記 §5.1 で本文化） |
| `realtime` | sounddevice のコールバックで 2048 サンプルごとに軽量ピッチ推定。描画は別スレッド |

### 5.1 歌詞PDF（`report.pdf` / FR-FB-05・FR-IN-06、実装済み）

- 入力: `analyze --song` が出力する `basis_notes.json`（音ごと比較。`t`=原曲秒 / `cents` / `onset_dev_ms` / `excluded`）と、利用者提供の LRC（`lyrics.parse_lrc` で `LyricLine(time_s, text)` に）。
- 対応付け: LRC・基準音符とも**原曲タイムライン**なので、行区間 `[time_s_i, time_s_{i+1})` に入る音を直接集約する。
- 指摘生成（`build_line_advice`、決定的・LLM 不使用）: 行内の対象音（`excluded is None` かつ `cents` 有）から
  - 音程傾向（中央値が `[report].line_flat_cents` 以上で「低め/高め」）
  - 安定性（50c 超が `[report].line_unstable_ratio` 以上で「不安定」）
  - リズム（onset ずれ平均が `[evaluate.reference_based].onset_tendency_tol_ms` 超で「走り/遅れ」）
  を重大度順に最大 `[report].max_advice_per_line` 件。各指摘に直し方テンプレートを添える。対象外の音は使わない（NFR-05）。
- 出力（`write_lyrics_pdf`）: reportlab。日本語は既定で組み込み CID フォント（`[report].font_cid`、ファイル不要）。TrueType を埋め込む場合のみ `[report].font_path`（Hiragino は CFF のため TTFont 不可）。音声は PDF に含めない（NFR-01）。
- CLI: `singcoach report <session> --lrc <path> [--out]` → `<session>/lyrics_feedback.pdf`。

---

## 6. エラー処理とログ

| 例外 | 発生条件 | CLI の表示 |
|---|---|---|
| `AudioLoadError` | 読み込み失敗 | ファイルパスと、ffmpeg 導入の確認を促す |
| `NoStableNotesError` | 音域テストで安定音なし | 録り方の指示 |
| `SchemaValidationError` | 評価 JSON がスキーマ不一致 | 内部エラーとして詳細をログへ |
| `LLMUnavailableError` | API 失敗 | LLM なしでレポートを出したことを通知 |

ログは標準の `logging` を使い、`sessions/<id>/run.log` に DEBUG、コンソールに INFO を出す。
