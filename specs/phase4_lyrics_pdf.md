# Spec: フェーズ4 — 歌詞PDFへの指摘書き込み

- ステータス: Draft
- 対応要件: FR-IN-06（歌詞の行ごとのタイムスタンプ=LRC を曲に紐付け）/ FR-FB-05（歌詞PDFに行ごとの指摘を書き込む）/ NFR-01 / NFR-04 / NFR-05
- 参照: [詳細設計 §5 report.pdf](../docs/03_detailed_design.md) / [基本設計 §3,§4](../docs/02_design.md) / [要件 FR-FB-05/FR-IN-06](../docs/01_requirements.md)

本フェーズのうち **歌詞PDF（FR-FB-05 ＋ FR-IN-06）** のみを対象とする。リアルタイム表示（FR-RT-01）は別 Spec。

## 目的

基準あり評価の計測値を、**実際の歌詞の各行の下に「どこをどう直せば上手くなるか」として書き込んだ PDF** を出力する。
「録音を聴く → 直す所を 1 つ決める → 録り直す」を、歌詞という最も自然な単位で支える（プロジェクトの核心）。

## 前提・方針

- **歌詞本文は利用者が用意する。** システムは歌詞を取得・配布しない（制約）。入力は **LRC 形式**（行＋時刻 `[mm:ss.xx]`）。
- LRC の時刻は**原曲タイムライン**。基準音符（`reference.notes`）の `onset_s` も原曲時刻なので、**行→音符の対応は原曲時刻で直接取れる**（整合は評価時に済み）。
- 指摘は **1 行あたり 1〜2 件**。重大度の高い順に選ぶ。評価対象外（整合失敗・オクターブ曖昧）の音は使わない（NFR-05）。
- **LLM は使わない。** 指摘文は計測値から決定的に生成する（テンプレート）。PDF に音声は含めない（NFR-01）。
- しきい値は `config/default.toml` の `[report]` に置く（NFR-04）。日本語フォントはヒラギノを埋め込む。

## データフロー

```
analyze --song 実行時:
  基準あり評価の音ごと比較(NoteComparison) を session に basis_notes.json として保存
    [{t: ref_onset_s(原曲秒), cents: signed_cents|null, onset_dev_ms|null, excluded}]

report --lrc <file> 実行時:
  LRC 解析 → 行[(time_s, text)]
  各行 i の区間 [t_i, t_{i+1}) に入る basis_notes を集約
  → 行ごとの指摘（音程・リズム）を生成
  → 歌詞PDF（行＋その下に指摘）を出力
```

## 成果物

1. 依存追加: `reportlab>=4.0`（PDF・日本語フォント埋め込み）
2. `config` 拡張: `[report]`（フォントパス・指摘しきい値）
3. `src/singcoach/types.py`: `LyricLine`（time_s, text）追加
4. `src/singcoach/lyrics.py`: LRC 解析（葉モジュール。`parse_lrc(path) -> tuple[LyricLine, ...]`）
5. `src/singcoach/report/pdf.py`: 行への指摘集約（`build_line_advice`）＋ 歌詞PDF 生成（`write_lyrics_pdf`）
6. `analyze --song` に basis_notes.json 出力を追加
7. CLI: `singcoach report <session> --lrc <path> [--out]`（歌詞PDF を出力）
8. 入力場所: `lyrics/`（LRC を置く。本文は gitignore。README）
9. テスト: UT-LRC-01（LRC 解析）、UT-LY-01（行への集約・指摘選択）、IT-LY-01（report で PDF 生成・終了0）
10. テスト仕様 §（UT-LRC/UT-LY/IT-LY）追加、詳細設計 §5 の report.pdf 本文化

## 型（`types.py`）

```python
@dataclass(frozen=True)
class LyricLine:
    time_s: float   # 原曲タイムラインの行開始時刻
    text: str
```

## 指摘の生成（行ごと、決定的）

行区間の対象音（`excluded is None` かつ `cents is not None`）を集約:
- **音程の傾向**: 中央値 `median_signed`。`|median| >= [report].line_flat_cents` なら「全体に低め/高め（中央値 X c）」。
- **音程の安定性**: 50c 超の割合が `[report].line_unstable_ratio` 以上なら「音程が不安定（Y%が半音の半分以上ずれ）」。
- **リズム**: 行内 `onset_dev_ms` 平均が `[evaluate.reference_based].onset_tendency_tol_ms` 超なら「走り/遅れ（Z ms）」。
- 各指摘に短い**直し方**を添える（テンプレート。例: 低め→「少し上から当てる/喉を開ける」）。
- 対象音ゼロ（間奏・評価対象外）の行は「（この行は評価対象外）」。
- 重大度（|median|・不安定率・|onsetずれ|）の上位 **1〜2 件**だけ書く。

## CLI 仕様

```
singcoach report <session_dir> --lrc <lrc_path> [--out <pdf_path>] [--config PATH]
```
- `<session_dir>`: `analyze --song` が作ったセッション（basis_notes.json を含む）。
- 出力: `<session_dir>/lyrics_feedback.pdf`（既定）。

## 受け入れ条件

- [ ] UT-LRC-01 / UT-LY-01 / IT-LY-01、ruff、mypy --strict
- [ ] LRC の各行に、計測値に基づく指摘（1〜2件）が対応して書かれる
- [ ] 評価対象外の音を指摘に使わない（NFR-05）、PDF に音声を含めない（NFR-01）
- [ ] しきい値・フォントパスが `config` にある（NFR-04）
- [ ] 歌詞本文・LRC・生成PDF をコミットしない（.gitignore）

## 対象外（後続）

- リアルタイム表示（FR-RT-01）
- 単語/音符単位の精密な行内位置づけ（まずは行単位）
- 既存 PDF への重ね書き（本 Spec は歌詞テキスト/LRC から PDF を生成する）
