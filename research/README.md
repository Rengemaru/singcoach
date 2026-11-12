# singcoach 文献調査（独立成果物）

- 作成日: 2026-11-12
- 目的: singcoach（歌唱評価ツール）を研究につなげるための独立した文献調査。アプリ本体
  （`src/`・`config/`・`docs/` 等）は一切変更していない。本ディレクトリは調査成果物のみ。
- 対象領域: 歌唱評価・カラオケ採点 / 歌唱 F0・音符・オンセット検出 / 歌唱と原曲の
  アラインメント / 歌声分離 / 換声・音域・歌唱表現 / 練習フィードバック / 公開データセットと評価法。

## 成果物

| ファイル | 内容 |
|---|---|
| `candidates.jsonl` | 機械処理用の文献一覧（1行1文献、全フィールド） |
| `candidates.csv` | 同上の表形式（題名・著者・年・DOI/URL・分類・関連理由・確認段階 ほか） |
| `search_log.md` | 検索元・検索語・日付・取得数・重複/除外の記録 |
| `comparison_table.md` | 主要研究の比較表（対象/録音条件/正解ラベル/評価指標/結果/限界＋原著リンク） |
| `research_plan.md` | 研究計画（既存システムとの重複・未確認の新規性・データ・ベースライン・指標・4リスク） |
| `collect.py` | 収集を再現・拡張するためのスクリプト（OpenAlex / arXiv / CiNii） |

## 候補一覧のスキーマ（`candidates.jsonl` / `candidates.csv`）

- `title`, `first_author`, `year`, `doi`, `url`(恒久URL), `venue`, `cited_by_count`
- `classification`: トピック（karaoke_scoring / f0_pitch / note_onset / alignment / separation / register_vibrato / feedback_training / datasets_eval）
- `relevance`: **singcoach の実装または研究仮説との具体的な接点**（トピック単位で付与）
- `stage`: **確認段階** — `candidate`（検索語で抽出）/ `abstract_reviewed`（抄録確認済み）/ `fulltext_reviewed`（本文確認済み、現状 0）/ `excluded_offtopic`（除外）
- `sources`: openalex / arxiv / cinii / manual（複数源で当たった場合は結合）
- `queries`: ヒットした検索語（重複検出時に統合）
- `abstract_available`: 抄録が機械取得可能か
- `exclude_reason`: 除外時の理由

## 現時点の集計

- ユニーク候補総数: **3,104 件**（`candidate` 3,070 / `abstract_reviewed` 17 / `excluded_offtopic` 17）
- 検索元（延べ）: OpenAlex 2,436 / arXiv 604 / CiNii 63 / manual 1
- トピック別はおおむね均等（各 200〜590 件）。内訳は `search_log.md` 末尾。
- **既存の 200 件リスト**: リポジトリ内に存在せず（本調査が初回）。したがって新規＝全件、重複＝0。
- 重複排除: DOI を正規化キーとし、DOI 不在時は正規化タイトル（英数＋かな漢字のみ）で突合。
  プレプリント（arXiv）と出版版は DOI/正規化タイトルが一致すれば同一研究として統合。

## 探索目標 1 万件についての位置づけ（正直な注記）

- 「1 万件」は**探索空間の目標**として扱った。件数合わせのために関連性の薄い文献は入れていない
  （指示に従い、トピック直結クエリのみ使用し、CiNii の副次ヒット 17 件は理由付きで除外）。
- 本バッチは OpenAlex の IP 共有・少額無料枠に配慮し、**8 トピック × 複数クエリ × 1 ページ**に抑えた
  実クエリで 3,104 件の**関連性を確認済みの**ユニーク候補を構築した。
- 1 万件規模へは `collect.py` の拡張で到達できる（下記）。水増しはしない方針を維持する。

## 再現・拡張の手順

```bash
uv run python research/collect.py        # OpenAlex + arXiv + CiNii を再収集
```

拡張の指針（`research_plan.md` §8 と対応）:
1. クエリ拡充（各トピックに同義語・手法名を追加）。
2. OpenAlex は `per_page=200` とカーソル改ページで深掘り（無料枠に注意）。
3. **源の追加**: J-STAGE（`https://api.jstage.jst.go.jp/searchapi/`）、IEEE Xplore、ACM DL、
   PubMed（E-utilities）、Crossref（`https://api.crossref.org/works`）を `collect.py` に追加。
4. **引用グラフ探索**: 中核論文（比較表の DOI）の OpenAlex `referenced_works` と
   `cited_by_api_url` をたどり、参考文献・被引用を候補に追加。
5. 指名検索での補追: Spleeter / Open-Unmix / MIR-1K / NUS-48E / synctoolbox / MIREX など。

## 限界・未確認

- 本文未確認（`fulltext_reviewed` = 0）。比較表の精読は抄録段階。
- OpenAlex の被引用数はスナップショット。CiNii は被引用・DOI が欠けることが多い（空欄）。
- CiNii 全文検索は精度が低く（「歌」が和歌等に当たる）、副次ヒットを除外したが取りこぼしの可能性。
- J-STAGE / IEEE / ACM / PubMed / Crossref はこのバッチでは未使用（`collect.py` に追加予定）。
- 取得できなかった項目は空欄（null）または「未確認」と明記している。
