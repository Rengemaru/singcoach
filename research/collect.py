"""singcoach 研究のための文献候補収集スクリプト（アプリ本体には依存しない独立ツール）。

OpenAlex / arXiv / CiNii Research の公開 API に実クエリを投げ、歌唱評価に関する
文献候補を収集して重複排除し、機械処理可能な成果物を出力する。

出力:
  research/candidates.jsonl   1 行 1 文献（全フィールド）
  research/candidates.csv     題名・著者・年・DOI/URL・分類・関連理由・確認段階
  research/search_log.md      検索元・検索語・日付・取得数・重複/除外の記録

設計方針:
- 件数を埋めるための無関係文献は入れない。クエリは singcoach の各モジュール／研究仮説に
  紐づくトピックに限定し、各候補にそのトピック由来の「接点（relevance）」を記録する。
- 確認段階は candidate（検索語で抽出）を既定とする。抄録確認・本文確認は人手で昇格する。
- 取得できない情報は空欄（null）にする。

OpenAlex は IP 共有の少額無料枠のため、クエリごとに 1 ページ（最大 per_page）に抑える。
"""

from __future__ import annotations

import csv
import json
import re
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

OUT_DIR = Path(__file__).resolve().parent
MAILTO = "ren0304game@gmail.com"
TODAY = date.today().isoformat()
UA = f"singcoach-litreview/0.1 (mailto:{MAILTO})"

# --- トピック定義。各トピックは singcoach の実装/仮説との接点（relevance）を持つ ---
TOPICS: dict[str, dict[str, object]] = {
    "karaoke_scoring": {
        "relevance": "採点ロジック/評価指標の先行研究。FR-AN-05/06・評価JSON（summary.pitch/rhythm）の比較対象",
        "en": [
            "karaoke scoring system",
            "automatic singing performance evaluation",
            "singing proficiency assessment objective",
        ],
        "ja": ["カラオケ 採点 アルゴリズム", "歌唱 評価 自動 音程"],
    },
    "f0_pitch": {
        "relevance": "features.pitch（pyin→torchcrepe/RMVPE）の手法選定と精度の根拠。裏声のオクターブ誤り（既知の落とし穴）",
        "en": [
            "singing voice fundamental frequency estimation",
            "pitch estimation deep learning CREPE",
            "melody extraction polyphonic music vocals",
        ],
        "ja": ["歌声 基本周波数 推定", "歌唱 ピッチ 抽出"],
    },
    "note_onset": {
        "relevance": "reference.notes_from_pitch（音符化）と reference_based の onset_dev_ms 検出の根拠",
        "en": [
            "singing voice note segmentation transcription",
            "vocal onset detection singing",
            "automatic music transcription singing melody",
        ],
        "ja": ["歌唱 音符 区切り 自動採譜", "歌声 オンセット 検出"],
    },
    "alignment": {
        "relevance": "preprocess.align（chroma DTW）の設計根拠。OPEN-P3-01/02/03（クロマ源・整合失敗検知・ms精度）",
        "en": [
            "audio-to-audio alignment dynamic time warping music",
            "cover song identification alignment chroma",
            "lyrics-to-audio alignment singing",
        ],
        "ja": ["歌唱 原曲 時間同期 DTW", "歌詞 音声 アライメント"],
    },
    "separation": {
        "relevance": "preprocess.separate（Demucs 採用, ADR 0001）の手法比較と、分離品質がピッチ精度を律速するか",
        "en": [
            "singing voice separation deep learning",
            "music source separation Demucs transformer",
        ],
        "ja": ["歌声 分離 深層学習", "音源分離 ボーカル"],
    },
    "register_vibrato": {
        "relevance": "diagnose.break（換声点）と features.metrics（ビブラート・HNR/jitter/shimmer）の根拠",
        "en": [
            "vibrato analysis singing voice",
            "vocal register transition passaggio singing",
            "singing voice quality jitter shimmer HNR",
        ],
        "ja": ["歌唱 ビブラート 分析", "換声点 ミックスボイス 音響"],
    },
    "feedback_training": {
        "relevance": "LLMフィードバック（測ると話すの分離）・練習効果の評価設計（FR-FB-02/03）",
        "en": [
            "singing training feedback system real-time pitch",
            "computer assisted singing practice feedback",
            "visual feedback intonation singing learning",
        ],
        "ja": ["歌唱 練習 フィードバック システム", "音程 可視化 歌唱 学習"],
    },
    "datasets_eval": {
        "relevance": "合成音テストの外部妥当性・評価用公開データセット・評価法（docs/04 test spec の層C）",
        "en": [
            "singing voice dataset annotation intonation",
            "MIR evaluation singing transcription dataset",
            "sung melody annotated corpus evaluation",
        ],
        "ja": ["歌声 データセット アノテーション", "歌唱 評価 コーパス"],
    },
}


@dataclass
class Candidate:
    key: str  # 重複判定キー（doi 優先、無ければ正規化タイトル）
    title: str
    first_author: str | None
    year: int | None
    doi: str | None
    url: str | None  # 恒久 URL（DOI が無い場合の代替）
    venue: str | None
    cited_by_count: int | None
    classification: str  # トピック
    relevance: str  # singcoach との接点
    stage: str = "candidate"  # candidate | abstract_reviewed | fulltext_reviewed
    sources: list[str] = field(default_factory=list)  # openalex/arxiv/cinii
    queries: list[str] = field(default_factory=list)
    abstract_available: bool = False


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9぀-ヿ一-鿿]", "", (t or "").lower())


def _get(url: str, *, retries: int = 3) -> bytes | None:
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            LOG.append(f"  ! fetch error ({i + 1}/{retries}): {e} :: {url[:120]}")
            time.sleep(3)
    return None


LOG: list[str] = []


def search_openalex(topic: str, query: str, relevance: str, per_page: int = 100) -> list[Candidate]:
    q = urllib.parse.quote(query)
    url = (
        f"https://api.openalex.org/works?search={q}"
        f"&per_page={per_page}&sort=relevance_score:desc&mailto={MAILTO}"
    )
    raw = _get(url)
    if raw is None:
        LOG.append(f"- openalex | {query!r} | {TODAY} | FETCH_FAILED")
        return []
    try:
        data = json.loads(raw)
    except Exception as e:  # noqa: BLE001
        LOG.append(f"- openalex | {query!r} | {TODAY} | PARSE_ERROR {e}")
        return []
    results = data.get("results", [])
    LOG.append(f"- openalex | {query!r} | {TODAY} | retrieved={len(results)}")
    out: list[Candidate] = []
    for w in results:
        title = w.get("title") or ""
        if not title:
            continue
        doi = w.get("doi")
        if doi:
            doi = doi.replace("https://doi.org/", "")
        authors = w.get("authorships") or []
        fa = authors[0]["author"]["display_name"] if authors else None
        venue = None
        loc = w.get("primary_location") or {}
        src = loc.get("source") or {}
        if src:
            venue = src.get("display_name")
        key = (doi or _norm_title(title)).lower()
        out.append(
            Candidate(
                key=key,
                title=title,
                first_author=fa,
                year=w.get("publication_year"),
                doi=doi,
                url=w.get("id"),
                venue=venue,
                cited_by_count=w.get("cited_by_count"),
                classification=topic,
                relevance=relevance,
                sources=["openalex"],
                queries=[query],
                abstract_available=bool(w.get("abstract_inverted_index")),
            )
        )
    return out


def search_arxiv(topic: str, query: str, relevance: str, max_results: int = 40) -> list[Candidate]:
    q = urllib.parse.quote(f"all:{query}")
    url = (
        f"http://export.arxiv.org/api/query?search_query={q}"
        f"&start=0&max_results={max_results}&sortBy=relevance"
    )
    raw = _get(url)
    if raw is None:
        LOG.append(f"- arxiv | {query!r} | {TODAY} | FETCH_FAILED")
        return []
    ns = {"a": "http://www.w3.org/2005/Atom"}
    try:
        root = ET.fromstring(raw)
    except Exception as e:  # noqa: BLE001
        LOG.append(f"- arxiv | {query!r} | {TODAY} | PARSE_ERROR {e}")
        return []
    entries = root.findall("a:entry", ns)
    LOG.append(f"- arxiv | {query!r} | {TODAY} | retrieved={len(entries)}")
    out: list[Candidate] = []
    for e in entries:
        title = (e.findtext("a:title", default="", namespaces=ns) or "").strip()
        if not title:
            continue
        doi = e.findtext("a:doi", default=None, namespaces=ns)  # arXiv Atom rarely has it
        arxiv_url = e.findtext("a:id", default=None, namespaces=ns)
        published = e.findtext("a:published", default="", namespaces=ns)
        year = int(published[:4]) if published[:4].isdigit() else None
        authors = e.findall("a:author/a:name", ns)
        fa = authors[0].text if authors else None
        key = (doi or _norm_title(title)).lower()
        out.append(
            Candidate(
                key=key,
                title=title,
                first_author=fa,
                year=year,
                doi=doi,
                url=arxiv_url,
                venue="arXiv",
                cited_by_count=None,
                classification=topic,
                relevance=relevance,
                sources=["arxiv"],
                queries=[query],
                abstract_available=True,
            )
        )
    return out


def search_cinii(topic: str, query: str, relevance: str, count: int = 50) -> list[Candidate]:
    q = urllib.parse.quote(query)
    url = f"https://cir.nii.ac.jp/opensearch/all?q={q}&format=json&count={count}"
    raw = _get(url)
    if raw is None:
        LOG.append(f"- cinii | {query!r} | {TODAY} | FETCH_FAILED")
        return []
    try:
        data = json.loads(raw)
    except Exception as e:  # noqa: BLE001
        LOG.append(f"- cinii | {query!r} | {TODAY} | PARSE_ERROR {e}")
        return []
    # CiNii OpenSearch(JSON-LD) は items をトップ直下に持つ。
    items = data.get("items", [])
    LOG.append(f"- cinii | {query!r} | {TODAY} | retrieved={len(items)}")
    out: list[Candidate] = []
    for it in items:
        title = it.get("title") or ""
        if not title:
            continue
        link = it.get("@id") or it.get("link", {}).get("@id")
        doi = None
        year = None
        d = it.get("dc:date") or it.get("prism:publicationDate")
        if d and str(d)[:4].isdigit():
            year = int(str(d)[:4])
        creators = it.get("dc:creator")
        if isinstance(creators, list):
            fa = creators[0] if creators else None
        else:
            fa = creators
        if isinstance(fa, dict):
            fa = fa.get("@value")
        key = (doi or _norm_title(title)).lower()
        out.append(
            Candidate(
                key=key,
                title=title,
                first_author=fa,
                year=year,
                doi=doi,
                url=link,
                venue="CiNii",
                cited_by_count=None,
                classification=topic,
                relevance=relevance,
                sources=["cinii"],
                queries=[query],
                abstract_available=False,
            )
        )
    return out


def merge(dst: dict[str, Candidate], items: list[Candidate]) -> tuple[int, int]:
    new = dup = 0
    for c in items:
        if c.key in dst:
            ex = dst[c.key]
            for s in c.sources:
                if s not in ex.sources:
                    ex.sources.append(s)
            for qq in c.queries:
                if qq not in ex.queries:
                    ex.queries.append(qq)
            # 分類は最初に当たったトピックを主とし、重複トピックは queries で追える
            if ex.cited_by_count is None and c.cited_by_count is not None:
                ex.cited_by_count = c.cited_by_count
            if not ex.doi and c.doi:
                ex.doi = c.doi
                ex.key = c.doi.lower()
            dup += 1
        else:
            dst[c.key] = c
            new += 1
    return new, dup


def main() -> None:
    LOG.append(f"# 検索ログ（{TODAY}）")
    LOG.append("")
    LOG.append("形式: - 検索元 | 検索語 | 日付 | retrieved=取得数")
    LOG.append("")
    store: dict[str, Candidate] = {}

    for topic, spec in TOPICS.items():
        rel = str(spec["relevance"])
        LOG.append(f"## topic: {topic}")
        for query in spec["en"]:  # type: ignore[index]
            n, d = merge(store, search_openalex(topic, query, rel))
            LOG.append(f"    -> openalex new={n} dup={d}")
            time.sleep(1.0)
            n, d = merge(store, search_arxiv(topic, query, rel))
            LOG.append(f"    -> arxiv new={n} dup={d}")
            time.sleep(3.0)  # arXiv は 3 秒間隔が推奨
        for query in spec["ja"]:  # type: ignore[index]
            n, d = merge(store, search_openalex(topic, query, rel))
            LOG.append(f"    -> openalex(ja) new={n} dup={d}")
            time.sleep(1.0)
            n, d = merge(store, search_cinii(topic, query, rel))
            LOG.append(f"    -> cinii new={n} dup={d}")
            time.sleep(1.0)
        LOG.append("")

    cands = list(store.values())
    cands.sort(key=lambda c: (c.classification, -(c.cited_by_count or 0)))

    with (OUT_DIR / "candidates.jsonl").open("w", encoding="utf-8") as f:
        for c in cands:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")

    with (OUT_DIR / "candidates.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "title",
                "first_author",
                "year",
                "doi",
                "url",
                "venue",
                "cited_by_count",
                "classification",
                "relevance",
                "stage",
                "sources",
                "queries",
                "abstract_available",
            ]
        )
        for c in cands:
            w.writerow(
                [
                    c.title,
                    c.first_author or "",
                    c.year or "",
                    c.doi or "",
                    c.url or "",
                    c.venue or "",
                    c.cited_by_count if c.cited_by_count is not None else "",
                    c.classification,
                    c.relevance,
                    c.stage,
                    ";".join(c.sources),
                    " | ".join(c.queries),
                    c.abstract_available,
                ]
            )

    # 集計をログ末尾に
    by_topic: dict[str, int] = {}
    by_source: dict[str, int] = {}
    for c in cands:
        by_topic[c.classification] = by_topic.get(c.classification, 0) + 1
        for s in c.sources:
            by_source[s] = by_source.get(s, 0) + 1
    LOG.append("## 集計")
    LOG.append(f"- ユニーク候補総数: {len(cands)}")
    LOG.append(f"- トピック別: {json.dumps(by_topic, ensure_ascii=False)}")
    LOG.append(f"- 検索元別（延べ）: {json.dumps(by_source, ensure_ascii=False)}")
    LOG.append("- 既存200件リスト: なし（本調査が初回。新規=全件、重複=0）")
    (OUT_DIR / "search_log.md").write_text("\n".join(LOG) + "\n", encoding="utf-8")

    print(f"candidates={len(cands)}  topics={by_topic}  sources={by_source}")


if __name__ == "__main__":
    main()
