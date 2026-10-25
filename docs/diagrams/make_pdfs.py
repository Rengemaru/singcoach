#!/usr/bin/env python3
"""ドキュメント用の図解 PDF を生成する。

  docs/architecture.pdf  … システムアーキテクチャ（レイヤ・依存・データ型・原則）
  docs/behavior.pdf      … 実行時の時系列と期待される挙動・出力

matplotlib だけで描く（追加依存なし）。日本語はヒラギノ。
    uv run python docs/diagrams/make_pdfs.py
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message="Glyph .* missing")
plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "sans-serif"]

DOCS = Path(__file__).resolve().parents[1]

# 配色
C_CLI = "#FDE9D9"
C_UPPER = "#E4F0FB"
C_FEAT = "#E3F4EA"
C_IO = "#F3E8FB"
C_CROSS = "#FFF6D6"
C_FUTURE = "#ECECEC"
C_OUT = "#E9F7F4"
C_NOTE = "#FFF0F0"
INK = "#1b1b1b"
HEAD = "#0b3d66"


# ---------- 描画ヘルパ ----------
def new_page(landscape: bool = True) -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(11.69, 8.27) if landscape else (8.27, 11.69))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str = C_UPPER,
    ec: str = "#3a6ea5",
    fs: float = 10,
    bold: bool = False,
    ha: str = "center",
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.2,rounding_size=1.1",
            linewidth=1.3,
            edgecolor=ec,
            facecolor=fc,
        )
    )
    tx = x + w / 2 if ha == "center" else x + 1.6
    ax.text(
        tx,
        y + h / 2,
        text,
        ha=ha,
        va="center",
        fontsize=fs,
        color=INK,
        fontweight="bold" if bold else "normal",
        linespacing=1.4,
    )


def arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#444",
    lw: float = 1.5,
    style: str = "-|>",
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle=style,
            mutation_scale=15,
            color=color,
            lw=lw,
            shrinkA=2,
            shrinkB=2,
        )
    )


def title(ax: plt.Axes, t: str, sub: str | None = None) -> None:
    ax.text(50, 94, t, ha="center", fontsize=19, fontweight="bold", color=HEAD)
    if sub:
        ax.text(50, 88.5, sub, ha="center", fontsize=10.5, color="#555")
    ax.plot([6, 94], [86, 86], color="#cccccc", lw=1)


def footer(ax: plt.Axes, page: str) -> None:
    ax.text(94, 2.5, page, ha="right", fontsize=8, color="#999")
    ax.text(6, 2.5, "singcoach — フェーズ1", ha="left", fontsize=8, color="#999")


# =======================================================================
#  architecture.pdf
# =======================================================================
def page_arch_cover(ax: plt.Axes) -> None:
    ax.add_patch(FancyBboxPatch((8, 40), 84, 34, boxstyle="round,pad=0.4", fc="#0b3d66", ec="none"))
    ax.text(50, 64, "singcoach", ha="center", fontsize=40, fontweight="bold", color="white")
    ax.text(50, 55, "システムアーキテクチャ図", ha="center", fontsize=20, color="#dce8f4")
    ax.text(50, 48, "歌唱を計測し、数値に基づくフィードバックを返す個人用ツール", ha="center",
            fontsize=11, color="#b9ccdf")
    ax.text(50, 44, "フェーズ1: 診断モジュール（音域テスト・換声点テスト）", ha="center",
            fontsize=10, color="#b9ccdf")
    box(ax, 10, 20, 80, 14,
        "設計の核:  「測る」と「話す」を分離する\n"
        "計測はローカルの信号処理で決定的に行い、LLM には数値 JSON だけを渡す。\n"
        "音声データは Mac の外に出さない。",
        fc=C_NOTE, ec="#d98a8a", fs=11, bold=False)
    ax.text(50, 12, "本PDFの内容: ①レイヤと依存  ②コンポーネント責務  ③データ型  ④設計原則",
            ha="center", fontsize=9.5, color="#666")
    footer(ax, "architecture / 1")


def page_arch_layers(ax: plt.Axes) -> None:
    title(ax, "① レイヤ構成とモジュール依存",
          "依存は cli → 上位 → features → io の一方向。下位は上位を import しない。")

    # 左側: 本体レイヤ
    box(ax, 8, 70, 58, 9, "cli  （コマンドの入口 / Typer）\nsingcoach diagnose range | break",
        fc=C_CLI, ec="#d98a4a", fs=10.5, bold=True)

    box(ax, 8, 55, 18, 9, "diagnose\nrange / breaks", fc=C_UPPER, bold=True, fs=10)
    box(ax, 28, 55, 18, 9, "report\nplot", fc=C_UPPER, bold=True, fs=10)
    box(ax, 48, 55, 18, 9, "llm  （将来）\nFR-FB-02", fc=C_FUTURE, ec="#aaaaaa", fs=9.5)

    box(ax, 8, 40, 27, 9, "features.pitch\nextract_pitch（pyin）", fc=C_FEAT, bold=True, fs=10)
    box(ax, 39, 40, 27, 9, "features.voice\nhnr_mean（parselmouth）", fc=C_FEAT, bold=True, fs=10)

    box(ax, 8, 25, 58, 9, "io  （録音・ファイル読み込み）\nload（m4a は ffmpeg 経由） / record",
        fc=C_IO, bold=True, fs=10)

    # 依存の矢印（上→下）
    for x in (20, 37):
        arrow(ax, x, 70, x, 64.2, color="#c0392b")
    arrow(ax, 20, 55, 20, 49.2, color="#c0392b")
    arrow(ax, 52, 55, 52, 49.2, color="#c0392b", style="-|>")
    arrow(ax, 20, 40, 20, 34.2, color="#c0392b")
    arrow(ax, 52, 40, 52, 34.2, color="#c0392b")
    ax.text(68.5, 52, "依存の向き\n（import）", ha="left", fontsize=9, color="#c0392b")
    arrow(ax, 70, 48, 70, 42, color="#c0392b")

    # 右側: 横断的な基盤
    box(ax, 76, 25, 18, 54,
        "基盤（全層が参照）\n\n"
        "config\n  default.toml\n  の読込と型化\n\n"
        "types\n  Audio / PitchTrack\n  StableSegment\n  BreakEvent\n  …Result\n\n"
        "errors\n  独自例外",
        fc=C_CROSS, ec="#caa63a", fs=9, ha="left")

    box(ax, 8, 9, 58, 11,
        "不変条件:  同じ入力・同じ設定なら計測値は同一（決定的 / 乱数はシード固定）。\n"
        "しきい値はすべて config/default.toml。コードに直書きしない。",
        fc="#f4f4f4", ec="#bbbbbb", fs=9.5)
    footer(ax, "architecture / 2")


def page_arch_components(ax: plt.Axes) -> None:
    title(ax, "② コンポーネントの責務（フェーズ1）",
          "各モジュールは単体で実行・テストできる。AI を使うのは features.pitch(pyin) のみ。")
    rows = [
        ("io", "録音 / ファイル読込・形式変換", "load(path, sr)→Audio、record()。m4a は ffmpeg で一時wav化", C_IO),
        ("features.pitch", "ピッチ曲線の抽出", "librosa.pyin。無声=NaN。method 設定で差し替え可(Protocol)", C_FEAT),
        ("features.voice", "声質指標（HNR）", "parselmouth で区間の HNR 平均。短すぎる区間は None", C_FEAT),
        ("diagnose.range", "音域テスト", "±0.5半音・0.3秒以上の安定区間→最低/最高/音域幅", C_UPPER),
        ("diagnose.breaks", "換声点テスト", "跳び(ピッチ)＋途切れ(RMS)＋HNR変化＋滑らかさ", C_UPPER),
        ("report.plot", "グラフ出力", "ピッチ曲線＋安定帯(緑)＋イベント線(赤/橙)。ヒラギノ", C_UPPER),
        ("config", "設定の読込", "default.toml＋ユーザ設定を深いマージ→frozen dataclass", C_CROSS),
        ("types / errors", "データ型・独自例外", "frozen dataclass で受け渡し。素の Exception は投げない", C_CROSS),
        ("cli", "コマンドの入口", "Typer。計測ロジックは持たず下位を束ねる＋出力保存", C_CLI),
    ]
    y = 79
    box(ax, 8, y, 18, 5, "モジュール", fc="#333", ec="#333", fs=10, bold=True)
    box(ax, 26, y, 26, 5, "責務", fc="#333", ec="#333", fs=10, bold=True)
    box(ax, 52, y, 42, 5, "フェーズ1での中身", fc="#333", ec="#333", fs=10, bold=True)
    for lbl in ax.texts[-3:]:
        lbl.set_color("white")
    y -= 7.4
    for name, resp, detail, c in rows:
        box(ax, 8, y, 18, 6.6, name, fc=c, fs=9.5, bold=True)
        box(ax, 26, y, 26, 6.6, resp, fc="white", ec="#cccccc", fs=9, ha="left")
        box(ax, 52, y, 42, 6.6, detail, fc="white", ec="#cccccc", fs=8.3, ha="left")
        y -= 7.4
    footer(ax, "architecture / 3")


def page_arch_types(ax: plt.Axes) -> None:
    title(ax, "③ フェーズ1の主要データ型（types.py）",
          "すべて frozen dataclass。ピッチ=MIDI(float, 無声NaN)、音程差=セント、時間=ms(＋遅れ)。")

    box(ax, 6, 64, 40, 18,
        "Audio\n"
        "  samples: float32[]  (-1.0〜1.0)\n"
        "  sr: int  = 22050\n"
        "  source: Path | None\n"
        "  duration_s（算出）",
        fc=C_IO, ec="#9b59b6", fs=9.5, ha="left")

    box(ax, 54, 60, 40, 22,
        "PitchTrack\n"
        "  times: float64[]   秒\n"
        "  midi:  float64[]   NaN=無声\n"
        "  voiced_prob: float64[]\n"
        "  hop: int = 256\n"
        "  method: str  (\"pyin\" …)",
        fc=C_FEAT, ec="#27ae60", fs=9.5, ha="left")

    arrow(ax, 46, 73, 54, 72, color="#777")
    ax.text(50, 75.5, "抽出", ha="center", fontsize=8.5, color="#777")

    box(ax, 6, 34, 40, 20,
        "StableSegment（音域テスト）\n"
        "  start_s, end_s: float\n"
        "  median_midi: float\n"
        "  std_cents: float\n\n"
        "RangeResult\n"
        "  lowest / highest: StableSegment\n"
        "  span_semitones, stable_notes[]",
        fc=C_UPPER, ec="#3a6ea5", fs=9, ha="left")

    box(ax, 54, 28, 40, 26,
        "BreakEvent（換声点テスト）\n"
        "  time_s: float\n"
        "  type: \"jump\" | \"gap\"\n"
        "  direction: \"up\" | \"down\"\n"
        "  from_midi, to_midi: float\n"
        "  jump_cents: int\n"
        "  gap_ms: int | None\n"
        "  hnr_before_db, hnr_after_db: float|None\n"
        "  octave_error_suspected: bool\n\n"
        "BreakResult(roughness_cents, events[])",
        fc=C_UPPER, ec="#3a6ea5", fs=9, ha="left")

    arrow(ax, 26, 60, 26, 54.2, color="#777")
    arrow(ax, 74, 60, 74, 54.2, color="#777")
    ax.text(50, 20, "符号規約:  セント マイナス=低い／プラス=高い   ・   タイミング プラス=遅れ",
            ha="center", fontsize=9.5, color="#444")
    box(ax, 18, 9, 64, 7,
        "octave_error_suspected = |jump_cents| が 1200±150 のとき True\n"
        "（息の多い裏声で pyin が 1 オクターブ誤る可能性への警告フラグ）",
        fc=C_NOTE, ec="#d98a8a", fs=9)
    footer(ax, "architecture / 4")


def page_arch_principles(ax: plt.Axes) -> None:
    title(ax, "④ 設計原則と品質ゲート", "なぜこの構造なのか")
    items = [
        ("測ると話すを分離", "計測=信号処理/専用モデル、解釈=LLM。LLM に音声は渡さない。"
         "汎用AIに聴覚と評価を兼ねさせた結果、根拠の無い評価が出た反省。"),
        ("プライバシー", "音声は Mac の外に出さない。外部送信は（将来の）LLM への JSON/テキストのみ。"),
        ("決定的なパイプライン", "処理順は固定。LLM が処理を選ぶエージェント構造にしない。"
         "同じ入力→同じ計測値（乱数はシード固定）。"),
        ("しきい値を外出し", "判定値はすべて config/default.toml。コード変更なしで調整できる。"),
        ("信頼度を第一級に（F2〜）", "品質の悪い区間を誤って批評しないため、区間ごとに信頼度を持たせる。"),
        ("集計は Python 側", "LLM は長い数値配列の計算を誤る。音域別傾向などは事前計算して渡す。"),
    ]
    y = 78
    for i, (h, d) in enumerate(items, 1):
        box(ax, 8, y - 4, 6, 8, str(i), fc=HEAD, ec=HEAD, fs=13, bold=True)
        ax.texts[-1].set_color("white")
        box(ax, 15, y - 4, 79, 8, f"{h}\n{d}", fc="white", ec="#cfd8e0", fs=9.3, ha="left", bold=False)
        ax.text(16.4, y + 1.6, h, ha="left", va="center", fontsize=10.5, color=HEAD, fontweight="bold")
        y -= 11.2
    box(ax, 8, 4, 86, 6,
        "品質ゲート:  pytest（合成音テスト・slow/live除外）  /  ruff  /  mypy --strict src/  をすべて通す。"
        "  A(合成音)が通らない変更はマージしない。",
        fc="#f0f6ff", ec="#9bbce0", fs=9)
    footer(ax, "architecture / 5")


# =======================================================================
#  behavior.pdf
# =======================================================================
def page_beh_cover(ax: plt.Axes) -> None:
    ax.add_patch(FancyBboxPatch((8, 40), 84, 34, boxstyle="round,pad=0.4", fc="#145a52", ec="none"))
    ax.text(50, 64, "singcoach", ha="center", fontsize=40, fontweight="bold", color="white")
    ax.text(50, 55, "実行時の時系列と期待される挙動", ha="center", fontsize=19, color="#cfe8e3")
    ax.text(50, 48, "コマンドを打ってから結果ファイルが出るまで、何が順に起きるか", ha="center",
            fontsize=11, color="#aed3cc")
    box(ax, 12, 23, 76, 12,
        "入口は 2 コマンド\n"
        "singcoach diagnose range  --file PATH | --record SEC\n"
        "singcoach diagnose break  --file PATH | --record SEC",
        fc=C_OUT, ec="#4aa89a", fs=11, bold=False)
    ax.text(50, 14, "本PDFの内容: ①全体フロー ②range時系列 ③break時系列 ④期待出力 ⑤内部アルゴリズム",
            ha="center", fontsize=9.5, color="#666")
    footer(ax, "behavior / 1")


def _step(ax: plt.Axes, n: int, x: float, y: float, w: float, h: float, head: str, body: str,
          fc: str) -> None:
    box(ax, x, y, w, h, "", fc=fc, ec="#8aa0ad")
    ax.add_patch(FancyBboxPatch((x + 1, y + h - 5.2), 5, 4.2,
                 boxstyle="round,pad=0.1", fc=HEAD, ec=HEAD))
    ax.text(x + 3.5, y + h - 3.1, str(n), ha="center", va="center", fontsize=11,
            color="white", fontweight="bold")
    ax.text(x + 8, y + h - 3.1, head, ha="left", va="center", fontsize=10.5,
            color=HEAD, fontweight="bold")
    ax.text(x + 2.2, y + h - 7.4, body, ha="left", va="top", fontsize=8.6, color=INK, linespacing=1.4)


def page_beh_overview(ax: plt.Axes) -> None:
    title(ax, "① 全体フロー（共通）", "range も break も ④までは同じ。⑤の解析だけが分岐する。")
    seq = [
        ("起動・引数解釈", "main() → Typer。サブコマンドとオプション(--file/--record/--out/--config)を解釈。"),
        ("設定読込", "default.toml ＋ ~/.config/singcoach/config.toml を深いマージ → Config。"),
        ("入力検証・準備", "--file と --record の排他(XOR)。sessions/<日時>_<test>/ を作成。"),
        ("音声読込", "load(): librosa→(m4a等は)ffmpeg。22.05kHz/mono/float32 の Audio に。"),
        ("ピッチ抽出", "extract_pitch(): pyin(C2〜C6,frame2048,hop256)。無声=NaN → PitchTrack。"),
    ]
    y = 78
    for i, (h, b) in enumerate(seq, 1):
        box(ax, 10, y, 80, 7.6, "", fc=C_UPPER, ec="#8aa0ad")
        ax.add_patch(FancyBboxPatch((11, y + 1.6), 5, 4.4, boxstyle="round,pad=0.1", fc=HEAD, ec=HEAD))
        ax.text(13.5, y + 3.8, str(i), ha="center", va="center", fontsize=11, color="white", fontweight="bold")
        ax.text(18, y + 5.3, h, ha="left", va="center", fontsize=10.5, color=HEAD, fontweight="bold")
        ax.text(18, y + 2.2, b, ha="left", va="center", fontsize=8.8, color=INK)
        if i < len(seq):
            arrow(ax, 50, y, 50, y - 2.0, color="#555")
        y -= 9.6

    # 分岐
    arrow(ax, 50, y + 0.4, 50, y - 2, color="#555")
    box(ax, 10, y - 11, 38, 10, "⑤a  range → analyze_range()\n安定区間を抽出し音域を出す",
        fc=C_FEAT, ec="#27ae60", fs=9.5, bold=True)
    box(ax, 52, y - 11, 38, 10, "⑤b  break → analyze_break()\n跳び・途切れ・HNR・粗さ",
        fc=C_FEAT, ec="#27ae60", fs=9.5, bold=True)
    arrow(ax, 45, y - 1.5, 29, y - 1, color="#555")
    arrow(ax, 55, y - 1.5, 71, y - 1, color="#555")

    box(ax, 10, y - 23, 80, 9.5,
        "⑥ 出力生成 → ⑦ コンソール表示 → ⑨ 終了\n"
        "JSONをスキーマ検証→<test>.json / plot→<test>.png / meta.json（設定・入力ハッシュ・版）",
        fc=C_OUT, ec="#4aa89a", fs=9.3, bold=False)
    arrow(ax, 29, y - 11, 29, y - 13.4, color="#555")
    arrow(ax, 71, y - 11, 71, y - 13.4, color="#555")
    footer(ax, "behavior / 2")


def page_beh_range(ax: plt.Axes) -> None:
    title(ax, "② range（音域テスト）の時系列",
          "「安定して伸ばせた音」だけを拾い、実測の最低音・最高音・音域幅を出す。")
    steps = [
        ("ピッチ抽出", "pyin で MIDI 曲線。各音を伸ばした区間は平らな線、無音は NaN。"),
        ("安定区間の抽出", "有声フレームを走査し、区間中央値から ±0.5半音 を超えたら区切る。"
         "無声でも区切る。長さ 0.3秒 以上だけ採用。"),
        ("音域の算出", "採用区間の中央値で最低音 lowest・最高音 highest・音域幅 span を決定。"
         "各区間は 音名+セント にラベル付け。"),
        ("例外", "安定区間が 0 件なら NoStableNotesError → 「各音を0.5秒以上伸ばして」。終了コード1。"),
        ("出力", "range.json / range.png（緑帯=安定区間） / meta.json。コンソールに要約。"),
    ]
    y = 77
    for i, (h, b) in enumerate(steps, 1):
        fc = C_NOTE if h == "例外" else C_FEAT
        box(ax, 8, y, 84, 8.6, "", fc=fc, ec="#8aa0ad")
        ax.add_patch(FancyBboxPatch((9, y + 2), 5, 4.6, boxstyle="round,pad=0.1", fc=HEAD, ec=HEAD))
        ax.text(11.5, y + 4.3, str(i), ha="center", va="center", fontsize=11, color="white", fontweight="bold")
        ax.text(16, y + 6, h, ha="left", va="center", fontsize=10.5, color=HEAD, fontweight="bold")
        ax.text(16, y + 2.6, b, ha="left", va="center", fontsize=8.7, color=INK)
        if i < len(steps):
            arrow(ax, 50, y, 50, y - 1.8, color="#555")
        y -= 10.4
    box(ax, 8, 4, 84, 7.5,
        "コンソール例:  最低音(安定) A2(-0c) / 最高音(安定) A4(+0c) / 音域の幅 24.0 半音(約2.0 oct) / 安定音 8",
        fc="#f4f4f4", ec="#bbbbbb", fs=9)
    footer(ax, "behavior / 3")


def page_beh_break(ax: plt.Axes) -> None:
    title(ax, "③ break（換声点テスト）の時系列",
          "グライド(サイレン)中の跳び・途切れ・声質の急変を数値で捉える。")
    steps = [
        ("跳びの検出", "連続する有声フレーム間で |Δmidi| ≥ 0.8半音 を跳び候補に。"),
        ("途切れの検出", "pyin は短い無音を補間するので音量で見る。RMS(512窓)→dB、"
         "周囲±0.5秒の中央値より 20dB 以上低い落ち込みが 0.03〜0.5秒 続けば途切れ。"),
        ("統合", "時刻順に並べ、0.15秒以内の候補は先頭1件にまとめる。"),
        ("付加情報", "各イベントに 前後0.2秒の HNR、jump_cents、octave_error_suspected(|≈1200c|) を付ける。"),
        ("滑らかさ", "有声フレームの、0.25秒移動中央値からの残差の標準偏差(セント)。小さいほど滑らか。"),
        ("出力", "break.json / break.png(赤=跳び/途切れ, 橙=オクターブ疑い) / meta.json。"),
    ]
    y = 78
    for i, (h, b) in enumerate(steps, 1):
        box(ax, 8, y, 84, 7.6, "", fc=C_FEAT, ec="#8aa0ad")
        ax.add_patch(FancyBboxPatch((9, y + 1.6), 5, 4.4, boxstyle="round,pad=0.1", fc=HEAD, ec=HEAD))
        ax.text(11.5, y + 3.8, str(i), ha="center", va="center", fontsize=11, color="white", fontweight="bold")
        ax.text(16, y + 5.3, h, ha="left", va="center", fontsize=10.3, color=HEAD, fontweight="bold")
        ax.text(16, y + 2.1, b, ha="left", va="center", fontsize=8.3, color=INK)
        if i < len(steps):
            arrow(ax, 50, y, 50, y - 1.7, color="#555")
        y -= 9.3
    box(ax, 8, 4.5, 84, 8,
        "コンソール例:\n"
        "  2.82s ↑ 跳び: D4(-0c) → E4(+50c) [+250c]  HNR 23.6 → 22.6 dB\n"
        "  ⚠ 7.10s のイベントは1オクターブ前後の跳び（録音で確認を推奨）",
        fc="#f4f4f4", ec="#bbbbbb", fs=8.6)
    footer(ax, "behavior / 4")


def page_beh_outputs(ax: plt.Axes) -> None:
    title(ax, "④ 期待される出力と終了コード", "1 回の実行で 1 つのセッションフォルダができる。")
    box(ax, 6, 60, 88, 22,
        "sessions/20261026_201500_break/\n"
        "   ├─ break.json   … 計測結果（スキーマ検証済み。再解析で同一になる決定的な値）\n"
        "   ├─ break.png    … ピッチ曲線グラフ（赤=跳び/途切れ、橙=オクターブ疑い、ヒラギノ）\n"
        "   ├─ meta.json    … 設定スナップショット・入力のSHA256・ライブラリ版（再現性の確認）\n"
        "   └─ take.wav     … 録音した音声（--record のときのみ）",
        fc=C_OUT, ec="#4aa89a", fs=9.5, ha="left")

    box(ax, 6, 34, 54, 22,
        "break.json（抜粋）\n"
        "{\n"
        "  \"test\": \"break\",\n"
        "  \"roughness_cents\": 12.4,\n"
        "  \"events\": [{\n"
        "     \"time_s\": 2.82, \"type\": \"jump\",\n"
        "     \"direction\": \"up\", \"jump_cents\": 250,\n"
        "     \"from_note\": \"D4(-0c)\", \"to_note\": \"E4(+50c)\",\n"
        "     \"hnr_before_db\": 23.6, \"hnr_after_db\": 22.6,\n"
        "     \"octave_error_suspected\": false }]\n"
        "}",
        fc="white", ec="#cccccc", fs=8.2, ha="left")

    box(ax, 63, 34, 31, 22,
        "終了コード\n\n"
        "0  … 正常\n\n"
        "1  … 計測できない\n     （安定音なし等の\n      独自例外）\n\n"
        "2  … 引数が不正\n     （--file/--record\n      の指定漏れ等）",
        fc=C_CROSS, ec="#caa63a", fs=9, ha="left")

    box(ax, 6, 10, 88, 20,
        "プライバシーと再現性（この実行で保証されること）\n\n"
        "・音声データは外部に送信されない（フェーズ1は LLM 呼び出し自体が無い）。\n"
        "・同じファイル・同じ設定なら、JSON の計測値は 2 回目も完全一致する。\n"
        "・使ったしきい値とライブラリ版は meta.json に残り、後から結果を再現・検証できる。",
        fc=C_NOTE, ec="#d98a8a", fs=9.5, ha="left")
    footer(ax, "behavior / 5")


def page_beh_internals(ax: plt.Axes) -> None:
    title(ax, "⑤ 内部アルゴリズムの要点（なぜこの作りか）",
          "試作で判明した pyin の癖に合わせた設計。")
    box(ax, 6, 60, 88, 22,
        "pyin の落とし穴①:  短い無音を前後の音で補間する\n"
        "→ 途切れ(gap)はピッチでは見えない。短窓(512サンプル≒23ms)の RMS 低下で検出する。\n"
        "   RMS の窓が途切れより長いと、落ち込みがならされて消えてしまう。",
        fc=C_NOTE, ec="#d98a8a", fs=9.5, ha="left")
    box(ax, 6, 35, 88, 22,
        "pyin の落とし穴②:  オクターブ跳びは「連続フレームの跳び」として拾えない\n"
        "→ 下の音の第2倍音が上の音の基本波と重なり、遷移フレームが無声化するため。\n"
        "   実際のオクターブ跳躍は声の切れ目を伴い、途切れ(gap)として検出され、\n"
        "   前後差 ≈1200c がそのまま jump_cents になる。octave_error_suspected は jump/gap 両方で立つ。",
        fc=C_NOTE, ec="#d98a8a", fs=9.5, ha="left")
    box(ax, 6, 12, 88, 20,
        "テストの考え方（正解の歌声は存在しない）\n\n"
        "A. 合成音テスト  … 正解が既知の合成音で計測ロジックを検証（pytest で自動・シード固定）\n"
        "B. 実声キャリブレーション … 実際の声でしきい値が妥当か（手動で記録）\n"
        "C. 妥当性確認  … 指摘が本人の実感と合うか（耳とツールの両方の校正）",
        fc="#f0f6ff", ec="#9bbce0", fs=9.5, ha="left")
    footer(ax, "behavior / 6")


# ---------- 生成 ----------
def build(path: Path, pages: list) -> None:
    with PdfPages(path) as pdf:
        for fn in pages:
            fig, ax = new_page(landscape=True)
            fn(ax)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"生成: {path}")


def main() -> None:
    build(DOCS / "architecture.pdf",
          [page_arch_cover, page_arch_layers, page_arch_components,
           page_arch_types, page_arch_principles])
    build(DOCS / "behavior.pdf",
          [page_beh_cover, page_beh_overview, page_beh_range,
           page_beh_break, page_beh_outputs, page_beh_internals])


if __name__ == "__main__":
    main()
