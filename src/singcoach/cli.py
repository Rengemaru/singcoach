"""コマンドの入口（Typer）。下位モジュールを束ねるだけで、計測ロジックは持たない。"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import jsonschema
import typer

from singcoach import store
from singcoach.config import Config, load_cli_config
from singcoach.diagnose import breaks
from singcoach.diagnose import range as range_mod
from singcoach.errors import (
    LLMUnavailableError,
    NoStableNotesError,
    SchemaValidationError,
    SingcoachError,
)
from singcoach.evaluate.reference_free import build_evaluation
from singcoach.features.pitch import extract_pitch
from singcoach.io import load, record
from singcoach.llm import generate_feedback
from singcoach.report.markdown import render_fallback, render_feedback
from singcoach.report.plot import plot_pitch
from singcoach.store import SessionRecord
from singcoach.types import Audio, PitchTrack

SCHEMA_DIR = Path(__file__).resolve().parents[2] / "schemas"
# meta.json に残す、再現性に関わるライブラリ（NFR-02）。
_TRACKED_LIBS = ["librosa", "numpy", "praat-parselmouth", "matplotlib", "soundfile"]

app = typer.Typer(
    help="歌唱を計測し、数値に基づくフィードバックを返す個人用ツール。", no_args_is_help=True
)
diagnose_app = typer.Typer(help="診断（音域・換声点）。", no_args_is_help=True)
app.add_typer(diagnose_app, name="diagnose")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _library_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in _TRACKED_LIBS:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "unknown"
    return out


def _validate(instance: dict[str, Any], schema_name: str) -> None:
    schema = json.loads((SCHEMA_DIR / schema_name).read_text())
    try:
        jsonschema.validate(instance, schema)
    except jsonschema.ValidationError as exc:
        raise SchemaValidationError(f"出力 JSON がスキーマに一致しません: {exc.message}") from exc


def _resolve_audio(
    test: str, file: Path | None, rec_sec: float | None, session_dir: Path, cfg: Config
) -> tuple[Audio, Path]:
    """--file / --record を解決して Audio と、ハッシュ対象の入力パスを返す。"""
    if rec_sec is not None:
        take = record(rec_sec, session_dir / "take.wav", cfg.audio.sr)
        return load(take, cfg.audio.sr), take
    assert file is not None  # 呼び出し側で排他チェック済み
    return load(file, cfg.audio.sr), file


def _write_outputs(
    session_dir: Path,
    test: str,
    result_json: dict[str, Any],
    schema_name: str,
    track: PitchTrack,
    png_title: str,
    input_path: Path,
    cfg: Config,
    *,
    segments: Any = None,
    events: Any = None,
) -> None:
    _validate(result_json, schema_name)
    (session_dir / f"{test}.json").write_text(json.dumps(result_json, ensure_ascii=False, indent=2))
    plot_pitch(track, session_dir / f"{test}.png", png_title, segments=segments, events=events)
    meta = {
        "test": test,
        "created_at": datetime.now().isoformat(),
        "input": {"path": str(input_path), "sha256": _file_sha256(input_path)},
        "libraries": _library_versions(),
        "config": cfg.raw,
    }
    (session_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))


def _prepare(test: str, file: Path | None, rec_sec: float | None, out: Path) -> Path:
    """入力の排他チェックとセッションディレクトリ作成。"""
    if (file is None) == (rec_sec is None):
        raise typer.BadParameter("--file か --record のどちらか一方を指定してください。")
    session_dir = out / f"{datetime.now():%Y%m%d_%H%M%S}_{test}"
    session_dir.mkdir(parents=True, exist_ok=True)
    return session_dir


@diagnose_app.command("range")
def diagnose_range(
    file: Path | None = typer.Option(None, "--file", help="解析する音声ファイル"),
    record_sec: float | None = typer.Option(None, "--record", help="マイクから録音する秒数"),
    out: Path = typer.Option(Path("sessions"), "--out", help="出力先ディレクトリ"),
    config: Path | None = typer.Option(None, "--config", help="追加の設定 TOML"),
) -> None:
    """音域テスト: 安定して伸ばせた音から最低音・最高音・音域幅を出す。"""
    cfg = load_cli_config(config)
    session_dir = _prepare("range", file, record_sec, out)
    audio, input_path = _resolve_audio("range", file, record_sec, session_dir, cfg)
    track = extract_pitch(audio, cfg.pitch)
    result = range_mod.analyze_range(track, cfg.diagnose_range)
    _write_outputs(
        session_dir,
        "range",
        range_mod.result_to_json(result),
        "diagnose_range.schema.json",
        track,
        "音域テスト（緑 = 安定して伸ばせた区間）",
        input_path,
        cfg,
        segments=result.stable_notes,
    )

    print("\n=== 音域テスト ===")
    print(f"最低音（安定）: {range_mod._segment_json(result.lowest)['note']}")
    print(f"最高音（安定）: {range_mod._segment_json(result.highest)['note']}")
    octaves = result.span_semitones / 12
    print(f"音域の幅      : {result.span_semitones:.1f} 半音（約 {octaves:.1f} オクターブ）")
    print(f"安定音の数    : {len(result.stable_notes)}")
    print(f"\n結果: {session_dir}/")


@diagnose_app.command("break")
def diagnose_break(
    file: Path | None = typer.Option(None, "--file", help="解析する音声ファイル"),
    record_sec: float | None = typer.Option(None, "--record", help="マイクから録音する秒数"),
    out: Path = typer.Option(Path("sessions"), "--out", help="出力先ディレクトリ"),
    config: Path | None = typer.Option(None, "--config", help="追加の設定 TOML"),
) -> None:
    """換声点テスト: グライド中の跳び・途切れと声質の変化を検出する。"""
    cfg = load_cli_config(config)
    session_dir = _prepare("break", file, record_sec, out)
    audio, input_path = _resolve_audio("break", file, record_sec, session_dir, cfg)
    track = extract_pitch(audio, cfg.pitch)
    result = breaks.analyze_break(audio, track, cfg.diagnose_break)
    _write_outputs(
        session_dir,
        "break",
        breaks.result_to_json(result),
        "diagnose_break.schema.json",
        track,
        "換声点テスト（赤線 = 跳び・途切れ、橙 = オクターブ誤り疑い）",
        input_path,
        cfg,
        events=result.events,
    )

    print("\n=== 換声点テスト ===")
    print(f"グライドの粗さ: {result.roughness_cents} セント（小さいほど滑らか）")
    if not result.events:
        print("跳び・途切れは検出されませんでした。")
    for e in result.events:
        kind = "跳び" if e.type == "jump" else f"途切れ({e.gap_ms}ms)"
        arrow = "↑" if e.direction == "up" else "↓"
        ej = breaks._event_json(e)
        print(
            f"    {e.time_s:.2f}s {arrow} {kind}: {ej['from_note']} → {ej['to_note']} "
            f"[{e.jump_cents:+d}c]  HNR {e.hnr_before_db} → {e.hnr_after_db} dB"
        )
        if e.octave_error_suspected:
            print(
                f"⚠ {e.time_s:.2f}s のイベントは 1 オクターブ前後の跳びです。"
                "ピッチ推定の誤りの可能性があるので、録音で確認してください。"
            )
    print(f"\n結果: {session_dir}/")


def _history_summary(conn: Any, environment: str, limit: int) -> str:
    """同一環境の主要指標の推移を短いテキストにまとめる（LLM に渡す）。"""
    metrics = ["pitch.mean_abs_cents", "pitch.within_25c_ratio", "expression.dynamics_range_db"]
    lines: list[str] = []
    for name in metrics:
        series = [v for _, v in store.trend(conn, name, environment)][-limit:]
        if series:
            lines.append(f"- {name}: {series}")
    if not lines:
        return "（同一環境の履歴なし）"
    return f"録音環境={environment} の推移（古い→新しい）:\n" + "\n".join(lines)


@app.command("analyze")
def analyze(
    file: Path = typer.Argument(..., help="解析する音声ファイル（分離済みボーカル推奨）"),
    env: str = typer.Option("home", "--env", help="録音環境 karaoke|car|home"),
    mode: str = typer.Option("free", "--mode", help="cover|free"),
    out: Path = typer.Option(Path("sessions"), "--out"),
    db: Path = typer.Option(store.DEFAULT_DB_PATH, "--db"),
    config: Path | None = typer.Option(None, "--config"),
) -> None:
    """基準なし評価: 評価JSONを作り、グラフと履歴DBに保存する。"""
    cfg = load_cli_config(config)
    audio = load(file, cfg.audio.sr)
    track = extract_pitch(audio, cfg.pitch)

    now = datetime.now()
    sid = f"{now:%Y%m%d_%H%M%S}_analyze"
    recorded_at = now.isoformat()
    session_dir = out / sid
    session_dir.mkdir(parents=True, exist_ok=True)
    session: dict[str, Any] = {
        "id": sid,
        "recorded_at": recorded_at,
        "mode": mode,
        "song": None,
        "recording": {"environment": env, "mic": None, "separation": {"applied": False}},
    }
    evaluation = build_evaluation(audio, track, cfg, session=session)
    _validate(evaluation, "evaluation.schema.json")

    (session_dir / "evaluation.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2)
    )
    plot_pitch(track, session_dir / "pitch.png", "ピッチ曲線")

    conn = store.connect(db)
    store.save_session(
        conn,
        SessionRecord(
            id=sid,
            recorded_at=recorded_at,
            mode=mode,
            environment=env,
            song_title=None,
            evaluation_path=str(session_dir / "evaluation.json"),
            reliability=evaluation["reliability"]["overall"],
        ),
        store.flatten_metrics(evaluation),
    )

    pitch = evaluation["summary"]["pitch"]
    print("\n=== 基準なし評価 ===")
    print(f"音程 平均絶対ズレ : {pitch['mean_abs_cents']} セント（最寄り半音から）")
    print(f"25セント以内の割合: {pitch['within_25c_ratio']}")
    print(f"総合信頼度        : {evaluation['reliability']['overall']}")
    print(f"\n結果: {session_dir}/  （feedback で講評を生成できます）")


@app.command("feedback")
def feedback(
    session: Path = typer.Argument(..., help="analyze が作ったセッションのディレクトリ"),
    provider: str | None = typer.Option(None, "--provider", help="ollama|anthropic"),
    db: Path = typer.Option(store.DEFAULT_DB_PATH, "--db"),
    config: Path | None = typer.Option(None, "--config"),
) -> None:
    """評価JSON＋履歴要約を LLM に渡し、Markdown のフィードバックを出す。"""
    cfg = load_cli_config(config)
    llm_cfg = dataclasses.replace(cfg.llm, provider=provider) if provider else cfg.llm

    evaluation = json.loads((session / "evaluation.json").read_text())
    env = evaluation["session"]["recording"]["environment"]
    conn = store.connect(db)
    summary = _history_summary(conn, env, cfg.llm.history_sessions)

    try:
        result = generate_feedback(
            evaluation,
            summary,
            llm_cfg,
            request_path=session / "llm_request.json",
            min_confidence=cfg.evaluate.min_confidence,
        )
        md = render_feedback(evaluation, result)
        note = f"（警告 {len(result.warnings)} 件）" if result.warnings else ""
        print(f"フィードバックを生成しました{note}")
    except LLMUnavailableError as exc:
        md = render_fallback(evaluation)
        print(f"LLM を利用できなかったため、計測値だけのレポートを出しました: {exc}")

    (session / "feedback.md").write_text(md)
    print(f"結果: {session / 'feedback.md'}")


@app.command("history")
def history(
    metric: str = typer.Option("pitch.mean_abs_cents", "--metric"),
    env: str = typer.Option("home", "--env"),
    db: Path = typer.Option(store.DEFAULT_DB_PATH, "--db"),
) -> None:
    """指標の推移を録音環境別に表示する。"""
    conn = store.connect(db)
    rows = store.trend(conn, metric, env)
    print(f"\n=== {metric} の推移（環境={env}）===")
    if not rows:
        print("データがありません。")
        return
    for recorded_at, value in rows:
        print(f"  {recorded_at}  {value}")


def main() -> None:
    try:
        app()
    except NoStableNotesError as exc:
        print(f"\n{exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    except SchemaValidationError as exc:
        print(f"\n内部エラー: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    except SingcoachError as exc:
        print(f"\nエラー: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
