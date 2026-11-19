"""設定の読み込み（詳細設計書 §2）。

しきい値はすべて `config/default.toml` に置く（NFR-04）。
default.toml を基底に、ユーザー設定（`~/.config/singcoach/config.toml`）と
`--config` 指定を深いマージで上書きする。
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# default.toml はリポジトリ直下の config/ に置く（基本設計書 §6）。
# ソースから実行する前提で、このファイルからの相対で解決する。
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "default.toml"
USER_CONFIG_PATH = Path.home() / ".config" / "singcoach" / "config.toml"


@dataclass(frozen=True)
class AudioConfig:
    sr: int
    hop: int


@dataclass(frozen=True)
class PitchConfig:
    method: str
    fmin_note: str
    fmax_note: str
    frame_length: int
    hop: int  # [audio].hop から流し込む（抽出器が単体で使えるように）


@dataclass(frozen=True)
class RangeConfig:
    stable_tol_semitones: float
    stable_min_sec: float


@dataclass(frozen=True)
class BreakConfig:
    jump_semitones_per_frame: float
    gap_min_sec: float
    gap_max_sec: float
    drop_db: float
    rms_frame_length: int
    local_window_sec: float
    merge_within_sec: float
    hnr_window_sec: float
    octave_error_tolerance_cents: float


@dataclass(frozen=True)
class EvaluateConfig:
    min_confidence: float
    pitch_bands_cents: tuple[int, ...]
    notable_notes_per_segment: int
    phrase_gap_sec: float
    clip_threshold: float
    octave_tol_cents: float


@dataclass(frozen=True)
class ReferenceFreeConfig:
    note_tol_semitones: float
    note_min_sec: float
    scoop_min_note_sec: float
    scoop_onset_ms: float
    scoop_threshold_cents: float
    attack_onset_ms: float
    stability_skip_ms: float
    settle_tol_cents: float
    vibrato_min_note_sec: float
    vibrato_frame_length: int
    vibrato_rate_min_hz: float
    vibrato_rate_max_hz: float
    vibrato_min_extent_cents: float
    dynamics_frame_length: int
    dynamics_floor_db: float


@dataclass(frozen=True)
class ReferenceBasedConfig:
    onset_match_window_ms: float  # 基準 onset から利用者 onset を探す許容窓
    onset_tendency_tol_ms: float  # |平均ずれ| がこれ以内なら「ほぼ合っている」
    onset_rms_frame_length: int  # onset 検出用の短窓 RMS 長
    onset_rms_floor_ratio: float  # ピーク RMS に対する発音判定の比
    min_user_window_ratio: float  # 対応窓が基準音符長のこの比未満なら対象外（間奏の片側停止）
    max_user_window_ratio: float  # 対応窓が基準音符長のこの比超なら対象外（逆方向の片側停止）
    octave_artifact_tol_cents: float  # 1200 の整数倍±この範囲はオクターブ曖昧として対象外


@dataclass(frozen=True)
class SeparateConfig:
    model: str
    two_stems: str
    shifts: int  # 0 = 乱数シフト平均なし（決定性のため既定 0）
    overlap: float
    segment_sec: int  # 0 = モデル既定のセグメント長
    device: str
    cache_dir: str  # 分離結果のキャッシュ先（同一入力の再分離を避け NFR-02 を担保）


@dataclass(frozen=True)
class AlignConfig:
    feature: str
    metric: str
    chroma_source: str  # "vocals" | "mix"。両系列を同種に揃える（OPEN-P3-01）
    global_constraints: bool
    band_rad: float
    subseq: bool
    hop: int  # 時間合わせ専用のホップ。ms 精度に効く（OPEN-P3-03）
    cost_threshold: float
    max_slope_frames: int = 50  # 互換のため受理するが未使用（停止は評価側で区間ごとに扱う）


@dataclass(frozen=True)
class ReferenceConfig:
    dir: str
    note_min_sec: float
    note_tol_semitones: float


@dataclass(frozen=True)
class ReportConfig:
    font_cid: str  # reportlab 組み込みの日本語 CID フォント名（font_path が空のとき使う）
    font_path: str  # TrueType を埋め込む場合のパス（空なら font_cid）
    font_index: int  # ttc 内のサブフォント番号
    line_flat_cents: float  # 行の中央値セント差がこれ以上で「低め/高め」
    line_unstable_ratio: float  # 行内で 50c 超がこの割合以上で「不安定」
    max_advice_per_line: int


@dataclass(frozen=True)
class LLMConfig:
    provider: str  # "ollama"（ローカル）/ "anthropic"（クラウド）
    model: str
    base_url: str  # ollama の OpenAI 互換エンドポイント。anthropic では未使用
    max_tokens: int
    temperature: float
    history_sessions: int
    max_notable_per_segment: int  # LLM へ渡す評価JSONの間引き上限


@dataclass(frozen=True)
class Config:
    audio: AudioConfig
    pitch: PitchConfig
    diagnose_range: RangeConfig
    diagnose_break: BreakConfig
    evaluate: EvaluateConfig
    reference_free: ReferenceFreeConfig
    reference_based: ReferenceBasedConfig
    separate: SeparateConfig
    align: AlignConfig
    reference: ReferenceConfig
    report: ReportConfig
    llm: LLMConfig
    raw: dict[str, Any]  # meta.json に残す設定スナップショット


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """override を base に深くマージした新しい辞書を返す。"""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f)


def _build(data: dict[str, Any]) -> Config:
    audio = AudioConfig(**data["audio"])
    pitch = PitchConfig(hop=audio.hop, **data["pitch"])
    rng = RangeConfig(**data["diagnose"]["range"])
    brk = BreakConfig(**data["diagnose"]["break"])
    ev_raw = dict(data["evaluate"])
    rf_raw = ev_raw.pop("reference_free")  # ネストした小節は別 dataclass に分ける
    rb_raw = ev_raw.pop("reference_based")
    ev_raw["pitch_bands_cents"] = tuple(ev_raw["pitch_bands_cents"])
    evaluate = EvaluateConfig(**ev_raw)
    reference_free = ReferenceFreeConfig(**rf_raw)
    reference_based = ReferenceBasedConfig(**rb_raw)
    separate = SeparateConfig(**data["separate"])
    align = AlignConfig(**data["align"])
    reference = ReferenceConfig(**data["reference"])
    report = ReportConfig(**data["report"])
    llm = LLMConfig(**data["llm"])
    return Config(
        audio=audio,
        pitch=pitch,
        diagnose_range=rng,
        diagnose_break=brk,
        evaluate=evaluate,
        reference_free=reference_free,
        reference_based=reference_based,
        separate=separate,
        align=align,
        reference=reference,
        report=report,
        llm=llm,
        raw=data,
    )


def load_config(*overrides: Path | None) -> Config:
    """default.toml に overrides を順に深いマージして Config を作る。

    overrides は優先度の低い順に渡す。None と存在しないパスは無視する。
    テストでは overrides を明示的に渡し、ユーザー設定を読まないようにする。
    """
    data = _read_toml(DEFAULT_CONFIG_PATH)
    for path in overrides:
        if path is not None and path.exists():
            data = _deep_merge(data, _read_toml(path))
    return _build(data)


def load_cli_config(cli_config: Path | None) -> Config:
    """CLI 用: default → ユーザー設定 → --config の順で上書きする。"""
    return load_config(USER_CONFIG_PATH, cli_config)
