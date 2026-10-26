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
class LLMConfig:
    provider: str          # "ollama"（ローカル）/ "anthropic"（クラウド）
    model: str
    base_url: str          # ollama の OpenAI 互換エンドポイント。anthropic では未使用
    max_tokens: int
    temperature: float
    history_sessions: int
    max_notable_per_segment: int   # LLM へ渡す評価JSONの間引き上限


@dataclass(frozen=True)
class Config:
    audio: AudioConfig
    pitch: PitchConfig
    diagnose_range: RangeConfig
    diagnose_break: BreakConfig
    evaluate: EvaluateConfig
    reference_free: ReferenceFreeConfig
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
    ev_raw["pitch_bands_cents"] = tuple(ev_raw["pitch_bands_cents"])
    evaluate = EvaluateConfig(**ev_raw)
    reference_free = ReferenceFreeConfig(**rf_raw)
    llm = LLMConfig(**data["llm"])
    return Config(
        audio=audio,
        pitch=pitch,
        diagnose_range=rng,
        diagnose_break=brk,
        evaluate=evaluate,
        reference_free=reference_free,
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
