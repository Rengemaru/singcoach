"""音源分離（詳細設計書 §5 / ADR 0001 / specs/phase3_reference.md）。

伴奏入り録音と原曲音源からボーカルを分離する（FR-AN-02）。

決定性について（NFR-02）: 分離は PyTorch/MPS の縮約順序依存で bit-exact 再現が
保証されない（ADR 0001）。そこで分離結果（ボーカル wav）を
「入力ハッシュ＋モデル名＋設定ハッシュ」をキーにキャッシュし、同じ入力・同じ設定
なら再分離せずキャッシュを返す。分離の下流（ピッチ抽出・整合・比較）は決定的なので、
分離出力さえ固定できればパイプライン全体で NFR-02 を満たせる。

分離バックエンドは `Separator` プロトコルで抽象化する。既定は Demucs（ADR 0001 で採用）。
audio-separator など第二候補への差し替え口を残すため、および torch 無しで
キャッシュ機構を単体テストするために注入可能にしている。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt
import soundfile as sf

from singcoach.config import SeparateConfig
from singcoach.errors import SeparationError
from singcoach.types import Audio


class Separator(Protocol):
    """分離バックエンド。伴奏入り音声を受け取り、ボーカルのサンプル列を返す。

    返すサンプルは入力と同じサンプリングレート・モノラル・float32 とする。
    """

    def __call__(self, audio: Audio, cfg: SeparateConfig) -> npt.NDArray[np.float32]: ...


def _cache_key(audio: Audio, cfg: SeparateConfig) -> str:
    """入力ハッシュ＋モデル名＋設定ハッシュのキャッシュキー。

    device / cache_dir は分離結果の意味を変えないためキーに含めない
    （MPS/CPU の差こそキャッシュで吸収したい対象。ADR 0001）。
    """
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(audio.samples, dtype=np.float32).tobytes())
    h.update(str(audio.sr).encode())
    # 分離結果に影響する設定だけを順序固定でキーに入れる。
    params = {
        "model": cfg.model,
        "two_stems": cfg.two_stems,
        "shifts": cfg.shifts,
        "overlap": cfg.overlap,
        "segment_sec": cfg.segment_sec,
    }
    h.update(json.dumps(params, sort_keys=True).encode())
    return h.hexdigest()


def separate_vocals(
    audio: Audio,
    cfg: SeparateConfig,
    *,
    separator: Separator | None = None,
) -> Audio:
    """伴奏入り音声からボーカルを分離して返す。キャッシュがあれば再分離しない。

    同じ入力・同じ設定なら、2 回目以降はキャッシュした wav をそのまま読んで返すので
    計測値が完全一致する（NFR-02）。`separator` を渡すと分離バックエンドを差し替えられる。
    """
    backend = separator if separator is not None else _demucs_separate
    cache_dir = Path(cfg.cache_dir)
    cache_path = cache_dir / f"{_cache_key(audio, cfg)}.wav"

    if cache_path.exists():
        samples, _ = sf.read(cache_path, dtype="float32")
        return Audio(samples=np.asarray(samples, dtype=np.float32), sr=audio.sr, source=cache_path)

    vocals = backend(audio, cfg)
    cache_dir.mkdir(parents=True, exist_ok=True)
    # float32 で保存し、読み戻しても値が変わらないようにする（決定性）。
    sf.write(cache_path, vocals, audio.sr, subtype="FLOAT")
    return Audio(samples=np.asarray(vocals, dtype=np.float32), sr=audio.sr, source=cache_path)


def _demucs_separate(audio: Audio, cfg: SeparateConfig) -> npt.NDArray[np.float32]:
    """Demucs でボーカルを分離する（ADR 0001 で採用）。

    torch / demucs は重いので関数内で遅延 import する。Demucs はモデル固有の
    サンプリングレート（44.1kHz）で動くため、入力をそのレートに合わせて分離し、
    ボーカルを元のサンプリングレートに戻して返す。
    """
    try:
        import librosa
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
    except ImportError as e:  # pragma: no cover - 環境依存
        raise SeparationError(
            "音源分離に必要なライブラリが見つかりません（demucs / torch）。"
            "`uv sync` で依存を導入してください。"
        ) from e

    try:
        model = get_model(cfg.model)
    except Exception as e:  # pragma: no cover - モデル取得失敗は環境依存
        raise SeparationError(f"分離モデル {cfg.model!r} を読み込めませんでした: {e}") from e

    model_sr = int(model.samplerate)
    device = cfg.device
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"  # MPS 非対応環境では CPU にフォールバック（基本設計書 §4）
    model.to(device)
    model.eval()

    # Demucs のネイティブレートへ変換し、モデルが期待する (channels, samples) にする。
    mono = audio.samples
    if model_sr != audio.sr:
        mono = librosa.resample(mono, orig_sr=audio.sr, target_sr=model_sr)
    wav = torch.from_numpy(np.ascontiguousarray(mono, dtype=np.float32))
    wav = wav.unsqueeze(0).repeat(model.audio_channels, 1)  # (channels, samples)

    segment = cfg.segment_sec if cfg.segment_sec > 0 else None
    with torch.no_grad():
        # two_stems="vocals" 相当。shifts=0 で乱数シフト平均を無効化（決定性）。
        sources = apply_model(
            model,
            wav.unsqueeze(0).to(device),
            shifts=cfg.shifts,
            overlap=cfg.overlap,
            segment=segment,
            progress=False,
        )[0]

    vocals_idx = model.sources.index(cfg.two_stems)
    vocals = sources[vocals_idx].mean(dim=0).cpu().numpy()  # チャンネル平均でモノラル化

    if model_sr != audio.sr:
        vocals = librosa.resample(vocals, orig_sr=model_sr, target_sr=audio.sr)
    return np.asarray(vocals, dtype=np.float32)
