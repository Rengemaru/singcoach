"""録音とファイル読み込み（詳細設計書 §3.1）。"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
import numpy.typing as npt
import soundfile as sf

from singcoach.errors import AudioLoadError
from singcoach.types import Audio

COUNTDOWN_MS = 3000
# 録音のピークがこの値未満なら、マイク権限などを疑う警告を出す。
SILENCE_PEAK = 0.01


def load(path: Path, sr: int) -> Audio:
    """音声を sr・モノラル・float32 で読み込む。

    まず soundfile（librosa 経由）で読む。m4a など libsndfile が対応しない形式は
    ffmpeg で wav に変換してから読む（既知の落とし穴: librosa 1.0 は audioread 非対応）。
    """
    try:
        samples, _ = librosa.load(path, sr=sr, mono=True)
        return Audio(samples=samples.astype(np.float32), sr=sr, source=path)
    except Exception:
        # soundfile が非対応の形式。ffmpeg にフォールバックする。
        return Audio(samples=_decode_with_ffmpeg(path, sr), sr=sr, source=path)


def _decode_with_ffmpeg(path: Path, sr: int) -> npt.NDArray[np.float32]:
    """ffmpeg で path を wav に変換して読み込む。失敗時は AudioLoadError。"""
    if shutil.which("ffmpeg") is None:
        raise AudioLoadError(
            f"{path} を読み込めませんでした。ffmpeg が見つかりません"
            "（brew install ffmpeg）。"
        )
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "decoded.wav"
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(path), "-ar", str(sr), "-ac", "1", str(wav)],
            capture_output=True,
        )
        if proc.returncode != 0 or not wav.exists():
            detail = proc.stderr.decode(errors="ignore").strip()[:200]
            raise AudioLoadError(
                f"音声を読み込めませんでした: {path}\n"
                f"{detail}\n"
                "ファイルの存在と ffmpeg の導入（brew install ffmpeg）を確認してください。"
            )
        samples, _ = librosa.load(wav, sr=sr, mono=True)
    return np.asarray(samples, dtype=np.float32)


def record(seconds: float, out_path: Path, sr: int) -> Path:
    """マイクから seconds 秒録音し wav で保存する。3 秒カウントダウン後に開始。

    ピークが小さいときはマイク権限の確認を促す（例外にはしない）。
    """
    import sounddevice as sd  # 録音時のみ必要なので遅延 import

    print(f"{seconds:.0f}秒間録音します。3秒後に開始…")
    sd.sleep(COUNTDOWN_MS)
    print("録音中… 歌ってください")
    buf = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    peak = float(np.max(np.abs(buf)))
    sf.write(out_path, buf, sr)
    print(f"録音完了: {out_path}（ピーク {peak:.2f}）")
    if peak < SILENCE_PEAK:
        print(
            "⚠ ほぼ無音です。システム設定 → プライバシーとセキュリティ → マイク で、"
            "使っているターミナルが許可されているか確認してください。"
        )
    return out_path
