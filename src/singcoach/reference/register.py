"""原曲登録の実装（詳細設計書 §5 reference / FR-IN-03）。

原曲音源を分離 → ピッチ抽出 → 音符化し、`references/<曲ID>/` に基準データを保存する。
決定性（NFR-02）: 分離は separate 側のキャッシュで固定され、以降のピッチ抽出・音符化・
クロマ計算は決定的なので、同じ原曲・同じ設定なら同じ基準データになる。
"""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import UTC, datetime
from pathlib import Path

import librosa
import numpy as np

from singcoach.config import Config, ReferenceConfig
from singcoach.errors import SingcoachError
from singcoach.features.metrics import onset_times
from singcoach.features.pitch import extract_pitch
from singcoach.io.audio import load
from singcoach.preprocess.separate import Separator, separate_vocals
from singcoach.types import NoteEvent, PitchTrack, Reference


class ReferenceNotFoundError(SingcoachError):
    """指定した曲 ID の基準データが見つからなかった。"""


def song_id(title: str, artist: str) -> str:
    """「タイトル_アーティスト」のスラッグを作る。

    パス区切りや空白など、ディレクトリ名に使えない文字を `_` に畳む。日本語はそのまま
    残す（利用者 1 名の個人用途で可読性を優先）。
    """
    raw = f"{title}_{artist}"
    norm = unicodedata.normalize("NFKC", raw).strip()
    # パス・空白・制御文字になりうるものをまとめて _ にする。
    return re.sub(r"[\s/\\:*?\"<>|]+", "_", norm)


def notes_from_pitch(track: PitchTrack, cfg: ReferenceConfig) -> tuple[NoteEvent, ...]:
    """ピッチ曲線を音符列に変換する（詳細設計書 §3.4 の安定区間抽出と同じ発想）。

    有声フレームを走査し、区間中央値から note_tol_semitones を超えて離れたら区切る。
    無声でも区切る。note_min_sec 以上の区間だけを音符として採用する。
    """
    midi = track.midi
    times = track.times
    frame_sec = _frame_sec(track)

    raw: list[tuple[int, int]] = []
    start: int | None = None
    for i, m in enumerate(midi):
        if np.isnan(m):
            if start is not None:
                raw.append((start, i))
                start = None
            continue
        if start is None:
            start = i
        elif abs(m - float(np.nanmedian(midi[start:i]))) > cfg.note_tol_semitones:
            raw.append((start, i))
            start = i
    if start is not None:
        raw.append((start, len(midi)))

    notes: list[NoteEvent] = []
    for s, e in raw:
        if (e - s) * frame_sec >= cfg.note_min_sec:
            notes.append(
                NoteEvent(
                    onset_s=round(float(times[s]), 3),
                    offset_s=round(float(times[e - 1]), 3),
                    midi=round(float(np.nanmedian(midi[s:e])), 3),
                )
            )
    return tuple(notes)


def register_reference(
    audio_path: Path,
    title: str,
    artist: str,
    cfg: Config,
    *,
    separator: Separator | None = None,
) -> Reference:
    """原曲を登録して基準データを `references/<曲ID>/` に保存する。再登録は上書き。"""
    sid = song_id(title, artist)
    out_dir = Path(cfg.reference.dir) / sid
    out_dir.mkdir(parents=True, exist_ok=True)

    audio = load(audio_path, cfg.audio.sr)
    vocals = separate_vocals(audio, cfg.separate, separator=separator)
    pitch = extract_pitch(vocals, cfg.pitch)
    notes = notes_from_pitch(pitch, cfg.reference)
    rb = cfg.reference_based
    onsets = onset_times(vocals, rb.onset_rms_frame_length, rb.onset_rms_floor_ratio, cfg.audio.hop)
    chroma = librosa.feature.chroma_cqt(y=vocals.samples, sr=vocals.sr, hop_length=cfg.align.hop)

    chroma_path = out_dir / "chroma.npy"
    np.save(chroma_path, np.asarray(chroma, dtype=np.float32))
    np.savez(
        out_dir / "pitch.npz",
        times=pitch.times,
        midi=pitch.midi,
        voiced_prob=pitch.voiced_prob,
    )
    _write_json(out_dir / "notes.json", [_note_json(n) for n in notes])
    _write_json(
        out_dir / "meta.json",
        {
            "song_id": sid,
            "title": title,
            "artist": artist,
            "sr": cfg.audio.sr,
            "pitch_hop": cfg.pitch.hop,
            "pitch_method": pitch.method,
            "chroma_hop": cfg.align.hop,
            "onsets_s": list(onsets),
            "registered_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    )

    return Reference(
        song_id=sid,
        title=title,
        artist=artist,
        pitch=pitch,
        notes=notes,
        onsets_s=onsets,
        chroma_path=chroma_path,
    )


def load_reference(sid: str, cfg: ReferenceConfig) -> Reference:
    """保存済みの基準データを読み込む。"""
    out_dir = Path(cfg.dir) / sid
    meta_path = out_dir / "meta.json"
    if not meta_path.exists():
        raise ReferenceNotFoundError(f"基準データが見つかりません: {sid}（{out_dir}）")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    with np.load(out_dir / "pitch.npz") as npz:
        pitch = PitchTrack(
            times=npz["times"],
            midi=npz["midi"],
            voiced_prob=npz["voiced_prob"],
            hop=int(meta["pitch_hop"]),
            method=str(meta["pitch_method"]),
        )
    notes = tuple(
        NoteEvent(onset_s=n["onset_s"], offset_s=n["offset_s"], midi=n["midi"])
        for n in json.loads((out_dir / "notes.json").read_text(encoding="utf-8"))
    )
    return Reference(
        song_id=sid,
        title=str(meta["title"]),
        artist=str(meta["artist"]),
        pitch=pitch,
        notes=notes,
        onsets_s=tuple(meta.get("onsets_s", [])),
        chroma_path=out_dir / "chroma.npy",
    )


def list_references(cfg: ReferenceConfig) -> list[str]:
    """登録済みの曲 ID を昇順で返す。"""
    base = Path(cfg.dir)
    if not base.is_dir():
        return []
    return sorted(p.name for p in base.iterdir() if (p / "meta.json").exists())


def _frame_sec(track: PitchTrack) -> float:
    if track.times.size < 2:
        return 0.0
    return float(np.median(np.diff(track.times)))


def _note_json(n: NoteEvent) -> dict[str, float]:
    return {"onset_s": n.onset_s, "offset_s": n.offset_s, "midi": n.midi}


def _write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
