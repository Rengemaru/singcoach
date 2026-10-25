#!/usr/bin/env python3
"""
歌唱診断モジュール（フェーズ1）
  range  : 音域テスト（出せる最低音〜最高音を、安定して伸ばせた音で判定）
  break  : 換声点テスト（サイレンのグライドで、ピッチの跳び・途切れ・声質の急変を検出）

使い方:
  python diagnose.py range --record 30
  python diagnose.py break --file siren.m4a
"""

import argparse
import json
import logging
import warnings
from datetime import datetime
from pathlib import Path

import librosa
import matplotlib
import numpy as np
import parselmouth
import soundfile as sf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message="Glyph .* missing")
plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "sans-serif"]

SR = 22050
HOP = 256
FRAME_SEC = HOP / SR

# ---------- 判定のしきい値（暫定。使いながら調整する） ----------
STABLE_TOL_ST = 0.5  # 安定音とみなす揺れ幅（±50セント）
STABLE_MIN_SEC = 0.3  # 安定音とみなす最短の長さ
JUMP_ST_PER_FRAME = 0.8  # 1フレーム（約12ms）でこれ以上動いたら「跳び」
GAP_MIN_SEC = 0.03  # 途切れとみなす無声区間の長さ
GAP_MAX_SEC = 0.5
DROP_DB = 20.0  # 周囲よりこれ以上音量が落ちたら途切れ候補


# ---------- 入力 ----------
def record(seconds: float, out_path: Path) -> Path:
    import sounddevice as sd

    print(f"{seconds:.0f}秒間録音します。3秒後に開始…")
    sd.sleep(3000)
    print("録音中… 歌ってください")
    audio = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="float32")
    sd.wait()
    peak = float(np.max(np.abs(audio)))
    sf.write(out_path, audio, SR)
    print(f"録音完了: {out_path}（ピーク {peak:.2f}）")
    if peak < 0.01:
        print(
            "⚠ ほぼ無音です。システム設定 → プライバシーとセキュリティ → マイク で、"
            "使っているターミナルが許可されているか確認してください。"
        )
    return out_path


def load(path: Path) -> np.ndarray:
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y


# ---------- 解析 ----------
def extract_pitch(y: np.ndarray):
    f0, voiced, _ = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C6"),
        sr=SR,
        frame_length=2048,
        hop_length=HOP,
    )
    midi = librosa.hz_to_midi(f0)
    midi[~voiced] = np.nan
    times = librosa.times_like(f0, sr=SR, hop_length=HOP)
    return times, midi


def note_label(m: float) -> str:
    nearest = int(round(m))
    cents = (m - nearest) * 100
    return f"{librosa.midi_to_note(nearest, unicode=False)}({cents:+.0f}c)"


def stable_segments(times, midi):
    segs, start = [], None
    for i, m in enumerate(midi):
        if np.isnan(m):
            if start is not None:
                segs.append((start, i))
                start = None
            continue
        if start is None:
            start = i
        elif abs(m - np.nanmedian(midi[start:i])) > STABLE_TOL_ST:
            segs.append((start, i))
            start = i
    if start is not None:
        segs.append((start, len(midi)))

    out = []
    for s, e in segs:
        if (e - s) * FRAME_SEC >= STABLE_MIN_SEC:
            seg = midi[s:e]
            out.append(
                {
                    "start_s": round(float(times[s]), 2),
                    "end_s": round(float(times[e - 1]), 2),
                    "median_midi": float(np.nanmedian(seg)),
                    "std_cents": round(float(np.nanstd(seg) * 100), 1),
                }
            )
    return out


def hnr_around(snd: parselmouth.Sound, t: float, before: bool, win=0.2):
    t0, t1 = (t - win, t) if before else (t, t + win)
    t0, t1 = max(t0, 0), min(t1, snd.duration)
    if t1 - t0 < 0.05:
        return None
    part = snd.extract_part(from_time=t0, to_time=t1)
    vals = part.to_harmonicity().values
    vals = vals[vals > -100]
    return round(float(np.mean(vals)), 1) if vals.size else None


def detect_breaks(times, midi, y):
    snd = parselmouth.Sound(y, sampling_frequency=SR)
    events = []

    # 1) 連続したフレーム間の急な跳び
    for i in range(1, len(midi)):
        a, b = midi[i - 1], midi[i]
        if np.isnan(a) or np.isnan(b):
            continue
        if abs(b - a) >= JUMP_ST_PER_FRAME:
            events.append({"type": "jump", "i": i, "from": a, "to": b})

    # 2) 短い途切れ（音量の急な落ち込みで検出。pYINは短い無音を補間してしまうため）
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=HOP)[0][: len(midi)]
    db = librosa.amplitude_to_db(rms, ref=np.max)
    voiced_idx = np.where(~np.isnan(midi))[0]
    if voiced_idx.size:
        lo_i, hi_i = voiced_idx[0], voiced_idx[-1]
        win = int(0.5 / FRAME_SEC)
        local = np.array([np.median(db[max(0, k - win) : k + win]) for k in range(len(db))])
        dip = db < local - DROP_DB
        dip[:lo_i] = dip[hi_i:] = False
        k = lo_i
        while k < hi_i:
            if dip[k]:
                j = k
                while j < hi_i and dip[j]:
                    j += 1
                gap = (j - k) * FRAME_SEC
                if GAP_MIN_SEC <= gap <= GAP_MAX_SEC:
                    before = midi[max(lo_i, k - 5) : k]
                    after = midi[j : j + 5]
                    a = np.nanmedian(before) if np.any(~np.isnan(before)) else np.nan
                    b = np.nanmedian(after) if np.any(~np.isnan(after)) else np.nan
                    if not (np.isnan(a) or np.isnan(b)):
                        events.append(
                            {"type": "gap", "i": j, "from": a, "to": b, "gap_ms": round(gap * 1000)}
                        )
                k = j
            else:
                k += 1

    # 近接イベント（0.15秒以内）は1つにまとめる
    events.sort(key=lambda e: e["i"])
    merged = []
    for e in events:
        if merged and (e["i"] - merged[-1]["i"]) * FRAME_SEC < 0.15:
            continue
        merged.append(e)

    result = []
    for e in merged:
        t = float(times[e["i"]])
        hb, ha = hnr_around(snd, t, True), hnr_around(snd, t, False)
        result.append(
            {
                "time_s": round(t, 2),
                "type": e["type"],
                "direction": "up" if e["to"] > e["from"] else "down",
                "from_note": note_label(e["from"]),
                "to_note": note_label(e["to"]),
                "jump_cents": round(float((e["to"] - e["from"]) * 100)),
                "gap_ms": e.get("gap_ms"),
                "hnr_before_db": hb,
                "hnr_after_db": ha,
            }
        )
    return result


def roughness_cents(midi):
    """グライドの滑らかさ: 0.25秒の移動中央値からの残差（セント）"""
    v = midi[~np.isnan(midi)]
    if v.size < 30:
        return None
    k = max(3, int(0.25 / FRAME_SEC) | 1)
    pad = k // 2
    padded = np.pad(v, pad, mode="edge")
    smooth = np.array([np.median(padded[i : i + k]) for i in range(v.size)])
    return round(float(np.std(v - smooth) * 100), 1)


# ---------- 出力 ----------
def plot(times, midi, path, title, segs=None, events=None):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(times, midi, lw=1.2, color="#378ADD")
    for s in segs or []:
        ax.axvspan(s["start_s"], s["end_s"], color="#1D9E75", alpha=0.15)
    for e in events or []:
        ax.axvline(e["time_s"], color="#E24B4A", lw=1, ls="--")
    v = midi[~np.isnan(midi)]
    if v.size:
        lo, hi = int(np.floor(v.min())) - 1, int(np.ceil(v.max())) + 1
        ticks = [m for m in range(lo, hi + 1) if m % 12 in (0, 4, 7)]
        ax.set_yticks(ticks)
        ax.set_yticklabels([librosa.midi_to_note(m, unicode=False) for m in ticks])
        ax.set_ylim(lo, hi)
    ax.grid(alpha=0.3)
    ax.set_xlabel("時間 (秒)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_range(audio_path, out_dir):
    times, midi = extract_pitch(load(audio_path))
    segs = stable_segments(times, midi)
    if not segs:
        print("安定して伸ばした音が見つかりませんでした。各音を0.5秒以上伸ばしてください。")
        return
    lo = min(segs, key=lambda s: s["median_midi"])
    hi = max(segs, key=lambda s: s["median_midi"])
    span = hi["median_midi"] - lo["median_midi"]
    result = {
        "test": "range",
        "lowest_stable": {**lo, "note": note_label(lo["median_midi"])},
        "highest_stable": {**hi, "note": note_label(hi["median_midi"])},
        "span_semitones": round(span, 1),
        "stable_notes": [{**s, "note": note_label(s["median_midi"])} for s in segs],
    }
    plot(times, midi, out_dir / "range.png", "音域テスト（緑 = 安定して伸ばせた区間）", segs=segs)
    (out_dir / "range.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 音域テスト ===")
    print(f"最低音（安定）: {result['lowest_stable']['note']}")
    print(f"最高音（安定）: {result['highest_stable']['note']}")
    print(f"音域の幅      : {span:.1f} 半音（約 {span / 12:.1f} オクターブ）")
    print(f"安定音の数    : {len(segs)}")


def run_break(audio_path, out_dir):
    y = load(audio_path)
    times, midi = extract_pitch(y)
    events = detect_breaks(times, midi, y)
    rough = roughness_cents(midi)
    result = {"test": "break", "roughness_cents": rough, "events": events}
    plot(times, midi, out_dir / "break.png", "換声点テスト（赤線 = 跳び・途切れ）", events=events)
    (out_dir / "break.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 換声点テスト ===")
    print(f"グライドの粗さ: {rough} セント（小さいほど滑らか）")
    if not events:
        print("跳び・途切れは検出されませんでした。")
    for e in events:
        kind = "跳び" if e["type"] == "jump" else f"途切れ({e['gap_ms']}ms)"
        arrow = "↑" if e["direction"] == "up" else "↓"
        print(
            f"  {e['time_s']:6.2f}s {arrow} {kind}: {e['from_note']} → {e['to_note']} "
            f"[{e['jump_cents']:+d}c]  HNR {e['hnr_before_db']} → {e['hnr_after_db']} dB"
        )


def main():
    p = argparse.ArgumentParser(description="歌唱診断モジュール（フェーズ1）")
    p.add_argument("test", choices=["range", "break"])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", type=Path, help="解析する音声ファイル（m4a / wav など）")
    src.add_argument("--record", type=float, metavar="SEC", help="マイクから指定秒数録音")
    p.add_argument("--out", type=Path, default=Path("sessions"))
    args = p.parse_args()

    out_dir = args.out / f"{datetime.now():%Y%m%d_%H%M%S}_{args.test}"
    out_dir.mkdir(parents=True, exist_ok=True)
    audio = record(args.record, out_dir / "take.wav") if args.record else args.file

    (run_range if args.test == "range" else run_break)(audio, out_dir)
    print(f"\n結果: {out_dir}/")


if __name__ == "__main__":
    main()
