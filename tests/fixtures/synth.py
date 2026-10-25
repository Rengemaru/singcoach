"""合成音フィクスチャ（テスト仕様書 §2）。

正解が既知の音を作って計測ロジックを検証する。すべてシードを固定する（NFR-02）。
フェーズ1で必要な関数のみ実装する。
"""

from __future__ import annotations

import librosa
import numpy as np
import numpy.typing as npt

SR = 22050
Signal = npt.NDArray[np.float32]


def tone(
    midi_curve: npt.NDArray[np.float64],
    harmonics: int = 7,
    noise: float | npt.NDArray[np.float64] = 0.01,
    seed: int = 0,
) -> Signal:
    """任意のピッチ曲線（MIDI）から倍音豊かな音を作る。

    noise はスカラか、サンプルごとの雑音振幅の配列。配列を渡すと区間ごとに
    声質（HNR）を変えられる。
    """
    rng = np.random.default_rng(seed)
    f0 = librosa.midi_to_hz(midi_curve)
    phase = np.cumsum(2 * np.pi * f0 / SR)
    sig = np.zeros_like(phase)
    for h in range(1, harmonics + 1):
        sig += (1.0 / h) * np.sin(h * phase)
    sig /= np.max(np.abs(sig))
    sig = sig + np.asarray(noise) * rng.standard_normal(sig.size)
    return (0.9 * sig / np.max(np.abs(sig))).astype(np.float32)


def steps(notes: list[int], dur: float = 0.8, gap: float = 0.3, seed: int = 0) -> Signal:
    """指定した音を順に伸ばし、間に無音を挟む（音域テスト用）。"""
    parts: list[Signal] = []
    for n in notes:
        parts.append(tone(np.full(int(dur * SR), float(n)), seed=seed))
        parts.append(np.zeros(int(gap * SR), dtype=np.float32))
    return np.concatenate(parts)


def vibrato(note: float, rate_hz: float, extent_cents: float, sec: float, seed: int = 0) -> Signal:
    """ビブラート付きの持続音。"""
    t = np.arange(int(sec * SR)) / SR
    curve = note + (extent_cents / 100.0) * np.sin(2 * np.pi * rate_hz * t)
    return tone(curve, seed=seed)


def glide(start: float, end: float, sec: float, jitter_cents: float = 0.0, seed: int = 0) -> Signal:
    """線形グライド（サイレン）。jitter_cents > 0 でピッチに乱れを加える。

    ジッタは約 20ms で平滑化する。サンプル毎の白色ジッタは pyin の分析窓
    （約 93ms）で平均され消えるため、pyin が追従できる時間スケールにする。
    """
    curve = np.linspace(float(start), float(end), int(sec * SR))
    if jitter_cents > 0:
        rng = np.random.default_rng(seed + 1)
        white = rng.standard_normal(curve.size)
        k = max(1, int(0.02 * SR))
        smooth = np.convolve(white, np.ones(k) / k, mode="same")
        smooth = smooth / smooth.std() * (jitter_cents / 100.0)
        curve = curve + smooth
    return tone(curve, seed=seed)


def octave_leap_with_gap(
    low_note: float,
    high_note: float,
    note_sec: float = 0.7,
    gap_ms: float = 80.0,
    seed: int = 0,
) -> Signal:
    """低音→無音→高音（主にオクターブ差）の跳躍。

    倍音の重なりで pyin はオクターブ跳びを連続フレームとしては拾えない。実際の
    オクターブ跳躍は声の切れ目を伴うことが多く、途切れ（gap）として検出され、
    前後の音高差がそのまま jump_cents になる（octave_error_suspected の検証用）。
    """
    low = tone(np.full(int(note_sec * SR), float(low_note)), seed=seed)
    silence = np.zeros(int(gap_ms / 1000.0 * SR), dtype=np.float32)
    high = tone(np.full(int(note_sec * SR), float(high_note)), seed=seed)
    return np.concatenate([low, silence, high])


def _linear_curve(start: float, end: float, sec: float) -> npt.NDArray[np.float64]:
    return np.linspace(float(start), float(end), int(sec * SR))


def glide_with_jump(
    start: float,
    end: float,
    sec: float,
    at_midi: float,
    jump: float,
    noise_after: float | None = None,
    seed: int = 0,
) -> Signal:
    """途中で jump 半音跳ぶグライド。noise_after で跳び後の雑音を増やせる（HNR 低下）。"""
    curve = _linear_curve(start, end, sec)
    idx = int(np.argmin(np.abs(curve - at_midi)))
    curve[idx:] += jump
    if noise_after is None:
        return tone(curve, seed=seed)
    noise = np.full(curve.size, 0.01)
    noise[idx:] = noise_after
    return tone(curve, noise=noise, seed=seed)


def glide_with_two_jumps(
    start: float,
    end: float,
    sec: float,
    at_sec: float,
    delta1: float,
    delta2: float,
    spacing_sec: float = 0.05,
    seed: int = 0,
) -> Signal:
    """at_sec とその spacing_sec 後に 2 回跳ぶグライド（統合テスト用）。"""
    curve = _linear_curve(start, end, sec)
    curve[int(at_sec * SR) :] += delta1
    curve[int((at_sec + spacing_sec) * SR) :] += delta2
    return tone(curve, seed=seed)


def glide_with_gap(
    start: float, end: float, sec: float, at: float, gap_ms: float, seed: int = 0
) -> Signal:
    """途中（時刻 at 秒）に gap_ms の無音を挿入したグライド。"""
    sig = glide(start, end, sec, seed=seed)
    lo = int(at * SR)
    hi = lo + int(gap_ms / 1000.0 * SR)
    sig[lo:hi] = 0.0
    return sig


def glide_with_jump_and_gap(
    start: float,
    end: float,
    sec: float,
    jump_at_midi: float,
    jump: float,
    gap_at_sec: float,
    gap_ms: float,
    seed: int = 0,
) -> Signal:
    """跳びと途切れを離して含むグライド（UT-BR-05 用）。"""
    sig = glide_with_jump(start, end, sec, jump_at_midi, jump, seed=seed)
    lo = int(gap_at_sec * SR)
    hi = lo + int(gap_ms / 1000.0 * SR)
    sig[lo:hi] = 0.0
    return sig


def scooped(
    note: float,
    attack_cents: float,
    settle_ms: float,
    sec: float = 1.0,
    seed: int = 0,
) -> Signal:
    """低く入って目標音へ合わせる音（しゃくり）。

    入りは note + attack_cents/100 半音から始まり、settle_ms で note へ直線的に
    収束し、以後は note を保つ。attack_cents はマイナスで「低く入る」。
    """
    n = int(sec * SR)
    curve = np.full(n, float(note))
    settle = min(int(settle_ms / 1000.0 * SR), n)
    if settle > 0:
        curve[:settle] += np.linspace(attack_cents / 100.0, 0.0, settle)
    return tone(curve, seed=seed)


def with_accompaniment(voice: Signal, level_db: float, seed: int = 0) -> Signal:
    """ボーカルに伴奏代わりの低音和音を混ぜる。

    level_db はボーカル RMS に対する伴奏の相対レベル（プラスで伴奏が大きい）。
    信頼度・分離のテスト用。
    """
    rng = np.random.default_rng(seed + 7)
    n = len(voice)
    t = np.arange(n) / SR
    acc = np.zeros(n)
    for m in (36, 43, 48, 52):  # 低音中心の和音（C/G/C/E）
        acc += np.sin(2 * np.pi * float(librosa.midi_to_hz(m)) * t)
    acc += 0.01 * rng.standard_normal(n)
    acc /= np.max(np.abs(acc))

    v_rms = float(np.sqrt(np.mean(voice.astype(np.float64) ** 2))) + 1e-9
    a_rms = float(np.sqrt(np.mean(acc**2))) + 1e-9
    gain = (v_rms / a_rms) * (10.0 ** (level_db / 20.0))
    mixed = voice.astype(np.float64) + gain * acc
    return (0.9 * mixed / np.max(np.abs(mixed))).astype(np.float32)
