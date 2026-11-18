"""現在の計測値から「カラオケ採点風」の参考スコアを出す（研究用・アプリ本体外）。

注意: これは正式な採点機能ではない。singcoach の基準あり評価の計測値（音ごとのセント差・
onset ずれ）を、調査した DAM の基準（音程最重視 / ±1/8半音≈12.5c=完璧 / ±50c=合格 /
リズムは軽め）に沿って 0-100 に素朴に写像した**参考値**である。

採点の透明性のため、重みと変換式はすべてここに明記する。実声の現状把握が目的。
"""

from __future__ import annotations

import numpy as np

from singcoach.config import load_config
from singcoach.evaluate.reference_based import evaluate_reference_based
from singcoach.io.audio import load
from singcoach.features.pitch import extract_pitch
from singcoach.preprocess.align import align_to_reference
from singcoach.preprocess.octave import estimate_key_offset_semitones
from singcoach.preprocess.separate import separate_vocals
from singcoach.reference.register import load_reference

SONG = "かくれんぼ_AliA"
TAKE = "audio/takes/9m28d_かくれんぼ.m4a"

# DAM 調査に基づく重み（音程 ≫ リズム）。表現・安定性は現状まだ較正不足のため今回は2軸に絞る。
W_PITCH = 0.8
W_RHYTHM = 0.2


def _within(signed: list[float], tol: float) -> float:
    return float(np.mean([abs(s) <= tol for s in signed])) if signed else 0.0


def _pitch_score(signed: list[float]) -> tuple[float, dict[str, float]]:
    """段階式: ±12.5c=満点 / 12.5-25c / 25-50c / 50c超 に重みを付けて 0-100。"""
    if not signed:
        return 0.0, {}
    w12 = _within(signed, 12.5)
    w25 = _within(signed, 25.0)
    w50 = _within(signed, 50.0)
    perfect = w12
    good = w25 - w12
    ok = w50 - w25
    off = 1.0 - w50
    score = 100.0 * (1.0 * perfect + 0.8 * good + 0.5 * ok + 0.1 * off)
    return score, {
        "±12.5c(完璧)": round(perfect, 2),
        "±25c": round(good, 2),
        "±50c": round(ok, 2),
        "50c超": round(off, 2),
    }


def _rhythm_score(mean_dev_ms: float | None) -> float:
    """|平均onsetずれ| が小さいほど高い。20msで約90点、100msで約50点。"""
    if mean_dev_ms is None:
        return 0.0
    return float(max(0.0, 100.0 - abs(mean_dev_ms) * 0.5))


def main() -> None:
    cfg = load_config()
    ref = load_reference(SONG, cfg.reference)
    take = load(TAKE, cfg.audio.sr)
    vocals = separate_vocals(take, cfg.separate)  # キャッシュ利用
    user = extract_pitch(vocals, cfg.pitch)
    chroma = np.load(ref.chroma_path)
    alignment = align_to_reference(chroma, vocals, cfg.align)
    offset = estimate_key_offset_semitones(user, ref.pitch)
    res = evaluate_reference_based(vocals, user, ref, alignment, offset, cfg)

    signed_all = [c.signed_cents for c in res.comparisons if c.signed_cents is not None]
    # 主音域ベース: 低音域のオクターブ残差（|差|>600c）はアーティファクトとして除く
    signed_core = [s for s in signed_all if abs(s) <= 600.0]

    rhythm = _rhythm_score(res.onset_dev_ms_mean)

    print(f"曲: {ref.title} / {ref.artist}   オクターブ補正 {offset} 半音（自動）")
    print(f"評価対象の音: 全{len(signed_all)} / 主音域{len(signed_core)}"
          f"（対象外: stall {res.n_excluded_stall} / octave {res.n_excluded_octave}）")
    print(f"リズム: 平均 {res.onset_dev_ms_mean}ms（{res.onset_tendency}） → リズム点 {rhythm:.0f}")
    print("-" * 56)

    for label, signed in [("全音符ベース（保守的）", signed_all), ("主音域ベース（推奨）", signed_core)]:
        ps, br = _pitch_score(signed)
        total = W_PITCH * ps + W_RHYTHM * rhythm
        print(f"\n■ {label}")
        print(f"  音程点 {ps:.0f}  内訳(割合) {br}")
        print(f"  総合スコア = 0.8×音程 + 0.2×リズム = {total:.0f} 点")

    print("\n注: 正式採点ではなく計測値からの参考値。表現・安定性・ビブラートは未算入（DAMでは軽め）。")
    print("    「主音域ベース」は低音域のオクターブ計測アーティファクトを除いた、実歌唱に近い値。")


if __name__ == "__main__":
    main()
