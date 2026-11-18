"""先行研究で挙げた2つのリスクを、正解既知の合成音で統制実験する（独立ツール）。

(a) 表現の誤指摘率: 意図した歌唱表現（しゃくり/ビブラート/語尾フォール）を、
    singcoach が「音程の誤り」と誤って大きく指摘しないか。
    - 表現音は「定常部の音程は正しい」ので、理想は誤指摘ゼロ。
    - 真の誤り音（終始フラット）はちゃんと指摘できること（取りこぼさない）。

(b) 分離有無での採点のブレ: 伴奏入り録音を「分離あり/なし」で評価したとき、
    音程スコアがどれだけ動くか（分離が妥当性に効くかの実測）。

アプリ本体は変更しない。合成音なので絶対の結論ではないが、手法の挙動を定量化する。
実声版は原曲・歌唱の wav を渡せば同じ関数で回せる。
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from singcoach.config import SeparateConfig, load_config
from singcoach.evaluate.reference_based import evaluate_reference_based
from singcoach.features.metrics import onset_times
from singcoach.features.pitch import extract_pitch
from singcoach.preprocess.align import align
from singcoach.preprocess.octave import estimate_key_offset_semitones
from singcoach.preprocess.separate import separate_vocals
from singcoach.reference.register import notes_from_pitch
from singcoach.types import Audio, Reference
from tests.fixtures import synth

CFG = load_config()
SR = synth.SR
DUR, GAP = 0.8, 0.25
NOTES = [60, 62, 64, 65, 67]  # C4 D4 E4 F4 G4
FLAG_CENTS = 25.0  # |signed_cents| がこれを超えたら「指摘」とみなす（DAM/我々のバンドに整合）


def _audio(sig: npt.NDArray[np.float32]) -> Audio:
    return Audio(samples=sig, sr=SR, source=None)


def _gap() -> npt.NDArray[np.float32]:
    return np.zeros(int(GAP * SR), dtype=np.float32)


def _note_clean(midi: float) -> npt.NDArray[np.float32]:
    return synth.tone(np.full(int(DUR * SR), float(midi)))


def _note_fall(midi: float) -> npt.NDArray[np.float32]:
    """語尾フォール: 大半は正しく、最後の150msだけ急降下する意図的表現。"""
    n = int(DUR * SR)
    curve = np.full(n, float(midi))
    tail = int(0.15 * SR)
    curve[-tail:] = np.linspace(float(midi), float(midi) - 2.0, tail)  # 最後に-200c
    return synth.tone(curve)


def _concat(parts: list[npt.NDArray[np.float32]]) -> npt.NDArray[np.float32]:
    out: list[npt.NDArray[np.float32]] = []
    for p in parts:
        out.append(p)
        out.append(_gap())
    return np.concatenate(out).astype(np.float32)


def _build_reference(ref_sig: npt.NDArray[np.float32]) -> Reference:
    track = extract_pitch(_audio(ref_sig), CFG.pitch)
    rb = CFG.reference_based
    onsets = onset_times(
        _audio(ref_sig), rb.onset_rms_frame_length, rb.onset_rms_floor_ratio, CFG.audio.hop
    )
    return Reference(
        song_id="exp",
        title="実験曲",
        artist="合成",
        pitch=track,
        notes=notes_from_pitch(track, CFG.reference),
        onsets_s=onsets,
        chroma_path=None,  # type: ignore[arg-type]
    )


def _evaluate(ref_sig, user_sig):  # noqa: ANN001, ANN202
    reference = _build_reference(ref_sig)
    user = extract_pitch(_audio(user_sig), CFG.pitch)
    a = align(_audio(ref_sig), _audio(user_sig), CFG.align)
    off = estimate_key_offset_semitones(user, reference.pitch)
    res = evaluate_reference_based(_audio(user_sig), user, reference, a, off, CFG)
    return reference, res


def experiment_a() -> None:
    print("=" * 64)
    print("実験(a) 表現の誤指摘率  —  正解既知の合成音")
    print("=" * 64)
    ref_sig = _concat([_note_clean(m) for m in NOTES])

    # 各音に役割を割り当てる（定常部は正しい音程に保つ＝表現であって誤りではない）
    #  0: しゃくり（低く入って着地）  1: ビブラート  2: 正しい（対照）
    #  3: 語尾フォール（表現）        4: 終始-40c フラット（真の誤り）
    take_parts = [
        synth.scooped(NOTES[0], attack_cents=-150, settle_ms=180, sec=DUR),
        synth.vibrato(NOTES[1], rate_hz=6.0, extent_cents=40.0, sec=DUR),
        _note_clean(NOTES[2]),
        _note_fall(NOTES[3]),
        _note_clean(NOTES[4] - 0.4),  # -40c の恒常的なフラット（真の誤り）
    ]
    roles = [
        "しゃくり(表現)",
        "ビブラート(表現)",
        "正しい(対照)",
        "語尾フォール(表現)",
        "フラット-40c(真の誤り)",
    ]
    is_expression = [True, True, False, True, False]
    is_true_error = [False, False, False, False, True]
    user_sig = _concat(take_parts)

    _, res = _evaluate(ref_sig, user_sig)
    comps = res.comparisons

    print(f"\n基準音符 {len(res.comparisons)} 個を検出（期待 {len(NOTES)}）")
    print(f"{'音':<22}{'signed_cents':>14}{'|>25c=指摘|':>12}")
    flagged = []
    for i, c in enumerate(comps[: len(roles)]):
        sc = c.signed_cents
        flag = sc is not None and abs(sc) > FLAG_CENTS
        flagged.append(flag)
        print(
            f"{roles[i]:<22}{(sc if sc is not None else float('nan')):>14.1f}{('●' if flag else '-'):>12}"
        )

    n = min(len(roles), len(comps))
    expr_idx = [i for i in range(n) if is_expression[i]]
    err_idx = [i for i in range(n) if is_true_error[i]]
    false_pos = [i for i in expr_idx if flagged[i]]
    caught = [i for i in err_idx if flagged[i]]

    print("\n--- 結果 ---")
    if expr_idx:
        print(
            f"表現の誤指摘率 : {len(false_pos)}/{len(expr_idx)} = {len(false_pos) / len(expr_idx):.0%}"
            f"  （誤指摘された表現: {[roles[i] for i in false_pos] or 'なし'}）"
        )
    if err_idx:
        print(f"真の誤りの検出 : {len(caught)}/{len(err_idx)} = {len(caught) / len(err_idx):.0%}")
    print("解釈: 中央値ベースのため、しゃくり・ビブラートは定常部が正しければ誤指摘されにくい。")
    print("      語尾フォールは中央値を押し下げるため誤指摘リスクが残る（＝表現保護の改善余地）。")


def experiment_b() -> None:
    print("\n" + "=" * 64)
    print("実験(b) 分離有無での採点のブレ  —  伴奏入り（実 Demucs）")
    print("=" * 64)
    # 全音正しい歌唱（真値は 0c）に伴奏を混ぜる。分離の有無で 0c をどれだけ復元できるか。
    ref_sig = _concat([_note_clean(m) for m in NOTES])
    voice = _concat([_note_clean(m) for m in NOTES])
    mixed = synth.with_accompaniment(voice, level_db=6.0)

    cfg_sep = SeparateConfig(**{**CFG.separate.__dict__, "cache_dir": "/tmp/sc_exp_cache"})

    def summ(user_sig, tag):  # noqa: ANN001, ANN202
        _, res = _evaluate(ref_sig, user_sig)
        print(
            f"[{tag}] median_signed={res.median_signed_cents}c  mean_abs={res.mean_abs_cents}c  "
            f"検出音={len(res.comparisons)}"
        )
        return res

    print("真値: 全音 0c（ずれなし）。0c に近いほど良い。\n")
    r_mix = summ(mixed, "分離なし(生ミックス)")
    vocals = separate_vocals(_audio(mixed), cfg_sep)
    r_sep = summ(vocals.samples, "分離あり(Demucs)")

    def absval(x):  # noqa: ANN001, ANN202
        return abs(x) if x is not None else float("nan")

    print("\n--- 結果 ---")
    print(
        f"真値0cからの外れ(|mean_abs|): 分離なし={r_mix.mean_abs_cents}  → 分離あり={r_sep.mean_abs_cents}"
    )
    print(
        f"採点のブレ(|median差|)      : {absval(r_mix.median_signed_cents) - absval(r_sep.median_signed_cents):+.1f}c "
        "（プラスなら分離で真値に近づいた）"
    )
    print("注: 合成サイン波は学習型分離に不利(OOD)。実声ではより効くと期待。実声版で要再測。")


if __name__ == "__main__":
    experiment_a()
    experiment_b()
