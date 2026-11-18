"""時間合わせ（詳細設計書 §5 preprocess.align / FR-AN-04）。

カラオケ版と原曲の尺・構成差を DTW で吸収して時刻を対応づける。
追加依存は入れず librosa（chroma_cqt / sequence.dtw）＋ numpy ＋ scipy で実装する。

失敗検知（整合に失敗した録音を評価対象外へ回すため。NFR-05）:
- 正規化した整合コストが閾値を超えたら `reliable=False`（整合全体が破綻）。

注: 「原曲の間奏・イントロで利用者が歌わない」区間ではワープパスが片側だけ停止するが、
これは正常な現象であり整合全体の失敗ではない（実声検証 research/experiment_realvoice_results.md）。
そのため停止は整合全体の reliable では判定せず、**音ごとの評価側（evaluate.reference_based）で
対応窓が潰れた音を対象外にする**ことで扱う。
"""

from __future__ import annotations

import librosa
import numpy as np
import numpy.typing as npt
from scipy.spatial.distance import cdist

from singcoach.config import AlignConfig
from singcoach.types import Alignment, Audio


def _chroma(audio: Audio, cfg: AlignConfig) -> npt.NDArray[np.float64]:
    """クロマ特徴（12 x フレーム）。時間合わせ専用のホップを使う。"""
    chroma = librosa.feature.chroma_cqt(y=audio.samples, sr=audio.sr, hop_length=cfg.hop)
    return np.asarray(chroma, dtype=np.float64)


def align(ref: Audio, user: Audio, cfg: AlignConfig) -> Alignment:
    """原曲 ref と利用者録音 user の時刻対応を DTW で求める。"""
    return align_chroma(_chroma(ref, cfg), _chroma(user, cfg), ref.sr, user.sr, cfg)


def align_to_reference(
    ref_chroma: npt.NDArray[np.float64], user: Audio, cfg: AlignConfig
) -> Alignment:
    """登録時に保存した原曲クロマと利用者録音を時刻対応づける（analyze --song 用）。

    analyze 時は原曲音声を持たず、基準データの事前計算クロマ（chroma.npy）だけを使う。
    クロマは登録時に同じ `[align].hop` で作られているので、sr は利用者側に合わせる。
    """
    return align_chroma(
        np.asarray(ref_chroma, dtype=np.float64), _chroma(user, cfg), user.sr, user.sr, cfg
    )


def align_chroma(
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    ref_sr: int,
    user_sr: int,
    cfg: AlignConfig,
) -> Alignment:
    """クロマ特徴どうしを DTW で対応づける。

    クロマのコスト行列を自前で作って NaN（無音フレーム同士の cosine）を最大コストに
    置換してから DTW にかける。無音は「対応なし」として高コストに倒れる。
    """
    # cosine は零ベクトル（無音フレーム）で NaN になるため、最大コスト 1.0 に置換する。
    cost = cdist(x.T, y.T, metric=cfg.metric)
    cost = np.nan_to_num(cost, nan=1.0)

    acc, wp = librosa.sequence.dtw(
        C=cost,
        global_constraints=cfg.global_constraints,
        band_rad=cfg.band_rad,
        subseq=cfg.subseq,
    )

    # librosa の wp は終端→始端の逆順で返るので昇順へ直す（librosa ギャラリーの慣例）。
    wp_asc = wp[::-1]
    ref_frames = wp_asc[:, 0]
    user_frames = wp_asc[:, 1]

    warp_ref_s = librosa.frames_to_time(ref_frames, sr=ref_sr, hop_length=cfg.hop)
    warp_user_s = librosa.frames_to_time(user_frames, sr=user_sr, hop_length=cfg.hop)

    cost_normalized = float(acc[-1, -1] / len(wp_asc))
    # 整合全体の信頼はコスト主体で判定する（間奏の片側停止で曲全体を失敗扱いしない）。
    reliable = cost_normalized <= cfg.cost_threshold

    return Alignment(
        warp_ref_s=np.asarray(warp_ref_s, dtype=np.float64),
        warp_user_s=np.asarray(warp_user_s, dtype=np.float64),
        cost_normalized=cost_normalized,
        reliable=reliable,
    )


def map_ref_to_user(
    alignment: Alignment, ref_s: float | npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """原曲時刻を利用者時刻へ写す単調写像（詳細設計書 §5）。"""
    mapped = np.interp(ref_s, alignment.warp_ref_s, alignment.warp_user_s)
    return np.asarray(mapped, dtype=np.float64)
