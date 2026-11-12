# 主要研究の比較表（singcoach 文献調査）

- 作成日: 2026-11-12
- 対象: `candidates.jsonl` のうち抄録を確認した中核文献（`stage = abstract_reviewed`）。
- 列: 対象タスク / 録音条件 / 正解ラベル / 評価指標 / 主な結果 / 限界 / singcoach との接点。
- 注意: 録音条件・正解ラベルは抄録・要旨ベース。本文未確認の項目は「未確認」と記す（`stage` は本文確認で `fulltext_reviewed` に昇格予定）。

凡例の確認段階: **抄録** = 抄録まで確認 / **未確認** = 本調査では取得・精読していない。

---

## A. 歌唱評価・カラオケ採点

### A-1. Automatic Evaluation of Karaoke Singing Based on Pitch, Volume, and Rhythm Features (2011)
- リンク: https://doi.org/10.1109/tasl.2011.2174224 ｜ TASLP ｜ 確認段階: 抄録
- 対象: アマチュア歌唱のカラオケ採点（原曲/参照歌唱を基準にした自動採点）
- 録音条件: カラオケ伴奏あり音源（未確認: マイク種別）
- 正解ラベル: 人手の主観評価スコア（聴取者評点）との相関で妥当性評価
- 評価指標: 自動スコアと人手評点の相関係数
- 主な結果: ピッチ・音量・リズムの複合特徴が主観評点と高相関。**singcoach の summary.pitch/expression/rhythm とほぼ同じ3軸**
- 限界: 参照（基準歌唱）依存、伴奏分離や表現の意図は扱わない
- singcoach 接点: FR-AN-05/06・評価JSON の設計の直接の先行研究。**ベースライン第一候補**

### A-2. An automatic singing skill evaluation method for unknown melodies using pitch interval accuracy and vibrato features (Nakano, Goto, Hiraga, 2006)
- リンク: https://doi.org/10.21437/interspeech.2006-474 ｜ INTERSPEECH ｜ 確認段階: 抄録
- 対象: 原曲基準なしでの歌唱スキル評価（「上手さ」の推定）
- 録音条件: アカペラ歌唱（未確認）
- 正解ラベル: 人手の上手い/下手ラベル
- 評価指標: 2クラス判別精度
- 主な結果: **音程区間の正確さ＋ビブラート**だけで高精度に判別。基準なしでも評価可能
- 限界: melody 基準なしのため絶対音程ずれは測れない
- singcoach 接点: **基準なし評価（FR-AN-05）とビブラート指標（features.metrics）の裏付け**。「測れるもので十分な識別力が出る」仮説の支持

---

## B. 歌唱 F0・ピッチ推定

### B-1. pYIN: A fundamental frequency estimator using probabilistic threshold distributions (Mauch & Dixon, 2014)
- リンク: https://doi.org/10.1109/ICASSP.2014.6853678 ｜ ICASSP ｜ 確認段階: 抄録
- 対象: 単旋律の F0 推定（YIN の確率化＋HMM 平滑化）
- 録音条件: モノフォニック（独唱・単楽器）
- 正解ラベル: アノテーション済み F0（RWC 等）
- 評価指標: RPA（Raw Pitch Accuracy）等
- 主な結果: YIN より堅牢な有声/F0 推定。librosa 実装が広く普及
- 限界: **伴奏混じり（polyphonic）に弱い**／無声の補間で短い途切れを埋める（singcoach の既知の落とし穴と一致）
- singcoach 接点: **features.pitch が実際に使う手法**。途切れ検出を RMS で別途行う設計の根拠

### B-2. CREPE: A Convolutional Representation for Pitch Estimation (Kim et al., 2018)
- リンク: https://doi.org/10.1109/icassp.2018.8461329 ｜ ICASSP ｜ 確認段階: 抄録
- 対象: データ駆動の単音 F0 推定（CNN、生波形入力）
- 録音条件: モノフォニック
- 正解ラベル: 合成・アノテーション F0
- 評価指標: RPA / RCA
- 主な結果: pYIN を上回る精度。torchcrepe として実装
- 限界: 伴奏下の頑健性は限定、GPU 前提で重い
- singcoach 接点: **フェーズ2以降の torchcrepe 切替候補**（設計 §4 技術スタック）

### B-3. RMVPE: A Robust Model for Vocal Pitch Estimation in Polyphonic Music (Wei et al., 2023)
- リンク: https://doi.org/10.21437/interspeech.2023-528 ｜ INTERSPEECH ｜ 確認段階: 抄録
- 対象: **伴奏混じり**のボーカル F0 推定
- 録音条件: ポリフォニック（伴奏あり）音源
- 正解ラベル: アノテーション付きボーカル F0
- 評価指標: RPA / VR / VFA
- 主な結果: 分離なしでも伴奏下で高精度。歌声向けに特化
- 限界: 学習データ分布への依存、モデルが重い
- singcoach 接点: **「分離＋pyin」の代替になりうる最有力候補**。ADR 0001 の「分離品質がピッチ精度を律速」仮説と直接関係

### B-4. Melody Extraction from Polyphonic Music Using Pitch Contour Characteristics (Salamon & Gómez, 2012)
- リンク: https://doi.org/10.1109/tasl.2012.2188515 ｜ TASLP ｜ 確認段階: 抄録
- 対象: ポリフォニックからの主旋律 F0 抽出（MELODIA）
- 録音条件: 伴奏あり
- 正解ラベル: MIREX melody データセット
- 評価指標: Overall Accuracy / Pitch / Voicing
- 主な結果: 輪郭の特徴で主旋律を追跡。古典的ベースライン
- 限界: 深層学習手法に精度で劣る
- singcoach 接点: 分離なしで主旋律を取る代替路の検討材料（OPEN-P3-01 の比較軸）

---

## C. 歌声分離

### C-1. Hybrid Transformers for Music Source Separation / htdemucs (Rouard, Massa, Défossez, 2023)
- リンク: https://doi.org/10.1109/icassp49357.2023.10096956 ｜ ICASSP ｜ 確認段階: 抄録
- 対象: 音楽音源分離（vocals/drums/bass/other）
- 録音条件: スタジオ混合音源
- 正解ラベル: MUSDB18-HQ のステム
- 評価指標: SDR（museval）
- 主な結果: Transformer ハイブリッドで SOTA 級
- 限界: SDR は「ピッチ推定に耐える明瞭さ」と必ずしも一致しない
- singcoach 接点: **ADR 0001 で採用した分離モデルそのもの**。評価指標を SDR でなくピッチ精度にした判断の対比

### C-2. Hybrid Spectrogram and Waveform Source Separation / Demucs v3 (Défossez, 2021)
- リンク: https://doi.org/10.48550/arxiv.2111.03600 ｜ arXiv/MDX ｜ 確認段階: 抄録
- 対象: 音源分離（時間領域＋周波数領域の融合）
- 録音条件: MUSDB18
- 正解ラベル: ステム
- 評価指標: SDR
- 主な結果: スペクトル＋波形の併用で改善。htdemucs の前身
- 限界: 同上（SDR 偏重）
- singcoach 接点: Demucs 系譜の理解、決定性（PyTorch 縮約順序）課題の背景

### C-3. Improving Singing Voice Separation using Deep U-Net and Wave-U-Net (2019)
- リンク: https://doi.org/10.23919/eusipco.2019.8902810 ｜ EUSIPCO ｜ 確認段階: 抄録
- 対象: 歌声分離に特化した U-Net/Wave-U-Net
- 録音条件: 伴奏あり
- 正解ラベル: ステム
- 評価指標: SDR/SIR/SAR
- 主な結果: 歌声特化の学習で分離改善
- 限界: 汎用性・最新手法比で劣る
- singcoach 接点: 第二候補（audio-separator 系）比較の文脈

---

## D. 歌唱と原曲のアラインメント

### D-1. Identifying 'Cover Songs' with Chroma Features and Dynamic Programming Beat Tracking (Ellis & Poliner, 2007)
- リンク: https://doi.org/10.1109/icassp.2007.367348 ｜ ICASSP ｜ 確認段階: 抄録
- 対象: カバー曲同定（クロマ＋動的計画法）
- 録音条件: 市販音源（別アレンジ・テンポ差あり）
- 正解ラベル: カバー対応の有無
- 評価指標: 同定精度（MIREX cover song）
- 主な結果: **クロマ＋DP で別アレンジ・テンポ差を吸収**
- 限界: 構成が大きく違うと誤対応
- singcoach 接点: **preprocess.align（chroma_cqt＋DTW）の直接の理論的根拠**。OPEN-P3-02（整合失敗検知）の課題そのもの

### D-2. Chroma Binary Similarity and Local Alignment Applied to Cover Song Identification (Serrà et al., 2008)
- リンク: https://doi.org/10.1109/tasl.2008.924595 ｜ TASLP ｜ 確認段階: 抄録
- 対象: カバー曲同定（局所アラインメント）
- 録音条件: 市販音源
- 正解ラベル: カバー対応
- 評価指標: 同定精度
- 主な結果: 局所アラインメントが大域 DTW より構成差に頑健
- 限界: 計算量
- singcoach 接点: **subseq/局所整合（AlignConfig.subseq）やフォールバック（synctoolbox）検討の根拠**

### D-3. End-to-end Lyrics Alignment for Polyphonic Music Using an Audio-to-character Model (Stoller et al., 2019)
- リンク: https://doi.org/10.1109/icassp.2019.8683470 ｜ ICASSP ｜ 確認段階: 抄録
- 対象: 伴奏込み音源への歌詞（文字）アラインメント
- 録音条件: ポリフォニック
- 正解ラベル: 単語/文字タイムスタンプ
- 評価指標: 平均絶対誤差（秒）
- 主な結果: 分離なしで歌詞時刻を直接推定
- 限界: 学習データ依存、言語依存
- singcoach 接点: **フェーズ4の LRC 行対応（FR-IN-06）**の設計材料。ms 精度（OPEN-P3-03）の比較

### D-4. shapeDTW: Shape Dynamic Time Warping (2017)
- リンク: https://doi.org/10.1016/j.patcog.2017.09.020 ｜ Pattern Recognition ｜ 確認段階: 抄録
- 対象: 形状記述子を使う DTW の改良
- 録音条件: 一般時系列
- 正解ラベル: 分類タスクのラベル
- 評価指標: 分類精度
- 主な結果: 局所形状を見て誤対応を減らす
- 限界: 音楽特化ではない
- singcoach 接点: align の誤対応（平坦区間）対策のアイデア。OPEN-P3-02

---

## E. 音符・発音（オンセット）検出 / データセット・評価法

### E-1. Evaluation Framework for Automatic Singing Transcription (Molina et al., 2014)
- リンク: https://doi.org/10.5281/zenodo.1417728 ｜ ISMIR ｜ 確認段階: 抄録
- 対象: 歌唱採譜（note 列化）の評価枠組み
- 録音条件: 独唱
- 正解ラベル: 人手の note（onset/offset/pitch）
- 評価指標: COnPOff/COnP/COn（音符の onset-offset-pitch 一致率）
- 主な結果: **歌唱の音符化を公平に測る指標を定義**
- 限界: 連続的な歌唱表現（しゃくり等）を離散音符に押し込む限界
- singcoach 接点: **reference.notes_from_pitch と onset_dev_ms の評価指標（COn 系）を採用できる**。docs/04 層C の外部妥当性

### E-2. On the Preparation and Validation of a Large-Scale Dataset of Singing (2021)
- リンク: https://doi.org/10.1109/icassp39728.2021.9414601 ｜ ICASSP ｜ 確認段階: 抄録（詳細未確認）
- 対象: 大規模歌唱データセットの構築・検証
- 録音条件: 未確認
- 正解ラベル: アノテーション（F0/note 等、未確認）
- 評価指標: 未確認
- 主な結果: 評価用の大規模歌唱コーパス
- 限界: ライセンス・入手性は要確認
- singcoach 接点: **実声較正（OPEN-04/P3-*）に使える公開データの候補**

### E-3. MUSDB18 lyrics extension (2021)
- リンク: https://doi.org/10.5281/zenodo.3989266 ｜ Zenodo ｜ 確認段階: 抄録
- 対象: MUSDB18 への歌詞アノテーション拡張
- 録音条件: スタジオ（分離評価標準）
- 正解ラベル: 歌詞タイムスタンプ＋ステム
- 評価指標: 分離 SDR／歌詞アラインメント
- 主な結果: 分離とアラインメントを同一素材で評価可能
- 限界: 楽曲数が限られる
- singcoach 接点: **分離＋アラインメントを一体で検証できる公開データ**（IT-RB の実素材版）

---

## F. 換声・声質

### F-1. The Interplay between Glottis and Vocal Tract during the Male Passaggio (2005)
- リンク: https://doi.org/10.1159/000087084 ｜ Folia Phoniatrica et Logopaedica ｜ 確認段階: 抄録
- 対象: 男声の換声点（passaggio）の生理
- 録音条件: 実験室（内視鏡・音響同時）
- 正解ラベル: 生理計測（声門・声道）
- 評価指標: 音響・生理パラメータ
- 主な結果: 換声点で声門と声道の相互作用が変化
- 限界: 少数被験者・臨床的
- singcoach 接点: **diagnose.break（換声点検出）と HNR 変化**の生理的裏付け。octave_error_suspected の解釈

---

## 比較から見える空白（singcoach の立ち位置）

- A 群（カラオケ採点）は **参照歌唱 or 原曲基準＋人手評点との相関**で妥当性を示すが、**伴奏・残響による計測誤差の定量**や**別アレンジ誤対応の明示的扱い**、**「意図した表現」を誤指摘しない仕組み**はほとんど扱われていない。
- B/C 群は手法の精度（RPA/SDR）に閉じており、**「分離品質→ピッチ精度→評価の妥当性」まで通した評価**は少ない（ADR 0001 の問いが未解決の空白）。
- D 群は同定精度が主で、**ms 精度のタイミング評価**（歌唱のリズム練習に使える粒度）は薄い。
- E-1 の COnPOff 系指標は singcoach がそのまま採用でき、**合成音だけに頼らない外部妥当性**を与えられる。
