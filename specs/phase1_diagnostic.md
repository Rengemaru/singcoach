# Spec: フェーズ1 — 診断モジュール

- ステータス: Ready
- 対応要件: FR-IN-01, FR-IN-02, FR-AN-01, FR-DG-01〜04, FR-FB-04, NFR-02, NFR-04
- 参照: [詳細設計書 §1〜3](../docs/03_detailed_design.md) / [テスト仕様書 §2〜3](../docs/04_test_spec.md) / `prototype/diagnose.py`

---

## 目的

利用者の自己分析（「換声がスムーズでない」）と、汎用 AI の評価（「換声が自然」）の食い違いを、計測データで判定できるようにする。あわせて、汎用 AI の推定ではない実測の音域を得る。

## 前提

- `prototype/diagnose.py` は合成音で動作確認済みの試作である。アルゴリズムはこれを正とし、構造を `src/singcoach/` のパッケージ構成に移す
- 試作で判明した注意点:
  - pyin は短い無音を前後の音で補間するため、途切れは音量（短窓 RMS）で検出する
  - RMS の窓が途切れより長いと落ち込みがならされる。窓は 512 サンプル（約 23ms）にする

## 成果物

1. `pyproject.toml`（uv 管理、Python 3.12、エントリポイント `singcoach`）
2. `config/default.toml` と設定読み込み（ユーザー設定の上書き対応）
3. `src/singcoach/` 配下: `types.py`, `config.py`, `io/`, `features/pitch.py`, `features/voice.py`, `diagnose/range.py`, `diagnose/breaks.py`, `report/plot.py`, `cli.py`
4. `schemas/diagnose_range.schema.json`, `schemas/diagnose_break.schema.json`
5. `tests/fixtures/synth.py` と、テスト仕様書 §3 のテスト
6. `README.md`（セットアップ、録り方、コマンド例）

## 実装手順

各ステップの完了時にテストを実行し、通ることを確認してから次へ進む。

1. **プロジェクトの雛形:** `pyproject.toml`、ディレクトリ構成、ruff・mypy・pytest の設定
2. **設定:** `default.toml` と `config.py`（UT-CF-01）
3. **合成音フィクスチャ:** `tests/fixtures/synth.py`（フェーズ1で使う関数のみ）
4. **io:** `load` と `record`（UT-IO-01〜03）
5. **ピッチ抽出:** `PitchExtractor` プロトコルと pyin 実装（UT-PT-01, 02）
6. **音域テスト:** `diagnose/range.py`（UT-RG-01〜03）
7. **換声点テスト:** `diagnose/breaks.py` と `features/voice.py`（UT-BR-01〜10）
8. **グラフ:** `report/plot.py`
9. **CLI と出力:** `singcoach diagnose range|break --file|--record`、`meta.json` の出力、JSON スキーマ検証（IT-01〜05）
10. **README**

## CLI 仕様

```
singcoach diagnose range (--file PATH | --record SEC) [--out DIR] [--config PATH]
singcoach diagnose break (--file PATH | --record SEC) [--out DIR] [--config PATH]
```

コンソール出力の例（break）:
```
=== 換声点テスト ===
グライドの粗さ: 12.4 セント（小さいほど滑らか）
    2.82s ↑ 跳び: D4(-0c) → E4(+50c) [+250c]  HNR 23.6 → 22.6 dB
    3.24s ↑ 途切れ(58ms): G4(-20c) → G#4(-30c) [+90c]  HNR 23.7 → 23.0 dB
⚠ 7.10s のイベントは 1 オクターブ前後の跳びです。ピッチ推定の誤りの可能性があるので、録音で確認してください。

結果: sessions/20261026_201500_break/
```

## 受け入れ条件

- [ ] テスト仕様書 §3 の UT・IT がすべて通る（PT-01 は手元の M5 で手動確認）
- [ ] `ruff check` と `mypy --strict src/` がエラーなし
- [ ] しきい値がコードに直書きされていない（`config/default.toml` のみ）
- [ ] 同じ入力で 2 回実行し、JSON の計測値が完全一致する
- [ ] iPhone のボイスメモ（m4a）を `--file` で解析できる
- [ ] README の手順だけで、新しい環境でセットアップから解析まで実行できる

## 対象外

- 伴奏入り録音の分離、基準との比較、LLM 呼び出し、履歴 DB（フェーズ2以降）
- pyin 以外のピッチ推定（プロトコルだけ用意し、実装はフェーズ2）

## 完了後に行うこと

- 利用者が車で実声を録り、テスト仕様書の CAL-01〜03、CAL-05 を実施
- 結果を `docs/calibration_log.md` に記録し、必要ならしきい値を調整
- 詳細設計書のフェーズ2部分を見直し、`specs/phase2_evaluation.md` を作成
