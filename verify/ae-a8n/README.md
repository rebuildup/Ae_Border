# verify/ae-a8n — 実AE検証手順（Border 固有条件）

[ae-a8n](https://github.com/ido-bata/ae-a8n)（隔離された実 After Effects を自動駆動する
検証基盤）で、候補ビルドを実AEに読み込み、**旧版で作成したプロジェクトのコピー**を
開いて値の読戻し・変更・描画・固有条件を確認する手順。利用者の既存プロジェクトは
変更しない。

## 現在の状態: NOT_RUN（成功扱いにしない）

- 本環境に AE ホスト・macOS/Windows 機なし（ADR-0003）。ae-a8n 実行不可。
- 候補 `.aex` / `.plugin` のビルドには AE SDK が必要（token 失効中）。

## 事前条件

1. 候補バイナリ（本ブランチのビルド成果物）と旧版バイナリ（baseline
   `bc13272c7bc5f01901e21f70a5b6621cb35cfbaa` 相当）。
2. ae-a8n が駆動する隔離 AE（AE 2020+。8/16/32bpc 切替可能なこと）。
3. 旧版で作成したテストプロジェクト `Border_legacy.aep`（各パラメータに keyframe なしの
   固定値を保存済み。AEP互換確認用）。

## 手順（スクリプト: run.sh）

1. 候補バイナリを隔離 AE の Plug-ins ディレクトリに配置（旧版と同一パス）。
2. `Border_legacy.aep` の**コピー**を開く（オリジナルは変更しない）。
3. 値の読戻し（保存値互換）: パラメータ値が旧版保存値と一致することを確認:
   - Stroke Width（disk ID 1）: 保存値がそのまま読み戻される
   - Color（disk ID 2）: 赤 (255,0,0) 既定のまま保存・読戻し
   - Threshold（disk ID 3）: 0（auto）と 1〜255 の保存・読戻し
   - Direction（disk ID 4）: Both / Inside / Outside
   - Show Line Only（disk ID 5）: ON/OFF
4. 描画比較（候補 vs 旧版）: 同一入力・同一設定でフレームを出力し
   8/16bpc は完全一致を、32bpc は旧版挙動（deep-as-u16 解釈）と一致することを確認。
5. 固有条件確認（Issue #4 固有仕様）:

| 条件 | 期待結果 |
|---|---|
| 空（全面透過）入力 | 何も描画されない（拡張バッファ含め全面透明） |
| 全面不透過 | 全面に縁が描画される（SDF=0 → 全域 stroke） |
| 1px 線 | 線の両側に AA 付きの縁。太さ0では入力コピーのみ |
| 穴（矩形抜き） | 外周と内周の両方に縁。Inside/Outside で内側/外側のみ |
| 半透明斜線 | 閾値(=128 auto)前後で縁位置が変化。AA・サブピクセル輪郭が段差化しない |
| 閾値前後（thr=1 vs 2） | alpha==1 の画素の扱いが反転する（`alpha > threshold` 厳密比較） |
| 縮小（downsample 1/2） | 縁の太さがバッファpxで2倍になる（resolution factor） |
| 8bpc ディザ | AA ランプに軽いディザが乗る（16bpc には乗らない） |
| Show line only | 背景が消え、縁のみ描画 |
| 拡張範囲 | Outside/Both で出力が入力より大きく確保される（FRAME_SETUP 拡張） |

## 失敗分類

- `param_readback_mismatch` — 保存値の読戻し不一致（disk ID/順序/型の破壊）
- `render_mismatch` — 描画差分（深度・条件を添えて記録）
- `crash` / `hang` — AE 落ち・無応答（パニック境界・FFI 起因を疑う）
- `env_mismatch` — 検証環境要件不足（実行不能。成功扱いにしない）

## 記録

実行時は結果（成功・失敗分類・差分条件・AE バージョン・OS・バイナリ SHA）を
本ディレクトリの `results-<date>.md` に保存し、Issue #4 に紐付ける。
