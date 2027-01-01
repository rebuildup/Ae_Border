# verify/ — 検証入口（雛形）

本ディレクトリは Issue #1 基盤PRの入口雛形。中身は後続 Issue #4/#6 の実装PRで入る。
検証の3層（局所試験 / aexlo / ae-a8n）、失敗分類、NOT_RUN 基準は
[`docs/adr/0003-verification-plan.md`](../docs/adr/0003-verification-plan.md) を正本とする。

## ディレクトリ

| path | 役割 | 実装Issue | 現状 |
|---|---|---|---|
| `golden/` | ref harness（旧 C++ 描画関数の参照実装）が生成する固定入力と期待値（raw dump + `manifest.json`）。整数経路は完全一致、浮動小数は事前定義の許容差で最大誤差・差分画素数・非有限値を報告 | #4/#6 | 空雛形 |
| `aexlo/` | 旧版/候補版の .aex/.plugin を aexlo で別プロセスロードし同一入力描画・差分比較するドライバと失敗分類（未実装 suite / stub / timeout の区別）。実行は CI（win x64 / mac arm64）の workflow_dispatch のみ | #4/#6 | 空雛形（SDK token 更新まで NOT_RUN） |
| `ae-a8n/` | 実 AE 検証の手順スクリプト（旧版プロジェクトコピーを開き、値読戻し・変更・描画・固有条件確認）。ホスト要件・実行コマンド・期待結果を docs 化する | #4/#6 | 空雛形（本環境に AE ホストなし = NOT_RUN） |
| `bench/` | criterion による kernel 性能測定結果（`results-<date>.json` + 実行環境・コマンド）。旧実装（FFI 経由, -O2相当）と Rust core を同一入力 1080p/4K・軽/高負荷で比較し中央値/p95 を保存 | #4/#6 | 空雛形 |

## 境界（繰り返し）

- 実 AE 検証は ae-a8n 経由のみ認定。未認定経路・fallback による「実機確認」を主張しない。
- NOT_RUN は成功扱いにしない。各検査の実行/未実施と理由は PR 本文と Issue コメントに証跡として残す。
- SDK 本体・資格情報は commit しない。
