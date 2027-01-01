# ADR-0003: 検証計画（局所試験 / aexlo / ae-a8n と NOT_RUN 基準）

- ステータス: accepted
- 日付: 2027-01-01
- 対象PR: #2（branch `1`）／Issue: #1（Issue #4 で中身を実装）

## 検証の 3 層と入口

| 層 | 対象 | 入口 | 実行環境 |
|---|---|---|---|
| 局所試験（SDK 不要） | Rust 描画コア（`core/` workspace）の fmt/clippy/test、golden 等価・契約・並行・失敗注入 | `mise run test:core`、`.github/workflows/core.yml`、`verify/golden/` | 任意（ubuntu-latest CI 常時） |
| aexlo（ホスト外） | 旧版/候補版の .aex/.plugin を別プロセスでロードし同一入力描画・差分比較 | `verify/aexlo/`（Rust or TS ドライバ） | CI: windows-latest / macos-26 arm64 のみ（Linux では稼働不可）。実行は workflow_dispatch のみ |
| ae-a8n（実 AE） | 実 AE 上で旧版プロジェクトコピーを開き、値読戻し・変更・描画・固有条件確認 | `verify/ae-a8n/`（手順スクリプト） | AE が入った macOS/Windows ホスト（本環境には存在しない） |

- 重量 bench（criterion）と aexlo 比較は候補凍結後に集約し workflow_dispatch のみ実行する
  （release-driven-solo / ADR-0036 準拠、SUPERVISION §4）。
- 実 AE 検証は ae-a8n 経由のみ認定。未認定経路・fallback を成功扱いにしない。

## 失敗分類

1. **NOT_RUN**: 実行環境・前提が揃わない（下記基準参照）。成功として数えない。
2. **環境入手失敗**: SDK・ツールの取得に失敗（例: token 失効）。コード品質とは無関係。
3. **compile 失敗**: 取得済み SDK・ツールでのビルド失敗。コード側の問題。
4. **検査失敗**: 試験・比較で期待値と不一致、または timeout。
5. **未実装**: 検査対象の suite/stub が未実装。失敗とは区別して記録する。

## NOT_RUN 基準（本 issue の時点での適用）

- 実行環境が Linux x86_64 で AE・macOS・Windows ホストなし（herdr machine list 空、wine 無し）
  → 実 SDK compile、aexlo 実行、ae-a8n 実 AE 検証、実バイナリ全体 bench は **NOT_RUN**。
- 本 issue の C++ 変更（PR #3 折り込み分）は本環境で compile 検証不可のため
  **「レビュー済み・未 compile 検証」**と明示し、Rust コア側検証（core.yml）と証跡を分ける。
  compile 検証は token 更新後の CI で実施する。

## SDK 入入手順と「入手失敗/compile 失敗」の分離

- 許諾済み SDK は `rebuildup/my-ae-sdk-storage` release `sdk`
  （`AfterEffectsSDK_25.6_61_win.zip` / `AfterEffectsSDK_25.6_61_mac.zip`）のみ。
  **SDK 26.5 は入手経路に存在しない。** したがって CI・検証は SDK 25.6 に整合させる。
- CI の SDK 取得は secret `AE_SDK_DOWNLOAD_TOKEN` が無効化されており失敗する。これは
  **「入手失敗」（token 失効が原因）であり「compile 失敗」ではない**。
  横断で分離確認済み（Ae_Stretch run 53090647126: release 自体は存在し、
  download が 401/失効 token で失敗している）。token 更新は user 操作のみ可能。
- **token 更新手順（user 実施）**: `my-ae-sdk-storage` の release `sdk` を読める PAT を作成し
  repo secret `AE_SDK_DOWNLOAD_TOKEN` を差し替える。以後、既存 `build.yml` が
  SDK 25.6 を取得して win/mac のビルドを検証する（`build.yml` は SDK 25.6 整合を維持）。
- SDK 本体・資格情報は commit しない（絶対禁止事項）。

## SDK 25.6 整合（PR #3 との照合結果）

- PR #3 は SDK 26.5 / AE 2026 前提の macOS 強化だった。SDK 26.5 は入手不可のため、
  要求は **SDK 25.6 整合で解消**した。現行HEAD（基準 `0ca9717`）は SDK 25.6 向けの
  修正履歴（AEFX_ChannelDepthTpl include 除去、FPTypes.h 不可、origin_h/origin_v 等）が
  済んでおり、CI 設定は 25.6 のままでよい。
- PR #3 のうち再現可能な修正（PiPL effect version の算術修正、OpenMP include guard、
  .gitignore 追記）のみを独立コミットとして branch `1` に折り込んだ。
  macOS ビルド基盤（project.yml / scripts/ae-macos.sh / docs/macos-sdk.md）は
  本環境で検証できないため採用を見送り、PR #3 を superseded として残す。

## 各 verify ディレクトリの予定

- `verify/golden/`: ref harness（旧 C++ 描画関数の参照実装）生成の固定入力と期待値
  （raw dump + manifest.json）。Issue #4 で実装。
- `verify/aexlo/`: 旧版/候補版の実バイナリ比較ドライバと失敗分類。SDK token 更新まで NOT_RUN。
- `verify/ae-a8n/`: 実 AE 手順スクリプト・docs。実 AE ホストが本環境にないため NOT_RUN。
- `verify/bench/`: criterion 結果（`results-<date>.json` + 実行環境・コマンド）。Issue #4 で実装。
## runner 移行記録（macos-14 → macos-26）

- GitHub Actions の `macos-14` runner label は **2026-11-02 に retire 済み**。
  `build.yml` は `macos-26`（arm64）+ Xcode **26.6** pin に移行済み
  （移行commit: `c0a87b371530650ca24d880c4a6ec2f24c088c6c`）。
- 情報源（2027-01-01 確認）:
  - https://github.com/actions/runner-images/issues/13518
  - https://github.com/actions/runner-images/issues/15456
- 本ADR・AGENTS.md・verify/README.md の runner 表記も `macos-26` に統一した。
