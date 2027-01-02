# verify/aexlo — 旧版/候補版のホスト外描画比較ドライバ

[aexlo](https://github.com/potistudio/aexlo)（After Effects プラグインランタイムの
独立実装。win x64 / mac arm64 専用）で、旧 SHA 版と候補版の `.aex` / `.plugin` を
**別プロセス**でロードし、同一入力を描画して差分比較する。

## 現在の状態: NOT_RUN（成功扱いにしない）

- **aexlo は "=0.4.0"（git tag v0.4.0 = d2cb2cf）にpin、Cargo.lock をcommit**
  （7製品横断裁定）。aexlo 0.4.0 は Linux でも `cargo check` が通るため、
  core.yml の `aexlo-check` ジョブが `cargo check --locked` を push/PR 毎に
  実行して **compile検証は実施済み**（実行は win x64 / mac arm64 のみ）。
- 本環境は Linux x86_64。aexlo の実行は win x64 / mac arm64 専用のため
  本ドライバの**描画実行は未実行**（compile は green）。
- 比較対象の実バイナリ（旧 SHA 版・候補版の .aex/.plugin）のビルドには AE SDK が
  必要で、CI の SDK 取得は `AE_SDK_DOWNLOAD_TOKEN` 失効中のため失敗する
  （ADR-0003。token 更新は user 操作のみ）。
- 実行入口は `.github/workflows/verify.yml`（workflow_dispatch, win + mac matrix）。
  token 更新後に手動実行する。

## 使い方（token 更新後）

```bash
# 1) 旧版バイナリ: baseline SHA (bc13272...) を checkout してビルド → old.aex
# 2) 候補バイナリ: 本ブランチをビルド → new.aex
# 3) ドライバ実行（aexlo 経由。Rust 1.99+）
cargo run --manifest-path verify/aexlo/Cargo.toml -- \
  --old /path/to/old.aex --new /path/to/new.aex \
  --cases verify/aexlo/cases.json --report verify/aexlo/report.json
```

`cases.json` は golden manifest と同じ条件族（空・全面・1px線・穴・半透明斜線・
閾値前後・縮小・ディザ・Show line only・深度8/16/32）から選ぶ。

## 失敗分類（report.json の `classification`）

| 値 | 意味 |
|---|---|
| `ok_exact` | 完全一致 |
| `ok_within_tolerance` | 許容差内（32bpp 浮動小数のみ。許容差は事前定義値） |
| `mismatch` | 差分が許容差を超えた |
| `unsupported_suite` | プラグインが要求した suite を aexlo が未実装（旧版で通ったのに候補で失敗した場合を含む） |
| `stubbed_suite` | suite が stub 応答で代替された（aexlo の観察 API から判定） |
| `timeout` | 描画が時間切れ |
| `load_error` | プラグインのロード自体に失敗 |
| `host_error` | 旧/候補いずれかがエラーステータスを返した |

## 前提と制限

- aexlo 自体が「描画できても AE と同一画素である保証はない」（README の警告）。
  そのため本ドライバの結論は **旧バイナリ vs 候補バイナリの相対比較** に限定され、
  実AE挙動との一致は ae-a8n（実AE検証）で別途認定する。
- ドライバは aexlo の公開 API（`Host::get().load()` / `set_input_layer` /
  `set_param` / `render_frame` / `read_output` / suite 観察）に対して書かれている。
  横断裁定により aexlo "=0.4.0" にpinしたため API 差分の心配は現状ない。pinを
  動かす場合は本ディレクトリのドライバを新版 API に合わせて更新する
  （その際 golden 側は変更しない）。旧SHA版と候補版は同一 aexlo 版で比較するため
  host差は比較に混入しない。
