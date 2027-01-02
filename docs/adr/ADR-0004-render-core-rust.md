# ADR-0004: 描画コアの Rust 移行と技術選定

- Status: Accepted（Issue #4 実装PR）
- Date: 2027-01-01
- 決定者: Issue #4 作業サブエージェント（監督承認は land 判定で行う）

## 背景

Issue #4 は `Border.cpp` の描画カーネル（EDT 系 SDF と合成）を AE ホスト外で試験可能な
ライブラリへ移すことを要求する。移行先の選定条件は Issue 本文より:

1. SDK 呼び出しとリソース寿命は薄いホスト層が所有し、描画主要処理を AE なしで試験できること。
2. フレーム単位の C ABI。バッファ長・stride・原点・整列・別名・数値オーバーフローを検査。
3. 借用の逸脱、例外や panic の境界越え、フレーム間の可変状態共有を防ぐ。
4. unsafe の前提を局所化し、失敗・並行実行も試験。

## 決定

**Rust（`crates/render-core` + `crates/render-ffi`）を採用する。**

### 根拠

| 条件 | Rust案 | 備考 |
|---|---|---|
| C ABI と所有権保証 | `#[repr(C)]` + `catch_unwind` 境界 + メタデータ検査→借用構築の順序で、借用逸脱を型システムが検査 | C++ では所有権は規約のみになる |
| panic 境界越えの防止 | `catch_unwind` で捕捉し `AcStatus::Panic`。FFI 境界を unwinding させない | C++ 例外は `noexcept` なしの ABI で処理系依存 |
| フレーム間状態共有の禁止 | カーネルは純粋関数（スレッド数は引数）。グローバル可変状態なし | 旧実装の `BORDER_THREADS` 静的キャッシュはホスト側に移設 |
| unsafe の局所化 | カーネル本体は `unsafe` なし（行グループ分割は safe な `&mut` 分割）。FFI 境界のみ unsafe + SAFETY comment | |
| 並行実行 | `std::thread::scope` + 行単位分割。結果のスレッド数非依存を golden で検証 | |
| 再現ビルド・配布 | cargo + staticlib。Win vcxproj / Mac pbxproj に cargo ビルドフェーズを統合（§5.6） | 実SDK compile は token 更新後の CI で検証 |
| 出力互換 | 数値式を旧カーネルから演算順序ごと転写し、整数深度は golden byte 完全一致を要求 | 受入1 |

### Blood（Rustグラフィックスライブラリ）不採用の記録

Issue 本文は「Blood への置換は、同じカーネルで所有権と解放後アクセス防止の保証、FFI、
対象OSでの再現ビルド・配布、出力と性能をRust案と比較し、保証を弱めず採用理由をADRで
示せる場合に限る。未確認ならRustで進める」とする。Blood は**本環境で実装・ドキュメント・
保守状況を一切確認できていない**ため、比較の前提（同一カーネルでの所有権保証・FFI・
対象OSでの再現ビルド・出力・性能）を検証できない。よって不採用とし、本ADRどおり
素の Rust + `std` で実装する。保証を弱めない要素（所有権・panic 境界・並行安全性）は
Rust案で満たしている。

## 代替案と見送り理由

- **C++ のまま試験 harness を整備する**: AE SDK 型依存のままでは AE なしの等価試験が
  stub 依存になり、所有権・panic 境界・並行安全性を型で保証できない。Issue の要求
  （バッファ検査・失敗注入・並行実行試験）を継続的に維持するコストが高い。
- **GPU/Rust コンピュートライブラリ**: 本効果は小バッファ・低レイテンシのホスト側
  描画であり、GPU パスは旧実装の出力互換（同一の浮動小数演算順序）を保証しない。
  旧実装は CPU のみであり、互換優先の本Issueでは対象外。

## 結果

- 8/16bpp の golden 全ケース byte 完全一致（`crates/render-core/tests/golden.rs`）。
- 契約・property・失敗注入・並行試験を CI（core.yml, SDK不要）で常時実行。
- ホスト層は SDK 呼出のみに縮小。旧カーネルは `ref/Border_legacy.cpp` に verbatim 保存。
