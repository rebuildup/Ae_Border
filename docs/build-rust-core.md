# Rust描画コアのビルドとリンク手順（Win / Mac）

- Status: Accepted（Issue #4・監督裁定 M-1）
- 重要: 本環境（Linux x86_64・AE SDK無し）では **実SDKでのC++ compile検証は実施
  できない**。この文書の Win/Mac 定義変更は **「レビュー済み・未compile検証」** と
  する（ADR-0003 の NOT_RUN 記録参照）。token更新後の build.yml CI compile検証で
  確定させる。
- Rust側（`crates/` workspace）は SDK 不要で `cargo fmt/clippy/test` 全greenを
  本ブランチで実施済み（PR本文の証跡参照）。

## 構成

| 層 | 場所 | 内容 |
|---|---|---|
| 純粋コア | `crates/render-core` | SDF（EdgeEDT系）と合成。AE型に非依存 |
| C ABI | `crates/render-ffi` | `border_render_frame`。staticlib `render_ffi`。バッファ検査・catch_unwind・AcStatus |
| ホスト層 | `Border.cpp` + `RenderFFI.h` | SDK呼出・PF_CHECKOUT寿命・FrameSetup拡張計算・`BORDER_THREADS` 解釈を残し、描画をFFIへ委譲 |

## Windows（`Win/Border.vcxproj`）

1. **PreBuildEvent**（Debug|x64 / Release|x64 の両構成に追加済み）:
   ```
   cargo build --release --manifest-path ..\core\Cargo.toml -p render-ffi
   ```
   → `core\target\release\render_ffi.lib` を生成。
2. **Link**（同構成）: `AdditionalLibraryDirectories` が
   `core\target\release` を指し、`AdditionalDependencies` に `render_ffi.lib`
   を追加済み。
3. **x64 の要件**: `x64-pc-windows-msvc` の rustup toolchain（stable）。
   Rust 1.x の MSVC staticlib は `/MT` リンクと両立する（本プロジェクトの
   `RuntimeLibrary=MultiThreaded` 準拠）。
4. **Win32 構成は変更していない**: 現行 PiPL（`CodeWin64X86`）が 64bit 専用
   のため対象外。
5. **Windows ARM64（手順のみ記録・未設定）**: AE on Windows ARM は現状 x64
   エミュレーションで動作し、本プラグインの PiPL も x64 専用のため、
   vcxproj に ARM64 構成は追加していない。将来ネイティブ ARM64 版が必要に
   なった場合の手順:
   1. `rustup target add aarch64-pc-windows-msvc`
   2. vcxproj に `ARM64` プラットフォーム構成を追加（Win32 を複製し
      `PlatformToolset=v143` のまま）
   3. PreBuildEvent に
      `cargo build --release --manifest-path ..\core\Cargo.toml -p render-ffi --target aarch64-pc-windows-msvc`
      を設定
   4. `AdditionalLibraryDirectories` を
      `core\target\aarch64-pc-windows-msvc\release` に変更
   5. PiPL に ARM64 用 code（`CodeARM64X64` 相当）を追加できるかは実SDKの
      PiPL 仕様確認後に確定させる（要確認事項）
6. もしリンク時に未解決シンボル（`__std_*` 等の CRT 関数）が出た場合は
   `cargo build --release -p render-ffi -- --print native-static-libs` の出力に
   従って追加のシステムlibを `AdditionalDependencies` に足すこと
   （実compile検証時に確定させる項目として記録）。

## macOS（`.config/project.yml` / XcodeGen + `Mac/Border.xcodeproj`）

1. **preBuildScripts**（`Border` target に追加済み・横断裁定 M-1）: arm64 と
   x86_64 の両 target を `cargo build --release` し、`lipo` で
   `crates/build/core/librender_ffi.a`（universal）を生成:
   ```sh
   cd "$SRCROOT/crates"
   cargo build --release -p render-ffi --target aarch64-apple-darwin
   cargo build --release -p render-ffi --target x86_64-apple-darwin
   mkdir -p build/core
   lipo -create \
     target/aarch64-apple-darwin/release/librender_ffi.a \
     target/x86_64-apple-darwin/release/librender_ffi.a \
     -output build/core/librender_ffi.a
   ```
2. **リンク**: `LIBRARY_SEARCH_PATHS` が `$(SRCROOT)/crates/build/core` を指し、
   `OTHER_LDFLAGS` の `-lrender_ffi` で universal archive をリンク
   （依存オブジェクトより後でリンクされる）。
3. **要件**: `rustup target add aarch64-apple-darwin x86_64-apple-darwin`。
   プロジェクトの `ARCHS: "arm64 x86_64"` に合わせ universal 化している。
4. **tracked な `Mac/Border.xcodeproj/project.pbxproj` 側も同様に更新済み**
   （shell script build phase を同一の双arch+lipo スクリプトに、
   `librender_ffi.a` の file reference を `crates/build/core/` へ）。
   XcodeGen は `mise run generate` で `.xcodeproj` を再生成すること
   （XcodeGen出力は source of truth ではない — .config/project.yml 参照コメント）。
   再生成した場合は pbxproj の差分を確認すること。
5. 生成物 `crates/build/` と `crates/target/` は `.gitignore` 済み。

## FFI 契約（変更時は両側を同期）

- 構造体 `AcGeometry` / `AcBuffer` / `AcBorderParams` / `AcStatus` のレイアウトは
  `RenderFFI.h`（C++側）と `crates/render-ffi/src/lib.rs`（Rust側）で
  **同一でなければならない**（`static_assert` と Rust側 layout テストで固定）。
- depth は 8/16/32（32 は旧実装に経路がないため NOT_COMPARABLE・別Issue）。
- 入力と出力の別名は拒否（aliasing検査）。panic は境界を越えない
  （catch_unwind → `AcStatus::Panic`）。abortしない。

## トラブルシュート

- `lipo` エラー（片方の target が無い）: `rustup target list --installed` で
  両 target を確認。
- XcodeGen 再生成後にリンク先が見つからない: preBuildScripts の
  `outputFiles` と `LIBRARY_SEARCH_PATHS` が `crates/build/core` を指しているか
  確認（旧パス `crates/target/release` は廃止）。
