# Border 描画コア契約（render-core contract）

Issue #4（描画コア刷新）における、変更前の契約の固定記録。抽出源は baseline
`bc13272c7bc5f01901e21f70a5b6621cb35cfbaa`（branch 1 head `3f25fce` と `Border.cpp`
本文は同一内容）の `Border.cpp` / `Border.h` / `BorderPiPL.r` / `Win/Border.vcxproj` /
`Mac/Border.xcodeproj/project.pbxproj`。

機械可読版は `crates/render-core/tests/fixtures/contract.json`。実行時契約（登録値・
バージョン・フラグ）は ref harness が**旧実装を改変なく compile したもの**から
`make -C ref contract` で生成する `verify/golden/contract-ref.json` と突合され
（`crates/render-core/tests/contract.rs`）、ドリフトを検出する。

## 1. プラグイン登録

| 項目 | 値 | 抽出源 |
|---|---|---|
| 登録名（PiPL Name / PF_REGISTER_EFFECT_EXT2） | `Border` | `BorderPiPL.r`, `PluginDataEntryFunction2` |
| Match name | `361do Border` | 同上 |
| Category | `361do_plugins` | 同上 |
| Entry point | `EffectMain`（CodeWin64X86 / CodeMacIntel64 / CodeMacARM64） | `BorderPiPL.r` |
| AE_Effect_Version | `0x00088001` = `PF_VERSION(1, 1, 0, PF_Stage_DEVELOP, 1)`（1.1.0 release bump。旧値 `0x00080002` = 1.0.0.2） | `BorderPiPL.r`（literal。GlobalSetup `my_version` と一致をテスト固定） |
| Global OutFlags | `0x02000640`（DEEP_COLOR_AWARE \| PIX_INDEPENDENT \| USE_OUTPUT_EXTENT \| I_EXPAND_BUFFER） | `BorderPiPL.r` / `GlobalSetup` |
| Global OutFlags2 | `0x08000080`（SUPPORTS_THREADED_RENDERING \| REVEALS_ZERO_ALPHA） | 同上 |
| Support URL | `https://github.com/rebuildup/Ae_Border` | 同上 |
| 予約情報 | `0`（`AE_RESERVED_INFO`） | 同上 |

## 2. パラメータ（順序・型・disk ID・既定値・範囲）

`ParamsSetup` の登録順。`num_params = 6`（添字0は入力レイヤー）。

| # | UI名 | 型 | disk ID | 範囲/既定値（登録呼出しの引数 positional） |
|---|---|---|---|---|
| 1 | Stroke Width | float slider（`PF_ADD_FLOAT_SLIDERX`） | 1 | args `[0, 2000, 0, 100, 2, 2(PF_Precision_TENTHS), 0, 0, 1]` |
| 2 | Color | color（`PF_ADD_COLOR`） | 2 | 既定 red=255, green=0, blue=0（alpha=255） |
| 3 | Threshold | slider（`PF_ADD_SLIDER`） | 3 | valid 0..255, slider 0..255, **既定 0** |
| 4 | Direction | popup（`PF_ADD_POPUP`） | 4 | 3項目 `Both Directions\|Inside\|Outside`, 既定 1（Both） |
| 5 | Show Line Only | checkbox（`PF_ADD_CHECKBOX`） | 5 | 既定 FALSE, flags 0 |

注意:

- `PF_ADD_FLOAT_SLIDERX` は SDK 25.6 上で10引数で呼ばれている。上記 args は
  **呼出しの位置引数をそのまま記録**したものである。位置 9 = disk ID（確定）。
  位置 5（値 `2`）と位置 7/8（値 `0`）の意味（STEP / 既定値 / FLAGS）は実SDKの
  マクロ定義確認後に確定させる（**要確認事項**、監督への質問を参照。AEP互換には
  disk ID と保存値のみが関与するため、描画互換・保存値互換には影響しない）。
- **監督裁定（2027-01-01）**: 本項目は「実SDK入手時の確認事項」として確定。
  追跡先は **token更新後の build.yml CI compile検証**（SDK マクロ展開を
  preprocess 出力で確認する。`BorderPiPL.r` / `Border.cpp` の変更は不要）。
- `Border.h` の `BORDER_THRESHOLD_DFLT (1)` はマクロ呼出しに**使われていない**。
  登録される既定値は `0`（auto）であり、契約は `0` と固定する。

## 3. 対応深度と描画経路

- **深度**: `PF_OutFlag_DEEP_COLOR_AWARE`。旧カーネルは `PF_WORLD_IS_DEEP` のみで分岐
  するため、8bpp = `PF_Pixel8`（u8x4）、**16bpp・32bpp とも** `PF_Pixel16`
  （u16x4, 0..32768）として解釈する。32bpp 専用経路は旧実装に存在しない
  （既存不具合。§7 を参照）。
- **チャネル順（横断裁定・2027-01-01）**: 深度のチャネル指定は「論理4ch
  premultiplied」であり、物理メモリ順は **AE ネイティブ**（`PF_Pixel` =
  `{alpha, red, green, blue}` = **ARGB順**）をそのまま渡す。swizzle禁止・
  bit互換。ref harness の stub も `PF_Pixel` を ARGB 順で定義し、Rust core も
  alpha を先頭チャネルとして読み書きする（golden は旧実装出力との byte 比較で
  順序の誤りを検出する）。
- **描画経路**: `PF_Cmd_FRAME_SETUP`（出力拡張サイズ計算）→ `PF_Cmd_RENDER`。
  `PF_Cmd_SMART_PRE_RENDER` / `PF_Cmd_SMART_RENDER` は `EffectMain` が
  `PF_Err_UNRECOGNIZED_PARAM_TYPE` で拒否する（SmartFX 非対応。到達不能コード）。
- **拡張（I_EXPAND_BUFFER）**: FRAME_SETUP で
  `expansionPx = ceil((outsideThickness / resolutionFactor) + 1 + 1)`、
  `out = src + 2*expansionPx`、`origin = (expansionPx, expansionPx)`。
  `resolutionFactor = min(downsample_x.den/num, downsample_y.den/num)`。
  direction=Outside は outside=thickness、Both は outside=thickness/2、Inside は拡張なし。
- **太さスケーリング**: `pixelThickness = t (t<=10) / 10 + 40*sqrt((t-10)/90) (t>10)`、
  `thicknessInt = (A_long)(pixelThickness / resolutionFactor + 0.5)`、
  stroke = Both のみ thicknessInt/2。`FRAME_SETUP` は丸め前の pixelThickness を使う
  （ホスト側計算として維持）。
- **origin**: 旧 `Render` は `originX = originY = 0` 固定。拡張時も入力は出力 (0,0) に
  コピーされ、余白は透明のまま（既存仕様として維持）。

## 4. カーネル数値仕様（変更禁止・golden固定）

- しきい値: `alpha > threshold` の**厳密比較**（生値比較: 8bpp は u8、16bpp は
  `threshold16 = (u16)(threshold8 * 32768/255 + 0.5)`）。`Threshold=0` は SDF
  生成のみ `128` に置換（UI値は保存されない。バウンディング走査にも 128 が渡る）。
- SDF: 境界（4近傍の solid/non-solid 不一致）集合に対する正確 EDT
  （Felzenszwalb-Huttenlocher 1D 2パス、近傍サイト伝播）+ Sobel 勾配による
  サブピクセル境界点補正（`t = (thresholdNorm - alpha0)/gmag`、±0.5 clamp）。
  境界が存在しない（全面 or 空）場合は SDF = 0。
- AA: SDF の Hermite 補間（smoothstep 重み）+ stroke カバー率
  `1 - smoothstroke(stroke-0.5, stroke+0.5, evalDist)`（AA_RANGE=0.5）。
- 8bpp 出力のみ決定論的ディザ `BorderDither8(x,y)`（量子化前の coverage に
  `(dither-0.5)/255` を加算）。16bpp にディザなし。
- 合成: straight-alpha Porter-Duff over の旧実装式をそのまま維持
  （格納は premultiplied、計算は旧式どおり）。
- 定数: `EDT_INFINITY=1<<29`, `COVERAGE_EPSILON=0.001`, `COORD_EPSILON=0.001`,
  `MIN_GRADIENT_MAGNITUDE=0.001`, Sobel 正規化 1/8。
- 内部並列: 既定 1 スレッド。`BORDER_THREADS` 環境変数（上限8）でのみ有効化。
  ホスト層で解決して `AcBorderParams.threads` で渡す。結果はスレッド数に依存しない
  （golden で 1 スレッドと多スレッドの一致を検証）。

### 4.1 浮動小数契約（横断裁定・2027-01-01）

- ref harness（旧実装の参照ビルド）は **`-ffp-contract=off` 固定**でビルドする
  （`ref/Makefile`、`crates/refsys/build.rs`）。GCC の FMA 縮約既定はプラットフォーム
  で異なり、旧カーネル自身の浮動小数出力が縮約の有無で変化し得る（横断で
  sep_color のCI実証あり）。非縮約を**参照契約**とする。
- したがって、プラットフォーム横断の bit 一致は**旧実装の性質として保証外**。
  本リポジトリの golden は「同一ビルド条件（Linux x86_64, g++ -O2
  -ffp-contract=off, SSE2 ベースライン）での byte 一致」を契約とし、CI
  （core.yml）も同一条件で再生成・検証する。

## 5. C ABI（`RenderFFI.h` / `crates/render-ffi`）

```
int border_render_frame(const AcBorderParams* params,
                        const AcBuffer* input, AcBuffer* output, int* err);
```

- `AcGeometry {width:u32, height:u32, row_bytes:size_t}`、
  `AcBuffer {ptr:u8*, geom, depth:u8}`。depth 8=u8x4, 16=u16x4(0..32768),
  32=f32x4。いずれも論理4ch premultiplied・**AE ネイティブ ARGB 物理順**
  （alpha が先頭）。行 padding（row_bytes > 幅×px）は書き込まない。
- 検査: null / 幅高さ0 / stride不足 / 未対応深度 / 深度不一致 / 非整列
  （16bpp 2バイト, 32bpp 4バイト） / 入出力別名 / オーバーフロー。panic は
  catch_unwind で捕捉し `AcStatus_Panic`。グローバル可変状態なし。
- `AcBorderParams` は旧カーネルが消費した素の値（thickness は A_FpLong 相当の
  f64、color は PF_Pixel8、downsample はパススルー）。単位変換・PF_CHECKOUT 系は
  C++ ホスト層に残す。
- **エラー番号の例外（レビュー m-5 記録）**: `AcStatus_*`（1..9）は本FFI内部の
  独自コードであり、AE の `PF_Err_*` 定数値とは**無関係**（番号の一致は偶然で
  互換性を持たない）。ホスト層（`Border.cpp`）は非Okの全ステータスを
  `PF_Err_INTERNAL_STRUCT_DAMAGED` に射影して AE に返すため、内部コードは
  AE に漏れない。内部コードを AE 値として解釈・再利用してはならない。

## 6. ビルド統合

- **Win**: `Win/Border.vcxproj` x64 構成に PreBuildEvent
  `cargo build --release --manifest-path ..\core\Cargo.toml -p render-ffi`、
  リンク `render_ffi.lib`（`..\core\target\release`）を追加。
- **Mac**: `Mac/Border.xcodeproj` に "Build Rust render core" shell phase（同コマンド）と
  `librender_ffi.a` リンクを追加。
- いずれも本環境で実SDK compile は不可 = **レビュー済み・未compile検証**
  （token 更新後の CI build.yml で検証。ADR-0003）。

## 7. 既存不具合（本PRでは修正しない・別Issue化）

1. **32bpp 誤読**: 旧実装は deep world を一律 `PF_Pixel16` として解釈するため、
   32bpc プロジェクトで正当な描画にならない。Rust core は f32 経路を実装済みだが、
   ホストの depth マッピングを切り替えると挙動が変わるため本PRでは旧挙動を維持。
   golden の 32bpp 期待値は存在せず NOT_COMPARABLE と記録する。
2. **拡張時の origin 未反映**: FRAME_SETUP が origin=(expansionPx,expansionPx) を
   返すが、Render は入力を出力 (0,0) にコピーする（拡張余白は全面透明のまま）。
3. **`BORDER_THRESHOLD_DFLT` 不使用**（登録既定値は 0）。
