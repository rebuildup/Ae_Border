# ref/ae_stub — 最小 AE 型スタブ

`ref/Border_legacy.cpp`（旧 `Border.cpp` の verbatim 抜出し）を SDK なしで compile するための
最小 stub 群。**旧カーネルのアルゴリズム・数値計算は一切改変しない**。代わりに suite / ホスト
呼び出しのみを stub で代替する。代替箇所は以下に全件列挙する（SUPERVISION §5.3 の要件）。

## 代替箇所（全件）

| 旧実装の呼び出し | stub での代替 | 影響 |
|---|---|---|
| `AEGP_SuiteHandler suites(in_data->pica_basicP)`（About 内） | 何もしない constructor（suite 参照なし） | 描画結果に無関係 |
| `PF_SPRINTF(out_data->return_msg, ...)`（About） | `snprintf` | 描画結果に無関係 |
| `PF_ADD_FLOAT_SLIDERX` / `PF_ADD_COLOR` / `PF_ADD_SLIDER` / `PF_ADD_POPUP` / `PF_ADD_CHECKBOX`（ParamsSetup） | ホスト登録の代わりに `g_border_stub_records` への記録（契約 dump 用） | 登録値そのものを保存するため契約検証は可能。実際の AE への登録は行わない |
| `PF_CHECKOUT_PARAM` / `PF_CHECKIN_PARAM`（SmartRender: 死対象パス） | zero clear + `PF_Err_NONE` | EffectMain は SMART_* を `PF_Err_UNRECOGNIZED_PARAM_TYPE` で拒否するため到達不能 |
| `extra->cb->checkout_layer`（PreRender: 死対象パス） | harness 提供の関数ポインタ | 到達不能（同上） |
| `extra->cb->checkout_layer_pixels` / `checkout_output` / `checkin_layer_pixels`（SmartRender: 死対象パス） | harness 提供の関数ポインタ | 到達不能（同上） |
| `PF_REGISTER_EFFECT_EXT2`（PluginDataEntryFunction2） | 登録文字列を `g_border_stub_reg_*` に記録 | 契約 dump のみに使用 |
| `STR(x)` | `GetStringPtr`（実製品 `Border_Strings.cpp` をそのまま使用） | 文字列は実製品と同一 |
| `DllExport` | visibility attribute |  |

## 型定義上の注意（意図的な差分）

- `PF_EffectWorld::width/height` を `A_long`（実SDKは `A_short`）とした。テスト寸法は 32k 未満であり数値挙動に影響しない。`PF_Cmd`/`PF_Err` の数値は任意の区別可能定数（同一性比較のみに使用）。
- `PF_Pixel8/16/32` のフィールド順は AE ホストのメモリ配置 `BGRA`（blue が先頭）に一致させた。旧コードはフィールド名アクセスのみのため、raw バッファの解釈が実AE環境と一致する。
- `PF_Err` 列挙値は実SDKと異なる番号だが、プラグインは値を AE へ返すだけで比較には `PF_Err_NONE` 等の同一性しか使わないため描画互換に影響しない（harness 内完結）。
- `PF_VERSION` マクロの pack 形式は実SDK（= aexlo `EffectVersion::bits` の逆工程: major bit 19/26, minor bit 15, bugfix bit 11, stage bit 9, build 下位9bit）と一致する。1.1.0 bump（minor≠0）で旧stubの `minor<<11` が誤りと判明し修正（minor=0 の 1.0.0.2 では PiPL literal `0x00080002` と偶然一致していた）。

## 旧実装の構造メモ（Issue #4 固有仕様・計測の前提）

- 実際に使われる描画経路は `PF_Cmd_FRAME_SETUP`（拡張サイズ計算）+ `PF_Cmd_RENDER` のみ。
  `PreRender` / `SmartRender` は compile されているが `EffectMain` が `PF_Cmd_SMART_PRE_RENDER` /
  `PF_Cmd_SMART_RENDER` を `PF_Err_UNRECOGNIZED_PARAM_TYPE` で拒否するため**到達不能（死対象コード）**。
- `Render` 内の origin は `originX = originY = 0` 固定（SDK 25.6 で origin フィールド非アクセスの
  既存仕様）。出力拡張時に呼び出し側が出力バッファを確保する。
- 内部並列 `BorderParallelFor` は `BORDER_THREADS` 環境変数でのみ有効化、既定 1 スレッド
  （`BorderGetInternalThreadCount`）。golden は既定（1 スレッド）で生成する。
- 32bpp: 旧実装に 32bpp 専用経路は存在しない（`PF_WORLD_IS_DEEP` を一律 `PF_Pixel16` として
  解釈）。これは既存不具合であり、修正は別Issue とする（SUPERVISION §5.6）。
