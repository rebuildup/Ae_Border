# ADR-0005: 最適化目標と実測

- Status: Accepted（Issue #4 実装PR）
- Date: 2027-01-01

## 主要負荷（事前指定）

Issue #4 の固有仕様（EDT 系 SDF と合成の分離、作業領域・走査回数・並列の重複測定）
から、kernel bench の主要負荷を以下に事前指定する。いずれも 8bpp・方向 Both・
downsample 1:1・host 側拡張（FRAME_SETUP 数学）を再現した出力バッファに描画する。

| 負荷 | 入力 | 条件 | 何を測るか |
|---|---|---|---|
| **軽負荷** | 1080p / 4K、中央1px線（不透過） | thickness=2（既定値） | bounds 走査 + 細い ROI の SDF/描画。ROI 限定が効く典型ケース |
| **高負荷** | 1080p / 4K、全面不透過 | thickness=100（sqrt 域。pixelThickness=50） | 全面 ROI の EDT（行/列2パス）+ 全面描画 + 全面合成 |

測定: criterion（`core/render-core/benches/kernel.rs`）。両実装とも同一 C ABI 経由
（Rust: `border_render_frame`、旧: `ref_border_render_frame`、cc による -O2・
fast-math なし）。warmup 3s + 20 samples。旧実装の内部並列は既定（1 スレッド、
`BORDER_THREADS` 未設定）、Rust core も `threads=1` で測る（AE MFR を前提とした
旧運用と同一条件）。

## 目標

- 主要負荷（軽・高の双方）で、旧実装の反復ばらつき（中央値95%信頼区間幅）を
  超える中央値短縮を目指す（目安: 10% 以上の短縮）。
- 達成できない場合は **「改善未証明」と記録し、最適化完了とは主張しない**。

## 実測（第1回・共有検証機上）

- 環境: Linux x86_64（共有検証機、2コア）、Rust 1.101.0 stable / g++ 14.2、
  criterion 0.5、sample_size=20、warmup 3s。
- **測定品質判定: 不合格（破棄）**。測定中に他製品作業の cargo bench / ビルドが
  同一機上で並走し、負荷平均 6.9（2コア機）。各ベンチの p95 が中央値の数倍〜
  60倍に達し、旧実装の中央値95%信頼区間幅も 20〜58% に拡大した。
  ばらつき >> 実装差であるため、この結果からは改善も劣化も証明できない。
- 破棄した生データは `verify/bench/results-2027-01-01.json` の
  `run1_discarded` に保存する（証跡として残すが、結論には使わない）。

## 実測（第2回・静穏時 = CI bench job）

横断通知（RGBDelay実証）: workflow_dispatch は既定ブランチに存在しない workflow
からは merge 前に実行できないため、bench job は **core.yml に
`if: github.event_name == 'workflow_dispatch'` gate 付き**で設置する
（push/PRではskip）。実行は `gh workflow run core.yml --ref 4`。

（CI bench job 実行結果をここに追記する。対象は 1080p/4K × 軽/高負荷の
中央値・p95・旧実装の反復ばらつき、および結論: 改善証明 or 改善未証明。）

## 旧実装の構造メモ（Issue 固有仕様の測定記録）

- `BorderParallelFor` とホスト並列（AE MFR）の重複: 旧実装の内部並列は既定で
  **無効（1スレッド）**。`BORDER_THREADS` 環境変数でのみ有効化（上限8）。
  つまり通常運用では `BorderParallelFor` は実スレッドを生成せず、ホスト並列
  （MFRのフレーム分散）のみが効く。重複は「明示的に環境変数を設定した場合に
  のみ」発生する。
- 距離変換の作業領域・走査回数: 旧 `ComputeSignedDistanceField_EdgeEDT_FromAlpha`
  は ROI に対して solidMask・edgeMask・edgeX/edgeY・fEdge・tmpD・tmpArgX・
  nearX・nearY・signedDist の9バッファ（≈34バイト/px）を確保し、
  行EDT→列EDT→符号距離の3走査 + Sobel エッジ精細化1走査を回す。
  Rust core はこれを interleave して5バッファ（≈14バイト/px）に削減し、
  列パスを符号距離計算と融合（走査回数は同一、値は不変）。
- golden 等価性により、これらの変更は **出力に影響しない** ことを全ケース
  byte-exact で検証済み。

## 決定

- 第2回測定の結果が目標（旧実装の反復ばらつきを超える改善）に達しない場合、
  本PRは「改善未証明」を維持し、追加の最適化（バッファ再利用の徹底、EDTの
  アルゴリズム的改善は互換性審査が別途必要）を後続Issue とする。
