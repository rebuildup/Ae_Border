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

### 第2回測定結果（run 53127029783、候補 `27a4e6d` 時点・静穏 CI runner）

`verify/bench/results-ci-latest.json` に保存（中央値 + 95%CI + p95 + samples、
ピークメモリ込み）。kernel bench は criterion sample_size=20 / warmup 3s。

| 負荷 | 旧実装 中央値 | Rust core 中央値 | 改善率 | 判定 |
|---|---|---|---|---|
| 1080p 高負荷 | 81.0 ms [79.9, 81.8] | 76.6 ms [76.1, 77.0] | **+5.4%** | CI非重複で有意、目標10%未満 |
| 4K 高負荷 | 325.2 ms [323.4, 328.8] | 307.2 ms [304.4, 309.6] | **+5.5%** | 同上 |
| 1080p 軽負荷 | 1.15 ms [1.13, 1.15] | 4.94 ms [4.85, 5.30] | **−330%（劣化）** | CI非重複で有意な劣化 |
| 4K 軽負荷 | 4.77 ms [4.73, 4.80] | 8.56 ms [8.53, 8.61] | **−79%（劣化）** | 同上 |

- **ピークメモリ（4K高負荷、VmHWM、1回描画/プロセス）**: Rust core
  **261,100 kB** vs 旧実装 **351,660 kB**（**−25.7%**、約90MB低減）。
  旧実装は SDF に9バッファ（≈34B/px）を確保するのに対し、Rust core は
  interleave 5バッファ（≈14B/px）に削減した効果と整合する。
- runner間で絶対値は大きく変わる（歴代3実行: 1080p高負荷 96→131→81ms）ため、
  **絶対値のrun間比較は無効**。結論は常に同一run内の A/B で出す。
- bounds走査は最適化済み（`08f8398`: per-row `position`/`rposition` スキャン。
  値不変、golden byte-exact を維持）が、軽負荷の劣化は残る。軽負荷は
  bounds走査・出力clear/copy・確保が支配的なため、軽負荷経路の追加最適化は
  **後続Issue** とする。

### 結論

- **「改善未証明」を維持する**。高負荷はノイズを超えて一貫して高速
  （歴代3実行で +1.0%, +2.2%, +5.4% / +4.4%, −2.4%, +5.5% の方向性）だが
  目安の10%に届かず、軽負荷は有意な劣化が残るため、本PRは
  **最適化完了とは主張しない**。
- 得られた確定的な差分はピークメモリ（−25.7%）と高負荷の中程度の短縮
  （+5%台）。軽負荷経路の計測・最適化は後続Issue に切り出す。
- **監督裁定（2027-01-01）**: 軽負荷の劣化は **別Issue追跡** に確定
  （ReptAll / LiteGlow / Stretch と同一裁定）。本PR（Issue #4）のスコープは
  「互換性の証明と測定基盤の整備」であり、軽負荷経路の追加最適化・
  ボトルネック特定は後続Issue で行う。

### p95 に関する注記（レビュー m-7）

- 静穏CI run でも**軽負荷ケースの p95 は中央値の数十〜数百倍**に達する
  （例: 1080p軽負荷 中央値 4.94ms に対し p95 ≈ 386ms）。これは criterion の
  sample列に runner のスケジューリング割込み等の外れ値が混入するためで、
  実装の性質ではない。**中央値とその95%信頼区間を唯一の判断基準とする**。
- p95 が意味を持つのは高負荷ケースのみ（中央値の +1〜2% に収まり、
  run内の一貫性がある）。
- 開発機（第1回・破棄）では中央値自体が汚染されたため破棄した。CI run では
  中央値のCI幅が0.5〜1%に収まっており、run内A/Bの判断に十分な精度がある。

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
