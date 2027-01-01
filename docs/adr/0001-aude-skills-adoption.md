# ADR-0001: aude-skills v0.21.0 の採用（project-init 0.3.0 からの移行）

- ステータス: accepted
- 日付: 2027-01-01
- 対象PR: #2（branch `1`）／Issue: #1

## 決定

本リポジトリの開発基盤を **rebuildup/aude-skills v0.21.0**（tag `v0.21.0`、commit
`1f0a4c5a33ad1a9d7294b98f1b15afc1de375df2`）に移行する。旧PR #2 が導入しようとしていた
project-init 0.3.0 の導入計画は、この移行で置き換える。

## 背景

- project-init は同一 repository の旧称である（`rebuildup/project-init` は
  `rebuildup/aude-skills` へ rename されており、GitHub API で redirect を確認済み）。
  したがって本移行は「別基盤への乗り換え」ではなく、同一 repo の継続更新であり、
  旧project-init 導入の意図（有効なローカル設定の継続更新）は保全される。
- v0.21.0 は本移行時点の最新正式 release である（releases 一覧で確認）。
- tag `v0.21.0` が指す commit は `1f0a4c5a33ad1a9d7294b98f1b15afc1de375df2` であり、
  v0.21.0 時点の `main` HEAD と一致する（GitHub API で確認）。skills-lock.json は
  各 skill をこの commit に pin している。

## 採用内容（推移依存を含む）

| 要素 | 内容 |
|---|---|
| 従う文書 | `PROMPT.ja.md`、`constitution/CONSTITUTION.md`、`organization/profiles/release-driven-solo.md`、`skills/skill-selection/SKILL.md`（いずれも v0.21.0） |
| constitution / profile | aude-skills v0.21.0 から **verbatim copy**（冒頭に出典 tag/SHA を明記）。編集は加えない |
| Skill 本体 | `bunx skills add` で選定 10 件 + 外部 `writing-discipline`（選定根拠は ADR-0002） |
| lock | `skills-lock.json`（version 2）。全 aude-skills 系 skill が commit `1f0a4c5` に、writing-discipline が `rebuildup/writing-skills` commit `15b4c08344be401ef06472fea839079db13c0586` に pin |
| CLI | `skills` CLI（`bunx skills`）。`.gitignore` は CLI が skill 実体を除外するよう追記（実体は commit しない） |
| 復元 | fresh clone → `bunx skills install --frozen-lockfile`（検証証跡は PR #2 / Issue #1 コメント） |
| 更新経路 | skill-selection skill 経由で版確認 → `mise run skills-update`。版は最新正式 release を解決して用いる |

旧 project-init 0.3.0 lock 由来で選定から外れた 12 skill は lock から除去した
（旧コミットは branch `1` の履歴に残るため差分は保全される）。

`docs/spec/render-core-contract.md` は Issue #4（コアPR）で作成する。
基盤PRでは作成しない。

## release branch の命名根拠

- 現行 version: CHANGELOG/PiPL とも **1.0.0.2**（PiPL effect version は
  `PF_VERSION(1, 0, 0, PF_Stage_DEVELOP, 2)` に対応する `0x00080002` が正しい算術値。
  PR #3 修正の採用は PR本文参照。effect version の修正は version bump ではない）。
- ticket PR では version bump を行わない。次 minor は **1.1.0**（規則どおり。
  1.0.0.2 の次の minor は 1.1.0 であり、旧記載の「次 minor は 1.0.1」は誤りだった。
  監督裁定 2027-01-01 により訂正）とし、release branch 名は `release-1-1-0` とする
  （SUPERVISION §2 の規約「現行version の次の minor」に従う。4部構成versionは
  branch名では3部に丸めるため 1.0.0.2 → 1-1-0）。
  ticket PR の向き先はこの branch とする。`release-* -> master` 昇格・タグ・公開は別承認。

## 旧PRの採否

- **PR #2（branch `1`, project-init 0.3.0）**: 直接 merge せず、branch `1` に移行
  コミットを追加して更新した（旧コミット 5 件は履歴に残る）。旧 constitution/profile
  は v0.21.0 copy で置換、旧 lock の未選択 skill は除去、AGENTS.md/mise.toml は移行後の
  実態に統合。
- **PR #3（branch `chore/macos-aesdk-template`, SDK 26.5 前提の macOS 強化）**: 現行HEAD
  と照合し、再現可能な修正のみ独立コミットとして branch `1` へ折り込んだ（PiPL effect
  version 修正、OpenMP include guard、.gitignore 追記）。SDK 26.5 は入手経路に存在しない
  ため、CI・検証は SDK 25.6 整合で解消した（ADR-0003）。macOS ビルド基盤
  （project.yml / scripts/ae-macos.sh / docs/macos-sdk.md / macOS 用 mise tasks・
  `[env]`・xcodegen pin）は、監督裁定により**本基盤PRに独立コミットとして折り込む**
  （他repoと同一の資産構成。SDK 25.6 表記に整合済み）。実行検証（generate/build/verify）
  は本環境に macOS ホストが無いため **NOT_RUN**（`bash -n` の構文検証のみ実施）。
  PR #3 は superseded として残す（close は統合時）。
