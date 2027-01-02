# AGENTS.md — Ae_Border dispatcher

## プロジェクト目的と境界

- Ae_Border は After Effects 用 effect plugin「Border」（SDF ベースの縁取り描画）。
- 対象ホスト: Windows + macOS。Adobe After Effects SDK は **25.6** を基準にする（SDK 26.5 は入手経路になく、採用しない）。
- このリポジトリの変更は plugin 本体・検証基盤・文書の範囲を超えない。他製品リポジトリへ手を入れない。

## 正本 (source of truth)

- 正本は GitHub（rebuildup/Ae_Border）。released state = 既定ブランチ `master`。
- active release branch: `release-1-1-0`（target version 1.1.0 = 現行version 1.0.0.2 の次のminor。命名根拠は `docs/adr/ADR-0001-aude-skills-adoption.md`）。
- 仕様・決定・障害・検証証跡は Issue/PR に残す。製品版の恒久文書は `docs/`（決定記録は `docs/adr/`）。

## bootstrap

```sh
mise install
mise run skills-bootstrap   # bunx skills install --frozen-lockfile（skills-lock.json から復元）
mise run test:core          # SDK 不要の Rust コア試験（crates/ は Issue #4 で追加）
```

## 作業開始の流れ

1. Issue 番号と同じ名前の branch を切る（例: `1`、`4`）。
2. meaningful commit（英語、`<prefix>: <短いtitle>`）を積み、push して PR を開く（向き先: release branch）。
3. 一時ファイルは `.tmp/` 配下のみ。text search は `rg`。

## 実機・GUI 検証の境界

- 実 AE 検証は **ae-a8n 経由のみ**を認定する。未認定経路・fallback で「実機確認済」と主張しない。
- aexlo（ホスト外ロード・描画）は CI（windows-latest / macos-26 arm64）で実行する設計。ローカル Linux では稼働不可。
- NOT_RUN は成功扱いにしない。検証入口・対象・失敗分類・NOT_RUN 基準は `docs/adr/ADR-0003-verification-plan.md` と `verify/`。

## Skill routing

- aude-skills の版確認・選定・更新 → **skill-selection**
- 依存・手順・設計分岐の判断返し → **engineering-decisions**
- 文章（Issue/PR/docs）を残す前に → **writing-discipline**
- コード変更前に → **code-naming** + **system-quality**
- 検証計画・受入・NOT_RUN 扱い → **correctness-assurance** / **quality-gate**
- 障害の調査・再現 → **debug-execution** / **agent-recovery**
- この repo の流れの再説明 → **onboarding**
- GitHub Issue/PR/CI の運用 → **github-delivery**

## 能力ごとの担当表

| 能力 | Skill | 使う場面 | 手動起動 path |
|---|---|---|---|
| 命名・構造設計 | code-naming | コード変更・公開interface設計の前 | `.agents/skills/code-naming/SKILL.md` |
| 品質・規模の判断 | system-quality | 変更の影響範囲・複雑度評価 | `.agents/skills/system-quality/SKILL.md` |
| GitHub PR/Issue 運用 | github-delivery | PR 本文・証跡・land 判断 | `.agents/skills/github-delivery/SKILL.md` |
| 設計判断の記録・返し | engineering-decisions | 分岐する設計判断の文書化 | `.agents/skills/engineering-decisions/SKILL.md` |
| 検証の網羅・誠実性 | correctness-assurance | 検証計画・実施結果の記録 | `.agents/skills/correctness-assurance/SKILL.md` |
| land 条件の確認 | quality-gate | ticket PR の品質ゲート通過判定 | `.agents/skills/quality-gate/SKILL.md` |
| 障害からの復帰 | agent-recovery | 作業中断・失敗後の再開 | `.agents/skills/agent-recovery/SKILL.md` |
| 障害の調査実行 | debug-execution | 不具合の再現・分離 | `.agents/skills/debug-execution/SKILL.md` |
| オンボーディング | onboarding | この repo の作業流れの確認 | `.agents/skills/onboarding/SKILL.md` |
| Skill 選定・更新 | skill-selection | aude-skills 版確認・追加・更新 | `.agents/skills/skill-selection/SKILL.md` |
| 文章規律 | writing-discipline | Issue/PR/docs 本文執筆の前 | `.agents/skills/writing-discipline/SKILL.md` |
