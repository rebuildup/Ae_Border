# ADR-0002: Skill 選定（能力ごとの担当と見送り理由）

- ステータス: accepted
- 日付: 2027-01-01
- 対象PR: #2（branch `1`）／Issue: #1
- 選定方針の正本: aude-skills v0.21.0 `skills/skill-selection/SKILL.md`（発火場面が明確で
  ちょうど当てはまる Skill のみ採用。広 trigger・儀式化する Skill は採らない）

## 決定

aude-skills v0.21.0（commit `1f0a4c5`）より 10 件、外部 `rebuildup/writing-skills` より
1 件の計 11 件を project-local に導入する。能力ごとに担当は 1 つに絞る。

## 採用表（能力 → 担当）

| 能力 | 担当 Skill | 使う場面（発火条件） |
|---|---|---|
| 命名・構造設計 | code-naming | コード変更・公開 interface 設計の前 |
| 品質・規模判断 | system-quality | 変更の影響範囲・複雑度の評価 |
| GitHub PR/Issue 運用 | github-delivery | PR 本文・証跡・land 判断 |
| 設計判断の記録・判断返し | engineering-decisions | 分岐する設計判断の文書化・監督への判断返し |
| 検証の網羅・誠実性 | correctness-assurance | 検証計画・実施結果・NOT_RUN の記録 |
| land 条件（品質ゲート） | quality-gate | ticket PR の land 可否判定 |
| 障害からの復帰 | agent-recovery | 作業中断・失敗後の再開・文脈復元 |
| 障害の調査実行 | debug-execution | 不具合の再現・原因分離 |
| オンボーディング | onboarding | この repo の作業流れの再確認 |
| Skill 選定・版管理 | skill-selection | aude-skills の版確認・追加・更新 |
| 文章規律 | writing-discipline（外部） | Issue/PR/docs 本文執筆の前 |

## 見送った Skill と理由

| Skill | 見送り理由 |
|---|---|
| agent-delivery-estimation | 本運用は監督がサブエージェントの成果を検収する方式で、成果予測を要する場面がない |
| design-refinement | UI/UX 系の反復設計を要する deliverable がない（effect parameter 仕様は Issue 正本が固定） |
| herdr-runtime / sandbox-runtime | herdr machine list は空・本環境は Linux サンドボックス固定で、それぞれの実行前提がない |
| interaction-discipline / policy-evaluation | user 対話と許可判断は監督（SUPERVISION）が規定しており重複する |
| linear-release-control | release 運用は SUPERVISION §2 と release-driven-solo が規定済みで重複する |
| parallel-orchestration | 横断7製品の orchestration は監督セッションが担い、各 repo 内では並列編成しない |
| secrets-management | SDK・資格情報のコミット禁止は SUPERVISION の絶対禁止事項として既に規定済みで、個別運用手順を要しない |
| security-audit / security-maintenance | 外部依存は skills CLI と AE SDK のみで、攻撃面を増やす変更予定がない。必要になった時点で再選定する |
| worktree-workflow | 作業は ticket branch 方式（Issue番号 branch）で完結し、worktree を要しない |
| supervisor-boundary | 監督との境界は SUPERVISION が正本であり、repo 側に重複規定を置かない |
| idea-discovery / resource-efficiency / non-interference-execution（v0.21.0 内のその他） | 本 issue の到達条件に対応する発火場面がない |

選定から外れた旧 project-init 0.3.0 lock の 12 skill（上記のうち repo に残っていたもの）
は lock から除去した。再選定は skill-selection 経由で行い、採否は本 ADR を更新して記録する。
