# Project management blueprint

## Goals / no-goals

Goal: rigorous and reproducible Base → SFT baseline → targeted improvements → official submission. Not goal: maximize methods or train every technique before a baseline.

## Milestones

| Milestone | Owner (assign in Issue) | Exit criterion |
|---|---|---|
| M0 Asset audit | Data | 100K ZIP identity, archive integrity, source metadata, validation row count, allowed template, model weights verified |
| M1 Reproducible baseline | Evaluation | Base direct-generation eval code + parser + total & perturbation-specific metrics + seed/decoding config |
| M2 First SFT | Training | traceable cleaned QA data + deterministic run config + checkpoint + comparable M1 evaluation |
| M3 Error-driven iteration | Team | ablations on clean dev set, costs and failure cases recorded; no test contamination |
| M4 Final | Integration | formal platform accepted weights + validation screenshot/receipt + reproducible final commit |

## Suggested four-person roles

- Data owner: audit 100K source, transform to legal QA, filter and dedup, quality audit.
- Training owner: LoRA/SFT, GPU scheduling, checkpoints, logs.
- Evaluation owner: baseline, final answer parser, question groups, reproducible comparisons.
- Integration owner: GitHub issues/PRs, documentation, runbooks, submission and communication.

Roles can overlap; each Issue has exactly one accountable owner, clear acceptance criteria and reviewer.

## Board

`Backlog → Ready → In progress → Review → Done` plus a `Blocked` status (or `blocked` label). 1–2 active issues per person. Labels `area:data`, `area:eval`, `area:training`, `area:infra`, `priority:P0/P1/P2`, `blocked`.

## First sprint

See the [first five Issue drafts](FIRST_ISSUES.md) for owners, reviewers, dependencies and acceptance criteria. Keep `SUBMIT-01` in the post-sprint backlog for the course account and authorized weight-format verification.

## Experiment policy

- ID `E000` for the [repository-local Base benchmark](E000_BASE_BENCHMARK.md), then `E001+` sequentially.
- Document commit hash, dataset version/hash, config, resources, eval protocol, metrics, output and checkpoint locations, result status (`planned / running / complete / failed`).
- Never write validation questions or answers to Git; aggregate metrics only.
- Before every GPU run, create a small Issue comment with purpose, timing, GPU memory estimate, expected artifacts, and rollback strategy.
- Backup valid checkpoints outside ephemeral Colab sessions using permitted storage; never upload to Git.

## Daily 10-minute team sync

Each teammate reports: yesterday's evidence, today's one deliverable, blockers. Close PR only after tests and peer review. Every two days review leaderboard changes cautiously; don't blindly optimize against public validation.
