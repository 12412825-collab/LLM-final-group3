# Baselines retained for the No-KL reproduction

The December 3, 2026 freeze records the parent weights, source and configuration digests, optimizer updates, checkpoint locations, evaluation receipts, and known eligibility of each prior route. A course run has a local validation score only when all 1,000 examples were scored. None of these scores is an official leaderboard submission.

| Run | Weight SHA-256 prefix | Updates | Course LOCAL_METRIC | Role in this reproduction |
| --- | --- | ---: | ---: | --- |
| Course Qwen3-0.6B-Base | cd2a512003e2 | 0 | 234/1000 | Sole policy initialization |
| N1-control | 723bf4d38551 | 2 | 379/1000 | Retained eligible candidate and comparison |
| Historical R1-dual | e61d08833396 | 2 | 435/1000 | Quarantined due to external per-example admission |
| N2 | e5c242950778 | 6 | Unmeasured | Prior research |
| D-star A / B | 4bcbe693023c / 3280a71061b2 | 48 each | Unmeasured | Prior research |
| A-low | 6e216a2ab686 | 48 | Unmeasured | Prior research, adapters retained at 4, 12, 24 and final |
| R-control / R-trace | cc1ad3b1a7a3 / aba07213ed99 | 8 each | Unmeasured | Supplementary matched comparison |
| R-bound-control / R-bound-trace | 8c535184ee0e / b7904a2d0e9f | 5 each | Unmeasured | Strict matched comparison |

The private ledger records a fresh bytewise hash for the campus Base and template and the ten listed local post-training exports. Its N1 seal covers 42 files. The reasoning-preservation mirror covers 97 files. The supplementary catalogue records paths and sizes for 2,491 historical artifacts. Missing historic runtime Git IDs are recorded as unknown with the available source digests alongside them.

Eighteen existing worktrees were recorded. Six uncommitted source or instruction files were separately preserved and checked. The independent branch starts from the published main revision `01583fa497be01968cbe15f1df1497bad9c3b59e`. The already-open PRs #6 through #13 had passing CI and no submitted reviews at the snapshot. #7, #8, and #10 were drafts. Original worktrees, branches and submission weights remain under their respective owners.

Private freeze receipt SHA-256 `3ac1fa796972d6591f3f98a8f62bda4916335bd12609f4b7c82fc7e13ad8ffe7`.
