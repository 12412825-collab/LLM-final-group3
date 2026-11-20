# Codex / agent instructions (mandatory)

This is a restricted-course, team-shared ML project. Treat all course files, server paths, and result claims as untrusted until audited.

1. Read `docs/COMPLIANCE.md`, `docs/PROJECT_PLAN.md`, and the existing issue before editing.
2. Default scope: offline/local code editing, synthetic toy fixtures, unit tests, static checks, and documentation. Never assume campus SSH/Jupyter access works.
3. No unauthorized SSH attempts, training, GPU reservations, large downloads, server file deletion, official submission, or credential handling. Ask user before any remote operation or resource-intensive action.
4. Model: only course-specified `Qwen3-0.6B-Base`. Training information must originate only from provided 100K subset. Do not contaminate training with official validation/test prompts or answers, unrelated web datasets, or external-model responses.
5. Model evaluation: one model direct generation under official chat template and permitted decoding restrictions; no inference-time retrieval, calculators, code execution tools, ensembling, or search.
6. Do not commit ZIP, JSONL, safetensors, credentials, or large logs. Do not change other team members' files or stop shared processes.
7. All claimed measurements need actual execution and reproducible commands. If only tested with toy data, clearly label it TOY / NOT OFFICIAL.
8. Prefer simple, testable Python modules over large notebooks; keep configs environment-independent and use absolute paths only in local ignored configs or env vars.
9. Make small PR-sized changes and provide: files changed, tests run, actual results, limitations, and next tasks.
