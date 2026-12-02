# Codex / agent instructions (mandatory)

This is a restricted-course, team-shared ML project. Treat all course files, server paths, and result claims as untrusted until audited.

1. Read `docs/COMPLIANCE.md`, `docs/PROJECT_PLAN.md`, and the existing issue before editing.
2. Default scope: offline/local code editing, synthetic toy fixtures, unit tests, static checks, and documentation. Never assume campus access works.
3. No unauthorized SSH attempts, training, GPU reservations, large downloads, server file deletion, official submission, or credential handling. Ask user before any remote operation or resource-intensive action.
4. Model: only course-specified `Qwen3-0.6B-Base`. Training information must originate only from provided 100K subset. Do not contaminate training with official validation/test prompts or answers, unrelated web datasets, or external-model responses.
5. Model evaluation: one model direct generation under official chat template and permitted decoding restrictions; no inference-time retrieval, calculators, code execution tools, ensembling, or search.
6. Do not commit ZIP, JSONL, safetensors, credentials, or large logs. Do not change other team members' files or stop shared processes.
7. All claimed measurements need actual execution and reproducible commands. If only tested with toy data, clearly label it TOY / NOT OFFICIAL.
8. Prefer simple, testable Python modules over large notebooks; keep configs environment-independent and use absolute paths only in local ignored configs or env vars.
9. Make small PR-sized changes and provide: files changed, tests run, actual results, limitations, and next tasks.

## Headless development

- Use Codex command tools, the filesystem, PowerShell, SSH, and Git. Run remote commands and read GPU status and live logs directly over SSH.
- Do not use Computer Use, PyAutoGUI, AutoHotkey, SendKeys, or other desktop automation. Do not activate foreground windows, simulate keyboard or mouse input, or capture the desktop.
- Keep the existing VS Code Remote-SSH setup and `sta324-group3` alias. VS Code is the user's editor. Use only the course-assigned Group 3 RTX 5090. Do not use JupyterLab, including in the in-app browser.
- Group any required authentication into a single request to the user. The user completes authentication directly. Do not drive authentication interfaces or save plaintext passwords.
- If tools or permissions are insufficient, report the actual blocker. Do not fall back to desktop control.
- Run authorized jobs in an isolated personal session. Record the run ID, PID, log path, and checkpoint path. Preserve teammate branches, files, and processes.
