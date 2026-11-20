# First Codex task: repo bootstrap + read-only checks

You are working in the local `sta324-math-posttraining` repo. Follow AGENTS.md.

**Phase A (run now, safe):**
1. Inspect repo structure, requirements, project plan, course compliance and existing tests.
2. Run `python -m unittest discover -s tests -v` locally and report actual output.
3. Execute `python scripts/audit_assets.py --help`; fix any portability issues, but do NOT generate or download external math training data.
4. Add an evaluation interface scaffold (without using official validation questions as training data). Use synthetic toy examples only for tests.
5. Check that `.gitignore` would exclude ZIP/JSONL/safetensors/passwords and that repository is safe for a private push.
6. Draft (do not execute) commands for campus read-only asset audit; in case campus SSH/Jupyter is unavailable, demonstrate fallback using a locally created toy ZIP/test validation JSONL and label all outputs TOY.

**Phase B (requires explicit user permission):**
- Configure remote VS Code SSH access, inspect real data, run GPU jobs, install global packages, submit model weights, or migrate/upload private data. Ask first. Never guess an SSH password.

**Deliver:** edited files, `git diff`, unit tests and results, first 5 Issues with acceptance criteria, blockers, and next action. No invented training score or successful remote connection.
