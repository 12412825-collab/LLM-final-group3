# Course rules (source: STA324 Lecture 10, 2026-11-20)

- Only specified base model `Qwen3-0.6B-Base`; it can be used for allowed data synthesis.
- Allowed training data source: **course-provided 100K subset of Nemotron-CC-Math-v1**. Cleaning, deduplication, QA/CoT construction permitted only from this subset. Any SFT/preference/synthetic training samples must be derived from that subset.
- Training methods / loss changes permitted. Do not interpret this as permission to add outside training data or other pretrained model knowledge.
- Final inference: **one model generating directly** with provided Chat Template, generally ≤ 9012 generated tokens; no external models, retrieval, search, calculators, code execution, or other external tools.
- Official leaderboard during course: validation; final result determined by hidden test rank. Both official validation and test must beat original Base to count as valid (per slides).
- Do not probe hidden tests, misrepresent model provenance, or submit inconsistent weights.
- Validation `valid_1000` is evaluation only; never use its text or answers to train or synthesize training samples.
- If slides and latest Blackboard rules differ, stop and reconcile with TA before altering formal submission flow.

## Audit status

Keep current asset paths and authentication details in the authorized local environment. Archive readability and record count establish structure. Verify training provenance against the course-issued original or its course-supplied checksum. See the [execution runbook](RUNNERS.md) and [Issue acceptance criteria](FIRST_ISSUES.md).
