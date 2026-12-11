# STA324 Group 3 H-line

H-line tests learning rates from the same native step-16 Mao V4 GRPO checkpoint. See the [measured H1 results](H1_RESULTS.md), [H2 expansion results](H2_EXPANSION_RESULTS.md), [H2 travel pilot](H2_TRAVEL_RESULTS.md), [search plan](HYPERPARAMETER_SEARCH_PLAN.md), [history matrix](HISTORY_CONFIG_MATRIX.md), [evaluation protocol](H_LINE_EVALUATION.md) and [literature notes](LITERATURE_NOTES.md).

## Reproduce H1 in the course environment

1. Copy the native step-16 checkpoint and its matching frozen training release into a common private input root, preserving their directory names. Check the native model, optimizer, scheduler/RNG, cursor, and frozen batch identities with `audit_parent.py`. Use its `--help` for input bindings.
2. Call `python stage_h1.py CAMPAIGN_CODE NEW_ADAPTED_CODE` with the pinned Mao V4 campaign code directory. The staging script validates the existing runner digest and adds H1-specific hooks in the new directory.
3. Call `bash run_h1.sh config ARM RUN INPUTS ADAPTED_CODE VENV_PYTHON COST_WRAPPER B_READY REWARD_ADAPTER SCORER SFT_PARENT JOB_ID`. Treat the expanded config as private. Compare arms with only learning rate and arm output directory varying.
4. After the shared card handoff, call the same command in `start` mode. The existing course wrapper acquires the lock, verifies card ownership and records GPU costs. The adapted worker restores the verified native parent and checks the optimizer and scheduler rates before stepping. Each attempt uses a unique run and job ID.
5. Inspect `run/native/outer-*.jsonl`, `run/native/generations-*.jsonl` and native checkpoint receipts. `report_h1.py` generates private per-arm CSV, charge records, and an aggregate HTML report. Pass all exact attempt IDs, including failed jobs, with `--job`. The paired evaluation uses `h1_development.sh` and `pair_development.py`.

The native checkpoint adapter and reporting tools require the existing course assets and environment. Keep all course inputs, predictions, weight artifacts, native state, expanded private configs and raw logs in authorized private storage.
