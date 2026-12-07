## Broad continuation from the incumbent

`train_broad.py` uses the same course prompt construction, native TRL SFTTrainer and update monitor as `train.py`. It uses a fresh FP32 fused AdamW optimizer with BF16 mixed precision and completion-only loss. `f0.json` gives the one-pass schedule. Each saved checkpoint includes optimizer, scheduler, RNG and Trainer state. The next segment restores that state under the original total-step schedule. The exposure trace records the actual data order across those segment boundaries.

Use the existing campus native TRL environment, including its pinned Math-Verify package. If that package lives in the existing private native runner package directory, export that directory on PYTHONPATH before running these commands. Keep the snapshot on LF line endings when moving the shell entry from Windows.

The training release, incumbent HF export, course Base tokenizer, frozen panel evaluator, frozen course evaluator and team scheduler are supplied by the private campus run directory. The release manifest and the files it identifies must be immutable. `inputs.sh` sets `RUN_ID`, `STA324_BASE`, `FULLB`, `FULLB_SHA`, `PANEL_EVALUATOR`, `COURSE_EVALUATOR`, `MANAGER`, `GPU_BUDGET` and `DEADLINE_EPOCH`. The same run directory contains `f0.json`, the existing `scheduled.sh`, `data/release.json`, `data/supervised.jsonl`, `data/evaluation.jsonl` and the verified `observations/fullb-0`.

```bash
bash experiments/native_trl/run_broad.sh preflight "$RUN"
bash experiments/native_trl/run_broad.sh arm "$RUN" f0
bash experiments/native_trl/run_broad.sh course "$RUN"
```

The arm command alternates native training, CPU BF16 export and independent course generation at the designated steps. The development and regression rows determine early stopping and selection. The previously opened public validation set runs once, after the selection receipt binds one eligible export. Any authorized second arm uses `f1.json` in the same run and completes before `course`. Actual row traces, complete models, restoration files and raw results stay in private storage.
