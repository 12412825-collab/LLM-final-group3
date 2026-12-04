# Training-side outcome recovery

`recovery_train.py` continues a native Raschka checkpoint with full-parameter AdamW and the existing sequence log-probability objective. Eight online samples per prompt form four disjoint two-sample groups. Pair membership is fixed before sampling. Only a pair with one confirmed positive and one confirmed zero contributes. Accepted pairs keep their original lane indices. Two distinct contributing prompts accumulate gradients under the same policy with equal weight per prompt, then equal weight per accepted pair within that prompt. The last pending prompt is flushed at the end of the frozen queue. Rollouts, group decisions and optimizer steps have separate private records.

The training reward consumes a source-certified exact scalar and its target unit. The outcome extractor locates a terminal claim before comparing it with the reference. Newly recovered claims also require agreement with the existing independent terminal grammar. A scope check quarantines explicit changes to the target or its units on both previous and newly recovered decisions. Truncation and unresolved claims retain the unknown state. The independent grammar is reproduced byte-for-byte from the earlier project artifact, SHA-256 `3269e3a1b1941658618538b6cca63d4acdbd38664672d8c3e6c2077ec3f79cb9`. The online reward uses this project's implementation. The published upstream extractor was executed separately for comparison. [verl's pinned DAPO reward](https://github.com/verl-project/verl/blob/3255f6b1b1fc978be03e8598bc48f4f48d714be0/verl/utils/reward_score/math_dapo.py)

The direct arm uses the parent optimizer. The master arm starts from the same forward parameters and Adam moments, converts optimizer arithmetic to FP32, and projects the master weights into the original forward dtypes after each update. Its resume state contains the FP32 weights, both moments, parameter names and step counters. The loader checks the projection against the model export.

## Reproduce a private run

Use a private working directory and the original LF source bytes. Set `NATIVE` to this experiment directory, `PARENT` to the authorized native checkpoint, `PARENT_POOL` to its authenticated question queue, `COURSE_BASE` to the permitted base, and `OUTPUT` to a new private directory. The private next-stage queue must include the consumed prefix exactly. Place the queue in `$RUNSPACE/data/pool.jsonl`. Use a separate plan and output directory for each precision arm. The run plan pins all six reward and training modules. In the native signature, `training_reward` identifies the active scope guard and `plan` binds its dependencies.

```sh
cp "$NATIVE"/{freeze_plan,recovery_train,precision_master,reward_recovery,reward_verified,reward_scoped,independent_terminal_oracle}.py "$RUNSPACE/"
PARENT_SHA=$(sha256sum "$PARENT/manifest.json" | cut -d' ' -f1)
python "$RUNSPACE/freeze_plan.py" experiment "$PARENT" "$PARENT_SHA" pool.jsonl master
python "$RUNSPACE/recovery_train.py" --native "$NATIVE" --base "$COURSE_BASE" \
  --parent "$PARENT" --parent-pool "$PARENT_POOL" --pool "$RUNSPACE/data/pool.jsonl" \
  --output "$OUTPUT" --plan "$RUNSPACE/plans/experiment.json"
```

In the matched direct arm pass `direct` as the final argument to the plan builder. Compare independent reloads using the same inputs and frozen course scoring entry point. The planned experiment chooses precision from the fixed regression panel and evaluates the continuation on a separately frozen source panel. The outcomes below concern training-side observations.

## Lower learning rate control

`prepare_low_lr.py` applies the stored two-hunk patch to an exact copy of the matched trainer. It accepts a frozen FP32-master plan, preserves its queue and parent checkpoint bindings and writes the new plan and runtime into a fresh private directory. Historical plan and output directories retain their contents.

```sh
python "$NATIVE/prepare_low_lr.py" --base-plan "$MATCHED_PLAN" \
  --name low_lr --output "$NEW_RUNTIME"
python "$NEW_RUNTIME/recovery_train.py" --native "$NATIVE" --base "$COURSE_BASE" \
  --parent "$PARENT" --parent-pool "$PARENT_POOL" --pool "$QUEUE" \
  --plan "$NEW_RUNTIME/plan.json" --output "$NEW_TRAIN_OUTPUT"
```

The matched trainer SHA-256 is `02d48db65152c383ec35f2c69500b319bfe461a64c53bfd2ea8b58c2401581d5`. The reconstructed lower-rate trainer SHA-256 is `15410ae9dc53f2755cfe951f30405578553285642c24a5233195582a5c6bb749`. The control restores the same model, masters, first and second moments, step counters and RNG state, then uses a prospective AdamW learning rate of `2.5e-6`. The preflight signature records the incoming and outgoing rates. The optimizer smoke check exercises the signed trainer's actual state-restore block.

## Precision diagnostic and reward validation

Three archived gradients reproduced every parameter of the original direct-optimization result. With those gradients fixed, the direct optimizer had changed 23,535,850 parameters from the common start after the third step. FP32 masters with a projection each step changed 50,762,388. The FP32 counterfactual used the original policy's gradients after the first step, so the two trajectories require a separate online comparison for mathematical transfer.

On 184 previously held-out real training-side outputs, the historical reward scored 38. The two-checker reward scored 76. The scope guard retained 74 after quarantining two earlier zero rewards. A separate set of 184 controlled output perturbations exposed 115 wrong rewards from changes of unit or objective. The scope guard quarantined all 115. These checks cover known perturbations. Most natural outputs lack an independently certified semantic label.

## Online learning and transfer

The first two arms started from the same five-update fullb checkpoint and independently generated eight on-policy completions for each of the same 38 sources. The two continuations both started from the resulting 14-update FP32-master checkpoint, each using the same 30 new sources once.

| Online arm | New optimizer steps | Trajectories used / sampled | Pairs with a confirmed correct and wrong mathematical answer | Prior 37 correct |
|---|---:|---:|---:|---:|
| FP32 masters, first 38 | 9 | 48 / 304 | 21 | 20 |
| Direct AdamW, first 38 | 5 | 22 / 304 | 10 | 20 |
| FP32 masters, new 30 at 1e-5 | 4 | 18 / 240 | 7 | 13 |
| FP32 masters, same new 30 at 2.5e-6 | 5 | 20 / 240 | 9 | 20 |

Across the four arms, 108 of 1,088 trajectories contributed to the loss. Of 54 mixed pairs, 47 paired a verified correct mathematical answer with a verified wrong mathematical answer. The other seven supplied a zero reward for a format or length outcome. After deduplication across arms, 30 of 68 independent sources contributed a gradient and 26 supplied a correct–wrong mathematical pair. The six relations with measured gradients were share after a withdrawal, balance after a percentage allocation, distance from a rate with unit conversion, proportional travel time, minimum total satisfying a ratio, and the ratio of unused to used supply. The arm-level updates belong to separate model lineages.

Relative to fullb on the prior 37, continuing at 1e-5 gained one correct answer and lost eight. It stopped naturally on 32/37. The lower-rate control recovered 20/37 correct, with 34 natural stops, below the preregistered minimum of 36. The separate 24-source extension remained unused.

The single selected challenger was the independently reloaded FP32-master checkpoint after the first 38 sources (14 cumulative updates). On the fresh source-isolated panel it and fullb answered the same 7/13 correctly, with zero gains and zero losses. The challenger stopped naturally on 12/13 versus 11/13 for fullb, had one extraction failure versus two, and generated 10,685 tokens versus 20,265. These 13 answerable questions were source-constructed. The comparison found a generation-cost improvement on this panel and no mathematical accuracy gain. Fullb remains the official 46.10% champion. No new full course evaluation or platform submission was made.

Online generation used 283,018 training tokens. Recorded GPU use was 71 seconds for the precision replay, 1,451 seconds for the four training arms and 526 seconds for development evaluation, totaling 2,048 seconds.
