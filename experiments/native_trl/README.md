# Native TRL mathematical post-training

The executed training classes are Hugging Face `trl.GRPOTrainer` and `trl.SFTTrainer` from release 1.18.0, commit `480dde905c9137898819b27b6c2c6f9be9f34046`. The installed GRPO trainer, GRPO config and SFT trainer matched the release source SHA-256 values. The mathematical verification package is Hugging Face Math-Verify 0.8.0, commit `68da5f36c72d83e987bda77155c3bb26898913c0`. Its installed parser and grader matched the tagged source. veRL was absent from the campus environment. The earlier fullb candidate was trained with the separate Raschka reproduction. [TRL source](https://github.com/huggingface/trl/tree/480dde905c9137898819b27b6c2c6f9be9f34046) · [Math-Verify source](https://github.com/huggingface/Math-Verify/tree/68da5f36c72d83e987bda77155c3bb26898913c0)

## Reproduce a training arm

Use the course model and a private, writable runspace containing the frozen source manifests. The experiments used Transformers 5.15.0, Torch 2.13.0+cu130, Accelerate 1.16.0, vLLM 0.29.0 and Math-Verify's ANTLR 4.13.2 parser. The private file `release.json` binds `train.jsonl` and `supervised.jsonl` by SHA-256. Both views contain `source`, `canonical`, `question`, `gold` and `relation`. RL also consumes `unit`; SFT additionally consumes the released `rationale`. The public entry parameterizes the private file locations and the two exercised group sizes. The frozen training expressions for each group size were checked against the executed programs. The three scoped reward modules matched their executed source after newline normalization.

```bash
export STA324_BASE="$COURSE_BASE"
export STA324_RUNSPACE="$PRIVATE_RUNSPACE"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
python -Bu experiments/native_trl/train.py sft sft-02
torchrun --standalone --nproc-per-node=1 experiments/native_trl/train.py grpo grpo-02
torchrun --standalone --nproc-per-node=1 experiments/native_trl/train.py grpo grpo8-01 --group-size 8
```

Run each through the existing team GPU lock. Use a new run name to preserve a completed run. `sft-config.json`, `grpo-config.json` and `grpo8-config.json` record complete expanded training arguments, with output locations parameterized. The private copy retains the original commands, configuration, checkpoint directories and costs.

Both arms initialize all 596,049,920 trainable parameters from the original authorized Base. Both create a fresh stock FP32 AdamW optimizer and use BF16 mixed precision. The GRPO arm uses the upstream sequence-normalized `loss_type="grpo"`, beta 0, epsilon 0.2, one policy iteration and native colocated vLLM generation. Five prompts contribute to each optimizer batch, with four online samples per prompt. The first stage uses one full epoch, peak LR 1e-6 and three warmup steps. The SFT arm uses one epoch, peak LR 5e-6, eight examples per effective batch, explicit masked labels and supervised response termination.

## Reward and measurement

The frozen course-side training adapter establishes a final scalar claim and its scope. Math-Verify compares the normalized claimed and reference scalars, with agreement required from exact rational arithmetic and the scoped check. Unsupported claims and truncated outputs abstain. TRL 1.18.0 excludes these rows from the group reward baseline and assigns zero advantage. The original course evaluation scorer remains independent.

Each optimizer step has a measured clipped gradient norm and a measured change in a fixed query projection. Native AdamW can move parameters on a step with no new gradient. Reports distinguish those steps from current-gradient updates. Source-level records tie every generated completion and nonzero advantage to its canonical question, relationship family and optimizer batch.

Three controls apply to the evaluation. Final weights are picked before scoring, all models use the same course template and greedy BF16 protocol, and the training data are isolated from the primary evaluation sources. The previously scored 27-item panel is a separate development regression. One of its historical parent keys overlaps fullb; it is excluded from the primary evidence. The campus evaluation uses vLLM 0.29.0. The official platform specifies 0.31.0. Model weights, data and individual outputs stay in private storage.

## Observed mathematical transfer

All arms used one epoch. The RL pool contained 375 distinct certified source records from 22 relation families, including 126 non-arithmetic problems. Each RL policy generated fresh trajectories for the same prompts. The SFT view contained 189 distinct certified sources with 8,201 supervised response tokens. The SFT and RL views have different content and learning targets.

| Native training run | Optimizer batches | Batches with current gradient and measured projection movement | Mixed-reward sources | Completions with nonzero advantage | Training generation tokens |
|---|---:|---:|---:|---:|---:|
| SFT | 24 | 23 | – | – | – |
| GRPO, four samples | 75 | 21 | 26 | 63 | 273,745 |
| GRPO, eight samples | 75 | 57 | 90 | 278 | 537,807 |

The reference and the SFT policy were independently reloaded alongside the four-sample policy. The initial comparison had 16 arithmetic problems and 21 source-constructed problems. The 24-item confirmation set used new sources across six non-arithmetic relation families. All confirmation questions were answerable and source-constructed. These sets measure limited forms of source transfer.

| Model | Initial comparison, correct / 37 | Natural stops / 37 | Confirmation, correct / 24 | Natural stops / 24 |
|---|---:|---:|---:|---:|
|Base|6|34|2|23|
|fullb|22|37|6|24|
|Native SFT|7|0|–|–|
|Native GRPO, four samples|12|35|2|23|
|Native GRPO, eight samples|–|–|2|21|

The first-stage GRPO result qualified for the preregistered eight-sample experiment. Each independent run used the same order and five questions per optimizer step. The 37-item result informed this decision. The final 24-item panel was frozen before the eight-sample run. The larger group exposed nonzero advantages on 23 non-arithmetic sources, up from six. It produced no net gain over four samples on confirmation and generated 30,188 evaluation tokens against 14,363 for four samples.

On confirmation the eight-sample policy gained 1 answer and lost 5 relative to fullb. Both correct answers of this policy occurred in one relation family. The data support retaining the official fullb champion (46.10%). We did not run the course validation set or change the official selection.

The measured SFT recipe hit the length cap on all 37 initial questions. RFT was not trained in this cycle. More diverse, source-isolated worked solutions are the next discriminating comparison.

[Full-parameter data-centric SFT and RFT results](DATA_CENTRIC.md)
