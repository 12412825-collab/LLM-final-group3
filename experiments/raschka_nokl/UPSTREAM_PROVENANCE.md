# Sebastian Raschka's Chapter 6 No-KL GRPO

This experiment adapts Sebastian Raschka's *Build a Reasoning Model (From Scratch)*, pinned to commit **4a43236459670b92989a5771a9ca31c506ab0c9c**. The policy-gradient method and the Qwen3 implementation are Raschka's work. The included upstream code carries his copyright notice and the complete Apache License 2.0 in [LICENSE-RASCHKA](LICENSE-RASCHKA). [Pinned upstream tree](https://github.com/rasbt/reasoning-from-scratch/tree/4a43236459670b92989a5771a9ca31c506ab0c9c)

## Objective and implementation

For one question, the sampler draws eight responses from the current weights. For response \(i\), let \(r_i\) be its binary outcome and \(T_i\) its sampled continuation tokens, including a sampled end token. The loss is

\[
A_i=\frac{r_i-\bar r}{s(r)+10^{-4}},\qquad
L=-\frac{1}{8}\sum_{i=1}^{8}\operatorname{stopgrad}(A_i)
\sum_{t\in T_i}\log\pi_\theta(t\mid x,t_{<t}).
\]

Here \(s(r)\) is the sample standard deviation, with denominator 7. Each sequence contributes its **sum** of causal log probabilities. The sampler applies temperature and top-p. The differentiable score uses the model's unmodified logits with FP32 log-softmax. The training objective has no reference policy, clipped ratio, KL penalty or length normalization. [Original training script](https://github.com/rasbt/reasoning-from-scratch/blob/4a43236459670b92989a5771a9ca31c506ab0c9c/ch06/02_rlvr_grpo_scripts_intro/rlvr_grpo_original_no_kl.py)

| Where to look | Code retained or adapted |
|---|---|
| [upstream_core.py](upstream_core.py) | Direct extractions of the 0.6B model configuration, full PyTorch Qwen3 model and KV cache from upstream qwen3.py, the nucleus filter from ch04.py and the sequence_logprob function from the Chapter 6 script. The extract omits dataset/model-download utilities. |
| [train.py](train.py) | Adapts the author's batched KV sampler, uses his exact nucleus filter and likelihood; handles both course stop IDs, on-policy group grading, sequential backward, atomic checkpoints, data provenance and cost telemetry. |
| [bridge.py](bridge.py) | Maps all native checkpoint keys to Raschka's model, including q/k normalization and the gate/up/down order. The course checkpoint ties input embedding and output projection; the bridge preserves this shared parameter. Norms train in FP32 and the original implementation's projection/embedding weights train in BF16. AdamW creates its moments using the actual parameter dtype. |
| [test_objective.py](test_objective.py) | Independent cross-entropy comparison for variable-length continuations, equality of group gradients after sequential backward, and the top-p crossing-token check. |

Implementation references are the [Qwen3 model](https://github.com/rasbt/reasoning-from-scratch/blob/4a43236459670b92989a5771a9ca31c506ab0c9c/reasoning_from_scratch/qwen3.py), [top-p filter](https://github.com/rasbt/reasoning-from-scratch/blob/4a43236459670b92989a5771a9ca31c506ab0c9c/reasoning_from_scratch/ch04.py), [batched sampler](https://github.com/rasbt/reasoning-from-scratch/blob/4a43236459670b92989a5771a9ca31c506ab0c9c/ch06/02_rlvr_grpo_scripts_intro/rlvr_grpo_original_no_kl_batched.py) and [original grader and prompt](https://github.com/rasbt/reasoning-from-scratch/blob/4a43236459670b92989a5771a9ca31c506ab0c9c/reasoning_from_scratch/ch03.py).

## Author experiment and course adaptation

| Setting | Author's Chapter 6 experiment | STA324 run |
|---|---|---|
| Initialization | Qwen3-0.6B-Base, author's checkpoint format | Course-issued Qwen3-0.6B-Base only, verified at load |
| Training questions | 12,000 MATH questions disjoint from MATH-500 | Frozen, source-verified course 100K derivatives; train partition only |
| Prompt | Author's direct helpful-math-assistant instruction and boxed answer | Course's exact locally supplied chat template and the original training question |
| Sampling | Eight trajectories, temperature 0.8, top-p 0.9, max 512 generated tokens, seed 42 | Same settings. Batched trajectories terminate at either official stop and include the sampled stop in the likelihood. |
| Optimization | Full-parameter AdamW, LR 1e-5, default betas (0.9, 0.999), epsilon 1e-8, weight decay 0.01, global grad-norm clip 1.0 | Same. One optimizer step after eight sequential backward contributions bounds activation memory. |
| Outcome | Last boxed expression and author's mathematical equivalence grader; missing box gives zero | Frozen exact-scalar course training contract. Confirmed task failures, unsupported outputs, uncertain cases and truncation are recorded separately. Any unknown skips the group. Full dependence is in reward.py. |
| Uniform groups | The default code calls AdamW even on zero coefficient groups. The optional skip-zero-advantage flag skips such calls. | Selects upstream's skip behavior. Attempts, uniform groups, actual optimizer calls and effective updates have separate counts. |
| Checkpoint | Weights every 50 attempted groups | First effective update, attempted groups 10, 25, 50 and any later authorized endpoint. Step 0 references the pinned original weights. Each saved checkpoint includes HF weights, tokenizer, config, optimizer and RNG state. |
| Evaluation | The results table uses greedy MATH-500 evaluation with a 2,048-new-token limit | Frozen course prompt, greedy, BF16, 9,012 total tokens and historical course scorer. Private development panels provide paired checks. |

The author's results table reports **15.2%** for Base and **47.4% / 44.0%** after 50 / 100 steps on MATH-500. The No-KL rows list average generated lengths of 586.11 and 555.95. These are results on a different dataset and evaluation budget. The numeric CSV supplied with the pinned revision contains 258 attempt rows. The README describes the example log as run with a 2,048-token training cap. Sixteen of the first fifty rows of that log have mean rewards strictly between zero and one. This separate log cannot establish the number of mixed groups in the published 512-cap accuracy experiment. [Chapter 6 results](https://github.com/rasbt/reasoning-from-scratch/tree/4a43236459670b92989a5771a9ca31c506ab0c9c/ch06/02_rlvr_grpo_scripts_intro) · [Numeric log](https://github.com/rasbt/reasoning-from-scratch/blob/4a43236459670b92989a5771a9ca31c506ab0c9c/ch06/02_rlvr_grpo_scripts_intro/logs/rlvr_grpo_original_no_kl_metrics.csv)

The course adaptation was developed from a blob-filtered sparse checkout containing the designated code, documentation, numeric metrics and license. All model loads use local paths. The course grader stays separate from the training outcome contract. The adapter exports the course HF layout and checks a fixed, non-course probe against Transformers, including input IDs, output logits, first token and the continuation log probability.

## Run

Use the authorized course GPU scheduler and its shared lock to invoke this entry point. All path variables below refer to private, local-to-server artifacts. Set the hashes from independent frozen manifests.

~~~sh
python experiments/raschka_nokl/train.py --model "$COURSE_BASE" --model-sha256 "$BASE_SHA" \
  --template-sha256 "$TEMPLATE_SHA" --pool "$FROZEN_POOL" \
  --pool-sha256 "$POOL_SHA" --output "$NEW_PRIVATE_RUN" --attempts 50
~~~

To resume, supply a completed checkpoint directory with --resume and a fresh output directory. The loader checks model, optimizer, pool, template, trainer and reward identities. Attempt 51 consumes the next frozen question when continuing past 50. A partial checkpoint directory is deliberately excluded from resumption.
