# Post-training architecture and measured baseline

## Evidence from the original scorer

The course benchmark below is the team's BF16/vLLM replay with the frozen template, 9,012-token cap and one direct generation. All scores are LOCAL_METRIC. The D0 column uses the original 192-update export. Both evaluators replayed its existing raw output. No new 1,000-question generation ran for this project.

| Checkpoint | Fixed D0 dev | Dev stops / 48 | Course correct / 1,000 | Course extraction failures | Course cap hits | Output tokens | Generation seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched Base | 21 | 46 | 234 | 469 | 31 | 485,782 | 287.62 |
| D0, original template target, 192 updates at 1e-4 | 36 | 0 | 70 | 1 | 1,000 | 9,012,000 | 4,240.00 |
| D0, original template target, 20 updates at 2e-5 | 18 | 0 | unmeasured | — | — | — | — |
| D0, stop-set target, 20 updates at 2e-5 | 23 | 48 | 67 | 0 | 0 | 7,658 | 1.82 |

On the 1,000 paired rows the original D0 gained 47 and lost 211 relative to Base. The stop-set run gained 39 and lost 206. All three scored 0/130 on underdetermined questions. The original D0 already exhibited a large transfer deficit. The comparison of 70 with 67 changes LR, update count and termination target simultaneously. The course-level causal contribution of each remains unidentified.

The original D0 supervised all 3,072 actual assistant turn endings. A replay of 133 supervised tokens matched native and independently shifted loss within 1.1e-7. Unmerged and merged versions both failed to terminate on the same four sampled prompts. In four held-out reference prefixes, the target-specific EOS NLL improved (16.84 to 7.77) while the probability of the alternate legal stop collapsed. The matched 20-step objective change repaired stopping on the 48-item arithmetic dev. The 1,000-item results establish a separate mathematical capability regression. The original D0 checkpoint, stop-repaired checkpoint and frozen local scorer remain available.

## SFT signal, budgets and trajectories

Use `scripts/sc_train.py train` with the original approved model, tokenizer, chat template and release. `--audit-loss` sums causally aligned token counts and NLL by reasoning, answer, format and termination. Inspect sequence masks, dropped overlength rows and effective supervision coverage. Masked prompt/padding have zero contribution. `--end-supervision template` uses native cross entropy. `dual-stop` replaces only supervised turn-end loss with `-log(p(151643)+p(151645))`. The inputs, labels, causal shift and denominator are identical.

In a two-example real D0 CPU check both arms used 14 supervised tokens. Native loss was 3.679574 and the stop-set objective was 1.213335 on identical logits. One in-memory all-linear update had pre-clip gradient norm 21.9541 and parameter delta L2 0.066284. This validates the implementation. It measures no held-out accuracy gain.

`--stop-probe-limit N --stop-probe-max-new-tokens C --checkpoint-step K --audit-update-step K` records Base, the requested checkpoints and the final state on a fixed dev prefix. The trace separates probability after a teacher-forced reference from probability at the model's first closed answer, with the latter missing when there is no closed answer. Store original IDs, completion, original scores, dev false refusals, finish reasons, continuation, elapsed time, step/gradient and artifact hashes in private output. On one real dev item the teacher probability went from 85.55% to 90.53% over two in-memory updates and all three generations reached the 32-token cap. A synthetic tiny Qwen run produced identical final weights with and without the probes.

The committed `config/sc_solo_paired.json` selects 2e-5 for the first all-linear LoRA arm, rank 32, alpha 64, dropout 0.05, accumulation 2, seed 42. The full SFT alternative uses the same runner with `--experiment SC-F-b`. The data modes are `--solo-variant d1-short|d2-compact|mixed`. The first experiment is the paired short/CoT comparison. No sweep is scheduled.

| Solo v1 plan | D1 short | D2 compact |
| --- | ---: | ---: |
| Same single exposure to each of 10 questions, 5 updates | 89 supervised tokens | 1,786 supervised tokens |
| Exactly 3,320 supervised tokens, whole examples | 373 exposures, 187 updates | 18 exposures, 9 updates |

The exact budget is the first common whole-example prefix sum in the preset shuffled streams after at least one full pass per view, searched up to 6,000 tokens. The final config has zero token tolerance. Token-matched D1 repeatedly exposes ten source questions. A score difference cannot be attributed solely to reasoning supervision across these two budgets. Prefer the one-pass views for a first bounded comparison. Use the same initialization, end target, seed and frozen evaluation panel in each pair.

Run from the personal source root. The shell variables below refer to private, verified data and fresh output directories. With Git unavailable on campus, package committed runtime sources locally via `python -m sta324.sc_source pack --repo . --output "$NEW_BUNDLE"` and run `python -m sta324.sc_source verify --repo .` after transport.

```bash
export PYTHONPATH="$PWD/src"
common=(--data-kind solo --prepared "$SOLO" --expected-prepared-sha256 "$SOLO_SHA"
  --frozen-dev-root "$D0" --course-approval "$DATA_APPROVAL" --model-approval "$MODEL_APPROVAL"
  --model-dir "$BASE" --template "$TEMPLATE" --config config/sc_solo_paired.json
  --device cuda --precision bf16 --experiment SC-L32-a --end-supervision dual-stop)
python scripts/sc_train.py train "${common[@]}" --plan-only --profile --solo-variant d2-compact --output "$NEW_PLAN"
```

For the matched short plan select `d1-short`. Removing `--profile` selects the exact token-budget plan. For an authorized one-pass training job remove `--plan-only`, choose a fresh private output, and add `--audit-loss --audit-update-step 1 --checkpoint-step 2 --stop-probe-limit 4 --base-dev`. A full comparison uses an application dev once delivered. D0 arithmetic dev is available for regression checks.

## Solo Data v1 interface and evaluation tiers

The frozen release manifest SHA-256 is `a4fbdf3f5d5af661c69dad324e18aafef8abca910778249335d95236349f14ab`. The course release provides 10 paired training questions, 2 short-only rows and 266 quarantined candidates. Paired arms exclude the short-only rows. The rollout adapter currently accepts 8 exact scalar paired training questions. The other 2 have ordered-tuple answers. The loader binds the release, original archive, views, groups, WARC lineage, protection paths and collator audit. Re-encoding both supervised views matched all released labels. Optimization additionally requires the exact tokenizer and template bytes. The local model mirror has one tokenizer configuration mismatch; the school model matches the release. New source-isolated application, relation and answerability dev sets are pending.

- Frozen D0 internal dev, 48 questions. Use `scripts/sc_panel.py --tier d0` with the D0 prepared directory, course/model approvals, local Base, template, fresh output and optional independently reloaded candidate. `python -m sta324.sc_regression --tier d0 --base "$BASE_PANEL" --candidate "$CANDIDATE_PANEL" --output "$NEW_PAIR"` verifies both manifests and compares per-item results.
- Future `application`, `relation` and `answerability` tiers use a producer-issued evaluation-only manifest plus its independently recorded digest. This is a proposed evaluation interface, separate from the current Solo train-release schema. The manifest declares `tier`, `usage=internal-evaluation-only`, `course_validation_input=false`, approved `archive_sha256`, eligible `training_manifest_sha256` list, and `files` mapping the two names below to their SHA-256. `items.jsonl` needs `id,question,answer,source_doc_id,cluster_id,category,split=dev`; paired tiers additionally need `pair_id`. `train-registry.jsonl` contains `id,question,source_doc_id,cluster_id` for every training release covered by the producer. Keep D0 train disjoint; answerability pairs need one literal None and one answerable variant. For a rollout-trained Solo candidate on D0, supply its pinned training directory via `--training-release` so exclusion can be rechecked. The paired output reports both-members-correct in addition to row-level transitions.
- Course 1,000. Use the established `sta324.generate_vllm` with `--audit-output` at a stage checkpoint. Replay existing complete outputs with `python -m sta324.sc_regression --tier course-1000 --base "$BASE_PREFIX" --candidate "$CANDIDATE_PREFIX" --course-validation "$VALIDATION" --output "$NEW_PAIR"`. Prefixes name each `.jsonl/.raw.jsonl/.generation.json` triplet without its suffix. The original scorer supplies accuracy. Results include answerable and underdetermined totals, extraction failures, false refusals, output lengths, costs and question-level gains/losses. Use internal dev for routine selection.

## Rollouts, RFT and GRPO

Collect private training-only output with the course template. The same verified, raw prompt/completion pipeline and sampling accounting serve rejection fine-tuning and online TRL GRPO. Source and checkpoint identities, raw IDs and text, seed, stopping, token count, extraction, verifier outcomes and review state are auditable. Reservations precede generation. Interrupted work retains a conservative charge. Completed samples are replayable without generating tokens. A failed or quarantined attempt consumes sampling budget and supplies no mathematical reward. A separate reviewer approves a correct reasoning trace by its exact digest before RFT.

```bash
python scripts/sc_posttrain.py collect --source d0 --prepared "$D0" --approval "$DATA_APPROVAL" \
  --checkpoint-kind base --model-dir "$BASE" --model-approval "$MODEL_APPROVAL" --template "$TEMPLATE" \
  --questions 4 --seed 42 --attempts 4 --max-tokens 128 --token-budget 2048 --output "$NEW_ROLLOUT"
```

The D0 pool is diagnostic-only. For a qualified Solo pilot use `--source solo --prepared "$SOLO" --pool-manifest-sha256 "$SOLO_SHA"`. Choose the same parent checkpoint and fixed training cohort for offline diagnostics and its corresponding RL run. Run `reward` with the same source, model and question count plus `--rollouts "$ROLLOUT" --reward-ledger "$NEW_LEDGER"`. The local course scorer and offline verifier have independent fields. Only a verifiable mathematical outcome yields 1 or 0. Log abstentions, multiple final claims, verifier failures, missing outputs, truncation and legal literal None separately.

| Control | Initialization and budget |
| --- | --- |
| CoT SFT | Approved Base, published D2, then fixed dev and checkpoint trajectory. |
| Direct GRPO | Approved Base, alone on the assigned GPU. Only proceed on a qualified training pool after a mixed-reward diagnostic. |
| CoT SFT followed by GRPO | Same pool, generation budget, training configuration and dev as direct GRPO. Bind the independent SFT export and producer manifest. |
| Continued SFT versus RFT | Start both arms at the identical selected SFT. Bind the same reviewed source questions. Report actual exposures, supervised tokens and GPU time for each. |

The primary framework is TRL 1.18.0. Explicit configuration uses `--loss-type grpo`, group-normalized binary mathematical reward, beta 0, one on-policy iteration and a single concurrent group. A first qualified pilot can use `--max-updates 4 --generations 4 --max-tokens 128 --token-budget 2048`. The hard ceiling is 20 updates and an explicit token cap. An online group with an unverifiable completion is quarantined before an update. A format-only success, homogeneous groups, missing trusted data or capability regression are reasons to stop. Use the independent internal application dev to decide whether to promote a candidate to course validation.

## Measured rollout and integration checks

The assigned RTX 5090 generated 16 Base completions on four authenticated D0 training questions with zero optimizer updates. Four attempts per question used 1,090 of 2,048 allowed tokens. Thirteen met EOS and three reached the 128-token cap. The successful collection process took 26.33 seconds including load and startup. An earlier invocation failed before generating a token because this campus Transformers version rejects an obsolete generation keyword. The failed reservation and its log were preserved separately. The successful raw ledger SHA-256 is `053a3b8c44df06f7e221511a34ccd339c742e4b1f465cbf88c2bf9418ec9424a`.

Offline replay first exposed a parser blind spot for terminal inline boxed scalars. The revised general rule was tested with independent synthetic scopes, conflicts and trailing text. Replaying the same 16 original samples produced three verified correct, three verified wrong, seven with no supported terminal claim and three quarantined truncations. The course scorer matched the final value on two truncated outputs. The training verifier keeps these observations separate. One question had both observed reward levels among the judged attempts. The other three groups each had at least one unjudged output. Zero of four groups had all four completions judgeable. No group met the online GRPO admission conditions. This is diagnostic evidence on the inspected D0 cohort. It supplies neither an independent estimate of verifier recall nor a capability estimate for application problems.

A separate synthetic integration test exercised the real campus TRL 1.18 GRPOTrainer on CPU with a tiny random Qwen model. One complete group yielded rewards 1 and 0, finite centered first-step loss 0, gradient norm 0.7171 and a maximum parameter change of 0.00100005 across 14 changed tensors. Both responses stopped at EOS. The mask and SQLite ledger accounted for 20 generated tokens out of 32 allowed. The model consumed 170 prompt and 20 completion tokens. GPU training and model improvement for a course RFT/GRPO candidate remain unmeasured.

`scripts/sc_posttrain.py rft` and `continue-sft` use the same selected parent, pinned reviewed decisions, question order, rank, LR, seed, update cap and conservative token budget. The latter substitutes the published source CoT/short view. Their per-step receipts report the actual supervised-token difference. Pilot bounds do not guarantee identical actual token counts.

See [implementation provenance](POSTTRAINING_SOURCES.md) for all referenced projects. Real training or policy improvement for the new Solo SFT/RFT/GRPO arms has not been measured.
