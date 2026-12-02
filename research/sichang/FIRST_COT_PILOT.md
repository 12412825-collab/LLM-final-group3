# First paired short-answer and Compact CoT pilot

## Measured result

On the frozen 48-question internal arithmetic regression set, Base solved 21, the short-answer candidate solved 39 and the Compact CoT candidate solved 23. Both independent training runs finished with exit code zero. Each saved a step-2 checkpoint and a final merged model, passed export integrity checks and reproduced the expected logits and a generation in a fresh CPU process. These are familiar arithmetic inputs. Application-problem generalization remains unmeasured.

### Same question exposure

Each run started from the same approved Qwen3-0.6B-Base, using the course template, both legal stops, all-linear LoRA with rank 32, alpha 64 and dropout 0.05, LR 2e-5, seed 42, microbatch 1 and accumulation 2. The arms saw the same ten verified Solo v1 training questions once in the same order. Both completed five optimizer updates. They differ in target length: 89 supervised tokens for short answers and 1,786 for Compact CoT. Two matched Base evaluations produced byte-identical predictions.

| Fixed internal regression | Base | D1 short | D2 Compact CoT |
| --- | ---: | ---: | ---: |
| Correct / 48 | 21 | 39 | 23 |
| Incorrect after extraction | 7 | 6 | 17 |
| Extraction failures | 20 | 3 | 8 |
| Natural stops / 512-token caps | 46 / 2 | 47 / 1 | 21 / 27 |
| Median generated tokens | 66.5 | 63.5 | 512 |
| Generated tokens | 4,435 | 3,812 | 15,414 |
| Generation seconds | 80.21 | 66.25 | 265.71 |
| Correct among the 25 extractable by all three | 18 | 21 | 13 |

D1 alone solved 17 of the D1–D2 pairs, D2 alone solved one, both solved 22 and neither solved eight. Of D1's 17 wins, D2 yielded an extractable wrong answer on 12 and failed extraction on five. E2 reached the ceiling even on seven correctly scored answers. For D2, the median visible suffix after the first closed answer box was 1,678 characters among generations that closed a box. D1's corresponding median was one. Four familiar checkpoint probes did not reproduce the full 48-question pattern.

| Training measurement | D1 | D2 |
| --- | ---: | ---: |
| Reasoning / answer / stop labels | 0 / 79 / 10 | 1,697 / 79 / 10 |
| Mean target NLL, reasoning / answer / dual stop | n/a / 1.7510 / 0.3640 | 0.2825 / 1.4459 / 0.1139 |
| First-step gradient norm before clipping | 19.4494 | 2.4811 |
| First-step parameter update norm | 0.066278 | 0.066288 |
| Peak allocated GPU GiB | 3.13 | 3.71 |
| Training seconds including checkpoint callbacks | 12.05 | 11.73 |
| Training seconds excluding checkpoint callbacks | 2.78 | 2.72 |
| Fresh-process maximum absolute logit difference | 4.58e-5 | 4.20e-5 |

Both answer targets contain 36 wrapper-only tokens, 39 numeric-value-only tokens and four crossing that boundary. The combined answer loss cannot establish which class contributed most to the update. D2 has lower teacher-forced stop loss and more free-running caps. Matching first-step update norms also leaves open how the two objectives changed later generation. D1's median length is close to Base on this panel; conclusions about excessive brevity on application questions require a source-isolated panel.

### Historical course transfer

Paired replay of the saved 1,000-row local course-protocol predictions gives Base 234, original D0 70 and stop-repaired D0 67. Each scored zero on the 130 underdetermined questions. Against Base, original D0 gained 47 and lost 211. The original D0 hit the cap on every row; the repaired D0 stopped on every row. The original candidate exhibited the transfer loss before the stop repair. Multiple training factors varied and these observations do not identify their individual effects. The new pilot used zero course-validation generations.

## Reward recovery and independent check

The archived 16 Base completions initially yielded 3 positive, 3 negative, 7 unsupported and 3 truncated. All seven unsupported completions had an interpretable unique endpoint under source-backed review. The frozen v5 extractor recovered four correct and one wrong terminal claim. Two completions with substantive trailing text or a calculation without an explicit final claim remained unassigned. One former negative was qualified as approximate and returned to quarantine. All three truncated attempts stayed unassigned. The total is 7 positive, 3 negative and 6 unassigned, with two partially scored mixed groups and zero fully scored groups.

Only the offline verifier changes. Explicit signed, fractional, decimal and percent forms use exact values; ordered pairs preserve position and type. Conflict, uncertain references, unsupported semantics, inexact qualifiers, absent answers and truncation can all abstain. A complete answerless trajectory has no automatic negative policy. Independent synthetic cases exercise equality and inequality, reversed pairs, conflicting claims, approximations and malformed forms. Real held-out answers in this sprint were scalar.

For the previously unseen reward-validation cohort, Base sampled four completions per Solo v1 scalar training question. Eight IDs cover seven distinct stems. The experiment froze the question pool, seed 42, temperature 0.7, top-p 0.95 and cap 256 before generation. The original collector kept its initial telemetry; the separately frozen v5 verifier replayed the same ledger. A separate agent derived the references from training sources before sampling, then assessed the raw completions without verifier decisions. It was a single-agent review.

| New Base rollout | Result |
| --- | ---: |
| Completed attempts / distinct token sequences | 32 / 32 |
| Actual / allocated generation tokens | 5,919 / 8,192 |
| Collection seconds including initialization | 106.127 |
| Natural stops at or before 128 / after 128 | 8 / 13 |
| Truncated at 256 | 11 |
| v5 positive / negative / unassigned | 5 / 4 / 23 |
| Complete mixed / complete all-correct / complete all-wrong groups (v5) | 0 / 0 / 0 |
| Partially scored groups with both rewards | 1 |
| Blind review correct / wrong / unresolved | 10 / 10 / 12 |
| Blind rationale sound / flawed / indeterminate | 12 / 16 / 4 |
| Blind review complete mixed / all-correct / all-wrong groups | 1 / 1 / 1 |

Every one of the nine assigned rewards agreed with the independent review. The verifier covered 9/32 attempts (28.1%) and 9/20 independently decidable attempts (45%). Among abstentions the review found five correct, six wrong, eleven truncated and one conflicting completion. All five automatic positives had an independently sound rationale. Across all attempts, nine had both a correct endpoint and sound reasoning. Three capped completions had a clear correct intermediate endpoint and stayed ineligible. Only one length-budget arm ran. Per-question generated token totals in frozen order were 702, 523, 700, 1,024, 889, 600, 928 and 553; per-question latency was not instrumented.

## Decision and handoff

Keep D1 as the arithmetic regression control. Both SFT paths and model exports are operational. Expanding D1 or D2 to a formal run awaits a larger certified paired release and a fresh source-isolated application dev. The next controlled hypothesis is that shorter source-verified rationales reduce post-answer continuation. Compare original and shortened derivations on identical paired questions with identical update settings; measure correctness on the independent application dev alongside suffix length and arithmetic regression. The current runs do not establish a causal effect of reasoning length.

Defer RFT and GRPO. With zero fully machine-scored mixed groups, the frozen Solo v1 pool does not support this project's GRPO pilot. The next verifier improvement can target semantically unambiguous endpoints across wording or units, with separate development examples and a fresh holdout before activation. Leave these completed holdout scores frozen. No RL updates, official full rerun, model submission or external data transfer were performed in the pilot.

The Data v2 handoff requests more source-verified short/CoT pairs, source- and near-duplicate-isolated application dev, independent relation changes, answerable/underdetermined pairs, typed exact scalars and ordered pairs, and target-token and relation distributions. Preserve source evidence, identical question/group IDs across supervision views, manifest, tokenizer and template hashes, and split isolation.
