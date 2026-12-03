# Course transfer from Raschka's No-KL GRPO

The checkpoint saved after ten attempted groups scored **432 out of 1,000** under the frozen campus protocol. Fresh runs of N1-control and the original Base scored 371 and 222. The checkpoint was selected using development results before any challenger course outputs were generated. There was one challenger, one complete course run per model and no platform submission.

## Matched course comparison

| Model | Correct / 1,000 | Answerable / 870 | Underdetermined / 130 | Answerable false refusals | Extraction failures | Natural stops | Length stops | Generated tokens | Generation seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original Base | 222 | 222 | 0 | 0 | 467 | 973 | 27 | 438,235 | 180.5 |
| N1-control | 371 | 371 | 0 | 0 | 171 | 983 | 17 | 372,694 | 138.4 |
| GRPO, attempt 10 | **432** | **430** | **2** | 0 | 96 | 978 | 22 | 453,320 | 172.2 |

Both comparator runs used exactly the challenger's course template, frozen scorer, BF16, greedy generation, one request per row and a 9,012-token **total** context. A duplicated question text occurs in two of the 1,000 rows and both were scored. The campus engine is vLLM 0.29.0. The course documents vLLM 0.31.0 for the platform. Historical results of 234 and 379 used a different generation configuration, including up to 9,012 **new** tokens. Cropping the historical outputs alone preserved those two scores. The available evidence does not isolate why fresh generation differs.

| Compared with | Newly correct | Previously correct and now wrong | Still correct | Retained | Net |
|---|---:|---:|---:|---:|---:|
| Original Base | 250 | 40 | 182 | 82.0% | +210 |
| N1-control | 125 | 64 | 307 | 82.7% | +61 |

CPU replay of all 3,000 raw outputs reproduced every scored row. Of the 125 gains against N1, 77 were previously extracted wrong answers and 48 were previously extraction failures. Of the 64 losses, 50 became extracted wrong answers and 14 became extraction failures. These transitions do not isolate a causal improvement in mathematical reasoning. The gain over N1 includes 59 additional answerable rows and two additional underdetermined rows on net. The challenger produces 21.6% more completion tokens than N1. Of 130 underdetermined rows, 128 remain unsolved. The preserved N1-control export remains the fallback. The historical externally adjudicated 435 candidate remains quarantined.

## What trained

The course pool contains 184 canonical scalar problems from 184 separately verified course source documents spanning 14 relations. The policy encountered 100 distinct questions from 100 different sources. Each attempt sampled eight fresh completions from the current weights. The run used the original course Base and full-parameter AdamW with LR 1e-5, clip norm 1, seed 42, temperature 0.8, top-p 0.9 and a 512-new-token limit. Raschka's sequence-summed policy loss uses sample-standardized group rewards. The upstream architecture, KV cache, nucleus filter and sequence likelihood are vendored under Apache-2.0. Course adaptations include the exact course tokenizer and template, both legal stops, tied course weights, a deterministic scalar outcome contract, HF export and frozen course evaluation. [Upstream source and differences](UPSTREAM_PROVENANCE.md) · [Data and reward contract](DATA_AND_REWARD.md)

| Attempt / checkpoint | Effective optimizer calls | Total training tokens | Prospective 13 | Constructed forward 42 | Target-change 42 | Seen arithmetic 48 | Seen arithmetic 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base / 0 | 0 | 0 | 2 | 9 | 10 | 18 | 3 |
| N1-control comparator | — | — | 9 | 32 | 37 | 47 | 25 |
| 10 | 2 | 13,150 | 12 | 37 | 39 | 46 | 27 |
| 25 | 2 | 33,846 | 12 | 37 | 39 | 46 | 27 |
| 50 | 3 | 70,405 | 12 | 35 | 39 | 47 | 28 |
| 75 | 3 | 110,435 | 12 | 35 | 39 | 47 | 28 |
| 100 | 3 | 145,073 | 12 | 35 | 39 | 47 | 28 |

The 13-question development release uses 13 previously unused sources. Eight questions use length, mass, volume or time conversions. All are source-grounded constructions. The 42/42/48/32 panels were seen in development. Conditional on a tie on the prospective release, the frozen selection rule ranks forward and target-change performance ahead of the seen arithmetic panels. Attempts 10 and 25 have identical weights. Attempts 50, 75 and 100 also have identical weights. Identical exports reuse the same predictions after hash verification. [Evaluation and selection procedure](EVALUATION.md)

## Learning signal and resource use

Three complete mixed groups triggered optimizer calls at attempts 2, 7 and 44. The counts of positive outcomes in those groups were 2, 6 and 7 out of eight. Pre-clipping gradient norms were 458.30, 388.59 and 379.90. Parameter-change probes had nonzero L2 differences after each call. At the selected checkpoint 56,630,901 of 596,049,920 unique parameters differed from Base. At attempt 50 the changes cover all 28 layers and all 310 saved tensors. The number of attempted groups measures sampling effort. The final fifty attempts added zero effective updates.

| Outcome across 800 trajectories | Count |
|---|---:|
| Correct verified terminal scalar | 431 |
| Incorrect verified answer | 61 |
| Natural finish without the required box | 17 |
| Length cap without the required box | 2 |
| Unknown under the frozen verifier | 289 |

Fifty-nine trajectories reached the generation cap, overlapping the outcome categories above. There were 3 complete mixed groups, 6 complete all-positive groups, zero complete all-negative groups and 91 groups containing an unknown. In 24 skipped groups there were already known positive **and** negative rewards. The conservative group policy discarded them because other completions were unresolved. Replaying the frozen grader on all 800 trajectories reproduced the original rewards. Duplicate consistent declarations and harmless terminal punctuation could account for at most two extra complete mixed groups on these development traces. This exploratory upper bound did not change the training run or the course scorer.

The single allocated RTX 5090 recorded 1,686 seconds of job occupancy. The two training jobs accounted for 837 seconds including setup and saves. Timed group sampling and updates took 780.78 seconds (185.8 generated tokens/s). The maximum recorded PyTorch allocation during training was 6.37 GiB. All three strict course runs together generated 1,264,249 tokens in 491.09 generation seconds. Per-arm wall time including startup and other overhead was 203 s for Base, 162 s for N1 and 195 s for the challenger.

## Reproduction and retained artifacts

Run the training command from the repository root as shown in the [training documentation](UPSTREAM_PROVENANCE.md), then follow the [evaluation commands](EVALUATION.md). The training source was committed as `d243268`. The selected HF export was independently reloaded in fresh processes with the upstream implementation and with Transformers. Its full model file is 1,192,265,240 bytes with SHA-256 `50ca340f1cf3721250969f2f31a539035a699bfdaab6b51b0b753f781a2a7ce5`. The authorized project archive holds the raw 800 rollouts, all course generations and paired scores, optimizer/RNG checkpoints, private data and the reference hashes for historical artifacts. The public PR includes the code, licensing and aggregate results. [Historical inventory scope](HISTORICAL_BASELINE.md)

Both fresh loaders accepted the complete export. On two fixed synthetic prompts the first greedy tokens agreed. One full greedy continuation diverged across implementations. Mean absolute per-token log-probability differences were 0.0279 and 0.0093. All three course comparators used the same vLLM backend.

A CPU replay of the existing 25 answerability pairs found 17/25 answerable correct for Base and 25/25 for both N1 and the challenger. All three had zero correct underdetermined responses, zero explicit false refusals on answerable items, and zero wholly correct pairs. Each of the 24 training and 25 development pairs passed the original deterministic two-witness check. The 25 development sources are disjoint from the 184 training sources. All 24 training-pair parent documents already occur in the 184-question pool. Reusing their paired versions could introduce new condition contrasts, while adding zero independent sources. The 13 prospective questions were all answerable. An independent answerability holdout is still needed to establish transfer of a subsequent answerability intervention.

The matched local improvement establishes transfer on this validation release. A single seed, three effective updates, limited fresh development coverage and the unresolved reward groups constrain conclusions about repeatability. The author's MATH-500 experiment used different data and evaluation settings. The course result does not estimate a hidden-test rank.
