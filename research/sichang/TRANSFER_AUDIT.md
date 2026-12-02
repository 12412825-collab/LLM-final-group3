# E1 course transfer and D2 mechanism audit

## Frozen evaluation

E1, the five-update Solo v1 short-answer candidate, solved **192/1,000** course validation problems under the local course-protocol scorer. The matched historical Base solved **234/1,000**. E1 gained 82 problems and lost 124. E1 remains a useful control on the familiar arithmetic panel; these results rule it out as an improvement over Base on the course validation. Historical original D0 and stop-repaired D0 scored 70 and 67 respectively on the same evaluation.

| Course validation | Base | E1 |
| --- | ---: | ---: |
| Answerable correct | 234/870 | 192/870 |
| Underdetermined correct | 0/130 | 0/130 |
| Extraction failures / generation failures | 469 / 0 | 432 / 0 |
| Natural stops / 9,012-token caps | 969 / 31 | 944 / 56 |
| Median generated tokens | 196 | 118 |
| Total generated tokens | 485,782 | 627,565 |
| Generation seconds | 287.62 | 454.72 |

The evaluation fixed the final reloaded E1 export, the original tokenizer and course template, greedy BF16 vLLM, the historical scorer and the native first-eight / remaining-992 batch schedule. Reconstruction used the stored renderer and tokenizer and matched all 1,000 historical prompt lengths. The original Base telemetry archived lengths and completions, without full prompt token arrays. The scorer reproduced the 234 correct Base predictions before candidate generation. The first eight E1 rows formed the technical check and also count in the final 1,000. Seven stopped naturally. The original evaluation order and per-question cap were preserved.

Before that check, the run reserved 1,500,000 total generation tokens and 1,800 wall seconds, including model setup. Incremental engine accounting covered unfinished sequences and reserved in-flight work. The candidate job exited successfully in 490 seconds and reached a token reservation high-water mark of 635,757. Its timings include budget observation and durable logging. The 56 capped rows account for 504,672 E1 tokens. On the 917 rows where both models stopped naturally, E1 still lost 30 net correct answers. Among 334 rows with an extracted answer on both sides, E1 solved 129 and Base 163. These subsets condition on model behavior. Transfer losses cannot be attributed entirely to extraction or truncation. No E2 full validation or platform submission was performed.

## How the output changed on the 48 familiar arithmetic questions

The replay extracted explicit conclusions from output text, recorded their exact character spans and hashes, then compared with the reference and the frozen scorer. The initial extraction missed two forms of whole-expression conclusions. The corrected extractor was replayed on all 144 outputs, with both versions retained. This is retrospective diagnostic evidence.

| Outcome | E0 Base | E1 short | E2 Compact CoT |
| --- | ---: | ---: | ---: |
| First explicit value present | 47 | 47 | 46 |
| First explicit value correct | 37 | 41 | 40 |
| Last explicit value about the original question correct | 37 | 41 | 40 |
| Frozen score correct | 21 | 39 | 23 |
| First correct, scored wrong / extraction failure | 2 / 14 | 0 / 2 | 13 / 5 |
| Length cap before / after an explicit value | 1 / 1 | 1 / 0 | 2 / 25 |

Of the 13 E2 cases with a correct first value and a scored wrong answer, six ended with an answer to another question, four ended with an unfinished derivation after another answer marker on the same problem, two contained an unfinished derivation on a new problem and one had a conflicting value of unclear scope. One separate output went from correct to a genuinely incorrect recomputation on the same problem and failed extraction; another genuinely corrected an initially wrong result. The original scoring results remain 21/39/23. The 25 jointly extractable cases were selected by the three models' output behavior.

### Two original token boundaries

The 48-row, 512-token generation artifacts contain decoded output and length/stop telemetry. The separate 128-token checkpoint probe retained exact generated and prompt token IDs. Before the new forward passes, two existing E2 probe cases were fixed: one substantive continuation and one immediate stop. Each exact prefix was replayed through the merged model on the campus CPU in FP32, retaining all vocabulary logits and processed scores. The absolute generation limit matched the historical probe; an observation criterion ended the replay after one token. Both the original-prompt and replay paths expanded to an empty logits-processor list.

| Natural boundary | Historical next token | Replay greedy next token | Probability of either legal stop | Matched raw and processed vectors |
| --- | ---: | ---: | ---: | --- |
| First box closed on generated token 57 | 382 | 382 | 0.00723935 | Exact |
| First box closed within generated token 85, including punctuation | 151643 | 151643 | 0.95663381 | Exact |

The historical teacher-forced stop probabilities for the same two questions were 0.8531 and 0.7871. The continuation prefix strongly favored more text, while the other favored EOS. These two observations support context dependence. They do not establish the mechanism on all 48 generations.

## Exact loss reduction

At each active position t the loss uses the logits from t−1. For a usual label it is −log p(y). Only the existing target 151645 immediately after the answer is replaced by −log[p(151643)+p(151645)]. Prompt, padding and the whitespace after the stop have zero weight.

For one optimizer batch s with Nₛ active labels, the implemented objective is Lₛ = (Σᵢ Σₜ ℓᵢₜ) / Nₛ. A microbatch mean for example i is multiplied by nᵢ/Nₛ before backward. The two accumulated gradients sum, then clipping at norm 1 and AdamW apply. All five updates use LR 2e−5. Replaying all real input IDs, labels, exposure and batch-plan hashes reproduced the following coefficients of the example means in each update.

| Update | D1 example masses | D2 example masses |
| ---: | --- | --- |
| 1 | 9/17, 8/17 | 193/233, 40/233 |
| 2 | 10/17, 7/17 | 339/552, 213/552 |
| 3 | 8/19, 11/19 | 154/356, 202/356 |
| 4 | 6/19, 13/19 | 50/387, 337/387 |
| 5 | 7/17, 10/17 | 57/258, 201/258 |

D1 had 79 answer and 10 stop targets. D2 had the same counts plus 1,697 reasoning targets. The logged objective is a run-wide token-weighted mean over successive model states. The measured category sums reproduced 1.595140 (D1) and 0.333002 (D2). A separate numerical gradient control using the true label masks and controlled logits matched explicit per-position reduction. Per-category parameter gradients were not saved. Token counts and first-step update norms cannot resolve component gradient directions or the contributions to final weights. The replay found no shift, stop-position or reduction defect.

## Next single-variable training test

Choose **C**, a reasoning-label weight control using the existing D2 texts, on the same ten verified examples. Keep the original Base initialization, data, order, five updates, seed, LoRA, LR, dual stop and evaluation settings. Set the reasoning weight to 89/1,697 and leave answer and stop weights at 1. Normalize the resulting token weights within each optimizer batch. This preregistered coefficient gives reasoning and answer-plus-stop equal total unnormalized mass on this cohort. In the baseline, reasoning held 92.7%–96.9% of each batch's scalar weight.

The hypothesis is that decreasing the relative reasoning-label weight reduces continuation after a finished answer without sacrificing arithmetic correctness. Use the existing E2 as control. On the same frozen 48 rows require fewer than 27 caps, a lower median visible suffix after the first closed box, and at least 23 correct under the original scorer. Record each denominator and inspect the paired rows. Source-isolated application diagnostics are a separate measurement. This is a proposed five-update experiment. The present audit performed zero training updates.

## Data v2 handoff

The released training manifest has SHA-256 `1c44bee75631b636fdadba67bcdc719111a9852c9b09fba903cac1419e67b3d5`. It binds 13 paired questions and 16 short-only examples, drawn from 27 source documents and 24 release groups. The exact compatibility patch in PR #10 passed the native loaders for all training views and the targeted 1/8/8-row evaluation tiers. The older execution commit rejected the complete release on an unsupported attested short-only origin and fractional tuple component. All 42 rendered sequences and labels were reproduced with the course tokenizer. The lineage audit replayed 75 source spans and five explicit deletions. Three rows also required deterministic whitespace normalization that had no separate deletion entry.

D1, D2 and short-only contain 110, 1,874 and 136 supervised tokens. The top three D2 source documents account for 1,079/1,874 (57.6%) of that supervision. The released targeted panels cover one application question, four relation pairs and four answerability pairs. Across panels these are five WARC sources; the two stress panels intentionally share four of them. The original unconditioned 64/24 sampling exercise had no released items. Accuracy on a representative new application dev remains unknown.

An identity-only freeze reserved 16 potential future scalar verifier cases from 16 additional WARC sources in 13 family blocks, after excluding the full v1 release and the historical D0 development-source superset. Three candidates have paired reasoning views; 13 have short answers only. Future independent acceptance requires keeping the complete reserved families out of verifier development and any models used to generate the acceptance traces. Their outputs have not been generated.

## Offline reward development replay

The original 32 Solo completions are now development material. The revised offline verifier first extracts a claim from generated text alone, recording its character span and completion digest. In a separate comparison it binds the questioned quantity, event, units, qualifier and option to an independently pinned reference, and records the exact rational comparison or abstention. A capability refusal on a trusted answerable task can be a task failure; capability refusal on an underdetermined task is distinct from a literal or evidenced underdetermination response. The course scorer is unchanged.

V5 scored 9/32. The revised verifier scored 18/32 (56.25%), including 18/21 natural endings: 9 correct answers, 8 mathematical errors and one explicit task failure. It recovered four positives and six negatives among the eleven prior omissions. Of the original nine decisions, eight survived and one previous negative was quarantined. Fourteen were left unassigned: eleven truncations, one competing claim and two unbound property/event endpoints. All 18 assigned signs agreed with the single independent agent review. Two additional decisions suggested by that review remain unresolved. This same-cohort result measures coverage; independent acceptance of the revised rules remains pending.

The two alias rows have the same source document and WARC, conditions, units, target, exact reference and stem after removing the explicit option list. They cite different spans in the same document. New sampling selects one representative of an authenticated canonical stem, preserving line boundaries and option-dependent targets. Legacy hashes, rows, attempts and charges remain available.

| Accounting across the 32 development trajectories | Historical sampling IDs | Canonical stems |
| --- | ---: | ---: |
| Questions with any machine-assigned reward | 6/8 | 5/7 |
| Complete mixed / all-correct / all-wrong groups | 1 / 1 / 1 | 1 / 1 / 0 |
| Partly or wholly unscorable groups | 5 | 4 |
| Groups excluded for combining aliases | 0 | 1 |
| Total prompt / generated tokens | 11,012 / 5,919 | 11,012 / 5,919 |

A complete group must be one actual sampled question and contain exactly one of each round. The eight attempts across two aliases cannot be treated as a four-attempt training group. The online pilot entry now selects only canonical questions that individually meet the offline mixed-group check within its update budget. The revised verifier still needs a frozen new-source acceptance run before training use. Zero additional rollouts and zero RFT/GRPO updates were performed here.
