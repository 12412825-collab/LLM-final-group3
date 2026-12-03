# Rejection fine-tuning and Base retention

## Frozen course comparison

We selected the existing R1-dual export before generating any new course predictions. The new source-isolated application dev contained one verified question from one document, too little evidence to choose between new checkpoints. We used the sole full evaluation slot for R1-dual. The export used for this comparison has SHA-256 `e61d08833396ea41f2dfed37acbee2dc1d1e816822adabeff3c7f109ac75c46d`.

| Local course measure | Original Base | R1-dual |
|---|---:|---:|
| Correct on all 1,000 | 234 | 435 |
| Correct on 870 answerable | 234 | 435 |
| Correct on 130 underdetermined | 0 | 0 |
| Extraction failures | 469 | 94 |
| Explicit refusals on answerable inputs | 0 | 1 |
| Natural stops | 969 | 980 |
| Reached length cap | 31 | 20 |
| Generated tokens | 485,782 | 470,222 |
| Generation seconds | 287.62 | 253.07 |

The paired counts were 181 correct for both, 254 newly correct, 53 lost and 512 wrong for both. Of the 254 gains, Base produced an unextractable answer on 194 and an extracted incorrect answer on 60. Of the 53 losses, 13 became unextractable and 40 had an extracted incorrect answer. These are observed outcomes under the unchanged scorer. They leave the individual contributions of answer formatting and mathematical reasoning unresolved.

Both arms used the course template, BF16 vLLM, greedy single-model generation with a 9,012-token limit and the frozen course scorer. We reused the matched 1,000-row Base record and kept the candidate's raw outputs, token IDs, stops and per-row grades in the private evidence archive. This comparison is a local course validation result. The independent one-question dev gave Base 0/1 and R1-dual 1/1. Both stopped naturally, after 80 and 123 tokens respectively. The independent dev contains no underdetermined example.

## Export precision

Across the changed FP32 parameter entries, 8.14% for S1 and 24.00% for R1-dual stayed distinguishable from Base after BF16 conversion. The corresponding update L2 norm retained 56.0% and 85.3%. On eight fixed arithmetic inputs, S1's original adapter and merged export produced identical full completions on 8/8 in FP32 and 5/8 in BF16. Comparing the actual merged FP32 and BF16 exports gave 6/8 for S1 and 5/8 for R1-dual. All comparisons used the same Transformers decoding setup and a 64-token cap.

The historical R1-dual export kept the merged weights. For an additional diagnostic we reconstructed rank-32 factors from the pinned FP32 update. Their relative reconstruction residual was 0.00002574. The proxy and the merged model produced identical completions on 8/8 in FP32 and 5/8 in BF16. The original R1-dual adapter is unavailable for this retrospective probe. No course-score difference has been attributed to precision.

## Base sampling and independent reward validation

The initial training pool contained 40 canonical questions from 16 source documents in the certified course subset. Twelve were compound arithmetic and 28 were application variants from four parent sources. Each received four Base samples at temperature 0.7 with a 512-token limit. Four unresolved application questions subsequently received a separate four-sample cohort with another fixed seed. The two cohorts consumed 42,761 and 4,120 generated tokens. We kept each original sampling group intact. An independent proof review rejected trajectories with faulty intermediate arithmetic, including cases with a correct terminal fraction and a false claim of primality.

On 12 reserved questions from 12 other documents, Base generated 48 fresh trajectories with a 384-token limit. The question packet, reference solutions and two independent review halves were committed to hashes before replaying either automatic verifier. Independent review assigned 29 positives, 6 negatives and 13 quarantines. Frozen v7 scored 24/48, up from 20/48 for v6. Its assignments agreed on 20 positive and two negative outcomes. Four previously missed positives were recovered. Both versions also assigned a positive to a role-replayed answer and a negative to an answer explicitly limited to an invented assumption. Both should have remained quarantined under the prespecified policy.

V7 assigned at least one reward on 11/12 blind questions. Two of the twelve groups were fully scored, including one all-correct and one mixed group. In the primary training cohort, only 1/40 questions supplied a fully scored mixed group. The independent misassignments and shortage of eligible groups kept the online GRPO run at zero generations and zero updates. The 7,196 tokens from the blind experiment count against the shared generation ledger. The blind trajectories are unavailable for training.


## Expanded RFT training

R2-dual started from the original Base. One pass exposed 23 unique, independently reviewed Base-generated solutions from 12 parent documents. We reused two eligible historical traces and added 21. Three of the five historical R1 training examples had since been reserved for internal verifier work and were excluded from R2. The new one-question application dev was source-isolated from both candidates. Every example had a trusted reference, a natural end, an accepted terminal answer and a source-bound proof review. Of the 21 new trajectories, nine came from compound arithmetic, five from group fractions, five from mixtures and two from volume relations. New difficulty-directed samples supplied one additional admissible trajectory. No school-ratio trajectory passed both gates. The application variants share parent problems, which limits the effective diversity of the expansion.

All-linear LoRA with rank 32, alpha 64, dropout 0.05, seed 42 and learning rate 0.00002 made six optimizer updates with microbatch size one and four-way accumulation. Gradient norms ranged from 0.7713 to 1.5190. The cumulative trainable-parameter L2 changes at steps 1, 3 and 6 were 0.06629, 0.15567 and 0.26628. We exported all three adapters and the final full model. Training took 6.14 seconds inside a 32-second GPU job and used a peak of 4,120,720,384 bytes. A separate CPU process reloaded the full weights and generated 16 tokens. The maximum absolute reload logit difference was 0.00004292. The merged candidate SHA-256 is `0c611da4d588df9ee111c210cb59c168af5182742702dc3bf418dd08858f2abe`.

The train-time objective included 3,493 raw completion labels and 23 marginal dual-stop positions. The 7,206 prompt tokens were masked. A CPU replay matched the native label IDs, positions and source hashes. A subsequent annotation of the final declaration assigned 3,158 tokens to preceding exposition, 102 to the final mathematical expression or unit, 233 to the final declaration's framing, and 23 to ending the turn. For 25 tokens that crossed annotation boundaries, overlap with the answer took priority over framing. These categories describe content. The optimizer applied no separate reasoning, final-answer or framing weight.

On the one new source-isolated application question, R2-dual answered correctly and stopped at 83 tokens. Base failed extraction at 80 tokens and R1-dual succeeded at 123. On the prior targeted application / relationship / answerability panels, Base scored 0/1, 1/8 and 0/8, R1-dual scored 1/1, 4/8 and 2/8, and R2-dual scored 0/1, 2/8 and 0/8. Those three panels share inputs and cover only 13 unique questions. Eleven of R2-dual's 13 generations stopped naturally, consuming 2,679 tokens in total. R1-dual stopped naturally on 12/13 and consumed 3,220 tokens. Data size, content and learning rate changed together between R1-dual and R2-dual, so these measurements cannot isolate any one cause.


## Retention and budget

On the 48 previously seen arithmetic development inputs under matched FP32 greedy inference, Base scored 21/48, R1-dual 34/48 and R2-dual 42/48. R2-dual retained all 21 original Base successes. It gained 12 and lost four against R1-dual. R2-dual extracted 47 answers, stopped naturally on all 48 inputs and generated 3,607 tokens. Of the 21 gains over Base, 18 followed a Base extraction failure. The broad course and small arithmetic panels measure different behavior.

The cumulative GPU ledger closed at 3,788 of 7,200 seconds, including 2,209 from the preceding sprint and 1,579 new seconds. No open job remained and 3,412 seconds were unused. We charged training-side generation conservatively, including held-out verifier inference. Prior consumption was 20,625 tokens, new Base training-pool sampling consumed 46,881 and blind checking consumed 7,196. Total consumption was 74,702 of 131,072 with 56,370 available. Course generation is reported separately above.

R1-dual is the highest measured local course candidate at 435/1,000. The only new full course evaluation was the one frozen for R1-dual. R2-dual remains available with early, middle and final native adapters for future matched comparisons. Its arithmetic gain, single independent application success and weaker targeted results do not justify promoting it above R1-dual. No platform score was obtained in this sprint.

The next controlled training question is whether replacing a fixed share of ordinary rationale supervision with source-certified answerable/underdetermined pairs improves correct refusal while preserving answerable accuracy. Both arms should keep the R1-dual training recipe, optimizer budget and approximate supervised-token exposure fixed, require two mathematical witnesses for each underdetermined example and measure both outcomes on source-isolated pairs before another course run.
