# Champion retention and answerability supervision

R1-dual remains the highest historical local course measurement, with 435 of 1,000 correct against a matched Base result of 234. Four of its five rationale admissions used an external per-example review and the fifth used a separate external per-example decision. The official rules reserve model-based sample annotation and scoring for the specified Base. The full checkpoint and original receipts are preserved for retrospective comparisons. This sprint withholds that lineage from official submission and from new course-eligible continuation.

The historical local comparison used vLLM 0.29 and a ceiling of 9,012 **new** tokens. Current course documentation specifies vLLM 0.31 and 9,012 tokens including the prompt. Replaying the archived token prefixes at the shorter boundary and rescoring changed zero decisions for either Base or R1-dual. This CPU sensitivity check does not supply an official platform result.

## Matched training

Both clean arms started from the course Base and used the same course tokenizer and template, dual-stop objective, rank-32 all-linear LoRA, alpha 64, dropout 0.05, learning rate 0.0001, seed 42 and two actual optimizer steps. Deterministic arithmetic verification admitted five native Base completions for the matched control. A source-independent arithmetic expression transformation supplied one complete answerable and underdetermined pair for the treatment. The latter has two valid assignments with different target values. Three other ordinary completions were byte-identical. The first optimizer batch contained 473 supervised tokens in each arm and all five exposures contained 559. The treatment replaced 234 tokens with exactly 234. The final trainable-parameter update norms were 0.545114 and 0.548243, respectively. Both exported models were loaded for direct generation in independent processes.

An earlier replacement arm ran with 568 supervised tokens. The problem renderers were drafted after inspecting the relevant source problems. That checkpoint and derived training release are quarantined. Their results cannot support promotion. N1 tests a controlled replacement within the new 559-token comparison. The historic five-rationale champion used 1,349 supervised tokens and has different training examples.

## Reward verification

The new opt-in offline verifier abstains when generated text starts another role or when its numeric conclusion relies on an unsupported hypothetical assignment. On a prospective diagnostic challenge, the original Base produced 32 trajectories for eight questions. The independent deterministic oracle found six clear negatives and 26 unknowns. Version 8 awarded two negatives, both confirmed, and no positives. Version 7 assigned three rewards to cases the oracle could not resolve. The new trajectories consumed 8,317 tokens and 147 GPU seconds. On the pre-existing training pool only one of 40 distinct questions yielded a complete group with mixed rewards, short of the four required. Online Dr.GRPO optimizer updates were zero.

## Frozen internal development results

Nine source-isolated rational-expression pairs form the primary panel. Sixteen further source-isolated affine-equation pairs test a second domain with a 1,024-output-token cap. Each pair contains an answerable and an underdetermined version. A supplementary panel of sixteen word-problem pairs uses previously frozen authored templates. It is a constructed diagnostic. On the primary and word panels the total context limit was 9,012. Each model generated one greedy BF16 completion per distinct question.

| Model | Answerable expressions / 9 | Answerable affine / 16 | Answerable word problems / 16 | Word-panel extraction failures / 32 | Word-panel natural stops / 32 | Word-panel generated tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 2 | 13 | 8 | 15 | 29 | 34,395 |
| R1-dual, historical | 8 | 15 | 14 | 4 | 31 | 19,591 |
| R2-dual, historical | 7 | 15 | 12 | 4 | 32 | 9,090 |
| N1 matched control | 9 | 16 | 13 | 4 | 32 | 8,575 |
| N1 paired replacement | 3 | 15 | 6 | 18 | 31 | 15,987 |
| D3 | 4 | 15 | 10 | 8 | 32 | 8,305 |

All six systems scored zero correct refusals on each panel. No answerable example received an explicit false refusal. Relative to the matched control, N1 replacement lost six primary answers and seven supplementary word answers. It gained none on those two comparisons. These are exact final-answer scores. An extraction failure alone does not distinguish mathematical error from answer formatting.

Deterministic source replay produced 24 complete linear training pairs from separate source documents and operator-tree families. Every underdetermined member had two exact assignments with distinct target values. The two new development domains shared no source with that pool or the N1 replacement. A separate full candidate replay found no new source-isolated contextual word problem satisfying the frozen question, mathematical interpretation and source-rationale/answer requirements. The one former short-answer candidate belonged to an already exposed historical source.

D3 started from Base on six intact linear pairs and three independently sourced expressions. One pass exposed 15 rows from nine source documents. Four optimizer updates supervised 791 reasoning, 80 answer and 15 termination tokens. Reasoning weight was 95/791. Its independently reloaded weight digest starts with 317b67700400. Neither paired intervention demonstrated transfer to correct refusal. The champion continuation was not run.

The ordinary-rationale control was frozen for the one local course comparison. Across the two new domains it solved all 25 answerable questions against 23 for R1-dual. It retained 12 of the champion's 14 successes on the constructed word problems, gained one, and lost two, while reducing completion tokens by 56%. These measurements motivate a transfer check, not a claim of improved word accuracy or refusal.

## Course transfer and closure

The unique preselected challenger, N1 matched control, scored **379/1,000** under the matched historical local protocol. It solved 379/870 answerable cases and correctly refused 0/130 underdetermined cases. Against Base it gained 214, lost 69 and retained 165. Against R1-dual it gained 82, lost 138 and retained 297. It produced 180 extraction failures, zero explicit false refusals, 987 natural stops and 13 length-limit completions. Generation used 342,821 tokens in 219.70 seconds. All 1,000 original-token outputs, stop reasons and paired grades were preserved. Applying the official prompt-inclusive 9,012-token boundary to the 13 overlength completions changed zero grades.

The historical runner initially rejected an experiment identifier outside its SC namespace before any generation. A separately attested namespace alias records the original training identifier and manifest hash. All model files were identical to the independent training export. The preflight failure used 14 seconds and the completed course run used 255 seconds, both within the original 720-second course allocation.

R1-dual retains the local accuracy record at 435. Its formal-submission hold remains. N1-control supplies a separately verified full checkpoint for team review with SHA-256 `723bf4d3855135f0ad6c5bbc357f237bab10ff37f6064af843a1804bd671f3c6` and size 2,384,234,968 bytes. This sprint produced no official score or final-model change.

The cumulative GPU ledger closed at 5,253/7,200 seconds, with 1,465 seconds used this sprint. The conservative training-generation account is 83,083/131,072 tokens, including the new blind trajectories and all 64 CPU reload-probe tokens. Internal benchmark generation contributed 184,061 further evaluation tokens. The one course benchmark contributed 342,821. Both evaluation totals are tracked separately from the training sampling cap.

The next controlled intervention is to keep the clean ordinary-rationale training recipe and replace its arithmetic rationales with source-attested contextual word-problem rationales at matched exposure. The absence of new source-verified contextual rationales and the repeated zero correct refusals limit inferences about teaching information sufficiency.
