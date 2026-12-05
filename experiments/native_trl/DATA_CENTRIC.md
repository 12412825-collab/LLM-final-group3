# Full-parameter math SFT on course sources

Full-parameter SFT used the pinned native TRL 1.18.0 SFTTrainer, FP32 AdamW parameters and BF16 mixed precision. All evaluation runs independently loaded the full BF16 exports. The official incumbent scored 46.10%. The two panels below are local and contain answerable questions.

On the previous 12-item development slice, changing the one supervised end token from 151645 to 151643 took natural stops from 0 to 12 and correct answers from 0 to 1. The inference stop set remained unchanged. The original and revised runs used the same 189 training questions, order and training settings.

| Training arm | Examples | Response tokens | Optimizer batches |
|---|---:|---:|---:|
| full | 3,549 | 142,766 | 444 |
| expanded | 2,669 | 139,672 | 334 |
| matched | 305 | 11,320 | 39 |
| rft | 305 | 19,699 | 39 |
| compact | 305 | 9,726 | 39 |

The expanded model continued from the full SFT export with a fresh optimizer. It saw 1,997 new algebra sources, seven source-worked solutions and 665 retention examples from the previous stage. The two stages together consumed 282,438 supervised tokens from 5,553 distinct sources. Most supervision came from verifiable source equations and deterministic source-bound constructions. One of the seven verbatim worked examples was a natural word problem.

The other three models continued from the same full SFT parent. They used the same order of questions, optimizer settings and single exposure. The matched arm used deterministic solutions. RFT used verified course-Base traces with six common source-worked examples. The compact arm removed redundant lines only when all required calculations and a unique final claim remained verifiable. The trust and redundancy checks preceded scoring.

| Model | First source panel, correct / 33 | Natural stops / 33 | New algebra sources, correct / 36 | Natural stops / 36 |
|---|---:|---:|---:|---:|
| base | 1 | 32 | 16 | 36 |
| fullb | 17 | 32 | 31 | 35 |
| full | 15 | 33 | 17 | 36 |
| matched | 14 | 33 | — | — |
| rft | 11 | 28 | — | — |
| compact | 12 | 32 | — | — |
| expanded | 17 | 33 | 26 | 35 |

The first source panel was frozen for the primary experiment and served as a regression panel for the later algebra expansion. The second panel withheld six sources and family-specific answer values for each of six algebra relations. No full course evaluation or official submission followed this experiment.

## Reproduce the training entry

Use the project’s pinned campus environment. Set `STA324_BASE` to the course Base and `STA324_RUNSPACE` to a private directory containing the selected release manifest and supervised JSONL. Each run name must be new. Save the intact first-stage export for all continuations.

```bash
python experiments/native_trl/train.py sft full --sft-end-token 151643 --sft-learning-rate 5e-6 --sft-warmup-steps 14 --sft-save-steps 148

# Select the private algebra release via STA324_RUNSPACE before continuing.
python experiments/native_trl/train.py sft expanded --initial-sft-model "$FIRST_STAGE_MODEL" --sft-end-token 151643 --sft-learning-rate 2e-6 --sft-warmup-steps 10 --sft-save-steps 167
```


## Continuation on worked natural word problems

We froze five source-disjoint problems before training on compact worked solutions from 12 other certified sources. The algebra expansion initialized a new full-parameter SFT run with nine AdamW updates over three passes of 487 supervised tokens each. Each update had a nonzero gradient and measurable projection movement. The final weights were independently reloaded.

| Model | Held-out natural problems, correct / 5 | Algebra retention, correct / 36 |
|---|---:|---:|
| fullb | 3 | 31 |
| Algebra parent | 0 | 26 |
| Natural-problem continuation | 0 | 26 |

The candidate stopped naturally and produced extractable final answers on all five natural problems. It gained one distributive linear equation and lost one polynomial coefficient relative to its parent, retaining 25 of 26 previously correct algebra answers. Relative to fullb it gained zero and lost three on the natural panel, and gained two and lost seven on algebra. Training-prompt accuracy stayed at 3/12 with one gain and one loss. These five held-out problems support item-level conclusions. Fullb retains its 46.10% official score.

## Recovering worked application problems from previously rejected passages

The replay covers 7,194 previously indexed passages from 4,097 sources. In 2,549 passages the old window lacked an explicit equals sign. In 2,413 it contained one but the old arithmetic reader could not replay a complete equation. A further 1,299 hit the question or target filter. These counts describe the extractor. They do not estimate how many original documents contain valid solutions.

Reopening the original problem and solution boundaries, parsing fractions and symbolic bindings, and tying the terminal calculation to the question recovered 49 new sources. Thirteen sources spanning six relation families were frozen before any generative screening. The other 36 supplied the only training examples. Of those 36, seven required additional question-only corroboration by the permitted original Base after deterministic source checks. None of the previous 12 training and five evaluation sources participated. Compact targets averaged 47.6 supervised tokens; 24 had a single equation line, which could contain multiple operations.

The algebra-expanded parent initialized full-parameter TRL SFTTrainer with FP32 AdamW parameters, BF16 compute, a peak learning rate of 8e-6, an effective batch of four and five passes. The run consumed 8,565 supervised token exposures across 45 optimizer steps. A monitored projection moved on 44 steps; the first used zero learning rate during warmup. Mean reported step loss by epoch was 1.3012, 0.6701, 0.3459, 0.1859 and 0.1256. The final checkpoint was fixed before evaluation and reloaded independently.

| Private local panel | Algebra parent | Fullb | Final continuation | Gained / lost vs parent | Gained / lost vs fullb |
|---|---:|---:|---:|---:|---:|
| Frozen natural problems, 13 sources | 2/13 | 5/13 | 3/13 | 1 / 0 | 1 / 3 |
| Algebra regression | 26/36 | 31/36 | 14/36 | 1 / 13 | 1 / 18 |
| Seen training prompts | 10/36 | — | 22/36 | 13 / 1 | — |

The continuation gained one measurement problem on the new sources relative to both controls. Against fullb it lost one measurement, one finance/percentage and one quantity problem. All 13 new-source generations stopped naturally with an extractable answer, compared with 33/36 natural stops on its seen training prompts. The candidate retains only 13 of its parent's 26 previously correct algebra answers. This run shows acquisition on the new training sources and limited transfer, alongside a large algebra regression. Fullb retains the official 46.10% score. No official submission or course-wide evaluation was made for this candidate.

## Single-pass mixed continuation from the algebra weights

The native full-parameter SFT run consumed 209 distinct sources in one pass. Algebra, exact arithmetic and other certified quantity relationships contributed 9,627 supervised tokens. The 36 previously recovered natural applications contributed 1,713 tokens and three newly recovered problems contributed 149, for a total of 11,489. This placed natural applications at 16.2% of the actual supervision. After deterministic source checks, the original Base corroborated one of 40 additional candidate solutions on question-only inputs. Two further new problems had independent source-bound deterministic solutions.

The algebra parent initialized fresh FP32 AdamW with BF16 compute and the established completion mask and EOS. Twenty-seven optimizer steps at a peak learning rate of 2e-6 produced a final BF16 model that was independently reloaded. Nine new sources were frozen before training. The two previously scored panels were retained for development only.

| Local panel | Algebra parent | Mixed final | Fullb | Gained / lost vs parent | Gained / lost vs fullb |
|---|---:|---:|---:|---:|---:|
| Fresh original applications | 2/9 | 2/9 | 6/9 | 0 / 0 | 0 / 4 |
| Historical natural regression | 2/13 | 3/13 | 5/13 | 1 / 0 | 0 / 2 |
| Historical algebra regression | 26/36 | 26/36 | 31/36 | 2 / 2 | 3 / 8 |

Both newly correct algebra items were linear equations. Both lost items involved polynomial coefficients. The candidate stopped naturally on all nine fresh problems. Historical natural completion NLL went from 1.5103 at initialization to 1.2526 at the midpoint and 1.1323 at the end. The corresponding algebra values were 0.0400, 0.0422 and 0.0505. Free generation on the fresh sources produced exactly the same correct set as the parent. Fullb retains the official 46.10% score; the mixed checkpoint was archived without a course-wide evaluation or submission.

## Matched mixed-SFT replacement on independent sources

Two one-pass, full-parameter TRL runs used the same algebra initialization, seed and optimizer configuration. Each consumed 209 unique sources and 11,489 completion tokens over 27 optimizer steps. The treatment replaced 30 slots and exactly 1,857 supervised tokens with source-bound, independently recomputed multistep applications spanning five relations. Both arms retained the same 39 natural-source training problems.

| Frozen panel | Sources | Fullb | Algebra initialization | Original mixture | Replacement | Gained / lost vs original mixture |
|---|---:|---:|---:|---:|---:|---:|
| Constructed applications, seven variants per source | 10 | 37/70 | 3/70 | 2/70 | 2/70 | 2 / 2 |
| Seen natural regression | 13 | 5/13 | 2/13 | 3/13 | 3/13 | 0 / 0 |
| Previous natural confirmation, now seen | 9 | 6/9 | 2/9 | 2/9 | 2/9 | 0 / 0 |
| Seen algebra regression | 36 | 32/36 | 26/36 | 26/36 | 28/36 | 3 / 1 |

The treatment stopped naturally and produced an extractable terminal answer on all 70 constructed variants. It answered two of 60 answerable variants correctly and refused none of the ten underdetermined variants. Supplying the relation on the ten canonical prompts raised its score from zero to two. The pure calculation score was three. The 70 variants cover two relation families. The source extraction pass yielded no new independently verified natural problems. Fullb retained its official 46.10% score. The treatment was archived without course-wide evaluation or platform submission.

## Source recovery and fullb-initialized mixed SFT

The 1,821 prior extraction occurrences came from 617 independent sources. Extending source boundaries enabled arithmetic replay for eight sources. The original spans already supported replay for 23 sources missed by prior acceptance. These categories can overlap. Two new natural-source problems were frozen for independent evaluation, and two were admitted to training. Ten additional training sources failed the existing three-draw corroboration rule.

Both full-parameter native SFT arms started independently from fullb, used fresh AdamW, and consumed 209 different sources and 11,489 supervised tokens in one epoch. In the treatment arm, two natural-source problems and 64 source-bound rational computations replaced exactly 3,228 tokens of the original mixture at 66 matched slots. Both arms completed 27 optimizer steps and were independently reloaded.

| Fixed panel | Fullb | Previous algebra-initialized mixture | Fullb + old replay | Fullb + replacement | Replacement gained / lost vs fullb |
|---|---:|---:|---:|---:|---:|
| Independent natural sources | 2/2 | 2/2 | 2/2 | 2/2 | 0 / 0 |
| Independent rational computation | 27/31 | 15/31 | 21/31 | 23/31 | 2 / 6 |
| Seen natural regression | 5/13 | 3/13 | 5/13 | 6/13 | 1 / 0 |
| Seen algebra regression | 32/36 | 26/36 | 22/36 | 23/36 | 0 / 9 |

On 19 new-source/value problems the replacement reached 17 correct, compared with 16 for fullb. On the 12 problems whose operation structures were withheld from the new computations it reached six, compared with eleven for fullb. The matched replay gained/lost comparison on all 31 arithmetic sources was five/three in favor of the replacement. Fullb retained its official 46.10%. There was no course-wide challenger evaluation or official submission.

## Three source-separated fullb continuations

Each round initialized independently from fullb with native TRL full-parameter SFT, a fresh FP32 AdamW optimizer, BF16 computation and completion-only supervision. A 48-source selection panel ranked three checkpoints. Each round froze one checkpoint before opening its own 30-source confirmation panel. All three selected step 16 of 23.

| Round | Training sources | Supervised tokens | Confirmation, fullb to candidate | Gains / losses | Seen algebra, fullb to candidate |
|---|---:|---:|---|---|---|
| 1 | 177 | 11,189 | 23/30 to 18/30 | 2 / 7 | 32/36 to 26/36 |
| 2 | 177 | 11,017 | 24/30 to 22/30 | 3 / 5 | 32/36 to 24/36 |
| 3 | 179 | 17,959 | 24/30 to 22/30 | 3 / 5 | 33/36 to 25/36 |

Across the three runs, 467 distinct training sources contributed 36,197 unique supervision tokens and 40,165 token exposures. The third round added explicit intermediate quantities and substitution checks. Its candidate gained one original percentage question, retained all three previously correct answers on four held-structure questions, and lost a net three on 23 new-source/value questions. Its confirmation score fell by a net two. The three confirmation panels contain different sources. Most questions were source-constructed. Transfer to complex natural word problems remains unmeasured.

The designated Base produced 48 solution attempts and 16 source-conditioned QA attempts. None passed the frozen verification of the reasoning and target. Each preselected candidate stopped naturally on all 30 confirmation questions. Fullb retains the official 46.10% score. This cycle ended before course-wide evaluation or official submission.
