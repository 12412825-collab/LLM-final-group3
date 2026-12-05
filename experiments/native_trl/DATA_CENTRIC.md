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
