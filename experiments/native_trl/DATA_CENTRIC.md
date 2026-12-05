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
