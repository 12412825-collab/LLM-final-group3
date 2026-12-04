# No-KL GRPO after the 449-point course validation

The retained complete-group model, **fullb**, scored **461/1,000 on official platform validation**. The previously recorded submission scored 460/1,000 there. Under the frozen local course protocol their respective scores were 449/1,000 and 432/1,000. The platform comparison is one additional correct answer. The local paired comparison found 68 gains and 51 losses. The project keeps the two evaluations separate. [Earlier local results](EXPANSION_RESULTS.md)

## What actually updated the weights

Fullb is the native checkpoint at attempt 136 with five cumulative optimizer updates. Of the three updates that took its parent from two to five, one used mass conversion and two used inverse percentages. Every group contained eight adjudicated on-policy outcomes with both reward values. The continuation restored native full parameters, AdamW state and RNG and used the same complete-group objective, sampling settings and frozen v3.1 reward. A partially adjudicated mixed group contains known positive and zero rewards alongside at least one unknown. Such a group produces no update under this objective.

| Online run | Groups | Complete mixed | Partial mixed | New updates | Generated tokens | Charged GPU seconds |
|---|---:|---:|---:|---:|---:|---:|
| Static A, certified scalar problems | 48 | 3 | 9 | 3 | 66,233 | 337 |
| Static B, relation variants | 38 | 0 | 6 | 0 | 93,657 | 366 |
| Static C, bridge problems | 24 | 1 | 10 | 1 | 47,740 | 218 |
| Static D, short scalar targets | 16 | 0 | 5 | 0 | 27,639 | 155 |
| Static E, inverse percentages and mass conversion | 7 | 0 | 0 | 0 | 10,820 | 75 |
| Separate dynamic variant run from fullb | 38 | 0 | 6 | 0 | 94,802 | 388 |

Through static attempt 269, all four new updates came from arithmetic. Static A–E produced 1,064 fresh completions, with 481 positive, 96 zero and 487 unknown rewards. Four of 133 groups updated the model, at a cost of 246,089 generated tokens and 1,151 GPU seconds.

The final seven sources tested the two relations that previously updated fullb. Six inverse-percentage problems produced four positive and 44 unknown rewards. One mass-conversion problem produced two positives and six unknowns. Three trajectories hit the generation limit. With zero adjudicated negative outcomes, these 56 samples offered no group containing both rewards. The final checkpoint retained the exact weights from static C.

The dynamic run used 38 distinct training sources and generated 304 completions. It produced 19 positive, 59 zero and 226 unknown rewards. The zeroes included 38 wrong terminal answers, eight naturally stopped outputs missing the required answer box, and 13 capped outputs missing the box under the frozen contract. Of the 226 unknowns, 123 continued substantially after an answer declaration and 72 lacked an anchored declaration. Replay reproduced all 304 decisions. Weights and all 310 AdamW states matched fullb exactly after sampling. CUDA RNG advanced. Static B used the same training sources and had 63/304 decidable trajectories, compared with 78/304 in the dynamic run. The two runs began from different policies and changed the problem wording, which limits causal attribution.

## Paired development performance

The primary panel has 37 source-grounded constructed questions from 20 sources across seven relations. The 24-question G1–G4 panel covers numeric changes, paraphrases, relation composition and condition sufficiency. Its 14 sources also occur in the primary panel. Both panels used greedy BF16 vLLM decoding, the course template, a 9,012-token total context and the frozen scorer. Each distinct model was reloaded. Runs with identical weights reused the corresponding outputs.

| Model, cumulative effective updates | Primary correct | Primary gains / losses vs fullb | Primary correct refusals | G1–G4 correct | G1–G4 gains / losses vs fullb | G1–G4 correct refusals |
|---|---:|---:|---:|---:|---:|---:|
| Fullb and dynamic final, 5 | 20/37 | reference | 0/10 | 19/24 | reference | 2/3 |
| Static A and B, 8 | 20/37 | 0 / 0 | 0/10 | 19/24 | 0 / 0 | 2/3 |
| Static C, D and E, 9 | 19/37 | 0 / 1 | 0/10 | 21/24 | 2 / 0 | 2/3 |

All three policies stopped naturally on all questions in both panels. False refusals were zero on the 27 answerable primary questions and the 21 answerable G1–G4 questions. The two extra G1–G4 solves at step nine came from the same source. On the primary panel, step nine lost one rate-conversion answer that fullb solved. The nine-update model failed the frozen promotion criteria. Fullb remains the retained course candidate. No continuation model received a course-wide run or an official submission.

The static and dynamic training arms generated **340,891 tokens**. Total charged GPU time was **1,687 seconds** across static training (1,151), dynamic training (388), the 37-question evaluation (72) and the 24-question evaluation (76).

For private replication, run `python experiments/raschka_nokl/relation_feedback.py GROUPS --out SUMMARY` on each stage's committed group ledger. It checks consecutive optimizer transitions, reward counts and generated-token counts before reporting per-relation costs. The raw trajectories, source records, full models and platform receipts stay in authorized storage. [Training objective and upstream version](UPSTREAM_PROVENANCE.md) · [Evaluation configuration](EVALUATION.md)
