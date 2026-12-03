# No-KL GRPO continuation from the 432-point checkpoint

The complete-group checkpoint at attempt 136 scored **449/1,000** in the frozen campus validation run. Against its parent it gained 68 previously missed rows and lost 51 previously correct rows, retaining 381/432 (88.2%). The net gain is 17 rows, or 1.7 percentage points. Exactly one challenger was selected for the full validation set. A separate CPU replay of the original scorer reproduced all 449 correct outcomes.

| Campus validation | Parent, attempt 10 | Complete groups, attempt 136 |
|---|---:|---:|
| Total correct / 1,000 | 432 | **449** |
| Answerable correct / 870 | 430 | **449** |
| Underdetermined correct / 130 | 2 | 0 |
| Explicit false refusals on answerable rows | 0 | 0 |
| Extraction failures | 96 | 63 |
| Natural stops / length stops | 978 / 22 | 982 / 18 |
| Generated tokens | 453,320 | 431,784 |

The gain is concentrated on answerable rows (+19), with two lost correct refusals. Both models used the course template, one greedy BF16 vLLM completion per row, a 9,012-token **total** context and the frozen scorer. The challenger generated the 1,000 answers in 151.56 seconds. Campus vLLM was 0.29.0. The earlier attempt-10 model also has a separately recorded **official platform validation result of 46.0%**. Its campus result is 43.2%. The attempt-136 model has a 44.9% campus result and no official submission this cycle. A platform gain cannot be inferred from these two different evaluation environments.

## Online learning from the retained champion

Both math arms restored the same attempt-10 full weights, AdamW moments and RNG state. The original model had two cumulative effective optimizer updates. Each branch continued Raschka's full-model No-KL objective, using eight fresh samples per question, temperature 0.8, top-p 0.9, up to 512 new tokens, LR 1e-5 and clip norm 1.0. A separate preliminary v2 run was retained as a training diagnostic. All three v2 updates used at least one outcome subsequently quarantined by the frozen v3.1 reward. Their descendants were excluded from selection before course generation. [Reward and source replay](REWARD_AND_RELEASE.md)

| Frozen v3.1 math arm | New groups | Fresh completions | Known / unknown | New effective updates | Cumulative updates | Training generation tokens |
|---|---:|---:|---:|---:|---:|---:|
| Complete groups | 126 | 1,008 | 484 / 524 | 3 | 5 | 186,875 |
| Partial-known control | 80 | 640 | 327 / 313 | 18 | 20 | 154,155 |

The complete-group arm applies the update only when all eight outcomes are adjudicated and both signs occur. Its three update denominators are eight. The partial-known control excludes unknown trajectories from both the reward statistics and the policy loss, retaining 2–7 samples per effective group. Its 86 selected trajectories included 52 positives and 34 zeroes and averaged 273.0 generated tokens, against 240.9 across all 640. CPU replay recovered the selected indices, denominators, advantages and logged sequence losses. All 21 new updates in the two safe branches had finite positive pre-clipping gradient norms and nonzero measured parameter deltas. At 20 cumulative updates the partial-known candidate failed the independent panel gate. Its greater update count did not qualify it for course evaluation.

## Selection and answerability

The new development release contains 20 rows from 13 distinct training-disjoint sources, including seven pairs. These are source-grounded constructions. A frozen threshold uses answerable accuracy, correct refusals, false refusals and stopping behavior. The complete-group candidate qualified on this release and was selected before opening course outputs. The safe partial-known checkpoints with five and ten cumulative updates also passed the independent gate. Only the selected complete-group model was tested on all 1,000 course rows. The math queue contained 222 certified source-distinct problems, including 38 additions to the original 184. The independent dev result is limited by its small size and lack of verbatim natural word problems.

The separate full-parameter answerability SFT branch trained for 83 updates on 45 verified pairs plus 76 ordinary solutions. It scored 6/20 on the new panel versus its parent's 12/20. All 20 generations reached the length limit and none of seven underdetermined questions was correctly refused. A subsequent 192-completion mixed-reward probe produced four positives, two zeroes and 186 unknowns. It had no complete mixed group and no positive witnessed refusal. No mixed-policy optimizer step was taken. [SFT recipe, diagnostics and mixed-policy gate](ANSWERABILITY_RECIPE.md)

The authorized private archive retains the complete model and tokenizer, resumes, raw generations, course scorer replay and row-wise comparisons. The selected full-model SHA-256 is `e54aa05cbbbb34de0d7d7efec2f642d395ab4245a2c4bfd533063d0235c4486c`, 1,192,265,240 bytes. The independent training branch uses the upstream code and Apache-2.0 license retained in the parent reproduction. [Upstream provenance](UPSTREAM_PROVENANCE.md) · [Evaluation protocol](EVALUATION.md)
