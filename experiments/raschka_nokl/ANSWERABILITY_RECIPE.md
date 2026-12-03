# Answerability SFT after the 432-point No-KL checkpoint

Kaicheng Mao's staged experiment trained a math GRPO checkpoint on 150 underdetermined and 400 ordinary examples for two epochs at LR 2e-6, followed by mixed GRPO. The SFT stage reported 67.7% correct refusals and 22.1% false positives. Here the questions, numerical witnesses and supervision come exclusively from the authorized course corpus. [Author's stage experiments](https://www.maokaicheng.me/en/blog/grpo-math-reasoning)

## Released supervision and optimization

The frozen release contains 45 complete pairs and 76 ordinary math solutions, 166 examples from 121 source documents. The 45 underdetermined examples account for 27.1% of the dataset. All source documents were already in the certified 184-question math training pool. The pairs cover 24 single-variable equations, four areas, four discounts, two fraction-remaining problems, four inverse percentages, three ratio shares and four unit prices. Each removal retains the target and every remaining condition. Two deterministic assignments satisfy those conditions and produce different exact targets. Ordinary examples use source-bound calculations. The manifest digest is `c97cd9ebc95096ccb07c0df969a7495be450172289f0a69dd98b1a5a6e228f76`.

The first SFT parameters came from the full attempt-10 model, SHA-256 `50ca340f1cf3721250969f2f31a539035a699bfdaab6b51b0b753f781a2a7ce5`. A fresh full-parameter AdamW supervised optimizer used FP32 master weights, BF16 autocast, ordinary template termination, uniform target weighting and the existing optimizer-batch token reduction. Seed 42, microbatch 1, accumulation 4, warmup fraction 0.03, maximum LR 2e-6, clip norm 1, weight decay 0.01. The full two-epoch schedule consumed 17,080 supervised tokens over 332 example exposures and 83 real updates. The halfway checkpoint was saved at update 42.

The existing course trainer is identified by source SHA-256 `2ce66101f4c4ee252732f5f0c3394c59725582f8729c19eedc05493168168fc9`. It is the archived runtime variant of the team's `sc_train.py`, with a training-only export option. Users with the course package can set `COURSE_SFT_TRAINER` to that file and `PYTHONPATH` to the matching course runtime. The small [SFT adapter](answerability_sft.py) verifies the original Base and template through the existing trainer, checks every native parent file against the independent reload receipt, and admits the pinned parent for full-parameter SFT. Set `NO_KL_PARENT_RELOAD` to that parent receipt and `RL_CHECKPOINT` to the original attempt-10 checkpoint directory containing `manifest.json` and `model/`. The other environment variables refer to private course assets.

```sh
python answerability_sft.py train --data-kind prepared --prepared "$SFT_DATA" \
  --course-approval "$COURSE_APPROVAL" --model-approval "$MODEL_APPROVAL" \
  --model-dir "$COURSE_BASE" --template "$COURSE_TEMPLATE" --config answerability-sft.json \
  --experiment SC-F-a --experiment-id SC-Raschka-AnswerSFT --end-supervision template \
  --audit-loss --audit-update-step 1 --no-dev-generation --checkpoint-step 42 \
  --initial-checkpoint-run "$RL_CHECKPOINT" \
  --initial-checkpoint-manifest-sha256 b54a9853daf07918741177977ca8c76ce1a823c128045cfd8db471eaa8320739 \
  --device cuda --precision bf16 --output "$NEW_PRIVATE_SFT_OUTPUT"
```

The public numeric configuration and the executed configuration have identical canonical JSON digest `a5c4d731374bfeb6c2c9eeca6e311012e1e2f79d876b36687f99d2b372f82299`. The portable wrapper reproduced the exact label hash, batch-order hash, exposure count and optimizer plan using real private assets in CPU plan-only mode. The reference run verified its full export in a separate Transformers process. SFT output SHA-256 `8608ed30739d2c5b1dbf36da158f8d198a699c2c720b7dc0746516de8755ba8f`. The first update changed 585,245,972 values. The initial L2 norm was 1446.7829336144034, exactly matching the independent whole-champion CPU measurement. The original Base gives 1446.7831829444522. Independent reconstruction of the logged initial-to-final maximum logit change also selected the champion within 0.000020, versus a 0.122845 discrepancy for Base.

## Matched development outcome

The SFT challenger scored **6/20** on new-source material versus **12/20** for its parent, with zero gains and six losses. Both models answered zero of seven underdetermined cases and emitted zero explicit false refusals on the 13 answerable cases. All 20 champion outputs stopped naturally. All 20 challenger outputs hit the context limit, consuming 174,122 tokens against 2,422 for the champion. On the full 248-row development collection the SFT export clipped 248 times and scored 120/248 versus 199/248. Its 17 correct refusals were confined to the previously seen pairs. Across 216 answerable items, explicit false refusals rose from zero to three. This challenger was ineligible for course evaluation. The 432 local champion remains intact.

## Fresh mixed No-KL phase

On the course CUDA allocation, the private entry point is `python -Bu "$MIXED_BUNDLE/mixed_stage_v31.py"`. It requires the independently reloaded SFT export and the frozen 166-question train queue `dfc2705bc4b497cc1b93dc9ba0a70f543800bb2f371e210206f220ceb0910f1e`. The scalar reward source is v3.1 with digest `4f592e3f35a5efcad19ef8e6f34bccff38309c4000f36ab547a8072298cf8ebc`. The binary [mixed outcome function](reward_mixed.py) admits an unambiguous terminal literal `None` on witnessed underdetermined references, and a unique scalar wrong answer scores zero on those questions. Ambiguous, conflicting or truncated responses on the witnessed side abstain. The policy applies the scalar reward to answerable rows. Correct refusals receive the same reward as correct scalar answers.

The entry first takes fresh eight-completion groups from the SFT policy for 8–24 training questions. It requires observed correct refusals, correct scalar responses and at least one complete non-uniform reward group. If that gate passes, it uses a disjoint 32-question queue segment, a newly initialized RL AdamW and seed 42, up to five effective mixed-group updates. It reuses the Raschka sampler, complete-group advantages and full sequence likelihood. The probe and optimization attempts have separate raw logs, token counts and policy identities. An unchanged course scorer evaluates the development and course outputs.
