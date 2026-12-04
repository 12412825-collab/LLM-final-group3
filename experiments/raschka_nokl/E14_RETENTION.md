# Retaining the stopping behavior of e14 during on-policy expansion

The official fullb model remains at 46.10%. A challenger trained on 54 sources answered 7 of 27 fresh internal questions correctly. Fullb answered 9. The challenger gained one answer, lost three and retained six of fullb's nine correct answers. Against its immediate training ancestor e14, it gained two answers and retained all five previously correct answers.

## What sent a small number of answers to the context limit?

Two previous continuations produced eight context-limit completions across seven development questions. Five never completed an answer box. Three continued after completing a box. Five repeated an exact token sequence across the final 512 tokens. All eight first diverged from e14 after only 1–21 common completion tokens.

At the normal e14 ending, every checkpoint ranked a legal stop first on all seven stored token prefixes. At the end of each failed trajectory, its own checkpoint ranked a legal stop second with only 0.010%–0.150% combined stop probability. These are teacher-forced raw-logit measurements on the original token IDs.

In a separate vLLM intervention, each failed model received the same prompt and common prefix. Forcing its own first divergent token led to seven of eight continuations reaching a 768-token diagnostic cap. Forcing the e14 token led to eight natural stops. The e14 model naturally stopped in eight of eight trials with either token. Four of eight failed-model own-token continuations matched every available historical continuation token up to the diagnostic cap. The intervention supports early trajectory sensitivity. Replay differences limit conclusions about an individual historical run.

## Matched training

The matched control continues native e14 FP32 master weights, AdamW moments and RNG with a learning rate of 2.5e-6. Its eight online samples per question form four preassigned pairs. Only fully decidable pairs with both reward values contribute. The single change scales the **past displacement** from the original e14 master weights by 0.25 at every optimizer step. For master weights `w`, reference `a` and the normal AdamW increment `d`, the result is `a + 0.25 * (w - a) + d`. Both arms take the same first step from e14. Later on-policy samples can differ.

| Arm and data | New optimizer steps | Correct on old 37 | Natural stops | Generated evaluation tokens |
|---|---:|---:|---:|---:|
| e14, starting point | 0 | 20 | 37 | 4,680 |
| Matched historical control, 30 sources | 5 | 20 | 34 | 31,664 |
| Carry 0.25, same 30 sources | 4 | 20 | 37 | 5,482 |
| Same treatment, 24 additional sources | 3 | 20 | 37 | 5,444 |

After the matched 30-source run, the control's FP32 parameter distance from e14 was 0.06741. The treatment's distance was 0.01833. The preregistered gate required at least 19 correct, at most two previously correct answers lost, at most one false refusal, at least 36 natural stops, p90 length at most 330 tokens and an actual mathematical update. Both treatment stages passed. The second stage continued directly from the first and retained the original e14 reference.

The two treatment stages consumed 52,997 and 51,941 online generation tokens. Respectively, 20 and 16 trajectories entered loss, including nine and seven pairs with a naturally terminated mathematical error as the negative. Six distinct sources in the additional stage contributed gradients across five relationship families. The 12 training, evaluation and diagnostic jobs charged 1,041 seconds in total.

## Fresh transfer result

The final checkpoint was selected before any fresh scores were opened. The panel contains 27 distinct, source-constructed, answerable questions from 27 held-out source records and eight relation families. The first four use familiar targets. The other 23 use new target formulations. The direct original-source, canonical and target-identity overlap checks with training and earlier development material all returned zero. These questions do not measure naturally occurring word-problem performance or refusal accuracy.

| Model | Correct | Natural stops | Generated tokens |
|---|---:|---:|---:|
| fullb | 9/27 | 27/27 | 8,359 |
| e14 | 5/27 | 27/27 | 6,711 |
| Matched historical 30-source control | 6/27 | 26/27 | 12,923 |
| Final 54-source challenger | 7/27 | 27/27 | 5,115 |

The gain relative to fullb was a reserve-allocation target. Two losses involved the same piecewise-speed relation on distinct sources. The third loss involved distance with a rest interval. On the 23 new-target questions there was one gain and one loss. The historical 30-source control is matched to the first treatment stage. The final 54-source comparison includes the additional data. The fresh result supports preserving fullb as champion.

## Reproducing the executed optimizer

Materialize the pinned low-learning-rate trainer with `prepare_low_lr.py` from the parent change. In that private runtime directory, apply `retention.patch` with `git apply --no-index`, and copy `anchor.py` alongside `precision_master.py`. The two-step patch chain reconstructs deployed trainer SHA-256 `c6ed59b3f32eb738f90431db20671c320094eb8a9889ac6f861ada043d58f15a`. The executed optimizer module is `0e64869c7d288587cc62ce732304e3f6d7d6254d18bed439b8db308be3d7299f`. The sealed run plan supplies the anchor state and manifest hashes, hashes of the modified trainer and optimizer, and the 0.25 carry coefficient. Source manifests, native optimizer states and paired outputs remain in private storage.
