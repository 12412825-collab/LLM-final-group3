# Reproduce the local transfer evaluation

The training reward and the course scorer serve different purposes. All transfer results in this reproduction use the frozen team scorer on the model's single free completion. The designated submitter handles any separate platform submission.

## Assets and pinned software

Provide the authorized course Base with its original tokenizer files, course template, and a complete local Hugging Face model export. Keep inputs, references, weights and raw generations in private directories. The campus evaluation used vLLM 0.29.0 with BF16; the documented platform version is 0.31.0. The checked-in portable entry point supports Python 3.11 or later; generation requires the campus Transformers and vLLM environment. CPU scoring replay uses the standard library.

Use the original LF bytes of `src/sta324/evaluation.py` at commit `4040f837131c49a5581aa03b9b34893b23f3c6d4`. The frozen scorer digest differs from the copy on the reproduction branch's original main base. From a repository checkout containing that commit, set `SCORER` to a private output path and extract the Git object in binary mode:

```bash
export SCORER="$PRIVATE/frozen_evaluation.py"
python -c 'import hashlib,os,pathlib,subprocess; b=subprocess.check_output(["git","show","4040f837131c49a5581aa03b9b34893b23f3c6d4:src/sta324/evaluation.py"]); assert hashlib.sha256(b).hexdigest()=="8e99492c0f979d94db452a12520b0490dd60de19f2efc9d6e31eec33d7ad4991"; pathlib.Path(os.environ["SCORER"]).open("xb").write(b)'
```

The public raw file at the same commit has the same digest. [Frozen scorer source](https://github.com/12412825-collab/LLM-final-group3/blob/4040f837131c49a5581aa03b9b34893b23f3c6d4/src/sta324/evaluation.py)

## Generate and score

Run from the repository root on the allocated GPU. `COURSE_BASE` is the course model directory; `WEIGHTS` is the evaluated model directory with its single `model.safetensors`; `WEIGHT_SHA` must come from the corresponding frozen model or exported checkpoint manifest. `PRIVATE` is a personal output root. Give each call a new output directory.

```bash
python experiments/raschka_nokl/evaluate.py \
  --format novel --input "$NEW_DEV" --input-sha256 4731f8207d4c4d86d06616bc3d43e05dee84d06736d04766e5ac6e6a068986cf \
  --course-base "$COURSE_BASE" --model "$WEIGHTS" --model-sha256 "$WEIGHT_SHA" \
  --scorer "$SCORER" --output "$PRIVATE/novel/$ARM"
```

The prospective 13-row release supplies `problem`, `canonical_answer` and `relation` or `answer_type`. For the frozen 215-row combined development panel use the prompt-only JSONL and its separately ordered references:

```bash
python experiments/raschka_nokl/evaluate.py \
  --format panel --input "$PANEL_QUESTIONS" --input-sha256 39e5ca08ce15da0325726b75d239dd7d38a2bed4882d13447dda628da37a7244 \
  --refs "$PANEL_REFS" --refs-sha256 6122c334d9cc2235d921e37c730fc8ce8921459da92ea8233c61fdb1192697f5 \
  --course-base "$COURSE_BASE" --model "$WEIGHTS" --model-sha256 "$WEIGHT_SHA" \
  --scorer "$SCORER" --output "$PRIVATE/internal/$ARM"
```

The input schema for this panel is `question,question_sha256`; each reference supplies `id,answer,relation` and can also contain tier and source metadata. The same ordered input and reference files apply to Base, N1-control and each saved attempt. Preserve the signed checkpoint selection before opening course outputs. The historical internal forward and inverse panels each contain 42 constructed questions, and the 48/32 panels were already seen during earlier development.

Once a single challenger has been selected, use the exact 1,000-row course file with the same frozen scorer. Repeat the command for the two comparators and that one challenger. `ARM` names the model in the private output tree. The original Base SHA-256 is `cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba`; the retained N1-control digest is `723bf4d3855135f0ad6c5bbc357f237bab10ff37f6064af843a1804bd671f3c6`.

```bash
python experiments/raschka_nokl/evaluate.py \
  --format course --input "$COURSE_VALID" --input-sha256 33bb1eb0ae12a99d59907e6437de859554c557cf3b1e2b47e184541178e0a6b3 \
  --course-base "$COURSE_BASE" --model "$WEIGHTS" --model-sha256 "$WEIGHT_SHA" \
  --scorer "$SCORER" --output "$PRIVATE/course/$ARM"
```

The course release has 1,000 scored rows and 999 distinct question texts. Generation sends every row in order. Scoring joins by row position and checks the text hash, preserving both appearances of the repeated prompt. The model receives only the rendered questions. Scoring uses the references after generation.

## Freeze a challenger before course generation

The frozen selection policy has SHA-256 `f7049faa10c80a172db545c5b4505ada8c18bfe11c3e10c6eb63b42e70a2030d`. Score saved attempts 10, 25 and 50 on the prospective 13 and internal 215 rows. If the latest checkpoint has fewer than five effective updates, continue the same policy to the next planned checkpoint, up to attempt 100. A checkpoint needs at least one effective update. Exclude it if accuracy has fallen at least 20 percentage points relative to Base on **both** the fresh and target-change panels. Also exclude it if its total internal correct count is at most half of Base's and the count of rows clipped or unextracted is both higher and at least twice Base's. Count each affected row once.

Rank eligible checkpoints lexicographically by prospective accuracy, the mean accuracy on fresh and target-change panels, and the mean accuracy on the two seen regression panels, then prefer fewer combined generated tokens and the earlier attempt. Freeze the winning weight digest and selection evidence before running the course file. If every checkpoint is excluded, skip course generation.

## Protocol and evidence

- Render a single user message through the original template using `add_generation_prompt=True`. Encode with `add_special_tokens=False`. The template SHA-256 is `8673dc788378c69c2a7a53f4f55724532eebd68cf78b0ca2fb1869101be15f9c`.
- Use vLLM BF16, greedy `temperature=0`, `top_p=1`, `n=1`, seed 42 and stop IDs `151643,151645`. Set the engine context to 9,012 and each request's generation limit to exactly `9012 - len(rendered_prompt_token_ids)`. Reject a prompt that exhausts the context. Campus settings were eager execution, maximum 80 sequences, GPU memory utilization 0.5 and `generation_config="vllm"`.
- `raw.jsonl` retains the raw text, token IDs, prompt and completion lengths, stop reason and per-row cap. `scored-rows.jsonl` records row-wise eligibility for pairing, correctness, extraction, refusal, stop and length. `scores.json` contains the original scorer's aggregate reports. `receipt.json` records hashes and measured generation time. Only completed, hash-verified receipts count as complete runs.
- For paired gains and losses, zip scored rows in order, verify each row number and question hash, and count incorrect→correct and correct→incorrect transitions relative to the same comparator. Retention is correct→correct divided by the comparator's correct count. Split on the exact reference string `None`; full course contains 870 answerable and 130 underdetermined rows.

For a CPU replay, substitute the following two arguments for the model and tokenizer arguments in any command above. Use the raw hash from the original completed generation manifest. The scoring command creates a new output directory and reads the already committed raw output.

```bash
--replay-raw "$ORIGINAL_RAW" --raw-sha256 "$ORIGINAL_RAW_SHA"
```

The private campus job used an existing generation runner with SHA-256 `8ec20cbefc9ee723bb944496e1772d56fde186ab7ed25edbda454f27dbd03b89` for the two development panels. The course variant has SHA-256 `bbb759584abd6cb1dbe0795e56b86d40068ff8357eedcd6974b8077611885332`; its single input-cardinality change admits the known duplicate course row. The public `evaluate.py` exposes the same engine and sampling calls with user-supplied private paths. Its CPU replay reproduced all 167 correct outcomes, 38,803 generated tokens and 213 natural stops on the 215-row frozen N1-control panel. A separate synthetic replay confirmed that identical prompts with different row references receive independent scores. Live engine execution and machine timings for this experiment come from the private campus runner.

All 215 question hashes, correctness flags, finish reasons and token counts matched the historical paired rows individually. A second CPU check ran both generation functions with the real course tokenizer and a recording vLLM replacement on two synthetic prompts. Engine arguments, prompt token IDs, per-row sampling arguments and emitted raw records matched exactly, including the different remaining generation limits of 8,723 and 8,720 tokens.
