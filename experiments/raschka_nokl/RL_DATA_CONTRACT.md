# No-KL data release contract

The scalar runner consumes a SHA-256-pinned JSONL queue with `question_id`, `canonical_question_id`, `source_id`, `problem`, `canonical_answer` and `split`. It indexes the queue in order. The course template receives `problem` unchanged. JSON fields beyond the native contract carry immutable provenance and remain outside the prompt and reward.

Each new release row also has `parent_question_id`, `answer_type`, `target_unit`, `relation_family`, `answerability`, `verification_evidence` and `release_version`. Use `scalar` with `answerable` for an exact scalar serialization supported by the existing reward. Its unit belongs in `target_unit`, and the stem defines the requested numerical unit. `none` with `underdetermined` and the literal reference `None` belongs to the mixed witnessed reward. It requires an intact `pair_id` and two distinct exact target values from assignments satisfying all retained conditions. Full assignments and source evidence belong in the private proof ledger. Group and split follow the parent. Development rows use `split=dev`.

Run the CPU contract check from the checkout with the private queue hash.

```sh
python experiments/raschka_nokl/pool_preflight.py \
  --pool "$V4_POOL" --sha256 "$V4_POOL_SHA" --release "$V4_RELEASE"
```

The answerability view uses `--mode mixed --complete-pairs`. A continuation uses `--parent-pool`, `--parent-pool-sha256` and `--preserve-prefix`. Use the exact previous pool as the comparison input and the checkpoint's attempted-question count as the prefix length. The expanded runner requires that prefix to match, including extra fields and order. A new queue may append independently eligible rows after the prefix. Keep the original pool and hash for resume. The original PR #14 trainer retains its existing checkpoint signature requirement.

The CPU check validates input shape, duplicate identities, scalar encodings, paired layout and the native resume prefix. Provenance and exact mathematical witness replay are independent release steps. Historical checkpoint signatures, training objective, dataset order within previously sealed queues, trainer, and reward entry points use their existing code.
