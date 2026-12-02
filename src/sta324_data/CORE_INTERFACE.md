# Core interface and evidence boundaries

Python 3.10+; default modules use the Python standard library only. No model/API, GPU, desktop, browser, or notebook is invoked.

## Commands

With `src` on `PYTHONPATH`, run:

```text
python -m sta324_data ingest --input INPUT --out RUN/ingest
python -m sta324_data extract --documents RUN/ingest/documents.jsonl --out RUN/extract
python -m sta324_data group --candidates RUN/extract/candidates.jsonl --out RUN/group
python -m sta324_data audit --documents RUN/ingest/documents.jsonl --candidates RUN/group/grouped_candidates.jsonl --out RUN/audit
```

`INPUT` can be a private review ZIP/directory with embedded non-executable review-data JSON, or raw source JSONL, or a ZIP containing one JSONL. For multiple JSONL members specify `--member`. `--expected-sha256` binds the exact input file bytes; the directory fingerprint is a different object from the full course archive hash. ZIP members are read without extraction and path traversal/symlinks are rejected. Raw JSONL ingestion streams; invalid/blank records are retained with flags and original bytes in base64.

For a certified course archive, `scripts/run_corpus_cpu.py` additionally requires the exact streamed member SHA-256 and expected row count from the policy. `source.archive_row` is the original one-based JSONL line. `source.locator.row` is the existing zero-based locator index. The certified path records invalid nested WARC UUIDs, unusable archive IDs, and unexpected evaluation markers.

Each stage writes atomic JSONL outputs and a manifest containing input and output hashes, configuration, core source-code hash, exclusive stage counts and nonexclusive flags. An unchanged stage reuses only outputs whose hashes still match. Changed inputs/config/code require a fresh output directory or explicit `--force`. Never point output at the source file. Reuse does not silently append or mix versions.

## Document records

`document_id` binds source WARC identity (or text fallback) and exact source text hash. `source.warc_id` prioritizes `metadata.warc_id`, then source.warc_id, then legacy top-level warc_id; disagreeing fields are retained and flagged. `text` is exact decoded source text. `source.locator` records source filename/member/row, while raw record and text hashes have distinct meanings.

Review packets consolidate repeated source documents while retaining every `review_aliases` entry. Optional priority evidence imports only hash-validated source question/proof spans. It never imports its independently generated answer or derivation as training data.

## Candidate records

Stable `candidate_id` binds document identity, source text hash and question span positions. `question`, `solution`, `answer`, `final_answer` each contain:

```json
{
  "text": "exact source slices joined with two newlines",
  "spans": [{"start": 0, "end": 10, "byte_start": 0, "byte_end": 12, "sha256": "..."}],
  "assembly": "exact_source_spans_joined_by_double_newline"
}
```

Offsets are **half-open Unicode codepoint offsets** and **UTF-8 offsets into the decoded original text field**, not offsets into the JSONL file or compressed ZIP. Spaces trimmed from field edges change the recorded offsets; source text itself is never normalized. `final_answer` remains a verbatim source anchor, which may be a sentence or formula; answer-type classification does not establish a correct numerical answer.

Question and answer headings, explanations, formulas, comments and subsequent questions are separate boundaries. Generic question headings and limited numbered-question fallback prioritize recall. Multiple candidates, prose answers and missing answer anchors remain explicitly unreviewed. A long worked answer can be retained as a solution span as well, flagged `SOLUTION_ANCHORED_IN_ANSWER_SECTION`.

The certified runner enables the `--multientry` recall path. It adds worked example headings, numbered items with local solution boundaries, standalone scenario paragraphs, and table-aware subquestions. Table and prose routes preserve exact source spans and report missing solution/answer evidence. The source profile command checks lengths with the declared Base tokenizer when provided and reconciles every historic QA row by archive ID, WARC ID, source hash and offsets.

Every core candidate has:

```json
{
  "status": "EXTRACTED_CANDIDATE_REQUIRES_MATH_REVIEW",
  "automatic_review": {
    "label_origin": "rule_based_not_human",
    "decision": "UNREVIEWED",
    "training_eligible": false,
    "mathematical_correctness": "NOT_ESTABLISHED"
  }
}
```

The subsequent independent verifier/adjudicator, not the extractor, is responsible for a machine-audited disposition. No core command generates a human annotation or freezes training data.

## Grouping and protected splits

Grouping preserves a union-find edge ledger for same WARC, exact source text, exact normalized question and number-masked trigram near-duplicate matches. Different answers to different subquestions from one document are not an answer conflict. Same-question numeric differences are flagged as potential conflicts; long textual differences remain unresolved instead of being called mathematical contradictions.

Near-duplicate candidate retrieval uses deterministic 16-value MinHash signatures, four bands, bounded bucket/pair counts, and exact Jaccard checks on retrieved pairs. It is approximate; it can miss pairs. Caps are explicit flags. This does **not** prove mathematical structure isolation. Exact source and question relations are checked globally within the loaded candidate pool. No validation set is loaded automatically.

Group splits are reproducible proposals only. Reconcile all protected historical source/skeleton groups before freezing. Growing or changing the pool can change component IDs and therefore split proposals; freeze group membership and use an explicit locked split manifest for training. Default `dev_fraction=0.1` targets hash assignment of components, not an exact item proportion. Candidate grouping holds candidate records in RAM; full100K extraction is streaming, while source-integrity audit indexes full source documents on disk with SQLite. For much larger candidate pools, replace only the grouping backend with the project's chosen scalable implementation and compare edge/partition invariants.

## Actual local smoke run

Input: the supplied private review packet, **not the absent full100K archive**.

- 297 distinct ingested source documents, 300 review aliases, 10 source-bound priority seed cases.
- 1,177 heuristic candidate spans from 216 documents; 81 documents have no supported question boundary.
- 974 candidates have no explicit final-answer anchor. The remaining 203 anchors are **not 203 verified answers**.
- 111 worked solutions were recovered from inside answer sections.
- 213 proposed source/duplicate components. This count is not a count of approved independent mathematical families.
- Source audit: 1,960/1,960 spans recomputed correctly, zero source-integrity failures; mathematical correctness is a separate stage.
- 14 synthetic regression tests passed: source identity precedence, exact Unicode/UTF-8 offsets, multi-question and comments boundaries, worked-answer recovery, seed hash failure, missing answer semantics, false textual versus potential numeric conflicts, same-source split consistency, order invariance, malicious ZIP paths, invalid JSON accounting, verified stage reuse, and tamper detection.

See `runs/core_smoke/pipeline_smoke.json` and stage manifests for actual outputs. Those directories contain private source material and must not be copied to public GitHub.
