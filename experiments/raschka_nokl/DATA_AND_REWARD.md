# Course data and training reward

The frozen pool contains 184 canonical problems from 184 different course documents. Independent fractions or arithmetic programs reproduced each target from an indexed source span. The release contains 106 previous source-IR problems, 24 single-variable equation problems, 10 previously released exact arithmetic problems, 35 additional arithmetic problems from the training partition and 9 problems from a bounded portion of the existing index. Only the problem and scalar target enter reinforcement learning.

| Relation | Training problems |
|---|---:|
| Exact arithmetic | 45 |
| Single-variable equation | 24 |
| Original total from a percentage | 24 |
| Rate conversion | 20 |
| Ratio share | 17 |
| Length, mass, time and volume conversion | 36 |
| Other direct conversion | 1 |
| Area | 7 |
| Unit price | 4 |
| Discount balance | 4 |
| Fraction remaining | 2 |

A separate development release contains 13 previously unused sources and canonical problems in eight relations. Its questions use source-grounded construction templates. It contains zero independently verified verbatim natural application problems. Reuse of mathematical templates limits what this panel measures. The existing 42-source, target-change and arithmetic panels retain their status as development regressions.

The builder checks the approved course archive, its indexed document copy, split and lineage manifests. It looks up the individual source records, binds the source spans and replays the established deterministic renderers and mathematics. It excludes historical externally adjudicated material, development and verifier sources, protects prior group closures and uses course-validation question fingerprints solely for overlap exclusion. No validation predictions or answers are used to produce training data or tune this reward. Training and the new development release share zero source IDs, canonical IDs or prompts.

## Frozen training contract

The course requests one final answer in a single box. The training adapter in reward.py implements that contract on the scalar domain. Its comparison tolerance is an absolute 1e-9, computed using exact rational arithmetic on the supported numerical literals. Independent synthetic checks exercise fractional, decimal and exponent forms, close threshold cases, malformed and conflicting declarations, role boundaries, refusals and truncation.

| Observable outcome | Training reward |
|---|---:|
| One unambiguous terminal numeric box within tolerance | 1 |
| One unambiguous terminal numeric box outside tolerance | 0 |
| Explicit boxed None on a verified answerable scalar question | 0 |
| Natural EOS with no indication of a box | 0, counted as a contract failure |
| Token limit reached with no indication of a box | 0, counted as a truncated contract failure |
| Token limit reached after a unique, complete, supported terminal declaration | Score that declaration and record truncation |
| Multiple boxes, partial box, alternate boxing macro, trailing substantive content, other role, unsupported scalar or reference, infrastructure failure | UNKNOWN |

In the two missing-box cases, “no box” means no recognized indication of a box, including alternate syntax. A mathematically correct plain-text answer can receive a contract failure because the requested box is missing. A complete but unsupported boxed expression, dimensioned quantity or percentage abstains. Only the unique declared terminal scalar is compared. The formal scorer remains separate. Exact reward on this supported domain does not assert correctness of the full reasoning trace.
