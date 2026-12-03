# Historical context-length replay

Both historical models used greedy BF16 generation in vLLM 0.29.0 with a 9,012-token generation limit and engine context 9,497. The course now specifies a 9,012-token total context and platform version 0.31.0.

We rendered the 1,000 original prompts with the archived course template and tokenizer. The ordered prompt-ID digest matched the original engine attestation. For every affected completion, the prompt-primed incremental decoder reproduced its archived text before the retained token prefix was rescored. Both the original and strict-prefix texts were scored with the frozen course scorer.

| Model | Over total context | Historical correct | Prefix correct | Historical/prefix extraction failures | Historical/prefix generated tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 31 | 234 | 234 | 469 / 471 | 485,782 / 474,407 |
| N1-control | 13 | 379 | 379 | 180 / 181 | 342,821 / 338,144 |

On the retained prefixes N1 gained 214 and lost 69 relative to Base. Neither model correctly refused any of the 130 underdetermined questions. These figures quantify sensitivity to truncating historical tokens. New generation under a changed engine configuration can follow a different token trajectory.

Private replay receipt SHA-256 `a2a1b0a7106766d6b08028c41ffd49b43b8e655dcf00ca2bee569f024e7a8df5`. The private 2,000-row fingerprint file has digest `552a06eefaf351d6a8e61702163bbf7809c587113c6b8872c4e8f083a60f9666`.
