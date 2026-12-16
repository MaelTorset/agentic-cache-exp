# KV context editing for agents: ghost memory and header repair (2026-12-15)

Hardware: rented RTX 3090 (24 GB), CUDA, llama.cpp master ca09e073d. Models in Q4_K_M unless noted: Qwen3-4B, Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct.

Question: an agent deletes or masks an old tool result. Every server then re-prefills everything after the edit point. Can the KV cache of the surviving blocks be reused instead, and what breaks if it is?

## Main result: deleted blocks leave a "ghost"

Setup: 8 tool results (llama.cpp docs, about 16k tokens), one is deleted, the model is asked to list the results still present. 3 document sets x 6 deleted positions = 18 cases, Qwen3-8B, runner `scripts/run_context_edit.py`.

| variant | tokens prefilled | ghost (deletion) | exact list | ghost (placeholder) | exact list |
| --- | ---: | ---: | ---: | ---: | ---: |
| full re-prefill (what servers do today) | ~6,800 | 0/18 | 11/18 | 0/18 | 14/18 |
| reuse, no repair (= `--cache-reuse`) | ~26 | 14/18 | 0/18 | 11/18 | 2/18 |
| reuse + recompute ~16 header tokens of the next block | ~42 | 0/18 | 10/18 | 0/18 | 12/18 |
| reuse + recompute the whole next block | ~2,400 | 0/18 | 11/18 | 1/18 | 13/18 |

"Ghost" = the answer still lists the deleted result. Tokens computed after the deleted block keep traces of it in their KV, even after the block is removed and positions are RoPE-shifted.

Recomputing only the first ~16 tokens of the block that follows the hole removes the ghost and keeps list accuracy close to a full re-prefill, for about 0.6% of its prefill.

## Same effect in llama-server

`llama-server --cache-reuse 256`, pure deletion of one tool result (`prefix-bench/edit_bench.py`):

- prefill after the edit: 13,542 tokens / 3.6 s without cache reuse, 1 token / 37 ms with it;
- the deleted result is still cited: Qwen3-8B 12/12 runs, Qwen3-4B 3/12, Llama-3.1-8B 6/8, Mistral-7B 0/8.

With a placeholder instead of a deletion, `--cache-reuse` reuses nothing (9,709 tokens re-prefilled either way), because a batch cannot write into a gap of a cached sequence (`llama-batch.cpp`, positions must continue the sequence). The runner works around this with a scratch sequence truncated at the gap and a partial `seq_cp`.

## By model family (runner, header repair)

| model | ghost, no repair | ghost, header repair |
| --- | ---: | ---: |
| Qwen3-8B | 14/18 | 0/18 |
| Llama-3.1-8B | 4/12 | 0/12 |
| Mistral-7B | 0/12 | 0/12 |

Phi-3.5 was not tested (no GQA, KV did not fit in 24 GB at this context).

## What the ghost keeps, and what it does not

- Content leak: a secret placed in the deleted block was never reproduced (Qwen3-8B, 0/18), even without repair. The KV keeps that a block existed, not what it said.
- "Ghost compaction" (use the ghost as a free summary of deleted blocks): refuted. Ghost minus floor = +0 points on Qwen3-8B, Qwen3-4B and Llama-3.1-8B; when the model cites the deleted block it uses the heading of the neighbouring block.

## Chained deletions

Masking the m oldest results (rolling window, `scripts/run_rolling_drop.py`), m = 1, 2, 4, 6, 2-3 cases per cell:

- no repair: Qwen3-8B cites a deleted block in 11/11 cases, Llama-3.1-8B in 6/12;
- header repair of the first remaining block: Qwen3-8B 0/11, Llama-3.1-8B 1/12 (at m = 2, where the clean prefill also has 1/3); exact lists at the level of a clean prefill.

Small N: this shows the repair composes, it does not measure a rate.

## Other measurements from the same session

- Prefix sharing, 4 sub-agents on a 20k-token shared prefix, Qwen3-8B: 23.3 s stock vs 6.07 s with the prefix computed once (-74%). Same ratio on Qwen3-1.7B.
- Fan-in (stitching sub-agent result branches into the orchestrator, 36 cases, 93.8% of the orchestrator prefill avoided): Qwen3-8B 21/36 correct, same as clean prefill (21/36); recomputing the last result 36/36. Qwen3-4B: 23/36 stitched, 24/36 with last result recomputed, 32/36 clean.
- Recompute curve after a mid-context deletion (Qwen3-4B, 36 cases): recomputing 12.5% of the suffix next to the hole removes 69% of the logit damage; the same budget next to the question removes almost none.
- Stale KV as a speculative drafter (teacher-forced): 93.7-99% per-token acceptance after a deletion, 88.9-91.7% after fan-in. The drafter costs as much as the full model, so this only helps latency.

## Bug found on the way

With `kv_unified = true`, `llama_memory_seq_add` on a `seq_cp` copy also shifts the source sequence, because the cells are shared. Reported as [ggml-org/llama.cpp#34885](https://github.com/ggml-org/llama.cpp/issues/34885), fix in progress in [#34910](https://github.com/ggml-org/llama.cpp/pull/34910).

## Prior work

Selective recompute when reusing KV across contexts exists (CacheBlend, EPIC, KVCOMM). Masking old observations in the KV is in AKV (arXiv 2610.28577), without repair. What these measurements add: the ghost effect of reuse-after-deletion as it exists today in `llama-server --cache-reuse`, its dependence on model family, and that a ~16-token header recompute removes it.

## Files

- Runner changes: `native/semantic_kv_runner.cpp` (`--kv-unified`, partial copy, truncating remove, `verify` op).
- Scripts: `scripts/run_*.py` / `scripts/analyze_*.py` (context_edit, rolling_drop, fanin, recompute_curve, lossless, ghost_compaction, seam_repair), `scripts/server_bench/` (llama-server benchmarks).
- Raw results: `benchmark-research-conclusion/data/2026-12-15/`.
