# Shared-prefix sub-agents on llama-server: protocol (written before any measurement)

Date: 2026-12-15. Machine: MacBook Pro M1 Pro (16-core GPU, 32 GB), Metal. llama.cpp master ca09e073d, stock `llama-server`.

## Question

N sub-agents start at the same time with the same long prefix (system prompt + tool definitions, ~20k tokens) and a short private task (~300 tokens). Does stock llama-server prefill the shared prefix once or N times, and how much time and KV memory would real prefix sharing save?

## Conditions

- `stock`: `llama-server -np N`, N requests sent at the same time. Variants: default KV layout and `--kv-unified`; prompt cache in RAM at its default (8 GiB).
- `stock-staggered`: same server, request i+1 sent once request i has started decoding (the prefix of a busy slot is not in the RAM cache).
- `ideal`: lower bound for a server that shares the prefix KV between slots (seq_cp, as validated in agentic-cache-exp): prefill the prefix once, then the N suffixes on top of it. Measured on one slot: request P+s1, then P+s2..P+sN reuse the cached prefix; ideal time to all first tokens = T(P+s1) + sum of the suffix prefills.

## Metrics

- `ttft_all`: wall time from the first request sent to the last first token received.
- prompt tokens actually evaluated (`timings.prompt_n`) and reused (`cache_n`) per request.
- KV memory: context needed to hold the N sequences, N*(P+s) without sharing vs P+N*s with sharing, and the KV buffer size llama-server reports for each.

## Kill criterion (fixed now)

If `ideal` improves `ttft_all` by less than 30% over `stock` at N=4, and stock already avoids re-prefilling the shared prefix in the concurrent case, the line stops. A gain of 30% or more on time or memory, with stock re-prefilling the prefix, justifies an upstream issue with these numbers.

## Models

Qwen3-1.7B-Q8_0 (main). Llama-3.2-1B-Instruct-Q4_K_M as a second check.
