---
type: Design
title: Lightweight text-only embedding families
description: Design notes and Stage-0 parity for multilingual_e5, qwen3_embedding, and embeddinggemma300m text encoders on the shared core.
resource: src/families
tags: [embedding, text, e5, qwen3, gemma3, parity]
status: stable
generated:
  by: human:samhv
  at: '2026-12-12T18:25:00Z'
---

# Overview

Three lightweight text-only families extend the `Encoder` trait with `Image = ()` (skipping `preprocess.rs` cleanly):

| Family | Model | Dim | Context | Pooling | Params / Disk |
|---|---|---|---|---|---|
| `multilingual_e5` | `intfloat/multilingual-e5-small` | 384 | 512 | `Mean` | ~118M / 471 MB |
| `qwen3_embedding` | `Qwen/Qwen3-Embedding-0.6B` | 1024 | 32K (default cap 8K) | `LastToken` | ~596M / 1.19 GB |
| `embeddinggemma300m` | `google/embeddinggemma-300m` (`unsloth/embeddinggemma-300m`) | 768 | 2048 | `Mean` + `post_pool` (`2_Dense -> 3_Dense`) | ~308M / 1.21 GB |

# Family specifics

## `multilingual_e5`

- **Architecture:** 12-layer BERT (`hidden=384`, `heads=12`, `head_dim=32`), standard `LayerNorm`, `Activation::GeluExact` (`gelu_erf`), bias on Q/K/V/O and MLP projections, learned `position_embeddings` (`position_ids = 0..s`) and `token_type_embeddings` (`0`), bidirectional `padding_mask`.
- **Scaling:** `q` multiplied by `1 / sqrt(head_dim)` (`1 / sqrt(32)`).
- **Prompts:** `query: ` and `passage: `.

## `qwen3_embedding`

- **Architecture:** 28-layer causal Qwen3 (`hidden=1024`, `heads=16`, `kv_heads=8`, `head_dim=128`, `rope_theta=1_000_000.0`), `RmsNorm::new` (standard weights, not `1 + weight`), `q_norm` & `k_norm` on heads before RoPE, `Activation::Silu`, causal `causal_padding_mask` over right-padded rows.
- **Termination & pooling:** Every sequence appends `<|endoftext|>` (`eos_token_id`) when absent; `Pooling::LastToken` reads state at `length - 1`.
- **Prompts:** `Instruct: <task>\nQuery:` for queries; empty string for documents.

## `embeddinggemma300m`

- **Architecture:** 24-layer bidirectional Gemma 3 (`hidden=768`, `heads=3`, `kv_heads=1`, `head_dim=256`, `5:1` sliding/full pattern, `rope_local_base_freq=10_000.0`, `rope_theta=1_000_000.0`), `RmsNorm::new_plus_one` on all layer/head norms, input embeddings scaled by `sqrt(hidden_size)`, `q` scaled by `1 / sqrt(query_pre_attn_scalar)`.
- **Bidirectional sliding window:** Hugging Face `Gemma3TextConfig` with `use_bidirectional_attention=true` halves the configured window (`sliding_window=512` becomes `|q - k| <= 256`), so `padding_mask` uses `Some(cfg.sliding_window / 2)`.
- **Projection heads:** `Encoder::post_pool` applies `2_Dense` (`768 -> 3072`, no bias) then `3_Dense` (`3072 -> 768`, no bias) before `Encoder::finish` L2-normalizes.

# Stage-0 Parity (Metal f32 vs Python CPU f32 sentence-transformers)

| Family | Reference Fixtures | Batch 1 `min cos` / `max \|diff\|` | Batch 4 `min cos` / `max \|diff\|` |
|---|---|---|---|
| `multilingual_e5` | `bench/e5/reference.py` (5 texts x 2 prompts) | `1.000000` / `1.79e-7` | `1.000000` / `1.79e-7` |
| `qwen3_embedding` | `bench/qwen3/reference.py` (5 texts x 2 prompts) | `1.000000` / `4.81e-7` | `1.000000` / `4.81e-7` |
| `embeddinggemma300m` | `bench/gemma300m/reference.py` (3 texts x 2 prompts) | `1.000000` / `2.83e-7` | `1.000000` / `2.83e-7` |
