# 05 — Context memory

"Context is not free" — correct, and it is the second-largest line item after the weights. Here is the whole bill at 1M tokens, and the one place where compression is actively dangerous.

**Built (2026-12-06):** planned 4-bit KV; built **BF16 KV**, 20 KiB a token (100K tokens ≈ 2 GB, 1M ≈ 20 GB — does not fit). GDN state **f32** (~60 MB), not BF16. The model's own sparse attention (past 2,048 tokens) runs on the CPU and is checked on the tiny model only; no superkeys, no fp16 window, no 1M run. PLE rows read in BF16 from the checkpoint mmap, no row cache. The tables below are the plan.

**Since (2026-12-07):** KV rows live in 256-token refcounted pages (`src/kv/pages.zig`): copy-on-write, snapshots fork the page tables, reset returns the pages; logits bit-identical to the contiguous layout. Overhead vs contiguous at the decode budget (2048 of 32K tokens): BF16 +5–11%, NVFP4 ~1%. NVFP4 KV is opt-in (`ZINC_KV=nvfp4`, `src/kv/nvfp4.zig`): E2M1 values, an E4M3 scale per 16, an f32 scale per row; 4.625 bits a value, 592 instead of 2048 bytes a token and layer (~5.5 GiB at 1M, `22`). Tiny model vs BF16: mean KL ~1e-3, 92–98% same greedy token; the real model is not measured; the disk cache skips NVFP4 states. An FP8 (E4M3) codec for index keys exists (`src/kv/fp8.zig`) but is not wired in: index keys stay f32 and are not paged. The prefill indexer selects a whole chunk's groups at once (tiled, same selection as token by token; 512-token chunk at 8192 groups 127 -> 6.85 ms). Still no 1M run, no rotation, no fp16 window, no needle on the real model.

**Long context (2026-12-07, docs/35):** a cost model and `zn bench long`; index keys on the GPU for every layer when whole layers do not fit, GPU selection in prefill, gathered K/V for prefill attention, RoPE checked against config.json (plain, f32 as upstream), needle tests to 1.1M positions; what 1M needs on a 30 GB box.

## The bill

| Item | bytes/token | @1M | Where it lives | Precision |
|---|---|---|---|---|
| KV cache (10 attention layers × 2 KV heads × 256 dims × K and V) | 5,120 | **5.37 GB** | host RAM | 4-bit |
| Recent window (last 4K tokens, exact) | — | 0.08 GB | VRAM | fp16 |
| Indexer superkeys (320 values/token, 4-token blocks) | 80 | **0.08 GB** | VRAM | 2-bit |
| Indexer rescore keys | 160 | 0.17 GB | host RAM | 4-bit |
| GDN recurrent state (30 layers × 32 heads × 128×128) | — | **0.03 GB** | VRAM | bf16 |
| **Total** | | **5.73 GB** | | |

Compare: unquantized KV would be 21.5 GB, FP8 would be 10.5 GB. We are at 5.7 GB, and 2.7 GB of that could be removed — see the warning below.

## The KV scheme

*Not built as written (a sketch, `src/kv/kv4.zig`, was never wired in and was removed 2026-12-18). The 4-bit KV that exists is NVFP4, opt-in, with no rotation, sinks or window (status above).*

### Keys: 4-bit, rotated, per-channel

1. Apply the Hadamard rotation **before** RoPE, on each KV head's 256-dim key. This is the RotateKV finding: RoPE pushes outliers into a few channels, and rotating after RoPE does not undo it.
2. Quantize per-channel in groups of 32 (not per-token). Key outliers are concentrated in specific *channels*, so per-token scaling smears one bad channel across the whole token.
3. Store the first 4 tokens (attention sinks) in fp16, plus any token whose key norm exceeds 6σ. KVQuant shows keeping just the sink token in fp16 is worth a large chunk of 2-bit quality.
4. Integral rotation: because the rotation is orthogonal, attention scores are unchanged at full precision. It is free.

### Values: 4-bit, per-token

Value outliers are per-token (one token with a huge magnitude), so the correct axis is the transpose of the key axis. This asymmetry is not a detail — KIVI's whole result is that getting it backwards costs several points.

### The window

The last 4,096 tokens stay in fp16 in VRAM (84 MB). Recent tokens are attended to most often and are the ones whose error is immediately visible. Cheap, obvious, keeps generation coherent.

### Why not 2-bit

NeurIPS 2026, "Length, Not Bit Width": with affine KV quantization, Qwen retrieves at every depth through 96K at FP16, through 64K under strict grading, and only through **32K** quantized. And int8 and int4 produce *identical* pass/fail patterns. The damage is not precision — it is the interaction between quantization and positional structure. A 1M-context engine that silently collapses to 32K of usable context is a fraud.

2-bit with rotation may work. We will test it (`--kv-bits 2`) and only enable it if needle@512K and @1M both hold at ≥0.98. It saves 2.7 GB. Not worth the risk as a default.

## The GDN state: do not touch it

The 30 Gated DeltaNet layers each keep a 128×128 matrix per value head. Total: 30 MiB, constant, forever — it does not grow with context.

The 2026 joint study measured what happens if you compress it: **4-bit state costs ~1 nat**, versus ≤0.03 nats for 4-bit KV. On an 8-bit state, GSM8K dropped 0.600 → 0.345 unless error feedback was added.

So: **BF16, untouched, 30 MiB.** *(Built: f32, untouched, ~60 MB.)* There is no scenario where saving 16 MB is worth a nat. This is also the answer to "what if we optimize that too" — the state is already almost free; the KV cache is where the bytes are.

If the state ever needs compressing (it will not), the correct method is LeapQuant: per-window quantization with high-precision compensator tokens, near-lossless at 8 bits.

## The indexer: the part that makes 1M affordable

Full attention over 1M tokens × 10 layers would read 5.4 GB per generated token — 4.6 tok/s at best. The model instead scores every past token with a tiny 128-dim key and attends to only a 2,048-token budget.

Our job is to make that scoring cheap:

| Stage | Data read | Time |
|---|---|---|
| 1. 2-bit superkey scan over 262K blocks (80 MB, in VRAM) | 80 MB | 0.13 ms |
| 2. 4-bit rescore of the top 4,096 candidates | 1 MB | 0.02 ms |
| 3. Fetch the selected 2,048-token blocks to VRAM | 11 MB over PCIe | 0.44 ms |

**~0.6 ms per token**, versus ~4.6 ms for a flat int8 scan from RAM. The superkey is a 2-bit-per-dimension projection of the 128-dim indexer key — a coarse but sufficient ranker, refined by the exact keys. Two stages, one order of magnitude.

The indexer key is stored per **4-token block** (128 dims per block, 10 layers), so 1M tokens is 262,144 blocks — not 1M keys. That is why the scan is cheap enough to run in VRAM every token.

Prefill builds the superkeys once as tokens arrive: 262,144 blocks × 128 dims × 2 bits = 8 MB of writes per layer, about 84 MB across the 10 indexer layers, a few seconds.

## PLE: on disk, with a row cache

*Built differently: the n-gram table (~38 GB BF16) stays in the checkpoint mmap with `MADV_RANDOM`; the 16 rows a token are prefetched at step start (27 -> ~1 ms a token). No 4-bit table, no cache.*

20.5B parameters in decoder layer 2, read 16 rows at a time. At 4 bits, 10.25 GB. It cannot live in RAM next to a 16 GB pack and a 6 GB context.

Per token, 16 rows are looked up. At 4 bits each row is ~1 KB → 16 KB of random reads per token. NVMe does that in ~30 µs. Even at 100 tok/s that is 0.3% of the time budget.

A 3 GB hot-row cache in RAM covers the rows that recur in your sessions (identifiers, common keywords, library names). At 4 bits a row is ~1 KB, so that is ~3M of the 10M rows. LRU, persisted between sessions, and *row-granular* — TurboQwenFare's port plan is explicit that the whole-expert cache is the wrong shape for PLE.

It is a cache, not a correctness requirement — a miss costs one 4 KB NVMe read, ~100 µs, which is 1% of a token.

## Measurement plan

*None run on the real model yet; `tools/needle.py` exists.*

The KV scheme is not real until these pass:

| Test | Depth sweep | Threshold |
|---|---|---|
| Needle-in-a-haystack @ 256K | 10 depths × 5 reps | ≥ 0.99 |
| Needle @ 512K | 10 depths × 5 reps | ≥ 0.98 |
| Needle @ 1M | 10 depths × 5 reps | ≥ 0.98 |
| Multi-needle (3 needles, 512K) | 5 orderings | ≥ 0.95 |
| Code retrieval: find a function 400K tokens back | 20 trials | ≥ 0.95 |
| Long-horizon: 50-turn session, recall turn 3 | 10 sessions | no drift |

If 4-bit fails any of these, the fallback is 8-bit KV (10.5 GB) and the pack loses 4.7 GB of headroom — which would force the cold experts from 2.67 down to 2 bits, or `down_proj` from 4 to 3.5. That is why this is gated before the pack is frozen.
