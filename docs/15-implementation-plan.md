# 15 — Implementation plan

Rewritten **2026-12-06** from the plan to what is built; status updated **2026-12-07**. The engine runs the real checkpoint end to end; the original milestones (M0–M9) are kept below with what happened to each, then what remains, in order. The audit backlog and its item-by-item status are in `22`; ZIR in `23`.

## 1. Repository layout (as built)

```
src/
  main.zig, config.zig, preflight.zig   CLI dispatch, exit codes, hardware probe
  cli/          gen, serve, quant, calib, kld, gate, zir, tokenize, pull (+ --mtp), mtp-accept,
                vision-check, bench (gpu, experts), launch (claude/codex/pi/hermes/opencode), wizard, setup, load
  engine/        the model: model, attn, indexer, gdn, ple, moe, hyper, prefill, prefill_dev,
                devstep (GPU-resident decode), xcache (VRAM expert cache), gpu, bpx (bitplane experts),
                xfile/qmat/quantize (quantized experts), calib, kld, session, snapshot, disk_cache,
                spec, mtp, vision, image, vision_input
  zir/          ZIR packages: manifest, build, verify, stamp, mount (docs/23)
  quant/        BP2/BP3/Q4 packing (Zig + C), rowq (PLE row codecs)
  cpu/          AVX-512 kernels gemv_bp2/bp3/q4, batched gemm_bpx, pool, barrier
  oracle/       scalar C oracles for the three kernels
  gpu/          hal.zig, cuda_hal.c (Driver API), matvec.cu -> PTX; rocm/intel stubs (no kernels)
  tok/          BPE, pre-split, chat template, stream decoder, sampler, ASCII filter
  server/       http (OpenAI chat, Anthropic messages), responses (OpenAI Responses), tool calls
  pack/         safetensors reader (used); qpk/packer (old .qpk pipeline, unused by the engine)
  kv/           pages (paged KV, wired in), nvfp4 (opt-in KV codec), fp8 (codec only), store (unused)
  sched/, trace/  expert cache, router, trace: unit-tested sketches, not wired in
  third_party/  Wuffs v0.4 (PNG/JPEG decode)
tools/golden/   NumPy oracle, transformers check, tokenizer comparison, vision reference
tools/gate/     held-out gate texts and thresholds
tools/needle.py long-context check
gui/            desktop client for zn serve (PR #6)
```

Language split held: Zig for control, C for kernels and oracles, PTX built from CUDA C, hand-written assembly for BP3/BP2 (`src/cpu/*_zen5.S`).

## 2. Milestones: what happened

| Milestone | Plan | Status 2026-12-06 (2026-12-07 in italics) |
|---|---|---|
| M0 Preflight | measure, print tier, refuse | **Built** (`zn preflight`). Refusal is not enforced by `gen`/`serve`. |
| M1 Pack skeleton | `.qpk` round-trip | Built, then **abandoned**: the engine reads safetensors directly plus an experts file. |
| M2 Quantizer + `gemv_bp3` | GPTQ, ≥150 GMAC/s/core | **Built differently**: fitted scales + importance weighting (`zn calib`, `--imatrix`), no GPTQ/rotation. Kernels 176–189 GMAC/s/core in L2, bit-exact with oracles. |
| M3 One layer | layer-0 KLD < 0.01 | Skipped; checked whole-model instead. |
| M4 Full CPU model | PPL within 2% on 100K tokens | **Built**: forward pass matches the NumPy oracle, which matches transformers. Bitplane experts: ppl 6.357 vs 6.340 (0.3%) on 511 positions only, KL 0.108, 86.5% top-1. |
| M5 GPU prefill | 16K chunks, TTFT@16K < 30 s | **Built differently**: 512-token layer-major chunks, batched GPU trunk, GDN recurrence on GPU, experts on CPU. 65 tok/s at 1,275 tokens. *Since: tiled int8 GEMM, chunk-parallel GDN, batched CPU expert GEMM, tiled indexer; benchmarks only, not timed on the real model.* |
| M6 Split dispatch + cache | measured hit rate | **Not built** as planned. No VRAM to spare (`21`). Decode instead: trunk resident on GPU, experts on CPU, best 30.9 tok/s. *A small VRAM expert cache exists (`xcache.zig`): 3–4 experts a layer here, 14–22% of expert uses, no speedup above the noise.* |
| M7 4-bit KV, indexer, 1M | needle@1M ≥ 0.98 | **Not built**: KV is BF16; sparse attention checked on the tiny model only. *NVFP4 KV opt-in (`ZINC_KV=nvfp4`) and a tiled prefill indexer exist, tiny model only; no needle or 1M run.* |
| M8 Prefix store | byte-identical restore | **Built differently**: prompt snapshots in memory and on disk (`~/.zinc/cache`), not content-addressed pages. *KV now in refcounted 256-token pages shared between snapshots (memory only), logits bit-identical to the contiguous layout.* |
| M9 Replay, gate, recert | | **Not built.** `zn kld` is the only quality gate. *`zn gate` built (docs/04); by the `zn kld` figure (KL 0.108) the current experts fail it; not yet run on the real model. No replay, no recert.* |

Also built, not in the plan: `zn serve` (OpenAI chat, Anthropic messages, Responses for Codex; threaded, keep-alives, resumable prefill), agent launchers, tokenizer matching HF on 114 files, GUI. Codex fixed a planted bug end to end on the real model. Since (2026-12-07, tiny model or synthetic tests only): image input end to end, MTP drafting (opt-in), ZIR packages (build, verify, load), `zn wizard` (the whole setup), server hardening (Host/Origin, limits, deadlines, optional API key, per-request PRNG), MIT OR Apache-2.0 license.

## 3. What remains, in order

1. **Memlock**: when the lock fails the experts are now copied into RAM (decode 10-29 tok/s on the loaded desktop, 4-8 before); measure with the lock held once the limit is raised.
2. **GPU kernel time** (~12 ms a token): the medium int8 shapes on the block kernel (512x2048 at 67 GB/s), then fewer launches (merge matrices that share an input: GDN qkv/z/a/b, hyper down/inject). *Done or dropped: matrices sharing an input run as one launch, ~240 launches a token fewer; the medium-shape kernels tried gave nothing (`21`). Not timed on the real model.*
3. **Attention core and PLE on the GPU**: fewer round trips per token (`09` item 2). *Deprioritized 2026-12-07: the attention core costs ~1 ms a token; PLE now makes one round trip.*
4. **MTP from the base model's head** (PR #9, merged): fetch the head, measure acceptance with `zn mtp-accept`, then decide. *Fetching (`pull --mtp`) and drafting (`--mtp FILE`) are built; acceptance and speed are what remain.*
5. **Long context on the real model**: needle runs, then a long agent session.
6. **VRAM expert cache**: built (routing measured as concentrated, `09` item 3); pays only with more free VRAM (`21`).
7. **A full Claude Code session** against the real model; opencode and pi end to end.
8. **`zn pull --run`** exercised; install scripts re-tested.
9. **Real-model checks of the 2026-12-07 work**: `zn gate`, prefill timing (`22` PF-01), `zn vision-check`, NVFP4 KV quality, a ZIR package built from the real model.

## 4. What must not be built yet

| Thing | Why not yet | When |
|---|---|---|
| HIP backend | No AMD card | If a card exists |
| QAT, GPTQ, rotation | Calibrated 3-bit PTQ already at KL 0.108 | Only if a real task regresses |
| 4-bit or 2-bit KV by default | BF16 is ~2 GB per 100K tokens; no long-context need measured. *NVFP4 exists opt-in (2026-12-07).* | After real-model needle runs |
| ~~VRAM expert cache~~ | ~~No spare VRAM; hit rate unmeasured~~ *Built anyway, small, after the router histogram showed concentrated routing (2026-12-06)* | ~~After the router histogram~~ |
| Lookup-draft speculation by default | Indexed lookup at depth 8 in `gen` and `serve` (`21`) | `--spec 0` disables it |
| Multi-request batching | One user | Never |

## 5. The three rules

1. **No milestone without a number.** Still the rule.
2. **Every kernel has an oracle before it has an optimisation.** Held for BP2/BP3/Q4 and the CUDA kernels (CPU parity tests).
3. **Artifacts are regenerable.** The experts file is re-made by `zn quant` from the checkpoint; there is no compatibility promise.
