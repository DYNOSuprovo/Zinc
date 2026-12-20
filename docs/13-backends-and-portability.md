# 13 — Backends: CUDA, ROCm, and "general compute"

Question this doc answers: **can this be optimised for CUDA and ROCm and compute in general, and what is the current approach?**

Short answer: **CUDA and Vulkan are built, ROCm is a port path, behind one HAL.** The format is already device-neutral and the CPU oracle is already the portable reference implementation, so about 80% of the project is portable today. The 20% that is not — six GPU kernels and the performance model — is exactly the 20% where portability costs speed. Keep it isolated behind a small HAL and a second backend is a fortnight, not a rewrite. Build a Vulkan/OpenCL abstraction now and it costs 2–4× on the hot path for a device you do not own.

**Status 2026-12-07:** `src/gpu/hal.zig` over the CUDA Driver API (`cuda_hal.c`, PTX from `matvec.cu`: compute 7.5+, and an sm_61 module for Pascal and old drivers, docs/31), with CUDA graphs and page-locked host buffers; no spinning host ring. A Vulkan backend (`vulkan_hal.c`, GLSL kernels in `src/gpu/vk` built to SPIR-V; `ZINC_GPU=vulkan`, the default without an NVIDIA driver) runs the same device step on AMD, Intel and any Vulkan 1.2 GPU (`libvulkan.so.1` or `vulkan-1.dll`; int8 dot products and cooperative matrices where the device has them), see `31` §4. `rocm_hal.c` (alloc/copy) and `intel_hal.c` (device probe) load at runtime with no kernels. One GPU at a time: a config that asks for several runs on one. No profile. The engine reads the safetensors checkpoint plus an experts file, or a ZIR package (docs/23), which is device-neutral and carries no tuning numbers. The VRAM table in §5 is the pre-code estimate.

## 1. What is portable already, and what is not

| Layer | Portable today? | Why |
|---|---|---|
| `.qpk` weight format | **Yes** | Single layout per tensor class (packed bitplane for experts, nibble for `down_proj`, bundled for 6-bit dense), all defined byte-for-byte. No CUDA types, no device assumptions. A ROCm build reads the same pack. |
| Quality pipeline (rotation, GPTQ, gates) | **Yes** | Pure math over the pack. Device-independent. |
| CPU decode path | **Mostly** | Portable to any x86-64 with AVX-512; a Zen 4 or Sapphire Rapids build needs no source change. An AVX2 fallback is a separate kernel set, not a flag. |
| Scalar oracles | **Yes** | Plain C, no intrinsics. This is the portability story nobody notices: every kernel already has a device-independent implementation that is bit-exact. |
| Scheduler, prefix store, replay harness | **Yes** | Zig, no GPU types. |
| GPU kernels | **No** | Six kernels, CUDA C. |
| The performance model | **No** | Every constant — 70 GB/s, 25 GB/s, 608 GB/s, 25 TFLOPS, 2.2 GB cache, 55% hit — is measured or assumed *for this box*. |

So the honest framing: **the artifact travels, the tuning does not.** That is the right split. A pack built here runs anywhere; a throughput number quoted here means nothing on a different machine.

## 2. Why "optimise for everything" fights the premise

Three decisions are deliberately non-portable, and they are the reason this design beats llama.cpp on this machine:

1. `-Dcpu=native` — the binary is compiled for this exact CPU and never leaves it.
2. Per-machine autotune baked into the install (tile shapes, chunk size, cache size).
3. Constants that come from this machine's measured bandwidth, not from a table.

An abstraction layer over the GPU is cheap. An abstraction layer over the *performance model* is not: the moment "how many experts fit in cache" becomes a compile-time constant that works everywhere, it is wrong somewhere.

The rule that follows: **abstract the verbs, never the numbers.** Every sizing decision is a runtime value read from a preflight measurement.

## 3. The HAL: sixteen verbs, one header

```
dev_init / dev_shutdown
dev_info              -> { name, vram_bytes, bw_gbs, cores, warp_size, has_int8_dot, has_fp16_mma }
buf_alloc / buf_free
buf_upload / buf_download
stream_create / stream_destroy / stream_sync
kernel_get(id)        -> function pointer, resolved once at init
graph_capture_begin / graph_capture_end / graph_launch / graph_set_expert_ids
host_ring_alloc       -> pinned, mapped, system-scope atomics
event_record / event_sync
```

That is the whole surface. The scheduler calls `k->gemm_bundled(...)` through a table resolved at init — one indirect call per layer, not per expert, so the cost is noise.

**What must not leak across the boundary:** `cudaStream_t`, `cudaGraph_t`, `__shared__` sizing, warp width assumptions, and any `#define` that encodes a tile shape. If the scheduler can name a CUDA type, the port is no longer a fortnight.

**Also keep out of the pack:** the autotune table. It is per-machine, so it lives in a sidecar (`<pack>.profile.<device-id>`), not the header. That is a correction to `08`'s "40-byte table in the pack header" — a pack that moves to a second machine would carry the wrong tile shapes.

## 4. The backend matrix

| Backend | Status | Honest cost | Verdict |
|---|---|---|---|
| **CUDA** (sm_86, 3070 Ti) | Primary | — | Build this. |
| **HIP / ROCm** | Port path | ~10–14 days of kernel work, then re-tuning | Structure for it now, write it when there is an AMD card in the machine. |
| **Vulkan / SPIR-V compute** | Built 2026-12-07/08 (`31` §4) | 3070 Ti: bandwidth-bound decode matvecs at CUDA's speed, the synthetic device step 1.5x CUDA's time (no graphs) | Rejected here first; the reasons below did not hold (`31`). |
| **Metal** | Rejected | TQF measured 0.96× because the GPU shares memory | Different machine class, no transferable win. |
| **CPU-only** | Nearly free | 25 tok/s decode, 20–60 min prefill at 1M | Ship it as the correctness baseline. |

### What actually breaks in a HIP port

Six kernels, and they are not equally hard:

| Kernel | Port difficulty | Why |
|---|---|---|
| `indexer_scan2` | 1 day | Pure int8 dot. `__dp4a` → `__builtin_amdgcn_sdot4`. |
| `router_exact`, `lm_head_q6` | 1 day each | GEMV/GEMM over fp16. Shape-agnostic. |
| `gemv_q4` / dequant LUT path | 1 day | `vpermt2w` has no direct AMD equivalent; the 216-entry table becomes a shuffle or a shared-memory LUT. |
| `gemm_bundled` (prefill) | 2–3 days | `mma.sync.m16n8k16` → `v_mfma_f32_16x16x16_f16`. Wave64 vs warp32 changes the whole tiling. |
| `attention_kv4` | 3 days | No `ldmatrix`; shared-memory layout and the sparse block gather both need rewriting. |
| CUDA graphs, pinned mapped memory | 1 day | `hipGraph*` and `hipHostMalloc(hipHostMallocMapped)` mirror the CUDA API closely. |

Then the part nobody budgets: **re-tuning**. Every tile shape, the chunk size, and the 2.2 GB cache size were chosen against 70 GB/s DDR5 and 608 GB/s GDDR6X. On a 16 GB AMD card with 900 GB/s, the optimal split is a different design point, and the first thing a port does is invalidate the throughput table.

### Why not Vulkan (original reasoning; Vulkan was built 2026-12-07/08, see the status line and `31` §4)

It is the only thing that is genuinely "general compute", and it fails on the specifics this design depends on:

- no CUDA-graph equivalent, and the design is 80–120 launches per token;
- no system-scope mapped atomics with the latency the host ring needs;
- cooperative-matrix int8/fp16 support is uneven across drivers;
- every kernel becomes a shader in a language with no shared-memory control worth the name.

You would pay 2–4× to reach hardware you do not have. That is not a trade, it is a tax.

### Why the CPU-only build is worth having anyway

It is already 90% written, because the scalar oracles and the CPU decode path exist. It gives:

- a correctness baseline that runs on any machine;
- a way to validate the pack without a GPU at all;
- a fallback if the GPU is busy with the desktop.

Its numbers, honestly: trunk + `lm_head` + MTP is 2.32 GB read per token, 33 ms at 70 GB/s, plus 6.3 ms of experts — **~25 tok/s at short context**, and prefill at 1M is **20–60 minutes**. Usable for a chat, not for 1M agentic coding. Say so rather than pretending the fallback is equivalent.

## 5. A port is a different design point, not a recompile

*Estimates. The expert cache built holds 3–4 experts a layer on this box (`21`); the trunk alone needs int8 to fit.*

This is the part worth internalising: VRAM changes the *architecture*, not just the speed.

| VRAM | Expert cache | Slots/layer | Est. hit | Where the critical path sits | Decode |
|---|---|---|---|---|---|
| 8 GB (this box), planned | 2.2 GB | 40 of 256 | 50–60% planned (built: 3–4 per layer, 14–22% measured, `21`) | CPU misses | **76 tok/s** (planned) |
| 12 GB | 6.2 GB | 113 | ~70% | CPU misses | ~87 |
| 16 GB | 10.2 GB | 186 | ~85% | CPU misses, barely | ~93 |
| 24 GB | 16.1 GB (whole pack) | 256 | 100% | GPU | ~175 |
| CPU only | 0 | 0 | 0% | CPU, all of it | ~25 |

Two things fall out of that table:

1. **The crossover is around 90% hit rate.** Below it the DDR5 miss path is the critical path and more VRAM is the best money you can spend. Above it the GPU-side grouped GEMM becomes the bottleneck and additional cache stops buying throughput. So "more VRAM" is not a monotone win, and a 24 GB card does not give 3× — it gives ~2.3×, because at that point you have deleted the CPU path entirely and are bound by the trunk.
2. **On a 24 GB card you would not port the split dispatch, you would delete it.** Half this document set — `07`, `11`, the CPU kernel work — exists to work around 8 GB. A port to a big card is a *simplification*, not a translation.

## 6. What is worth doing now, in order

1. **Write the HAL header before the first kernel.** Sixteen verbs, ~200 lines, zero runtime cost. This is the only portability work that is free.
2. **Make every sizing decision a runtime input.** Cache bytes, chunk size, tile shape, thread count. Preflight measures, scheduler obeys.
3. **Keep the autotune table in a sidecar**, keyed by device id. The pack stays neutral.
4. **Do not write a second backend until there is a second device.** An unmeasured port is a liability that looks like an asset; it will be wrong in ways only hardware reveals.
5. **Do write the CPU-only target**, because it is the gate's reference and costs almost nothing.

## 7. Risks a ROCm port carries that a CUDA port does not

- **The host ring may not work.** `11` depends on system-scope atomics between CPU and GPU over PCIe. That path is well-trodden on NVIDIA and much less so on AMD; budget for falling back to `hipMemcpy` + stream sync, which costs ~0.4 ms/token.
- **Wave64 changes the thread plan.** Eight experts across eight cores is a CPU decision and survives; the GPU tile shapes do not.
- **`sdot4` is not `dp4a`.** Same shape, different throughput and different accumulator behaviour. Measure, do not assume parity.
- **ROCm's install surface is the real cost.** Kernel version pinning, `gfx` target selection, and the fact that a driver update can change your numbers. On one machine this is tolerable; it is not free.

## 8. Decision

**D21.** CUDA is the only backend built now, behind a 16-verb HAL. HIP is a documented port path with a per-kernel cost table, not a second codebase. Vulkan, OpenCL and Metal are rejected. A CPU-only target is built because it is the correctness reference, not because it is fast. *(Revisited 2026-12-07 in `31`: the goal is now other machines, and Vulkan and Metal are on the roadmap.)*

**D22.** The pack is device-neutral; every per-machine number (autotune table, cache size, chunk size, thread plan) lives in a sidecar profile keyed by device id.

The test of whether this was done right: moving the pack to a different machine should require **zero** changes to the pack, and a rebuild plus a re-run of `recert` should be the entire port for the CPU side. If a `cuda` header ever appears in the scheduler, the HAL has failed.
