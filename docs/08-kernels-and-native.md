# 08 — Kernels and native codegen

**Built (2026-12-06):** CPU kernels: BP3 and BP2 in hand-written Zen 5 assembly (`src/cpu/*_zen5.S`, used in release) with C AVX-512 fallbacks, Q4 in C intrinsics (`gemv_q4_avx512.c`); scalar oracles in `src/oracle/`, bit-exact. BP3/Q4 run at 176–189 GMAC/s/core in L2 (`zn bench`; estimate was 230–300), DRAM-bound in decode. int8 VNNI activations measured no gain (`21`). GPU: CUDA C built to PTX (`src/gpu/matvec.cu`), bf16/int8 matvecs and batched multiplies plus trunk kernels for GDN and hyper-connections. Decode kernels: int8 x int8 (dp4a) matvecs; a one-pass GDN head with the state in registers (`k_gdn_head1`, 50 -> 14 us); norm, low-rank act, stream mix and silu-mul fused with the int8 quantization of their output. Routed experts run on the GPU only from the VRAM expert cache (`xcache.zig`: the file's tiles, bit for bit the CPU's, `xexact.cuh`). About 12 ms of GPU kernels a token, measured with `ZINC_GPU_PROF=1`; the medium int8 shapes (512x2048 at 67 GB/s on the block kernel) were the next target (tried 2026-12-07, no gain; below). No autotune, no `gemm_bp3`, `attention_kv4`, `indexer_scan2` or `lm_head_q6`.

**Status 2026-12-07:** added since. CPU: batched BP3/Q4 kernels for prefill (`src/cpu/gemm_bpx_avx512.c`, AVX-512 VNNI/GFNI): each 8x128 tile decoded once for up to 64 tokens, bit-identical to the per-token kernels; `zn bench experts` prefill phase 1.75–1.8x faster at 8 threads. Decode splits each expert's rows in 2 pool tasks (`ZINC_EXPERT_PARTS`). GPU: a tiled int8 x int8 GEMM for prefill (`mm_q8q8`, 4–9x a matrix in `zn bench gpu`; `ZINC_NO_GEMM=1` reverts); chunk-parallel GDN for prefill in WY form (`k_gdn_prep`, `k_gdn_state`, `k_gdn_out`; within 1.6e-5 of the sequential kernel; 512 tokens x 32 heads 1.28 -> 0.60 ms; `ZINC_GDN_SEQ=1` reverts); matrices that read the same input uploaded and run as one launch (`ZINC_NO_GROUP=1` reverts); the MoE output and inject in one kernel (`k_moe_out`); the expert-cache kernels (`k_xc_*`). The medium shapes were tried (warp kernel, 2 or 4 rows a warp) and gave nothing: the 512x2048 time was launch latency (`21`). No GPU attention: the indexer and attention core stay on the CPU (`09` item 2); the prefill indexer is now tiled per chunk (`05`). Microbenchmarks only; the real model has not been timed since.

## The build

```
zig build -Dcpu=native -Doptimize=ReleaseFast   # built: zig build --release=fast (native is Zig's default target)
```

`-Dcpu=native` is correct here *because the binary never leaves this machine*. That is the entire reason we own the format. It exposes the full Zen 5 feature set:

| Feature | Use |
|---|---|
| AVX-512 F/BW/DQ/VL | 512-bit integer and float lanes, mask registers |
| **VNNI** (`vpdpbusd`) | int8 dot products — the bitplane inner loop |
| **VBMI/VBMI2** | `vpermt2w` — 128-entry table lookup in one instruction |
| BITALG / VPOPCNTDQ | bitplane packing, popcount-based sign handling |
| BF16 / F16C | router exact path, fp16 scale conversion (`vcvtph2ps`); note Zen 5 lacks AVX-512 FP16 |
| IFMA | not used (no big-integer work) |

One caveat that matters for the gate: **do not enable FP reassociation** on the verification path. `ReleaseFast` is fine for kernels, but the KLD gate must see the same arithmetic every run or the numbers are not comparable across installs. Fast-math stays off in anything that feeds a checksum or a metric.

## Zig vs C vs assembly

| Layer | Language | Why |
|---|---|---|
| Control plane: pack loader, scheduler, thread pool, CLI, progress UI | **Zig** | Comptime, no hidden allocation, easy FFI both ways |
| Kernel codegen: one specialised function per (level count × group size × tile) | **Zig comptime** | The kernel is generated at build time, not dispatched at runtime |
| CUDA glue, GPU dequant + MMA, memory pinning | **C** | CUDA is C; pretending otherwise costs a week |
| Scalar reference for every kernel | **C** | Must be trivially auditable and bit-exact |
| Inner loops that measurement proves are hot: `gemv_bp3`, FWHT | **Assembly** | Only after the C/Zig version is measured and the gap is real |

Rule: **no hand-written assembly ships without a scalar oracle that it matches bit-for-bit** on random, all-zero, all-max, and subnormal inputs. Assembly is a liability with a short half-life; it earns its place with a measurement, not an opinion.

## Kernel inventory

*Plan; see the status above for what exists.*

| Kernel | Shape | Path | Target |
|---|---|---|---|
| `gemv_bp3` | 2048×512, 3 bitplanes | CPU decode | ~230 G-MAC/s/core |
| `gemv_bp3_batch` | 8 experts of one layer as one contiguous 11 MB stream | CPU decode | +5–8% over 8 separate calls |
| `gemv_bp2` | same, 2 planes (4 levels, cold experts) | CPU decode | ~330 G-MAC/s/core |
| `gemv_q4` | 512×2048 nibble (`down_proj`) | CPU decode | ~300 G-MAC/s/core |
| `gemv_q6` | trunk projections | CPU fallback | ~250 G-MAC/s/core |
| `gemm_bp3` | prefill, bitplane→fp16 in-register→MMA | GPU | ~25 TFLOPS |
| `attention_kv4` | 2 KV heads × 256, sparse block gather | GPU | — |
| `indexer_scan2` | 262K 4-token blocks × 128 at 2 bits (80 MB) | GPU | 0.13 ms |
| `router_exact` | 2048×256 bf16 | GPU | — |
| `lm_head_q6` | 248320×2048 at 6 bits | GPU | 0.63 ms |
| `fwht2048` | install-time rotation | CPU | — |

## The `gemv_bp3` inner loop

For one expert projection, one token:

```
acc = 0
for g in groups of 128:                      # 4 groups per 512-wide row; each dpbusd covers 64 weights, so 6 per group
    p0, p1, p2 = load 3 bitplanes (48 B total)
    t = dpbusd(a, p0) + 2*dpbusd(a, p1) + 4*dpbusd(a, p2)
    acc += scale[g] * (t + offset[g] * sum_a[g])
```

Six `vpdpbusd` per 128 weights, three per 64-weight half (128 weights = 48 B across 3 planes), no table, no dequantization, no branch. `sum_a` is computed once per token per group and reused across all 320 routed experts — that is the trick that makes the offset term free.

**Latency hiding.** A single expert row is 1.18 MB at 3 bits; there is zero reuse. So the loop is a pure streaming problem: 4 experts in flight per thread, software prefetch 8 lines ahead, non-temporal hints because the data will not be touched again this token.

**Thread plan.** Per layer there are at most 8 routed experts (320 across 40 layers, 40 per thread total), all uniform in shape; each of the 8 threads takes 1 expert (or partitions output rows across the misses when some experts hit in VRAM). Static assignment is correct here; dynamic stealing adds more sync than it saves.

**Why not tensor cores on CPU.** AMX is not present on this chip. 512-bit VNNI is the ceiling. Note the honest number: bitplane needs *three* `vpdpbusd` per 64 weights, so it runs at roughly a third of dense int8 throughput (~230 vs ~700 G-MAC/s/core). That is irrelevant here because decode needs 0.55 ms of compute against 6.3 ms of memory time — the kernel is 11× faster than the bus it feeds. Do not spend a week optimising it.

## GPU path

*Not built: experts stay on the CPU in prefill too (`10` C36), now through the batched CPU kernels. The only routed-expert GPU code is the VRAM expert cache (the file's tiles).*

Prefill and GPU-cached experts read the **exact same packed bitplane bytes** as the CPU path (`03-quantization-format.md`, `10` C25). Three 1-bit planes per 128 weights = 48 bytes = exact 3.000 bpw, so PCIe traffic is identical to bundled 3-bit, and warp lanes unpack bits directly in registers (`(p0 >> lane) & 1`) with no unaligned cross-byte shifts:

```
load 3 packed bitplanes (48 B / 128 w) → extract bits to fp16 lanes → mma.sync fp16 → accumulate
```

At 16K-token chunks the weights are read once per chunk and reused across 16K tokens, which is why the chunk size (not the kernel) dominates prefill performance.

## Autotune

*Not built.*

At install time, after repack, run every CPU kernel over 12 candidate tile shapes and pick the best per (kernel, shape) pair. Store the result as a 40-byte table in a per-machine sidecar next to the pack, **not** inside it — the pack stays device-neutral (`13`, D22).

This is **not** runtime dispatch — it is a one-time measurement that becomes part of the artifact. The binary stays a single specialised path, which is the whole point of per-machine translation. Dispatch cost: zero. Future-proofing: re-run `recert` after any CPU or driver change.

## Correctness

1. Every kernel has a scalar C oracle in the same repo.
2. A CI target compiles both, runs them over random + adversarial inputs, and diffs bit-exactly.
3. The pack carries per-tensor checksums; a kernel that reads past its tensor fails the load, not the gate.
4. Any kernel whose measured throughput is within 5% of the C oracle is deleted and the C version is kept. Assembly that is not faster is just harder to fix.
