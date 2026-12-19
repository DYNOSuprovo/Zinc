# 31 — Portability: older NVIDIA, x86 without AVX-512, other GPUs, ARM, CPU-only

The owner, 2026-12-07: "we need to work on supporting non nvidia, and even pascal", then ARM.
This revisits `13` (which rejected Vulkan and Metal for a single-box design). The target is
now other people's machines, so audience counts as well as peak speed. Pascal (§1) and the Vulkan backend (§4) are built.
The rest is design: what each port needs, what it costs, and the order to do them in (§8).

## 1. Pascal (GTX 10-series, sm_61): built

- **Two PTX modules**, both committed and both rebuilt by `just ptx`:
  - `matvec.ptx`: nvcc, compute_75, PTX ISA 6.5 (needs a CUDA 10.2 driver; `matvec_sm80.ptx` 7.0 / CUDA 11.0, `matvec_sm120.ptx` 8.8 / CUDA 12.9; pinned in `src/gpu/ptx_pin.zig`, rewritten and ptxas-checked by `zig build ptx`).
  - `matvec_sm61.ptx`: clang++, sm_61, ISA 6.4 (needs a CUDA 10.1 driver).
  - nvcc 13.5 (`/opt/cuda`) rejects compute_61 because CUDA 13 dropped sm_5x-7.0.
  - clang 23 targets sm_61 using the CUDA 13.5 headers and libdevice. It lacks a body for
    `__dp4a`, so `matvec.cu` maps it to the `dp4a.s32.s32` instruction under clang.
- **What needed sm_75:** only `vision.cu`'s tensor-core GEMM and flash attention (`mma.sync
  m16n8k8`, `ldmatrix`).
  - The rest has no `__reduce_*`, cp.async, bf16 math or f16 arithmetic (checked in the
    sm_61 PTX: its only `.f16` ops are `cvt`).
  - It already uses fp32 math throughout, reads bf16 by shifting, and gets int8 dot products
    from dp4a, which sm_61 has.
  - Shared memory stays under 48 KB a block, with no opt-in.
  - The sm_61 build therefore leaves out `vg_mma_*` and `vg_flash_*` (`VG_MMA`). The vision
    tower runs the scalar `vg_ref_*` / `vg_attn_ref` kernels, the same path as
    `ZINC_VISION_REF`.
  - `vg_attn_ref` holds heads up to 72 wide. That covers Qwen4's tower (1152 / 16 heads =
    72), so it stays on the GPU. Wider heads take the vision tower to the CPU.
  - The driver floor is CUDA 10.1 for the PTX. CUDA graphs (`cuGraphInstantiateWithFlags`)
    need 11.4; on an older driver `cuda_hal.c` reports no graphs and launches directly.
- **Selection** (`engine/gpu.zig` `loadMod`): the sm_61 module is loaded in three cases:
  - compute below 7.5;
  - `ZINC_PTX=61`;
  - the driver rejects the sm_75 module (a driver older than CUDA 10.2), after a message that says to update it. The sm_80 and sm_120 overlays
    fall back to the base kernels the same way.

  `Gpu.hasMma()` says which module is loaded. Doctor reports which kernels a card gets
  (`doctor_check.gpuKernels`). The placement math is unchanged, because the same bytes are
  resident either way.
- **Tests:** `ZINC_PTX=61 zig build test-gpu` runs the GPU tier on the sm_61 module (`zig build test`, the unit tier, hides the GPU; build.zig
  passes the variable to the test runs, so it does not return cached results). On the 3070 Ti
  it passes against the same CPU references. One test checks that the module really is sm_61. Another checks that both PTX
  files have the same kernels (except the tensor-core ones) with the same parameter sizes.
- **Expected speed** (estimate, not measured on a Pascal card): decode is bandwidth-bound on
  the trunk plus the CPU's experts, and prefill is bound by dp4a throughput. The 3070 Ti does
  52-54 tok/s decode and ~250 tok/s prefill at 8K.

  | Card | VRAM, GB/s | int8 TOPS (dp4a) | Decode | Prefill 8K |
  |---|---|---|---|---|
  | 1080 Ti | 11 GB, 484 | ~45 | ~45-50 | ~120-150 |
  | 1080 / 1070 Ti | 8 GB, 320-256 | ~33-30 | ~40-45 | ~90-110 |
  | 1070 | 8 GB, 256 | ~26 | ~38-42 | ~80-100 |
  | 1060 6 GB | 6 GB, 192 | ~16 | ~30-35 | ~50-60 |

  - Decode: the int8 trunk takes 3.9 ms at 608 GB/s and 12.3 ms at 192 GB/s, against a
    ~19 ms token.
  - PCIe 3.0 halves upload speed, which matters only for the expert cache and vision uploads.
  - Vision without tensor cores is several times slower per image.
  - A 1060 3 GB cannot hold the int8 trunk (2.2 GiB + 0.7 headroom). It still runs, with
    attention and part of the trunk on the CPU.
- **Not supported:** Maxwell (sm_5x, no dp4a) or older; the old `src/gpu/ptx/*.ptx` scaffold
  (`gpu/kernels.zig`, which the engine does not load).
- **To do on real hardware:** run the GPU tests and `zn bench model` on a Pascal card, and
  check JIT time. The `hal.zig` "M5 HAL" test will fail there, because it asserts
  `has_fp16_mma` and loads an sm_80 PTX. Clang's codegen speed against nvcc's is also
  unmeasured. JIT-compiling the 2.4 MB PTX happens once per driver; the driver caches it in
  `~/.nv/ComputeCache`.

## 2. Hard dependencies today (grep, 2026-12-07)

| Where | Dependency | Effect elsewhere |
|---|---|---|
| `src/gpu/cuda_hal.c` | CUDA Driver API via dlopen(libcuda.so.1): graphs, pinned/mapped host memory, events | NVIDIA; `vulkan_hal.c` (§4) covers the rest; `rocm_hal.c`/`intel_hal.c` probe or alloc only |
| `src/gpu/matvec.cu` + `vision.cu` (84 entry points) | CUDA C, PTX; dp4a; mma/ldmatrix (vision) | every GPU kernel |
| ~45 files import `gpu/hal.zig` or `engine/gpu.zig` | `hal.Backend` is the CUDA struct, `DevPtr` a CUdeviceptr, `Func` a CUfunction; launch geometry assumes warps of 32 | the backend seam exists but is CUDA-shaped |
| `engine/gpu.zig` `ptxParams` | parses PTX for graph-record parameter sizes | per-backend |
| `src/cpu/*_avx512.c`, `act64.h` | AVX-512F/BW/VNNI + GFNI + F16C, selected at **compile time** (`-Dcpu=native`) | without them: the scalar oracles (~10x slower experts) |
| `src/cpu/gemv_bp{2,3}_zen5.S` | hand-written AVX-512 asm, x86_64 only | already guarded by arch |
| `engine/xmat.zig`, `bpx.zig`, `quant/bp2.zig`, `bp3.zig`, `q4.zig` | comptime `featureSetHas(.avx512*)` picks kernel or oracle | dispatch is comptime, not runtime |
| `src/sys/hw_probe.c` | `<cpuid.h>` | does not compile on ARM |
| `preflight.zig`, `doctor*.zig` | avx512 flags, `/proc/cpuinfo`, CUDA driver version | Linux + x86 wording |
| `ple*.zig`, `mat.zig`, `offload.zig`, `load.zig`, `trunk_cache.zig`, `warm.zig` | Linux mmap/madvise/mlock/statfs, `/proc/meminfo` | macOS needs a small `sys` layer |
| Zig `@Vector` code (attention, rot, quant, indexer, gdn) | portable: LLVM lowers to any ISA | fine on AVX2 and NEON |

Formats: the experts file is 8-row tiles of 128-weight groups, with f16 scales and int8
activations in groups of 64.
- It has no register-width assumption. AVX2 (32 B), NEON (16 B) and SVE all consume it.
- The CUDA expert cache reads the tiles as stored (a fill is a copy); a backend that
  wants its own layout can still convert at upload.
- ZIR (`23`) is device-neutral.
- So no port needs a new file format. At most a backend converts at load time.

## 3. x86 without AVX-512 (AVX2, AVX-VNNI): the biggest audience

Who: Zen 2/3 (AVX2 only), Intel 12th-14th gen and Core Ultra (AVX2 + AVX-VNNI + GFNI-ymm),
and most laptops. AVX-512 is only on Zen 4/5 and some Xeons. Today these users get the scalar
oracles.

- **Kernels:** a `src/cpu/*_avx2.c` set: BP3, BP2, Q4 and Q8 GEMV, the BP3/Q4 GEMM for prefill,
  and act quantization. Same signatures as `_avx512`.
  - int8 dot product: `vpdpbusd ymm` (AVX-VNNI) where present. Otherwise
    `vpmaddubsw`+`vpmaddwd`+`vpaddd`, which is about 3x the uops of VNNI. The u8 x s8 operand
    order matches the existing kernels.
  - Bitplane unpack: `gf2p8affineqb ymm` where GFNI exists. Otherwise `pshufb` nibble LUTs
    plus shifts, about 2x the unpack cost.
  - 16 ymm registers instead of 32 zmm: tiles stay 8 rows, with half the columns a pass.
- **Speed vs AVX-512 at DRAM bandwidth:** decode reads ~0.4-0.5 GB of routed experts a token,
  5.6-7 ms at 70 GB/s.
  - Compute is ~1 G int8 MAC a token.
  - AVX2 without VNNI on 8 cores at 4.5 GHz sustains ~300-400 GMAC/s with unpack, so ~3 ms,
    which hides under the DRAM time.
  - Expected: 85-100% of AVX-512 decode with AVX-VNNI+GFNI, 70-85% with plain AVX2. Typical
    DDR4 (40-50 GB/s) sets the ceiling, not the ISA.
  - Prefill (compute-bound on the CPU's experts) drops to ~50-60%.
- **Dispatch:** move from comptime to runtime.
  - Compile each kernel file once per ISA tier with its own flags: `-mavx512...`, `-mavx2
    -mavxvnni -mgfni`, `-mavx2 -mfma -mf16c`. Use symbol suffixes.
  - Fill a function table at startup from cpuid (`hw_probe` already has the flags).
  - This lets one release binary (x86_64_v3 baseline) serve everyone. `-Dcpu=native` still
    works and pins the table.
- **Effort:** kernels 6-8 days (BP3 and Q4 first: they carry the default experts file), plus
  dispatch 2-3 days. The oracles already give bit-exact tests per kernel.

## 4. Non-NVIDIA GPUs

The trunk-on-GPU, experts-on-CPU split (per-layer handoff, graphs, int8 trunk) is what has to
map onto each API.

### Vulkan compute: built 2026-12-07/08

`ZINC_GPU=cuda|vulkan|metal|cpu` picks the backend; unset, CUDA when an NVIDIA driver
answers and Vulkan otherwise (a Mac: Metal with `ZINC_GPU=metal` or `ZINC_METAL=1`).
`ZINC_VK_DEVICE=1` or a name (`radv`, `Arc`) picks the device, discrete GPUs first.
- **The HAL** (`vulkan_hal.c`, with `vulkan_buf.c`, `vulkan_xfer.c` and `vulkan_kern.c`
  included into it, and `vulkan_os.h`) opens `libvulkan.so.1` or `vulkan-1.dll` at run time.
  `vk_defs.h` declares the slice of the API it uses, so building needs no SDK. `hal.Backend`
  sends each call to CUDA or Vulkan, chosen once at init.
  - **Device pointers are buffer device addresses** (Vulkan 1.2 core), so `dev + off` still
    works. Each allocation is its own buffer; a sorted table maps an address back to it.
  - **Parameters are push constants.** A kernel keeps its CUDA twin's name and parameter
    order (pointers as `uint64_t`); the HAL reads the block's offsets and sizes from the
    SPIR-V, and a test checks every kernel against its PTX twin's sizes.
  - **A stream** records into a command buffer, a full barrier before each command (CUDA's
    in-order streams), and submits every 64 commands, at a sync, or early (from 4 commands,
    `ZINC_VK_EAGER`) when its last submission has finished. A timeline semaphore counts its
    submissions; events are points on it (timed ones add a timestamp query).
  - **A free waits** for every stream's queued and recorded work first, as `cuMemFree`
    does: freeing a buffer that recorded copies still targeted lost the device.
  - **Transfers** stage through a per-stream host-visible buffer (up to 64 MiB a piece).
    `hostRegister` imports host memory (`VK_EXT_external_memory_host`, 1 GiB pieces) and
    uploads from it copy with no staging. Host rings are host-visible coherent buffers with a
    device address: `k_handoff` writes the floats and the flag into host memory and the host
    spins on the flag, as with CUDA's mapped memory.
  - **No graphs** (`captureBegin` is false) and no virtual memory (the expert slab is one
    allocation).
- **Features** (`zn doctor` prints them): int8 dot product (`VK_KHR_shader_integer_dot_product`,
  Vulkan 1.3), cooperative matrices (`VK_KHR_cooperative_matrix`: the int8 16x16xK shape the
  driver lists, with the Vulkan memory model), fp16 (required), bf16 (`VK_KHR_shader_bfloat16`,
  shown only), subgroup sizes (32 required where `subgroupSizeControl` allows).
- **Kernels:** GLSL in `src/gpu/vk/*.comp`, one SPIR-V per kernel (`-DK_<name>`), listed in
  `vk/kernels.zig`, built by `zig build spirv` (`just spirv`, `/usr/bin/glslc`) into
  `vk/spv/` and committed like the PTX. Block size and dynamic shared memory are
  specialization constants (0-3; 4 is the cooperative matrix K).
  - A warp is 32 lanes: reductions are `subgroupClustered*(v, 32)`, so 64-lane subgroups work
    too. The int8 kernels exist twice: `name.dot.spv` with the dot-product instructions,
    loaded when the device has them, the other unpacking bytes (`ZINC_VK_NO_DOT` forces it).
  - Where the CUDA kernels round each op as the CPU does (indexer, norms, ropes, NVFP4/FP8
    encoding, routing), the GLSL marks them `precise`, and division, sqrt and `exp` go
    through float-float corrections (`vk/exact.glsl`); the int8 quantizers divide that way
    too, as CUDA's IEEE division does.
  - **Tensor cores:** `mm_q8q8_tc` (`vk/coop.comp`) and `k_xpf_gu_tc`/`k_xpf_dn_tc`
    (`prefill.comp` with `COOP`) use cooperative matrices: int8 x int8 -> int32 tiles of
    16x16xK (K 32 on the 3070 Ti's driver; 16 where a driver lists only that, untested: no
    device here offers it), the sums taking the scales through shared memory in the dp4a
    kernels' order, so the floats are the same (two tests say so). `gpu.hasTc()` picks them
    on either backend, on by default where the device has them; `ZINC_VK_NO_COOP` turns them
    off.
- **Ported:** 99 kernels: float and int8 matvecs, batches and skinny multiplies, `k_quant_x`,
  `q8q8`, the trunk glue and its fused int8 variants, GDN (decode, one-pass dk 128,
  conv+head, the prefill token loop, the chunkwise WY kernels, speculative rounds), routing,
  the VRAM expert cache, the decode attention core (bf16 and NVFP4 K/V, f32 and FP8 index
  keys, the fused combine+quantize), prefill attention (`k_pf_*`), the prefill GEMM (dp4a and
  cooperative), the streamed experts' tiles (both), DFlash2's drafter (`k_df_*`), handoff
  and argmax.
- **Not ported:** `*_tc80` and `k_pf_attend_tc` (sm_80 PTX), `mv_spec.cuh` (`ZINC_SPEC` is off
  on Vulkan), and vision (`vision.cu`: on Vulkan the tower runs on the CPU).
- **Testing** (3070 Ti, NVIDIA 620.85; Radeon iGPU, RADV Mesa 26.3): `ZINC_GPU=vulkan zig build
  test-all` runs the whole suite on Vulkan, every GPU test against the CPU oracles at the CUDA
  tests' tolerances (bit for bit where they are), the tiny model's device decode included.
  On the 3070 Ti: 933 of 959 pass, none fail; 26 skip (14 opt-in or env-gated, HIP's too; one
  macOS-only; 11 CUDA-only: vision, `mv_spec`, graphs, VMM slabs and adaptive VRAM, the CUDA
  HAL and sm_61 tests). Before main's last kernels landed, `ZINC_VK_NO_DOT=1 ZINC_VK_NO_COOP=1` (byte
  unpacking, no cooperative matrices) passed the GPU tests too, and `ZINC_VK_DEVICE=radv` ran
  them on the iGPU (no cooperative matrices there: RADV does not offer the extension on
  RDNA2). `ZINC_VK_TRACE=file` lists each kernel's first launch: the suite launches 98 of the
  99 (not `k_spin`, a profiling helper). `ZINC_VK_VALIDATE=1` turns on the Khronos validation
  layer: over the HAL, cooperative-matrix GEMM, trunk, tiny-model, streamed-expert and twin
  tests, before main's last kernels, it reported nothing (it had found one wrong sType,
  fixed).
- **Speed against CUDA** (measured 2026-12-08 at 321ce330: 3070 Ti, driver 620.85.02,
  `--release=fast`, `zn bench gpu` and `zn bench step` on synthetic weights; medians of 5
  interleaved rounds, no other GPU process at each round's start, other agents' builds on the
  CPU):

  | | CUDA | Vulkan |
  |---|---|---|
  | int8 x int8 decode matvec, 8192x2048 / 4096x2048 / 2048x4096 | 35.1 / 19.4 / 19.3 us | 33.7 / 18.6 / 19.0 us |
  | the same, 1024x2048 / 512x2048 / 8192x256 | 5.8 / 4.0 / 5.9 us | 7.1 / 5.3 / 7.5 us |
  | int8 GEMM, 512 tokens, 8192x2048 / 4096x2048 / 2048x4096 | 527 / 266 / 371 us (`_tc80`) | 673 / 325 / 338 us (coop); 860 / 387 / 460 (dp4a) |
  | device step, 4 layers, 62080 vocab (ms a token) | 1.53 (1.46-1.60, graphs) | 2.32 (2.20-2.99); 2.43 without early submits |

  The bandwidth-bound matvecs run at CUDA's speed; small ones take 1.2-1.3x as long, and the
  step 1.5x (1.4-2.0x over the rounds' ranges): no graphs, so each launch is recorded and
  barriered. The cooperative-matrix GEMM beat the dp4a one at every shape benched. The
  per-kernel table of `zn bench step` and its "handoff behind a kernel" lines mean nothing on
  Vulkan: `k_spin` is a no-op there (no global timer), so launches do not queue behind it.

The plan it followed:
- **Reach:** AMD (RADV/AMDVLK), Intel Arc and iGPUs, NVIDIA too, Android (Adreno/Mali), and
  macOS through MoltenVK. llama.cpp's Vulkan backend shows decode within ~10-30% of
  ROCm/CUDA on the same card. That answers `13`'s 2-4x worry, which was about dequant-heavy
  kernels without integer dot products.
- **Kernels:** GLSL compute shaders compiled offline with `glslc` to SPIR-V, committed like
  the PTX and embedded.
  - Slang is the alternative if we want one source for Vulkan and Metal (it emits SPIR-V and
    MSL). Hand-written SPIR-V is not worth it.
  - Specialization constants replace the CUDA templates (encoding, tile).
  - Port in the order the device step uses the kernels: int8 matvec (q8, q8q8), rmsnorm and
    small ops, GDN, attention, then the expert-cache and prefill GEMMs.
- **Extensions:**
  - Required: `VK_KHR_shader_integer_dot_product` (dp4a; packed 4x8 dot, fast on RDNA2+,
    Arc and Turing+), `KHR_shader_subgroup` arithmetic and shuffle (warp reductions; subgroup
    size 32 or 64, so kernels take it as a specialization constant), and 8- and 16-bit
    storage.
  - Optional: `VK_KHR_cooperative_matrix` for prefill and vision (the mma equivalent), and
    `shaderFloat16`.
- **Graphs to command buffers:** the device step is a fixed sequence a layer.
  - Record one command buffer a segment (between handoffs), with pipeline barriers between
    dependent dispatches, and resubmit it every token.
  - What changes per token (position, expert ids) lives in a small uniform/storage buffer the
    host writes, never in the command buffer. This is the same rule as the CUDA graphs'
    device-side hit list.
  - Indirect dispatch covers variable sizes.
- **Handoff memory:** a `HOST_VISIBLE | HOST_COHERENT` buffer, device-local and host-visible
  where ReBAR exposes it.
  - Otherwise use host memory imported with `VK_EXT_external_memory_host`, the
    `cuMemHostRegister` analogue.
  - Wait on a timeline semaphore, or poll a host-visible flag the last dispatch writes, the
    analogue of the CUDA event spin.
- **HAL change:** `hal.Backend` becomes an interface (vtable or comptime-selected). Kernels
  are named by id, not looked up by PTX name. `ptxParams` turns into a per-kernel parameter
  layout.
- **Effort:** 5-8 weeks for decode parity on one AMD card, plus 2-3 for prefill and vision.

### HIP / ROCm
- `matvec.cu` hipifies almost mechanically: dp4a becomes `__builtin_amdgcn_sdot4`, and the
  graph and pinned-memory APIs map one to one.
- RDNA runs wave32, so the warp-of-32 assumptions hold. CDNA (wave64) needs work.
- Fastest AMD path per hour of effort (2-3 weeks), but it reaches only the cards ROCm
  supports on Linux.
- Worth doing only if Vulkan is measured well short of it on the same card.

### Metal (Apple Silicon)
- MSL kernels: simdgroup reductions, `simdgroup_matrix` for prefill. No dp4a: int8 dot
  products are emulated (char4 dot), or use f16 math, which is full-rate on Apple GPUs.
- Command buffers are re-encoded each token (cheap) or replayed with indirect command
  buffers.
- Unified memory changes the plan (§5): no handoff copies at all.
- Effort: 4-6 weeks, plus the macOS `sys` layer (§2).

## 5. ARM CPUs, and Apple Silicon's unified memory

- **NEON kernels** (all ARMv8.2+ phones, Graviton, Ampere, Apple, Snapdragon X):
  - `SDOT`/`UDOT` (dotprod) is the vpdpbusd analogue at 16 B; mixed-sign `USDOT` needs i8mm.
  - Bitplane unpack: `TBL` lookups plus shifts.
  - f16 scales: `FCVTL`.
- **i8mm `SMMLA`/`USMMLA`** (2x8 by 8x2 int8 tiles): a ~2x GEMM for prefill (several tokens).
  Decode GEMV gains little.
- **SVE2** (Graviton 3/4, Neoverse V): vector-length-agnostic versions of the same kernels.
  Write them after NEON.
- **Port blockers:** `hw_probe.c`'s cpuid (use `getauxval(AT_HWCAP)` on Linux and `sysctl` on
  macOS), and the Linux-only `sys` calls on macOS. The zen5 asm is already guarded.
- **Speed:** CPU decode is DRAM-bound everywhere.
  - Graviton 4 (~500 GB/s for 96 cores): fine for many sessions.
  - Snapdragon X / M-series CPU (~120-135 GB/s): ~1.5-2x this box's 70 GB/s on the expert
    side.
- **Apple Silicon, different placement:** 400 GB/s (M-Max), 546 (M4 Max), 800 (Ultra) of
  unified memory, which both GPU and CPU read.
  - The whole model (~13 GB experts + 2-4 GB trunk) sits in memory both can use. Run
    everything on the GPU via Metal: no per-layer handoff, no expert cache, no
    VRAM-vs-RAM plan.
  - A token reads ~2.7 GB (int8 trunk + routed experts): ~7 ms at 400 GB/s. That is
    ~100+ tok/s theoretical, 60-90 expected on an M-Max with 36 GB+.
  - The placement planner gets a `unified` mode: one budget, from the GPU's recommended
    working set.
  - 16-24 GB Macs need the experts file-mapped, which `4-8 tok/s file-mapped` warns about,
    or a smaller quant.
- **Effort:** NEON 6-8 days (same kernel list as §3), i8mm GEMM 3 days, Linux/macOS `sys` and
  probe layer 3-4 days.

## 6. CPU-only mode

It already works: no CUDA means the whole model runs on the CPU. What it needs is to be good:
- The planner's no-GPU branch: experts in RAM, sessions, and threads split between trunk and
  experts.
- The trunk's matvecs on the int8 CPU kernels, not f32: it is 2.2 GiB a token, so int8 halves
  its DRAM time against bf16.
- `13`'s estimate stands: ~25 tok/s decode on this box. It scales with DRAM bandwidth, so
  ~40+ on 8-channel servers.
- Effort: 3-5 days, mostly planner and trunk-kernel plumbing. It is also the reference that
  every other port is tested against.

## 7. Abstractions every port needs

1. **A kernel registry per ISA/backend:** a table of function pointers (CPU) or kernel ids
   (GPU), filled once at startup from probes. It replaces today's comptime `featureSetHas`
   and PTX names.
2. **Runtime dispatch with a forced override** for tests, as `ZINC_PTX=61` does now (e.g.
   `ZINC_CPU_ISA=avx2`). Every variant runs the same oracle tests on one machine.
3. **A backend interface for `hal`:**
   - alloc and copy;
   - streams and events;
   - recorded segments (CUDA graph / Vulkan command buffer / Metal ICB);
   - host-visible buffers;
   - capability flags: int8 dot, matrix units, subgroup size, unified memory.

   Launch geometry moves into each backend's kernel wrappers.
4. **Formats stay portable:** one experts file. A backend that wants another layout converts
   at load or at cache-fill time, as the GPU expert cache does. Variants are never stored in
   the package.
5. **The planner learns `unified`** (Apple, iGPUs) besides discrete VRAM + RAM.

## 8. Roadmap (ordered by users reached per week of work)

| # | Work | Effort | Who it reaches |
|---|---|---|---|
| 1 | Pascal sm_61 module | done | GTX 10-series; Turing+ only on drivers that reject the sm_75 module |
| 2 | CPU runtime dispatch + AVX2/AVX-VNNI expert kernels | 1.5-2 wk | every x86 PC without AVX-512 (most of them) |
| 3 | CPU-only polish (int8 trunk on the CPU, planner) | 1 wk | machines with no usable GPU; the reference |
| 4 | ARM: probe/sys layer + NEON (+i8mm) kernels | 2 wk | Linux ARM servers, Snapdragon laptops, Mac CPU path |
| 5 | HAL as an interface (kernel ids, segments, caps) | 1 wk | groundwork for 6 and 7 |
| 6 | Vulkan backend: decode, then prefill and vision | built 2026-12-07/08 but vision (§4) | AMD, Intel Arc, Android; NVIDIA as a check |
| 7 | Metal backend + unified placement | 5-7 wk | Apple Silicon (likely the fastest non-NVIDIA box) |
| 8 | HIP | 2-3 wk | only if Vulkan trails ROCm by more than ~20% on AMD |

Each step is validated the way Pascal was: force the variant on this machine, then match the
CPU oracles within the existing tolerances. A Pascal card, an AMD card and a Mac are needed
for the performance numbers, and none of these estimates is measured until then.
