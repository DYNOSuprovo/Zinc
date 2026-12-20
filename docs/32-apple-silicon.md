# 32 — ARM and Apple Silicon: NEON kernels, the Metal backend, a 16 GB Mac

The target is the owner's M4 MacBook Air (16 GB unified memory, ~120 GB/s, 256 GB SSD), plus
ARM Linux in general. `31` §5 and §7 give the plan; this note covers what was built on
2026-12-07 and how to test it. It was cross-compiled from Linux; the first run on the M4
(2026-12-08) is §7.

Labels as in `26`: **measured** (on this box), **derived** (arithmetic from measured or
published numbers), **guess**.

## 1. State

| Piece | Where | State |
|---|---|---|
| Kernel tables picked at run time (x86, NEON, +SDOT, +SMMLA, scalar) | `src/cpu/kern.zig` | x86: tested, same kernels as before. aarch64: bit for bit equal to the scalar oracles under `qemu-aarch64` on cortex-a53 (NEON only), cortex-a76 (+dotprod), neoverse-v1 and max (+i8mm) |
| NEON / SDOT / SMMLA expert kernels (BP2, BP3, Q4, Q8; gemv, gemm; activation quantization) | `src/cpu/neon_body.h`, `gemv_neon*.c` | bit-exact on the M4 too (all four tables); speed in §7 |
| `zig build` for aarch64-linux and aarch64-macos (CPU path) | `build.zig`, `src/sys/` | native on the M4: every test passes (§7) |
| macOS memory signals (hw.memsize, host_statistics64, vm.swapusage, pressure level) | `src/sys/mac_mem.c`, `os.zig` | run on the M4 (doctor, plan, /zinc/stats) |
| Metal HAL through the Objective-C runtime | `src/gpu/metal_hal.c`, `metal.zig` | runs on the M4 |
| MSL kernels (34) | `src/gpu/metal/*.metal` | compile at run time on the M4 (no Xcode Metal toolchain needed) |
| `zn metal-check` (every MSL kernel against a CPU reference) | `src/cli/metal_check.zig` | 36 of 36 PASS on the M4; `--bench` times the experts |
| Unified-memory plan | `src/engine/placement_mac.zig` | `zn plan` and doctor on the M4 |
| `zn doctor` on macOS | `src/cli/doctor_mac.zig` | runs on the M4 |

## 2. CPU kernels

`kern.active()` returns a table of function pointers; `xmat.gemv/gemm` and `bpx.quantAct` call
through it. On x86 the table holds the same symbols the build used before, chosen by the same
compile-time feature tests (AVX-512 + GFNI, the Zen 5 asm, else the AVX2/oracle fallbacks).
On aarch64 the choice is made at run time: `getauxval(AT_HWCAP/AT_HWCAP2)` on Linux,
`sysctl hw.optional.arm.FEAT_DotProd / FEAT_I8MM` on macOS. `ZINC_ISA=scalar|neon|dot|i8mm`
forces a table (for A/B runs on the device).

Exactness: every table gives the oracles' `y` bit for bit. The integer dots are exact. The float
epilogue is the oracle's: per 64-value half, `y_h += (as·ws)·(dot − zp·sum)`, done as separate
multiplies and adds, with `-ffp-contract=off`. Then `y = y_0 + y_1`. `kern_test.zig` checks
every table, format, and shape (partial row tiles, 33 groups past the batched limit), and
that gemm equals gemv.

Decoding on NEON. A tile row pair is decoded into 16 int8 codes (row a cols 0-7, row b cols
0-7), which one SDOT against the step's 8 activations duplicated gives four partial sums:
- **BP2/BP3 bitplanes:** a `TBL` broadcasts each plane byte over 8 lanes, and `CMTST` against
  {1,2,4,...,128} turns each bit into 0 or 0xFF. Then `MLA` by 2 folds the planes into minus
  the code (0xFF is −1), so SDOT gives minus the dot and the sign comes back in the epilogue.
  BP3 per 8-column step (8 rows): 12 TBL + 12 CMTST + 8 MLA + 4 SDOT.
- **Q4:** the gemv skips the decode. `AND 0x0F` and `USHR 4` give the even and odd columns of
  4 rows, one row per 32-bit lane, dotted against the even/odd activations (two TBLs a step).
  Per step: 2 loads, 2 AND, 2 SHR, 4 SDOT.
- **Q8:** the codes reach 254, but SDOT is signed × signed. So `EOR 0x80` gives code − 128,
  and `+128·sum` (the per-64 sums are already an input) restores the exact dot.
- **SMMLA** (i8mm) handles two tokens a step in the batched kernel. The decoded row pair is the
  2×8 A matrix and the two tokens' activations are B, giving `[A·t0, A·t1, B·t0, B·t1]`, which
  `UZP1/UZP2` split per token. That is half the instructions of SDOT for the same work. A gemv
  has one token, so SMMLA would waste half its lanes there, and gemv stays on SDOT.
- **Without dotprod** (ARMv8.0, cortex-a53), SDOT is emulated with `SMULL` + `ADDP` + `SADALP`.
  This is exact because every |product| is below 2^14.

Benchmark notes. Speed was not measured: qemu timings mean nothing. Instruction counts per
64 weights are ~36 for BP3, ~24 for BP2, ~10 for Q4 and ~12 for Q8. At 4 NEON pipes and
~4.4 GHz, an M4 P-core would run BP3 at ~30 GMAC/s (guess). That is ~11 GB/s of 3-bit
weights a core, so four P-cores make ~45 GB/s, below the 120 GB/s bus. BP3 is therefore
compute-bound on the CPU and Q4 is not. Next steps if the device numbers say so:
- the 3-SDOT form for BP3 (one SDOT per plane against the CMTST masks, which skips the MLAs);
- repacking BP3 to nibbles at load (+33% bytes);
- or the experts on the GPU (§3).

To measure on the Mac: `ZINC_ISA=dot zn bench experts` against `ZINC_ISA=i8mm zn bench experts`
(the batched/prefill line shows SMMLA), and `zn bench` for the per-format kernels.

## 3. Metal backend

`hal.Backend` is the Metal HAL when building for macOS and CUDA elsewhere. The switch is
comptime, the API is identical, and the rest of the engine does not change. `metal_hal.c`:
- **Objective-C without the SDK.** It `dlopen`s `libobjc` and `Metal.framework` (plus
  Foundation and CoreGraphics; command-line tools need the latter for a device) and calls
  `objc_msgSend` cast to each call's exact prototype. It never calls it variadically, and
  arm64 has no `_stret`. Autoreleased objects are retained and wrapped in pool push/pop.
  Nothing links against a framework, so `zig build -Dtarget=aarch64-macos` works on Linux.
- **Device pointers are host addresses.** `alloc` makes a shared `MTLBuffer` and returns its
  `contents`, so the engine's pointer arithmetic (`dev + off * rb`) still works. A launch finds
  each pointer parameter's buffer and offset in a sorted table and binds them with
  `setBuffer:offset:atIndex:`; scalars go through `setBytes`. Upload and download are
  `memcpy` once the stream's queue has drained. `copy` is a blit.
- **`hostRegister` wraps host memory in place.** It uses `newBufferWithBytesNoCopy` on
  page-rounded ranges (16 KiB pages), at most `maxBufferLength` each, cut every max − 256 MiB
  so any access under 256 MiB from its start falls inside one buffer. That is how the
  mmapped experts file becomes GPU-readable with no copy and no second resident set.
- **A stream is a command queue** with one open command buffer and a serial compute encoder.
  It commits every 128 dispatches and waits on sync. Events are the command buffer open at
  record. No graphs: `captureBegin` returns false, so the engine launches directly.
- **Kernels** compile at run time from the embedded MSL (`newLibraryWithSource`, fast math
  off). Each keeps its CUDA twin's name and parameter order, and buffer *i* is CUDA parameter
  *i*. The HAL reads each kernel's signature from the source to tell pointers (8 bytes, bound
  as buffers) from scalars (`uint`/`float` 4 bytes, `ulong` 8). gpu.zig takes the same sizes
  for its launch records. A test checks the indices run 0, 1, 2, ... in every kernel.

Kernel coverage (names as in `matvec.cu`):

| Group | Ported | Not yet |
|---|---|---|
| Float matvec | `mv_warp/mv_block/mm` × bf16, f16, f32 | |
| int8 trunk | `mv_warp/mv_block/mm_q8`, `_q8g`, `k_quant_x`, `mv_warp/mv_block_q8q8` | `mm_q8q8`, `k_rot_quant_x*` |
| Glue | `k_group_rms`, `k_rank_act`, `k_mix`, `k_inject_act`, `k_inject`, `k_silu_mul`, `k_add_scaled_sig`, `k_add`, `k_argmax(_fin)`, `k_spin` (no-op) | `*_q` fused variants, `k_add_rms_q`, `k_moe_out`, `k_route` |
| GDN | `k_gdn_conv`, `k_l2norm`, `k_gdn_head` (per token) | `k_gdn_head1(n)`, `k_gdn_conv_head1n`, the `_n` prefill kernels |
| Attention | | all `k_attn_*`, `k_pf_attend` |
| Experts | new: `k_mx` (one matrix) and `k_mx_sel` (a layer's selected experts, indexed in the file) over BP2/BP3/Q4/Q8 tiles with per-64 int8 activations, the CPU oracle's arithmetic | `k_xc_*`, `k_xpf_*` (CUDA's VRAM-cache paths, not needed with unified memory) |

So the device step cannot run on Metal yet. Without the attention, routing and fused kernels,
`devstep` fails over to the CPU path. That is why `Gpu.init` uses Metal only with
`ZINC_METAL=1`; by default a Mac runs CPU-only, which is the tested-by-construction path.
With `ZINC_METAL=1` the trunk's matvecs (`mvDev`) run on the GPU, waiting on the queue for each
download. Whether that beats the CPU is for the device to tell (guess: not by much, since
each sync costs tens of µs).

Stage 2, in order:
1. the attention-decode kernels and `k_route`, the fused `_q` kernels and `k_moe_out`;
2. a device step that keeps the experts on the GPU: route on the GPU, then `k_mx_sel` over the
   wrapped experts file for gate_up and down, with no CPU phase and no download per layer;
3. `MTLSharedEvent` instead of CPU waits between queues, and indirect command buffers
   instead of graphs.

## 4. Memory on a 16 GB Mac

From `placement_mac.zig`. RAM is shared, so there is one budget; buffers the GPU uses also
count against Metal's `recommendedMaxWorkingSetSize`.

| Item | GiB | Label |
|---|---|---|
| macOS and apps (max(3, RAM/5)) | 3.2 | guess |
| int8 trunk (Metal buffer, or CPU) | 2.21 | measured (`26` §1) |
| KV + recurrent state, 8K context | 0.27 | derived |
| PLE row cache (rows read from the SSD) | 0.50 | guess |
| scratch | 0.25 | guess |
| **left for experts** | **~9.6** | derived |
| smallest `zn compile` file (gate_up BP2, down BP3) | 9.22 | derived from the layout |
| all-BP2 file (down BP2 too) | 7.97 | derived |
| default file (gate_up BP3, down Q4) | 12.97 | measured |
| Metal working set on 16 GB (2/3 of RAM) | ~10.7 | guess: `zn doctor` prints the real one |

What follows:
- The 9.22 GiB file fits beside the trunk when the experts run **on the CPU**. The GPU would
  need trunk + KV + experts ≈ 11.7 GiB inside a ~10.7 GiB working set. `sudo sysctl
  iogpu.wired_limit_mb=12288` (macOS 14+) raises the limit until reboot, and then the experts
  fit on the GPU too.
- **Quality caveat:** `27` measured 2/3-bit experts at KL 0.31, against 0.08-0.10 for the
  default file. `zn compile` puts the bits where its sensitivity says they matter, and reports
  KL for the plan it built. Read that number before choosing. The alternative on 16 GB is the
  12.97 GiB default file, mmapped and not locked: macOS keeps the hot experts resident and
  pages the rest from the SSD (see §5).
- The PLE table stays on the SSD and goes through the row cache. With `--ple-codec q4g32` it
  is ~11 GiB on disk (q8: 19.4).
- No `mlock` on macOS: wiring 9 GiB on a 16 GB machine invites trouble. Clean file pages can be
  evicted and paged back.

## 5. Expected speed (derived and guessed)

Bytes a token: the int8 trunk ~2.4 GB (all of it is read each token, lm_head included) plus
the routed experts, 8 × 40 slices of the file: 0.31 GB at 9.22 GiB, 0.44 GB at 12.97.

| Path | Arithmetic | tok/s | Label |
|---|---|---|---|
| Ceiling at 120 GB/s, 9.22 GiB experts | 120 / 2.7 GB | 44 | derived |
| Everything on the GPU (stage 2), ~70% of peak | | ~30 | guess |
| CPU only, NEON (today's path), 4 P-cores | trunk + experts compute-bound | 8-15 | guess |
| 12.97 GiB default file, ~30% of expert bytes from a 2-3 GB/s SSD | +130 MB/token from SSD | ~8-12 | guess |

For scale: 46-49 tok/s measured on the Linux box (8 GB 3070 Ti + DDR5) with the default file.

## 6. Building and testing on the Mac

1. **Install Zig 0.17.1** (the version this repo builds with; `zig version` on the Linux box).
   Download `zig-aarch64-macos-0.17.1.tar.xz` from ziglang.org/download, unpack it, and put
   the directory on `PATH`. `brew install zig` works only if it gives 0.17.1.
2. **Build:**
   ```
   git clone <the repo> && cd qwen4.asm
   zig build -Doptimize=ReleaseFast          # = --release=fast; the binary is zig-out/bin/zn
   ```
   No Xcode or SDK is needed: Metal loads at run time. If macOS refuses to run the binary,
   `codesign -s - zig-out/bin/zn` (Zig signs ad hoc already; this is a fallback).
3. **Make the files on the Linux box.** Do not download the 104 GB checkpoint onto a 256 GB
   disk:
   ```
   zn compile --budget-gib 9.2 --no-switch     # resumable, hours; leaves experts.q4x alone
   # -> ~/.zinc/models/experts-<hash>.q4x and its .json report (KL against BF16)
   zn zir build --model ~/.zinc/models/raw --experts ~/.zinc/models/experts-<hash>.q4x \
       --out ~/mac/pkg --no-vision --ple-codec q4g32           # trunk int8 + experts + PLE
   zn zir verify ~/mac/pkg
   ```
   This gives ~23 GiB (trunk 2.3, experts 9.2, PLE ~11; `--ple-q8` instead: ~31). Copy it over,
   for example `rsync -a --progress ~/mac/pkg mac.local:zinc/`. To try the default file
   instead, build the package from `experts.q4x` (12.97 GiB).
4. **Run:**
   ```
   zn doctor                                  # chip, kernel table, memory, Metal, budget
   zn gen --model ~/zinc/pkg --prompt "Hello" --max-tokens 64
   zn bench model --model ~/zinc/pkg
   ```

### Test checklist (on the device)

- [ ] `zig build test-all --summary all`: includes `kern_test` on the real CPU (expect the
  `i8mm` table on an M4) and the HAL signature test. The Metal tier is
  `ZINC_METAL=1 zig build test-gpu` (a test that needs an unported kernel skips).
- [ ] `ZINC_KERN_LIST=1 zig build test -Dtest-filter="active table"` prints `kern: i8mm`,
  `dot`, `neon`, `scalar`.
- [ ] `zn doctor`: the Machine section shows the M4, `i8mm`, the memory pressure, the Metal
  device with its working set and largest buffer, and the experts budget.
- [ ] `zn metal-check`: PASS on every line. A compile error prints the Metal compiler's
  message: send it back.
- [ ] `zn gen` smoke on the package: coherent text.
- [ ] `zn bench model` (CPU path): tok/s, and RSS against `zn doctor`'s budget. Watch memory
  pressure in Activity Monitor.
- [ ] `ZINC_ISA=dot` and `ZINC_ISA=neon` against the default: `zn bench experts` and
  `zn bench model` numbers.
- [ ] `ZINC_METAL=1 zn bench model`: does the GPU matvec path run, and is it faster?
- [ ] `sysctl iogpu.wired_limit_mb` before and after raising it: does `zn doctor`'s working
  set change?

## 7. First run on the M4 (2026-12-08)

MacBook Air M4 (4 P + 6 E cores, GPU family 9), 16 GB, macOS 27.2, Zig 0.17.1 native; Xcode
is installed but not its Metal toolchain, which nothing needs. All numbers **measured** there.
It is fanless and had 5-13 of background load (mediaanalysisd, suggestd): the same bench run
again, or in another order, moves 20-30%, so the tables give the best of several runs.

- **Tests** (before the test tiers, every test in one run): 711 pass, 143 skip; `ZINC_METAL=1`
  725 pass, 129 skip (a test that needs an unported kernel skips); `ZINC_ISA=neon` and `dot`
  pass too. Tables found: i8mm, dot, neon, scalar.
- **Metal:** working set 11.8 GiB (not 10.7), largest buffer 8.9 GiB. `zn metal-check`: 36 of
  36 PASS, every MSL kernel but the empty `k_spin` (`k_mx` bit-exact in all formats; the
  hyper-connection and GDN kernels against `hyper.zig` and `gdn.core`). With `ZINC_METAL=1` the tiny
  model decodes on per-matvec GPU calls (the device step needs unported kernels): the same 24
  token ids as the CPU, at 119 tok/s against 6500, as each round trip costs ~180 µs.
- **What broke on first run** (fixed, one commit each): `zn serve` could not listen
  (`SOCK.CLOEXEC` is a std.posix shim on Darwin); the file tools' openat2 and stdio MCP's
  pidfd_open ran raw Linux syscalls (now `O_RESOLVE_BENEATH` and kqueue); `zn status`, `zn
  stop` and restart read `/proc`; `/zinc/stats` and `zn bench model` read only `/proc`; `zn
  plan` counted the working set as VRAM; doctor said 0 GiB free and sent you to `zn setup`;
  three test harnesses hung (8 KiB socket pairs, `accept` not woken by `shutdown`, warm's hook).
- **Not yet:** the runtime plan under `ZINC_METAL=1` still counts the working set as VRAM
  beside RAM (only `zn plan` uses `placement_mac`); `install.sh` refuses macOS.

| One P-core, 2048x512, GMAC/s (gemv / gemm of 8) | BP2 | BP3 | Q4 | Q8 |
|---|---|---|---|---|
| i8mm | 32.6 / 87.8 | 21.7 / 75.2 | 72.1 / 103.7 | 77.0 / 94.5 |
| dot | 32.6 / 84.1 | 21.7 / 72.3 | 72.1 / 99.4 | 77.0 / 92.8 |
| neon | 23.6 / 40.2 | 17.3 / 37.3 | 42.8 / 43.8 | 43.3 / 42.1 |
| scalar | 1.8 | 2.5 | 6.8 | 2.3 |

| Decode expert phase, 8 of 256 random experts (10.9 MB a layer) | 4 P threads | 10 threads |
|---|---|---|
| memory read alone | 72 GB/s | 100 GB/s |
| i8mm or dot (the same gemv) | 270-345 µs a layer (11-14 ms a token) | 189-218 µs (7.6-8.7 ms) |
| neon | 318-442 µs | 232-271 µs |
| Metal `k_mx_sel`, queued / a sync each layer | 552 / 830 µs | |

- The CPU kernels are compute-bound (about 2x the read time). The GPU's `k_mx` runs at half
  the CPU's speed: a bit at a time, one simdgroup a row tile. It needs the CPU's decode tricks.
- Prefill, batched (SMMLA): 285 GMAC/s on 4 P threads, 436 on 10 (dot 238 / 397, neon 115 / 196).
- Metal int8 matvec (`zn bench gpu`): 23-25 GB/s on 1 MB matrices, 63-72 at 16-32 MB, with a
  ~12 µs floor a call. The 32-token column waits for `mm_q8q8`.
- `zn bench step|rows|round|vram|prefill` stop at the first unported kernel.
