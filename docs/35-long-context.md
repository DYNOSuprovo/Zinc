# 35 — Long context: cost model, what runs where, 1M on a 30 GB box (2026-12-07)

Synthetic, no model: `zn bench long` (`ZINC_BENCH_CTX=128,512,1024` in K tokens,
`ZINC_BENCH_DISK=DIR` adds spilled-KV reads). The model: `src/engine/long_cost.zig`.
RTX 3070 Ti beside a desktop and another zn using 5 GB of it, Ryzen 9700X at load 7-12:
GPU figures moved 2x between runs; best of 3 below.

Shape (config.json): 10 indexed-attention layers of 40, 2 KV heads x 256, 16 query
heads; the indexer: 4 heads x 128 dims, a key per 4-token group, 2048-token budget (512
groups). Plain RoPE (`rope_type` default, no YaRN), theta 1e7, 64 of 256 dims rotated,
`max_position_embeddings` 1,048,576 (zn serve warns when `--ctx` is past it).

## Memory, all 10 layers, GiB

| ctx | KV BF16 | KV NVFP4 | index keys f32 | keys FP8 | full GPU mirror | mirror NVFP4 + FP8 |
|---|---|---|---|---|---|---|
| 128K | 2.50 | 0.72 | 0.16 | 0.04 | 2.66 | 0.76 |
| 512K | 10.0 | 2.89 | 0.63 | 0.16 | 10.6 | 3.05 |
| 1M | 20.0 | 5.78 | 1.25 | 0.32 | 21.3 | 6.10 |

## Decode, ms a token (19 ms of the rest: 52 tok/s at short context)

Per layer measured, x 10. "Before" is what the 3070 Ti ran past ~40K tokens: the mirror
did not fit, so layers fell to the CPU (index scan from RAM, CPU top-k and attend).

| ctx | before: CPU layers | full mirror, old kernels | now: keys on GPU (f32) | keys FP8 | full mirror, now |
|---|---|---|---|---|---|
| 128K | 30.3 (scan 6.5) | 21.1 | 25.0 | 25.1 | 20.3 |
| 512K | 46.4 (scan 21.8) | 24.9 | 25.9 | 26.1 | 21.5 |
| 1M | 75.5 (scan 50.0) | 29.9 | 26.1 | 26.9 | 22.9 |

A layer at 1M: CPU scan 5.0 ms, GPU score 0.61 -> 0.28 ms (score2: 8 chains a thread),
top-k 0.45 -> 0.07 ms (two levels past 16K groups), attend 0.035 (GPU) / 0.34 (CPU).
A keys-only layer's pick (iq up, select, sel down) is 0.26-0.36 ms; with its CPU attend that
is ~0.6 ms a layer: the largest term left (one sync a layer instead of two is next).
FP8 keys scan no faster than f32 (decode-bound); they only save VRAM.

The columns are pure cases. The split the planner picks on the owner's card:

| ctx | before (0.83 GiB grant, plan) | grant 0.83 GiB, planKeys | grant past 32K (now) |
|---|---|---|---|
| 128K | 2 whole + 8 CPU: ~26.5 | 2 whole + 8 keys: ~23.8 | 3 whole + 7 keys: ~23 |
| 512K | 10 CPU: ~49 | 10 keys: ~25 | 10 keys: ~25 |
| 1M | 10 CPU: ~70-75 | 6 keys + 4 CPU: ~43 | 10 keys: ~26 |

The grant is lazy: startup plans as for 32K at any --ctx (short use keeps the expert cache
and resident layers). When a conversation passes the 32K working context, the mirror takes
all 10 layers' f32 index keys at the cap (`keysGrant`: 1.34 GiB at 1M) through the
adaptive VRAM planner (xpf.planner shrinks the cache / drops resident layers first), and
gives it back when the next context is short or the conversation retires
(`releaseLong`). **Opt-in until measured: off by default; `ZINC_LONG_KEYS=1` turns it on.**
Prefill's gathered K/V and pf_sel ask the planner the same way.
`zn serve --long-reserve` (`ZINC_LONG_RESERVE=1`) reserves both at startup instead.

Real-model A/B for the lazy grant (run both, same prompt, median of 3):

    P=prompt-128k.txt   # a >32K-token prompt
    zn gen --model M --prompt-file $P --max-tokens 256     # default: no lazy grant
    ZINC_LONG_KEYS=1 zn gen --model M --prompt-file $P --max-tokens 256
    # read decode tok/s past 32K and VRAM (expert cache shrink); keep the default off
    # unless the grant is faster and the cache loss is worth it. `ZINC_IDX_KEYS=0`
    # additionally drops keys-only layers (the old split) for the same command.

## Prefill, a layer and a 2048-token chunk, ms

| ctx | select CPU | select GPU | attend CPU | attend GPU |
|---|---|---|---|---|
| 128K | 103-146 | 19 | ~207 | ~17 (TC, docs/33) + gather |
| 512K | 290-414 | 77 | ~207 | ~17 + gather |
| 1M | 557-913 | 157 | ~207 | ~17 + gather |

The GPU selection is one path (`pf_sel.zig`) on prefill round 3's kernels (`k_pf_score`,
`k_pf_topk`): measured beside this branch's own (k_pfs_score and a two-level top-k) they
were faster at every length (1.4/5.0/18.2/85/182 against 2.1/5.8/21.1/89/188 ms at
4K/32K/128K/512K/1M), so only theirs remain. pf_sel keeps its keys apart from pf_attn's
K/V, so it also feeds gathered K/V and the CPU's attend. `ZINC_PF_GSEL=0`: the CPU picks.
Gathered K/V runs on the tensor-core attend too (F16 rows after the upload, the tail
offset in `k_pf_attend_tc`).

Before, past ~60K on the 3070 Ti (and always with NVFP4 KV) prefill attention was CPU
select + CPU attend: ~300-750 ms a layer and chunk, ~3-7 s a chunk in attention alone.
Now: GPU select, then GPU attend over gathered K/V when the union of the chunk's groups
fits (up to 256K rows; staging and upload ~2 KB a row, ~10 GB/s pageable), else the CPU
attends with the GPU's groups. The union's size on real text is not measured.

## What runs where (defaults)

- Decode mirror (`attn_dev.zig`, `attn_fit.planKeys`): when not every layer fits whole,
  index keys for as many layers as fit (f32: the CPU's groups to the bit) and whole layers
  in what is left, when that costs less than the old split (past ~58K tokens). Within the
  planner's grant (`placement.attn_bytes`, xadapt's reserve); batch mirrors keep the old
  split. `ZINC_IDX_KEYS=0`: old split. `ZINC_IDX_FP8=1`: FP8 keys (opt-in: they changed the
  tiny model's logits by 0.48; the real model's recall with them is unmeasured).
- Decode kernels: score2 from 8K groups, two-level top-k from 16K groups (same groups).
- Prefill: index keys on the GPU across chunks and slices (`pf_sel.zig`; short of VRAM it
  asks xpf's planner hook), K/V kept whole when it fits (`pf_attn.zig`), else gathered.
  Past 16K tokens decode's mirror is dropped first (rebuilt after the prompt anyway).
  `ZINC_PF_GSEL=0`, `ZINC_PF_GATHER=0`, `ZINC_PF_ATTN=0`, `ZINC_PF_TC=0`.
- RoPE stays f32 as transformers' qwen3 models compute it (`inv_freq.float() @
  positions.float()`); at 1.1M positions that differs from f64 by up to 0.021 in cos for the
  fast pairs (a test measures it; not changed, the model was run that way).
- NVFP4: CPU attend 1.5 -> 0.31 ms a layer (SIMD block decode); the switch at
  `--kv-nvfp4-after` 15.5 s -> 1.9 s at 131072 tokens (pages over the pool).

## 1M tokens on the owner's box (30 GB RAM, 8 GB card)

RAM a request needs (`kv_room`): NVFP4 KV 5,920 B + f32 index keys 1,280 B a token = 7.0
GiB at 1M, plus its 1 GiB margin, plus the reply horizon (32K tokens, 0.22 GiB). Beside:
the experts' copy 12.97 GiB, GDN state ~0.12 GiB, zn's own buffers and pinned rings
~1-2 GiB, desktop and OS. 13 + 7 + 1 + 2 = 23 GiB before the desktop: 1M fits only with
~5-7 GiB left for everything else, and only after the switch (BF16 to 131K is 2.5 GiB).
What would make room, in order: FP8 index keys on the host too (-0.93 GiB; the CPU's
selection would change, so only with the GPU picking), a smaller reply horizon at the cap,
`--ctx 786432` (5.3 GiB).

VRAM at 1M on the 8 GB card: the grant holds all 10 layers' f32 keys (1.34 GiB) and leaves
~64 MiB for gathered K/V. Prefill reuses the mirror's room (decode's mirror is dropped):
pf_sel's 1.34 GiB of keys + 64 MB of scores fit just; if not, the CPU selects (no partial
fallback yet). The gathered K/V takes its share (`placement.gather_bytes`) and as much
pageable RAM for staging, which kv_room counts as taken past 32K.

Spilling KV to disk (not built): random 4 KiB O_DIRECT reads on this NVMe are 68 us on one
thread, 4.4 us with eight; a token whose 5120 selected groups all came from disk would wait
23 ms (and 350 ms on one thread). Only worth it if few selected groups are cold.

## Correctness at length (tests)

`needle_test.zig`: a planted group at 128K and 512K (BF16) and past 1M positions (1.1M,
NVFP4) is selected and its value read back by the CPU core; the GPU's decode selection (two
levels) and prefill selection pick the same groups. GPU selection is the CPU's bit for bit
to 70K groups with ties; prefill's in sub-batches and across calls. Positions are u32 on
the GPU (4G tokens), row offsets size_t.

## Owner's checks (real model; not run here)

    zn bench long                                          # this table on your box
    zn eval --long --only recall --recall 131072,524288    # through a running zn serve
    ZINC_IDX_FP8=1 zn serve ... ; zn eval --long --only recall --compare   # FP8 keys
    ZINC_KV=nvfp4 zn serve ... ; zn eval --long --only recall --compare    # NVFP4 KV
    # NVFP4 KL at 128K (a 128K+ text; the reference is 256 MB in the scratch dir):
    zn kld --model M --text LONG.txt --tokens 131328 --skip 131072 --save /home/brook/data/zinc-scratch/ref128k
    ZINC_KV=nvfp4 zn kld --model M --experts E --ref /home/brook/data/zinc-scratch/ref128k --skip 131072
    ZINC_IDX_FP8=1 zn kld --model M --experts E --ref /home/brook/data/zinc-scratch/ref128k --skip 131072
    just perf --long 131072                                # 128K prefill + decode tok/s
    ZINC_TTFT_PROF=1 zn gen --model M --prompt-file P512K --max-tokens 64  # 512K split
    ZINC_PF_GATHER=0 / ZINC_PF_GSEL=0 / ZINC_IDX_KEYS=0 ... # A/B each change
