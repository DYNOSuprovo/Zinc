# all-resident: VRAM findings

Branch `all-resident` (from `main` at 57bedc8), one RTX 4070 Ti SUPER 16 GB.

## After the merge with origin/main bb136aa9

Main's planner is authoritative. Kept from this branch: `ZINC_MIRROR_CTX` (tokens reserved for the mirror
through main's borrow path; the ceiling `attn_cap` is unchanged), `ZINC_VRAM_LOG=1` (per-phase low watermark),
and `ZINC_PREFILL_RELEASE=1` (free prefill's chunk buffers after every prefill; off by default, main frees them
only after a raised chunk). Dropped (main has them or they change defaults): the 4K `mirror_start` seed and
`attn_max`, headroom 192 MiB, `vram_keep` 96 MiB, serve's default-on mirror borrow. Items 1, 2, 3 and 5
below describe the pre-merge branch.

## What changed

1. **The attention mirror is reserved for a short context and grows on demand**
   (`placement.mirror_start` 4K, `Plan.attn_max`). The plan still computes the
   full working-context ceiling (32K + 25% growth = 40K tokens) and
   `attn_dev.max_cap` still gets it; only the bytes charged to the expert split
   are the 4K seed (106 MiB instead of 850 MiB). A run that knows how far it can
   go (`gen` sets `Want.need`) reserves the whole need, as before. `ZINC_MIRROR_CTX`
   overrides the seed. In `serve`, the existing borrow path (`mirrorGrant`) is now
   on by default, so a growing context takes room back from the cache or resident
   layers instead of falling to the CPU (`ZINC_MIRROR_BORROW=0` keeps the old
   reserve-only behavior).
2. **Headroom 700 -> 192 MiB** (`placement.headroom`). The engine's steady decode
   scratch is ~140 MiB (device step buffers ~65, mirror fixed buffers, graph
   execs, int8 activation slots). Prefill's chunk buffers (~50 KB a token) are now
   freed before decode, and a long prompt drops the mirror before it runs, so it
   can use the mirror's reserve. The governor keeps its own 256 MiB margin on top.
3. **Prefill chunk buffers, the GEMMs' F16 copy and the GDN scratch are freed
   after every GPU prefill** (`prefill_dev.run`), not only after a raised chunk.
   Decode makes its own smaller set on its first row; the next prefill sees the
   same total VRAM because the bytes are free again.
4. **`ZINC_VRAM_LOG=1`** samples free VRAM after the trunk copy, a cache or
   mirror build, every prefill chunk and every decode step, and prints the low
   watermark with the card's total at shutdown. That is the measurement the
   headroom figure is checked against.
5. `attn_dev.vram_keep` 256 -> 96 MiB: the mirror's own scratch is small now that
   prefill's buffers are freed and the plan's headroom covers the rest.

## VRAM breakdown before/after

Free VRAM 15893 MiB (15.5 GiB) is the figure that reproduces the report's
"today 34" exactly with the old code. Sizes: int8 trunk 2263 MiB, mirror
21,760 B a token over 10 attention layers, one expert 1,359,872 B, 256 experts a
layer = 332 MiB.

| Item | Before | After |
|---|---|---|
| int8 trunk | 2263 MiB | 2263 MiB |
| attention mirror (32K ctx) | 850 MiB (40K tokens reserved) | 106 MiB (5K reserved, may grow to 40K) |
| headroom | 700 MiB | 192 MiB |
| expert layers resident | 34 = 11,288 MiB | **40 = 13,280 MiB** |
| expert cache | 768 MiB (98 slots a layer) | 0 (no layers left for it) |
| **total** | **15,869 MiB** | **15,841 MiB** |

`zn plan --vram-free 15893M --ram-free 55G --ctx 32768`:

- before: `experts of 34 layers resident ... expert cache 768 MB (98 a layer)`
- after: `attention mirror 5K tokens 0.10 GiB (grows to 40K) ... experts of 40 layers resident
  12.97 GiB, no expert cache`

The same free figure with a 16K context: before 36 layers + 512 MB cache, after
40 layers + no cache (the mirror's ceiling is 20K tokens there). At 14.5 GiB:
28 -> 34 layers; at 13.5 GiB: 23 -> 30.

## Not done

- **lm_head 6-bit or 4-bit.** `lm_head` is 248,320 x 2048: 500 MiB as int8 (2 scales
  a row per 64), 970 MiB bf16. A 6-bit row would save ~125 MiB, 4-bit ~250 MiB.
  The branch has no 6/4-bit dense kernel (the q6 kernels live on `q6-kernels`,
  PR #58), and the quality gate is a real-model KL run (`zn kld --ref ...`), which
  this session is not allowed to run. Left for a branch that merges q6 and can
  run the KL check.
- **Exact peak measurement.** `ZINC_VRAM_LOG=1` is wired, but no real-model run
  was made, so the 192 MiB headroom is derived from the allocation tally, not
  measured. If a real run's watermark shows more slack, lower it; if it comes
  close, raise it.
- **q6 trunk.** With the q6 trunk the same free figure has ~500 MiB more for
  layers, so all 40 fit with even more slack (the reported 36 becomes 40 here).

## Tests

- `zig build test`: 972 passed, 10 skipped, 0 failed.
- `zig build test -Dtest-filter=placement`: 83 passed.
- `zig build test-gpu -Dtest-filter='widened tiny model'` under
  `flock /tmp/zinc-gpu.lock`: passed, including the new checks that `d.pf`,
  the F16 GEMM copy and the GDN scratch are empty after prefill.
- `zig build test-gpu -Dtest-filter='GPU attention without room'` under the
  lock: passed.
- `zig fmt --check` on every touched file.
