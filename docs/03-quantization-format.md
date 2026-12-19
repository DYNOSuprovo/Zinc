# 03 — Quantization format

**Built (2026-12-06):** experts only, uniform: gate_up 3-bit BP3 (the bitplane identity below), down 4-bit Q4, 128-weight groups, fitted scales weighted by `zn calib` importance, in an experts file (`Q4ZB`, `src/engine/bpx.zig`) beside the BF16 checkpoint. 12.97 GiB, KL 0.108 vs BF16. No 2.67-bit tier, no per-expert allocation, no 6-bit trunk (the trunk is bf16, or int8 in VRAM), no `.qpk`. **Since (2026-12-07):** the ZIR package (docs/23) replaces the pack idea: a manifest plus content-addressed shards holding the experts file, the trunk (raw, or `q8r64` rows the GPU uploads as they are), optional vision and MTP parts, and the PLE tables raw or in row codecs (q8g128 / q4g32, `src/quant/rowq.zig`; 0.65% / 8.1% relative RMS error on real rows; q4 waits for a real-model quality check). Tested on synthetic inputs, not yet built from the real model. The rest of this doc is the plan.

## Level counts: what is actually achievable

Six levels is 2.585 bits *only as an information-theoretic limit*. To store it you must pack whole symbols into bytes or words.

| Levels | Symbols/byte | Packing waste | Real bpw | Lookup table size | Kernel |
|---|---|---|---|---|---|
| 4 | 4 (2 bits) | none | **2.000** | 16 entries | `pshufb`, 1 shuffle |
| 5 | 3 (5³=125 ≤ 256) | 51% of codes unused | 2.667 | 125 entries | 1 shuffle if split sign/magnitude |
| **6** | **3 (6³=216 ≤ 256)** | 16% unused | **2.667** | 216 entries | **2 shuffles** |
| 8 | 8 per 3 bytes (3 bitplanes) | none | **3.000** | none (bitplane) | 3 bitplanes / 3 `vpdpbusd` |
| 16 | 2 (4 bits) | none | **4.000** | 256 entries | nibble, 1 shuffle |

**The senary trap:** 6 levels and 5 levels both land on 2.667 bpw when byte-aligned, but 6 levels needs a 216-entry table while 5 needs 125. On AVX-512 a single `vpermt2w` indexes 128 entries. So:

- 5 levels → 1 shuffle, 2.667 bpw.
- 6 levels → 2 shuffles, 2.667 bpw. **Same size as 5 levels, ~30% slower.**
- 8 levels → 3 bitplanes, exactly 3.000 bpw, no table at all.

True 2.585 bpw would need 12 senary symbols in 31 bits — bit-unaligned reads across word boundaries. Saving 0.08 bits is not worth breaking the kernel.

**Conclusion:** the interesting points are 2.00, 2.67, 3.00, 4.00. We use 3.00 (8 levels) for hot experts, 2.67 (6 or 5 levels) for the cold tail, and 4.00 for `down_proj`.

## The bitplane identity

An L-level weight `w` with code `c ∈ {0..L-1}` and bits `b0,b1,b2`:

```
c = b0 + 2·b1 + 4·b2
w = s · (c − (L−1)/2)          s = per-group scale
```

So the inner product with an activation vector `a` is:

```
a·w = s · [ (a·p0) + 2(a·p1) + 4(a·p2) ]  −  s·m·Σa
```

where `p0,p1,p2` are the bit planes (0/1 bytes) and `m` is the zero-point offset.

This is the whole reason for bitplanes: **each plane is an int8 dot product against a 0/1 mask**, which is one `vpdpbusd`. No multiplies, no dequantization, no table. Three planes per 32 weights = 3 instructions per 32 weights.

For 4 levels it is two planes; for 4-bit it is a nibble unpack plus a `pshufb` table.

## Why the mixed pack wins even though it is bigger

| | Uniform 6-level | 8-level hot / 6-level cold, 4-bit down |
|---|---|---|
| Expert gate+up (21.5 B) | 7.17 GB | 8.05 GB |
| Expert down (10.7 B) | 3.57 GB | 5.37 GB |
| Trunk | 0.84 | 0.84 |
| Router | 0.04 | 0.04 |
| Emb + head | 0.77 | 0.77 |
| MTP | 1.00 | 1.00 |
| **Total** | **13.4** | **16.1** |

Uniform senary is **2.7 GB smaller**. The mixed pack deliberately spends that difference on 4-bit `down_proj` and 3-bit hot experts.

That is the mixed-precision result: at a fixed byte budget, *where* the bits go is worth several PPL points (uniform 2.0 bpw MoE: 11.37 → 6.90 PPL from allocation alone), while the level count itself is worth fractions of a point (ternary, 2-bit and 3-bit land within noise of each other in the ParetoQ scaling study).

So the honest framing is: **we did not shrink the model by choosing 8 levels — we spent 2.7 GB of KV savings on precision where it pays.** Uniform senary would leave 6 GB of the 32 GB idle.

## Per-expert allocation

*Not built (2026-12-06).*

Sensitivity is measured, not guessed.

1. For each expert, compute the KL divergence between the full-precision block output and the block output with *only that expert* quantized to each candidate width (2, 3, 4 bits). This is the `ε` term from the MxMoE formulation, but evaluated on KLD instead of an F-norm.
2. Weight by activation frequency, so a rarely-routed expert's error counts proportionally less.
3. Solve a small knapsack: maximise quality subject to total bytes ≤ budget. Integer programming over 256 experts × 3 widths per layer finishes in under a second.
4. Sort the resulting assignment by *measured* KLD contribution and pin it. The pinned table ships inside the pack header so it is reproducible.

Anti-pattern, recorded so we do not do it: a 2026 study allocated precision by route-phase statistics and got *worse* p99 KLD (0.44 → 0.49). Statistics about routing are not statistics about error.

## Pack layout (`.qpk`)

*Superseded 2026-12-06: `zn pack` still writes this, but the engine cannot load it and its quality was never measured. The package the engine loads is ZIR (docs/23).*

```
header (device-neutral; per-machine fingerprint and autotune live in <pack>.qprof)
  magic "QPK1", version, model hash, creation timestamp
  level-count table (per tensor)
  per-tensor index: offset, bytes, layout id, group size, scale dtype
  pinned allocation table (expert → bits)
tensor blocks (aligned 64 B)
  bitplane layout   : p0 plane (16 B), p1 plane (16 B), p2 plane (16 B), fp16 group scale (2 B) per 128 weights
  nibble layout     : 4-bit (64 B), fp16 group scale (2 B) per 128 weights
  bundled layout    : 6-bit trunk/embeddings/lm_head, fp16 group scales
  fp16 exceptions   : router, norms, sinks, GDN state
checksums (xxh3 per tensor, blake3 over the file)
```

One layout is stored per tensor — **never** duplicate copies of the same expert weights (`10` C25):

- **bitplane** — for 3-bit experts (`gate_proj`, `up_proj`; BP2 uses two planes, 32 bytes, 2.000 bpw). Three packed 1-bit planes per 128 weights = **48 bytes** = exact 3.000 bpw. That is identical in size over DRAM and PCIe to interleaved 3-bit bundled codes, so GPU prefill and GPU expert-cache uploads read the exact same bytes and unpack bits directly in registers (`(p0 >> lane) & 1 | ...`) with zero extra RAM or disk cost.
- **nibble** — for 4-bit `down_proj` and MTP.
- **bundled** — for 6-bit GPU-resident tensors (trunk, embeddings, `lm_head`).

Group size is 128 along the reduction dimension; scales are plain fp16 per group (**2 bytes per 128 weights = +0.125 bpw**, or ~0.57 GB across 36.3B parameters; optional 512-weight fp16 super-scale + 128-weight uint8 sub-scale saves 0.14 GB at 1.5 bytes/group = +0.094 bpw if needed).

## Tensor-level plan

*Plan. Built: experts 12.97 GiB (BP3 + Q4); everything else BF16 from the checkpoint (int8 per 64 in VRAM when bf16 does not fit). The MTP block is not in this checkpoint; the base model's head is a separate BF16 file (`zn pull --mtp`, 1.7 GB). Estimated text-only ZIR package (docs/23): 54.3 GiB with BF16 PLE, 37.6 with q8r64, 35.5 / 26.9 with q8g128 / q4g32.*

| Tensor | Bits | Layout | Params | GB |
|---|---|---|---|---|
| Expert `gate_proj` + `up_proj` | 3 (hot) / 2.67 (cold) | bitplane | 21.5 B | 8.05 |
| Expert `down_proj` | 4 | nibble | 10.7 B | 5.37 |
| Attention, GDN, norms | 6 | bundled | ~1.1 B | 0.84 |
| Router | 16 | exact | 21 M | 0.04 |
| Embeddings | 6 | bundled | 0.51 B | 0.38 |
| `lm_head` | 6 | bundled | 0.51 B | 0.38 |
| MTP block | 4 | nibble | 2.0 B | 1.00 |
| **Total** | **3.55 avg** | | **36.3 B** | **16.1** |

Engram (20 B) is separate: 4 bits on NVMe = 10 GB, plus a 3 GB hot cache. MTP checkpoints may ship a second, smaller MTP at 3 bits if the 1.0 GB is needed elsewhere.

## Metadata cost

Plain fp16 scales at one per 128 weights = 2 bytes / 128 = **+0.125 bpw** (~0.57 GB across 36.3B params; optional fp16 super-scale/512 + uint8 sub-scale/128 = 1.5 B/128 = +0.094 bpw). That is counted in the table above; real pack size with full headers and 64-byte alignment lands around **16.1–16.5 GB**.
