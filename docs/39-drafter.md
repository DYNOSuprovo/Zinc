# 39 — A tiny dense drafter for Qwen4-35B-A3B (Eagle-style, ~50 MB)

Status: **built and tested on the tiny fixture; not trained on the real model, not
measured on it.** The inference path, data dump and trainer exist; the coordinator
run below is what remains (see §6). All acceptance/speed figures for the real
model in this note are *modelled* (arithmetic) or quoted from the brief, and are
labelled as such.

## 0. Why

LookAtMyQuant ships a 52 MB 4-bit Eagle-3-style drafter (no licence, so it cannot
be used) reported at 1.87 tokens per verify step (acceptance 60/38/22 % at steps
1/2/3) with no MoE experts to run. Our MTP head (`src/engine/mtp.zig`) is a full
extra decoder layer with routed experts — about 1.6 GiB (1.72 GB) in BF16, read into RAM a
few experts a draft. A ~50 M-parameter *dense* drafter that reads the target's
final hidden states would make drafting nearly free on an 8 GB card: the draft
weights are tens of MB, read once a proposal from RAM (or kept resident in VRAM),
and no expert pages are faulted in.

This note is the design and the first verifiable slice: Zig inference behind
`zn gen --drafter FILE` (with `serve` as a later port, §5), a `zn draft-dump`
command that writes (hidden state, next token) pairs, and a torch trainer that
trains on the tiny fixture and reports held-out acceptance. Nothing here changes
any default: `--drafter` is opt-in, `--spec 0` disables it, and verification is
the existing speculative path, so greedy output is identical to plain decoding
by construction (tested on the tiny model, §5).

## 1. Architecture (v1, implemented)

One stateless function, drafted a step at a time. No attention, no KV cache, no
experts, no recurrence beyond the previous draft's output vector:

```
feat_t   = Wh · rms(hidden_t)  +  We · rms(embed(token_t))     (first step of a round)
feat_{t+k} = y_{t+k-1}         +  We · rms(embed(draft_k))     (chained steps)
y        = feat + Σ_l W2_l · silu(W1_l · rms_l(y))             (L residual MLP blocks)
logits   = lm_head[subset] · (Wo · rms_out(y))                (mode=target, default)
         | Whead · rms_out(y)                                 (mode=own)
draft    = argmax over the subset
```

- *Inputs.* `hidden_t` is the target's final HC streams (`State.streams`,
  width `w = hidden*hc_count` = 2048·4 = 8192 on the real model, 48·4 = 192 on
  the tiny fixture), fed by `Session` exactly as for the MTP head
  (`spec.Drafter.accept/prompt/mark`, `src/engine/spec.zig`;
  `src/engine/session.zig` prefill sink + post-verify feed). `embed` is the
  target's embedding row, frozen. This is the Eagle fusion (feature + token
  embedding), with the target's last hidden states in place of Eagle's
  penultimate layer — the streams *are* the final states in Zinc's HC layout,
  and they are what MTP already consumes (`mtp.fc_hidden` reads the same
  `State.streams`).
- *Drafter width `d`, `L` blocks.* `L = 2` residual dense MLP blocks
  (rms → W1 → silu → W2, no gating expansion, no norm parameter sharing tricks).
  `d = 512` on the real model (§3). One draft step is a handful of dense matvecs;
  at `d = 512, w = 8192` the dominant cost is `Wh` (512×8192) read once a round,
  not once a draft — chained steps reuse `y`.
- *Head.* Default `mode=target`: the drafter outputs a `hidden`-sized vector
  through `Wo` and scores it with the target's own `lm_head` rows for a draft
  vocabulary subset (the same trick as the MTP draft vocabulary,
  `src/engine/draft_vocab.zig`: 32K of 248K ids, an eighth of the head's reads).
  `mode=own` carries its own `[subset][d]` head instead. Verification always
  runs the full target, so the subset/head choice cannot change output — only
  acceptance.
- *Chaining.* Step k+1 consumes `y_k` (the previous output, before `Wo`) and
  `embed(draft_k)` — no target forward, no drafter KV. This mirrors MTP's
  chained path but the state is a single `d`-vector instead of a decoder cache.
- *Confidence.* Each draft's top-1 softmax probability over the subset is
  reported through `spec.Drafter.confidence`, so `spec_pick`/`Depth` can cut
  low-confidence drafts exactly as for MTP.

Deliberately *not* in v1: multi-layer taps (DFlash-style, `taps.zig`) are
available if acceptance disappoints — see §7. The v1 bet is that final streams
plus the token embedding carry enough (that is the Eagle hypothesis, and the
MTP head's prior is also final-streams-only).

## 2. Training objective and data

**Data.** Generations of the target itself: prompts the coordinator chooses
(a mix resembling real use — chat, code, prose; `evals/` has prompt corpora),
run greedily (or at the serving temperature, §6) by `zn draft-dump`, dumping
per position `(streams_t, token_t, greedy_next_t)`. On-policy data matters:
the drafter drafts what the target actually writes, so it trains on the
target's own continuations rather than on human text (forced text is a valid
second source; `--text` mode dumps teacher-forced pairs from any text file).

ZDD1 file: magic, JSON header `{w,h,hc,vocab,eps,n}`, then per record
`u32 position, u32 token_t, u32 target_t1, f32 hidden[w]`. At `w = 8192` one
record is ~32 KB; 2M records ≈ 64 GB — so dump *subsampled* runs or strip
positions (the trainer reads whole records; a coordinator-side stride is a
one-line filter, and §6 budgets disk for ~1M records ≈ 32 GB, or ~16 GB at
fp16 — not yet supported, see §7).

**Objective.** Cross-entropy at every chain step k = 0..K−1 (K = 4 training
steps by default):

- step 0: target = the dumped `target_t1` (the target's greedy next token) —
  or, with `--target-col next`, the sequence's own next token (identical on
  greedy dumps; differs on teacher-forced text). Drafting serves greedy and
  sampled decoding alike through verification; training on the greedy target
  matches the greedy acceptance metric and the `mtp-accept` precedent.
- step k ≥ 1: target = token `t+1+k` of the dumped sequence, inputs chained
  teacher-forced on the sequence's own tokens (the trainer feeds the true
  token at each step, as MTP training does). Acceptance at step k measured
  held-out is the *conditional* rate given steps 0..k−1 held (the trainer
  reports cumulative and conditional), and tokens/round follows the same
  chain formula as `spec_cost.chainTokens`.

Embeddings and `lm_head` are frozen (they are the target's); only
`Wh, We, W1_l, W2_l, Wo/Whead` and the norm gains train. Draft-vocabulary
targets outside the subset are masked out of the loss (they cannot be drafted
by construction; the subset is chosen by target-token frequency on the dump,
which is also the coverage ceiling the trainer prints).

**Format.** ZDR1: magic, JSON header `{w,h,d,layers,vocab,eps,mode,subset_n}`,
f32 norms, then qmat 4-bit packed weights (group 64, f16 scales — the exact
`src/engine/qmat.zig`/`quantize.zig` packing, bit-checked in §5), then the
subset ids. The Zig loader (`src/engine/drafter.zig: parse/loadFile`) validates
every shape against the target and refuses unsorted subsets, truncation, and
target mismatch.

## 3. Size budget (modelled arithmetic, real-model shapes)

Target: `h = 2048, hc = 4 (w = 8192), vocab = 248320`. Drafter `d = 512, L = 2`:

| matrix | shape | params | 4-bit bytes |
|---|---|---|---|
| Wh | 512×8192 | 4.19M | ~2.2 MB |
| We | 512×2048 | 1.05M | ~0.55 MB |
| W1,W2 ×2 | 4×512×512 | 1.05M | ~0.55 MB |
| Wo (target mode) | 2048×512 | 1.05M | ~0.55 MB |
| norms + subset (32K u32) | — | — | ~0.15 MB |
| **total (target mode)** | | **~7.3M** | **~4 MB** |

That is well under the ~50 MB budget — the budget buys width/depth headroom:
`d = 1024, L = 3` is ~26M params ≈ 14 MB; `d = 1536, L = 3` ≈ 50M ≈ 27 MB;
`mode=own` adds a 32K×d head (16M params at d=512 ≈ 8 MB; at d=1024 ≈ 17 MB).
The brief's reference point (52 MB, 60/38/22 %) suggests the upper end of this
range; §6 trains `d = 1024, L = 2, mode=target` first (~14 MB) and reserves
headroom to widen. Packed bytes = params/2 + one f16 scale per 64 weights
(params/64 × 2 B) + norms/subset.

For contrast (measured shapes, docs in-tree): the MTP head is a full decoder
layer with 256 routed experts; `zn pull --mtp` fetches 1.72 GB of its tensors
(`src/cli/pull_mtp.zig`). The drafter reads **no experts at all** — on an 8 GB
card the drafting cost collapses to reading ~15–50 MB of dense weights from RAM
(or holding them in VRAM), while verify still pays the trunk.

## 4. Where it plugs in

- **Speculative path (unchanged):** `spec.Drafter` (`src/engine/spec.zig`) —
  `propose` (chained drafts), `prompt` (prefix keep/cutback, like MTP's),
  `accept` (last consumed streams), `mark` (prompt-end snapshot), `confidence`.
  `Session` feeds it prefill chunks and each verify round's accepted streams
  exactly as it feeds MTP (`src/engine/session.zig`); verification itself is
  `verify_dev`/host batch unchanged. `--spec N` caps depth; adaptive depth
  (`spec.Depth`) and confidence cutting apply as for MTP.
- **Flag:** `zn gen --drafter FILE [--spec N]` (mutually exclusive with
  `--mtp`/`--dflash` in v1; the spec mix can add it later as another source).
  `--spec 0` disables it, as with the other drafters. `serve` support is a
  straight port of the gen wiring (same `Session.speculative` assignment).
- **CPU only in v1.** No GPU kernels: the matvecs are small and the dominant
  read (`Wh` packed, once a round) is RAM-resident. A VRAM-resident int8 copy
  is a later optimisation if drafting shows up in profiles.
- **Placement:** no VRAM reservation in v1 (CPU weights); `placement.want`
  untouched. If a GPU path lands, reserve like `dflash_bytes`.

## 5. What is built and tested (tiny fixture, host)

Commands run (all through `zbuild`, `-Dtest-filter` while iterating):

- `zbuild zig build test -Dtest-filter=drafter` → **78 passed, 0 skipped,
  0 failed** (`test-test-unit.tsv`), including:
  - *scalar reference*: one `step` matches a from-scratch loop over the
    dequantized packed weights to 1e-4 (`engine.drafter.test.…scalar reference…`);
  - *lossless*: a `Session` with the toy drafter (random weights, `d=32, L=2`,
    subset 64) generates byte-identical greedy output to plain decoding over
    24 tokens with `spec_stats.drafted ≥ 24`
    (`engine.drafter.test.…keeps plain greedy output (lossless)`);
  - *ZDR1 round-trip*: `writePacked`→`parse` reproduces drafts exactly;
    bad magic / truncation / target mismatch / unsorted subset refused.
- `zbuild zig build test -Dtest-filter=draft-dump` → **69 passed, 0 failed**,
  including a ZDD1 record check on the tiny model (header `w=192`, record
  layout, greedy targets) for both `--text` and `--prompt-file` modes.
- Trainer (`tools/drafter/train.py`, torch 2.15 CPU in `tfvenv`): synthetic
  learnable-rule run trains and writes ZDR1 (17,552 bytes for the toy);
  held-out loss falls epoch over epoch (6.26 → 5.93 over 3 epochs on the toy
  rule — the toy rule's ceiling is low because its embeddings are random;
  *not* an acceptance claim). The Python 4-bit packing was checked by decoding
  packed rows under the qmat layout (max abs err 0.048 at σ=0.1 weights).

Files: `src/engine/drafter.zig` (inference + ZDR1 + tests),
`src/cli/draft_dump.zig` (`zn draft-dump`), `src/cli/gen.zig` (`--drafter`
wiring), `tools/drafter/train.py`. Registration: `engine.drafter` in
`model.zig` (plus its test-root import), `draft_dump_cmd` in `root.zig`/`main.zig`.

**Not verified / not done:** real-model acceptance, speed, or memory (no
real-model runs by agents — §6 is for the coordinator); GPU drafting;
`serve --drafter`; fp16 dumps; training-data quality/size choices.

## 6. Coordinator runbook (real data + training)

Exact commands, in order. Nothing here was run against the real model in this
job (rule: no real-model runs by agents).

1. **Prompts.** Build a prompt mix approximating real use (chat/code/prose;
   aim 2–5k prompts averaging ~200 tokens of reply). `evals/` corpora are a
   starting point. One prompt per line goes to `--prompt-file`.
2. **Dump (GPU hours: generation-bound).**
   `zn draft-dump --model <DIR> --prompt-file prompts.txt --out dump.zdd --max-new 512`
   This generates greedily on the host step and re-runs teacher-forced to
   capture streams, so budget ~2× plain generation time. At ~10–20 tok/s
   host generation (model- and rig-dependent — *modelled, measure first*),
   1M dumped tokens ≈ 15–30 GPU… no: CPU hours. If the coordinator instead
   dumps with the device trunk it must first add a streams-carrying path
   (host-only today, §7). `--text` mode over a large text file is the cheap
   alternative (prefill-speed teacher forcing, no generation).
   Disk: ~32 KB/record at `w=8192` → 1M records ≈ 32 GB. Keep ≤1M records
   for the first train; subsample positions if needed.
3. **Train.**
   `python tools/drafter/train.py --data dump.zdd --model-dir <DIR> --out drafter.zdr --d 1024 --layers 2 --subset-n 32768 --mode target --epochs 3`
   GPU hours (modelled): ~7–26M trainable params, 1M records, K=4 chain
   steps ≈ 4M drafter forwards/epoch at ~50–200 MFLOP each — minutes-to-an-hour
   on a desktop GPU for 3 epochs; the dump (§6.2) dominates. Watch the printed
   held-out conditional acceptance: the target to beat is MTP's measured
   prior (`spec.mtp_prior` ≈ 0.69/0.65/0.63/0.58 on chat) at a fraction of
   the size, and the brief's reference (0.60/0.38/0.22 → 1.87 tok/round).
4. **Verify on the real model (main-session window):**
   `zn gen --model <DIR> --drafter drafter.zdr --spec 4 --prompt "…"` vs
   `--spec 0` (identical greedy output is the gate), then acceptance/tok-s
   from the printed speculative line; compare against `--mtp` at equal depth.
   A `mtp-accept`-style offline acceptance over the held-out dump comes free
   from the trainer's eval numbers — sanity-check them against the live run.
5. **Iterate** on width/depth/subset/mode from the acceptance curve (own-head
   mode if the subset ceiling bites; wider `Wh` first — it holds most params).

## 7. Open questions / follow-ups

- *Streams width.* `Wh` reads all 8192 streams; a learned down-projection to
  `d` is already `Wh`. If acceptance is poor, try (a) tapping later-layer
  inputs (DFlash taps exist), (b) `mode=own` with a full-vocab head, (c) K=6–8
  training chains, (d) sampling-temperature dumps (`--temperature` reuse from
  `gen`'s sampler) for non-greedy serving.
- *Dump cost.* Host-only `draft-dump` is the bottleneck for real data; a
  device-trunk streams path (like MTP's prefill sink on GPU prefill) would
  cut it. fp16 record storage halves disk.
- *GPU drafting* and *serve wiring*: straightforward ports, deferred until
  acceptance justifies them.
- *Mix*: adding the drafter as a `spec_mix` source beside lookup/MTP/DFlash
  is a small wiring change once it earns acceptance on the real model.
