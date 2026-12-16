# 35 — Expert-prediction lab (2026-12-09)

Try every expert predictor on real routing traces before it touches decode, for
both target boxes: 30 GB (warm CPU cache/VRAM a layer ahead) and 16 GB (hide
SSD reads a layer or more ahead). Today's predictor is `ZINC_ROUTE_PREDICT` in
`src/engine/prefetch.zig`: layer L+1's router on layer L's MoE input. Measured
on the real model: top-8 recall 57.4%, top-16 72.4% (per layer 12–80%; L0 11.7%,
L1 14.9%, L14 22%, L6 31%) vs last-token 39.8%; as prefetch +4–10% decode.

## Recording (`ZINC_TRACE_DUMP=DIR`, `src/engine/predict_trace.zig`)

One `trace-<n>.zpt` per generation (`Session.generateStream`), forced onto the
host-routed path (like `ZINC_ROUTE_TRACE`): a trace records **host** routing,
never device-trunk routing — read the header flags (2 = host) so a traced run
is not mistaken for the device path. The sink is a single global claimed by
one generation at a time; a concurrent generation (e.g. a second
`--sessions` slot on another thread) traces nothing rather than interleaving
records. The batched scheduler path never opens a generation at all, so
record with `zn gen`, not `zn serve`. Little-endian:

- Header `ZPT1`: u16 layers, experts, top_k, hidden, hc_count, flags
  (1 = MTP records present, 2 = host path); u32 vocab, moe_inter,
  shared_inter; u64 reserved; then each layer's router
  `[E][H]` f16 (dequantized), so router-next scores offline exactly.
- `T` token (u32 n=layers): per layer H f16 MoE input (normed, as routed) +
  top_k (u16 ids, f16 weights), interleaved per layer. One per decoded token.
- `H` head (u32 n): `[n][hc*H]` f16 main-model final streams, queued after
  their token and flushed before the next record — pairs in order with `T` rows.
- `M` mtp (u32 n=1): u32 draft token, u32 head pos, hc*H f16 head streams after
  its layer, H f16 head MoE input. Drafts may follow later tokens; pairings in
  the lab are by file order (documented approximation — drafts have no token
  ordinal in the file; the exact pairing is the `H` rows).

Speculative cutbacks checkpoint/rollback the file, so rejected draft rows never
land. Prefill and batched multi-request serving are not traced. Mutually
exclusive with `ZINC_ROUTE_TRACE`.

Size: ~40 layers × 2048 × 2 B ≈ 164 KB/token plus `H` rows; a 20K-token domain
is ~3–5 GB. Keep domains separate and score incrementally.

## Lab (`tools/predict/`, Python + numpy)

    python3 tools/predict/make_synth.py synth.zpt
    python3 tools/predict/score.py synth.zpt --json results.json

Budgets 8/12/16/24. Recall = hits / actual top-k count, per layer and averaged,
train = first 70% of tokens, held-out = last 30% (blend weight tuned on the
last 20% of train only). Methods: router-next (lookahead 1–3 layers),
last-token, per-layer blend of the two score signals (z-normalized, alpha per
layer), learned linear (ridge on multi-hot targets) and 1-hidden-layer MLP
(tanh, Adam, numpy) from layer L's state to L+1..L+3's top-k, and MTP-routing
(prev token's final streams through each layer's router, or a learned map;
draft rows in file order). Lookahead 2–3 covers the 16 GB SSD tier's need to
fetch ahead. Output also prints MODELLED bytes (useful vs wasted fetches at
`--expert-bytes`, default 1 MB/expert) and learned parameter counts/MACs —
no wall time is claimed until a winner is wired into `prefetch.zig`.

## Synthetic trace from the tiny model

`tools/predict/make_synth.py` writes a deterministic 240-token trace
(L=3, E=16, K=3, H=12) whose next-layer routing is a permuted, mixed view of
the current layer's — router-next has signal but is imperfect, and a learned
map can beat it. `test_predict.py` loads it and runs the full lab; wire it
into CI as `python3 tools/predict/test_predict.py` (needs numpy).
Recording on the tiny model itself: `zn gen` on the testdata model with
`ZINC_TRACE_DUMP` set (host path, `ZINC_ROUTE_TRACE` unset).

## Real-model recording (night runner; needs owner window)

~20K generated tokens a domain, greedy (temperature 0), one domain per run,
MTP on for one of them. MODEL_DIR/SPECS as in `zn bench model`:

    # code (tools/gate/code.txt as the prompt, completion-only decode)
    ZINC_TRACE_DUMP=traces/code ZINC_PREFETCH=0 zn gen --model MODEL \
      --prompt-file tools/gate/code.txt --max-tokens 20000 --spec 0 --think off
    # prose
    ZINC_TRACE_DUMP=traces/prose zn gen --model MODEL \
      --prompt-file tools/gate/prose.txt --max-tokens 20000 --spec 0 --think off
    # chat transcript (--user wraps the chat template)
    ZINC_TRACE_DUMP=traces/chat zn gen --model MODEL \
      --user "$(cat traces/chat_prompt.txt)" --max-tokens 20000
    # long context (perf_long.txt as prompt, 20K out)
    ZINC_TRACE_DUMP=traces/long zn gen --model MODEL \
      --prompt-file src/cli/perf_long.txt --max-tokens 20000 --think off
    # MTP on (draft rows + H rows; speculative rounds are rolled back on reject)
    ZINC_TRACE_DUMP=traces/code-mtp zn gen --model MODEL --mtp MTP.safetensors \
      --prompt-file tools/gate/code.txt --max-tokens 20000 --spec 4 --think off

Then `python3 tools/predict/score.py traces/*.zpt --json results.json`.
Phase 2 (after traces exist): train/score, wire the winner(s) into
`prefetch.zig` (and the 16 GB SSD tier) behind a flag, measure decode.
