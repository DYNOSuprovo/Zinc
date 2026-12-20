# 37 Quantization correction head (QCH)

The idea is the owner's. Train a small low-rank adapter offline so the quantized model's
next-token distribution follows the BF16 model's. The base model stays frozen. The adapter
runs once a token, after the trunk.

Status: the head is built and integrated, and it is off unless a file is present. On the
widened tiny model (H = 128) the winner is variant A, linear and KL-trained. It cuts held-out
KL by 5% at r/H = 1/8 and by 15% at full rank (0.0852 to 0.0728 with GPTQ experts). Data
it has not seen confirms the gain, but the model has random weights, so this is not a
forecast for the real one. Variant C (EoRA corrections on the experts) goes further,
-16% to -28% held out, but needs 12x to 25x A's values and adds bytes to every corrected
expert read on the CPU path that bounds decode, so it stays a measurement. **Nothing has
run on the real model.**

## Where it sits

ZInC has no final norm of its own. `hyper.pre(mixer)` RMS-normalises the four HC streams,
gates them and mixes them into `x`, and `lm_head` reads `x`. The head corrects that `x`:

    x' = x + B act(A n(x)),   n(x) = x / rms(x),   A [r][H], B [H][r], act = SiLU or none

The streams are untouched, so the MTP feed, the KV cache and `streamsOut` keep the same
bits. With no SiLU, `W x' = W x + (W B)(A n(x))`: this is a LoRA on `lm_head` over the
normalised input. B starts at zero, so an untrained head changes nothing, bit for bit.

## Related work

| Work | What it does | How it bears on this |
|---|---|---|
| LoRA (Hu et al. 2021, [2106.09685](https://arxiv.org/abs/2106.09685)) | Frozen weights plus trained low-rank `BA` per layer | Variant A is a LoRA on `lm_head`'s input |
| LQER (Zhang et al., ICML 2024, [2402.02446](https://arxiv.org/abs/2402.02446)) | SVD of the activation-scaled weight error `(W - Wq) S`, no training | Per-matrix and closed form, like variant C |
| QERA (Zhang et al., ICLR 2025, [2410.06040](https://arxiv.org/abs/2410.06040)) | Closed form that minimises the layer *output* error from input autocorrelation | `rrr.zig`'s reduced-rank ridge is the same estimator applied at the residual stream |
| EoRA (Liu et al. 2024, [2410.21271](https://arxiv.org/abs/2410.21271)) | Projects the compression error into the eigenspace of input activations; +10.8% ARC-C for LLaMA3-8B at 3 bits | Variant C (`train/eora.zig`) |
| LLM-QAT (Liu et al. 2023, [2305.17888](https://arxiv.org/abs/2305.17888)) | Distils the quantized model from the full one on its own generations | The teacher-KL loss here; ours trains only the head |

## Variants and how they are trained

- **A** (the owner's design): the head above. It is trained on KL(teacher top-k + tail
  bucket ‖ corrected) through the frozen `lm_head` (`train/loss.zig`, the `mtp-tune` loss)
  with AdamW (`train/qch_fit.zig`), keeping the values with the best validation loss.
  **A-mse** fits the same shape in closed form to `x_bf16 - x_q` (`train/rrr.zig`: ridge,
  then the top r eigenvectors of the fitted output).
- **B**: adapters on the four HC streams after every k-th layer,
  `s += B (A gn(s))`, where gn is RMS per stream. They are fitted layer by layer to the
  BF16 model's streams in closed form, in order, so each one sees the corrected upstream.
  On the real model that is the only practical recipe: per-layer BF16 hidden states from
  teacher runs. The tiny model has 5 layers, so k = 4 and 8 do not map. k = 1 puts adapters
  after layers 0 to 3, k = 2 after layers 1 and 3, and "last" after layer 4 (the final
  streams). End-to-end backprop through the trunk is not built: `train/` has no backward
  for GDN or PLE, and layers 0, 1 and 3 are GDN.
- **C** (EoRA on the hottest experts): `W' = Wq + B A` for an expert's gate_up and down,
  where B A is the rank-r fit of `W - Wq` in the metric of that expert's BF16 inputs:
  B = the top r eigenvectors of `dW C dWᵀ` with `C = XᵀX`, A = Bᵀ dW (`train/eora.zig`,
  checked against `rrr.zig`'s regression on `Y = X dWᵀ`). It is closed form, from
  calibration inputs only. The tiny-model run reads each bitplane expert back through its
  own kernels and runs `Wq + B A` as BF16 experts (`train/qch_sweep_c.zig`). It is not in
  the engine.

## Tiny-model results

The testbed is `determinism_test.Wide`: the tiny model widened to H = 128, 5 layers,
V = 320. It has random weights, so the "text" is samples from the BF16 model at T = 0.8.
Two expert files: the RTN bitplanes Wide makes (`rtn`), and what `zn compile` enables
(`gptq-rot`: GPTQ rotated, refine, scale tune, GPTAQ). Calibration uses uniform random ids.
The splits are three samples with different seeds, so they are strictly disjoint:

- train: 8192 positions
- validation: 1024 positions, used for early stopping and picking the values
- test: 2048 positions, reported only

Every window is 128 tokens from a fresh state. Each number is the exact KL over the full
vocabulary on the test split. The baselines are higher than the 0.06 the 14-token test
prints. Run: `ZINC_QCH_SWEEP=1 zig build test --release=fast -Dtest-filter="qch sweep"`,
which prints lines starting `QCH|`.

Baselines (test): `rtn` KL 0.0949, top-1 17.9%, perplexity 317.8. `gptq-rot` KL 0.0852,
top-1 21.1%, perplexity 310.3. BF16 perplexity is 310.3.

**Variant A**, the change in test KL. "kl" means trained on the top 256 + tail; "mse" is
the closed form; "mse, then kl" is the closed form fine-tuned on KL at lr 5e-4.

| r (r/H) | 1 (.008) | 2 | 4 (.031) | 8 | 16 (.125) | 32 (.25) | 128 (1) |
|---|---|---|---|---|---|---|---|
| rtn, kl linear | -0.6% | -1.0% | -1.8% | -3.2% | -6.2% | -9.7% | -16.4% |
| rtn, kl SiLU | -0.4% | -0.8% | -1.7% | -2.8% | -5.2% | -8.3% | -12.7% |
| rtn, mse | | | -1.6% | | -5.2% | -8.4% | -16.8% |
| rtn, mse, then kl | | | -1.8% | | -6.1% | -9.6% | -16.4% |
| gptq-rot, kl linear | -0.4% | -0.7% | -1.5% | -2.9% | **-5.0%** | -8.3% | **-14.5%** |
| gptq-rot, kl SiLU | -0.4% | -0.6% | -1.3% | -2.4% | -4.2% | -6.9% | -11.2% |
| gptq-rot, mse | | | -1.2% | | -4.5% | -7.2% | -14.9% |
| gptq-rot, mse, then kl | | | -1.4% | | -5.0% | -8.2% | -14.9% |

The gain grows about linearly with r/H. Linear beats SiLU at every rank. Training on KL
matches the closed form, which needs the BF16 hidden states; fine-tuning the closed form on
KL adds up to 1 point. Top-1 and perplexity move within noise: top-1 over 2048 positions
is ±0.9% (one standard error). Perplexity moves toward BF16's, e.g. 317.8 to 308.3 at
r = 128 on `rtn`.

**Negative result: a top-32 teacher.** The same run with only the teacher's top 32 + tail
learns nothing: test KL +0.1% to +0.2%. On the tiny model's near-flat 320-way distribution
(perplexity 310), the top-32 + tail loss sees 0.026 of the 0.091 full KL, and its gradient
is noise. The real model's distributions are much sharper, but a short teacher list loses
signal there too. Use `--k 256`, the loss's maximum; it is qch-train's default.

**Training over a draft vocabulary** (`--vocab`, r = 16, linear; change in test KL and
top-1 agreement, scored on all 320 rows; uncorrected top-1 is 17.9% on `rtn`, 21.1% on
`gptq-rot`):

| rows trained (teacher mass inside) | rtn KL | rtn top-1 | gptq-rot KL | gptq-rot top-1 |
|---|---|---|---|---|
| all 320 | -6.2% | 17.7% | -5.0% | 20.6% |
| 240 (71%) | -5.6% | 16.1% | -4.6% | 20.1% |
| 160 (49%) | -3.5% | 15.1% | -1.6% | 18.7% |
| 240, teacher's outside mass in the tail (`mtp-tune`'s loss) | +18.4% | 10.2% | +25.3% | 11.4% |
| 160, the same | +416% | 0.3% | +467% | 0.9% |

The last two rows are the first version. It put the teacher's mass on ids outside the
vocabulary into the tail bucket, and the head can fill that bucket only with rows inside
it, so it learned to move mass where the teacher has none. `loss.runCond` conditions both
distributions on the vocabulary instead. With 71% of the mass inside, it keeps 90% of the
full-vocabulary gain, but top-1 falls by up to 1.8 points at 240 rows and 2.7 at 160. The
logits outside the vocabulary are not constrained, and the values are picked on the
conditional loss. A real model's distributions are sharp, so a 32K vocabulary should hold far
more than 71%; qch-train prints the share.

**Overfitting** (gptq-rot, kl linear, the last of 30 epochs with no early stop; test KL,
baseline 0.0852; two seeds agree to ±0.0003):

| train positions | r = 16: train KL | r = 16: test KL | r = 128: train KL | r = 128: test KL |
|---|---|---|---|---|
| 512 | 0.0873 -> 0.0754 | 0.0872 (+2.4%) | 0.0873 -> 0.0547 | 0.0963 (+13%) |
| 2048 | 0.0879 -> 0.0797 | 0.0828 (-2.7%) | 0.0879 -> 0.0681 | 0.0777 (-8.8%) |
| 8192 | 0.0861 -> 0.0798 | 0.0809 (-5.0%) | 0.0861 -> 0.0707 | 0.0728 (-14.5%) |

The closed form behaves the same way. At r = 128 with 512 positions, test KL is 0.0976
(+15%); with 8192 it is 0.0725 (-14.9%). With too little data the head fits the training
text and hurts. At 8192 positions the test gain is still growing at every rank, so more data
would help. That works out to about two positions per trained value (r = 16 has 4096
values). Early stopping on validation keeps the harm away (the main table).

**Variant B** (closed form, layer-wise, change in test KL; r/W with W = 4H = 512):

| | r = 4 (.008) | r = 16 (.031) | r = 64 (.125) |
|---|---|---|---|
| rtn, every layer (after 0..3) | -1.1% | -4.3% | -15.3% |
| rtn, every 2nd (after 1, 3) | +0.8% | +0.2% | -1.9% |
| rtn, after the last layer | +0.4% | +0.8% | +1.0% |
| gptq-rot, every layer | -1.1% | -4.2% | -12.4% |
| gptq-rot, every 2nd | +0.3% | +0.8% | +0.3% |
| gptq-rot, after the last layer | +0.7% | +1.1% | +2.0% |

Adapters after every layer reach A's full-rank gain, but with 8x A's values: 4 x 2 x 512 x
64 = 262K against 32K. Every second layer does little. An MSE fit to the final streams hurts:
the mixer normalises the streams, so stream MSE is the wrong target. A at the lm_head input
gets the most per value, so A is what got integrated.

**Variant C** (change in test KL against the bitplane experts; "values" counts A and B,
r (2H + 3I) an expert; experts ranked by how often the train text routes to them):

| experts corrected | routes | r | values | rtn KL | rtn top-1 | gptq-rot KL | gptq-rot top-1 |
|---|---|---|---|---|---|---|---|
| none: Wq as BF16 experts (no int8 activations) | 0% | 0 | 0 | +0.6% | 17.8% | -0.4% | 21.5% |
| hottest quarter | 29% | 4 | 26K | -0.4% | 17.6% | -0.9% | 22.1% |
| hottest quarter | 29% | 16 | 102K | -1.0% | 18.1% | -2.3% | 22.7% |
| hottest half | 55% | 4 | 51K | -3.6% | 19.1% | -2.0% | 21.8% |
| hottest half | 55% | 16 | 205K | -10.5% | 21.0% | -8.0% | 22.9% |
| all 40 | 100% | 4 | 102K | -5.1% | 19.0% | -4.5% | 22.1% |
| all 40 | 100% | 16 | 410K | -18.4% | 23.6% | -16.0% | 25.3% |
| all 40 | 100% | 32 | 819K | -33.3% | 29.7% | -28.3% | 30.2% |
| all 40, r = 128: B A = W - Wq (the check) | 100% | 128 | 3.3M | KL 0.00000 | 100% | KL 0.00000 | 100% |

The check row recovers the BF16 model exactly, so the read-back, the fit and the swap are
right. Per value A wins: A at full rank (33K values) gives -16.4% and -14.5%, and C needs
410K values for the same. C is not capped at r = H, though, and at 819K values it reaches
-33% and -28%. Unlike A, C moves top-1: 17.9% to 29.7% on `rtn` at r = 32, where A at full
rank gives 19.1%. Perplexity moves less (317.8 to 313.7 on `rtn`; BF16 is 310.3). On these
random weights the error has little low-rank structure: rank 16
leaves 54% to 59% of the experts' output error on the train inputs, rank 32 leaves 28% to
36%. Routing here is close to uniform, with the hottest quarter taking 29% of routes. On the
real model the hottest quarter takes 81% (docs/09), so hot-expert C would get more per value
there.

## Cost

One token, H = 2048 (synthetic weights), on the dev box (AVX-512 CPU, RTX 3070 Ti):

| r | file | CPU (`Qch.apply`, one thread) | GPU (`qch_dev`, SiLU: 5 launches, outside a graph) |
|---|---|---|---|
| 16 | 256 KiB | 6.6 us | 19.8 us |
| 64 | 1 MiB | 11.6 us | 28.2 us |
| 256 | 4 MiB | 36.5 us | 25.5 us |

The GPU time is launch overhead and is flat in r; linear needs 4 launches. Inside the
device step the head runs before `lm_head` in the same stream, with no extra copy. Against
a 23.5 ms token (42.5 tok/s), every row of the table is 0.03% to 0.15%. A fused kernel
could take the launches to one, but at this size it is not worth new PTX.

C's cost on the real model, modelled and not measured: an expert there has H = 2048 and
I = 512, so r = 16 is 90K values, 176 KiB in BF16, next to about 1.3 MiB of BP3/Q4 bitplanes.
That is 13% more bytes on every corrected expert read, on the CPU expert path that bounds
decode. The hottest quarter of the 10,240 experts at r = 16 is 460 MB of RAM and takes 81% of
routes, so about 11% more expert bytes a token. It would also need hooks in the CPU bitplane
kernels and the GPU expert cache.

## Files and commands

- `engine/qch.zig`: the file format and the CPU head. `engine/qch_dev.zig` is the GPU head,
  built from existing kernels (`k_group_rms` with unit weights, A and B as resident f32
  matrices through `mvDev`/`mmDev`, `k_silu_mul` with ones, `k_add`). It needs no new PTX.
- `<experts>.qch`: `ZQCH` header (hidden, rank, act, a fingerprint of the experts file),
  then A and B as f32. Rank 64 at H = 2048 is 1 MiB.
- `load.experts` attaches it when the file sits beside the experts. That covers gen, serve,
  chat and kld. A head made for other experts is refused. `ZINC_QCH=0` ignores it.
- Applied at every `lm_head` call: `Model.head` (CPU step and prefill's last row),
  `batch.zig`, `prefill.zig` (all rows), `devstep` (GPU decode), `batch_round.zig` and
  `round_dev.zig` (GPU rounds and verify). GPU prefill (`prefill_dev`) makes no logits.
  The MTP and DFlash drafters' `lm_head` is not corrected: verification is.
- `zn qch-train --model DIR --experts FILE --teacher REF --rank R [--test REF] [--act
  linear|silu] [--k 256] [--epochs 30] [--lr 2e-3] [--vocab N|FILE] [--out FILE]`. REF is
  a BF16 reference from `zn kld --save` (no `--experts`). Every 10th block of 256
  positions is validation; the exact full-vocabulary KL is reported on `--test` (another
  text's reference), or on the validation blocks when no test is given.
- `--vocab` trains through a draft vocabulary's `lm_head` rows only: N ids, the ones with
  the most of the teacher's top-k mass, or a `.vocab` file from `mtp-tune`. The teacher is
  conditioned on it (`loss.runCond`). The rows are copied in their own encoding, so the
  logits are the head's own. The final score still uses every row.
- `train/eora.zig` and `train/qch_sweep_c.zig`: variant C's fit and its tiny-model run.

## Real-model recipe (not run)

1. Teacher: BF16 logits on a training text that is none of the gate's sets.
   `zn kld --model RAW --text train.txt --save train.ref --tokens 16384`, with no
   `--experts`. It needs the raw checkpoint (BF16 experts) and costs the same per token as
   making gate references. A Q4ZL reference is 1 MiB a position (V = 248320), so 16K
   positions is 16 GiB on disk.
2. Train: `zn qch-train --model RAW --experts E --teacher train.ref --test code.logits
   --rank 64 --vocab 32768`. That writes `E.qch` (1 MiB). It prints how much of the
   teacher's top-256 mass the vocabulary holds. Read the test line's top-1 as well as its
   KL: on the tiny model `--vocab` kept most of the KL gain but lost top-1. If the share is
   under ~95% or top-1 falls, run once without `--vocab` and compare. Then try `--rank 256` (r/H = 1/8, the tiny
   model's -5% point, 4 MiB). `--test` only reports; values are picked on the teacher's
   validation blocks.
3. Judge: `zn gate --model RAW --experts E --refs DIR`, once as is and once with
   `ZINC_QCH=0`. Keep the file only if gate KL drops on every set.

Time and memory, modelled from `mtp-tune`'s measured lm_head step: 0.66 s per 512 positions
on the 32K draft rows, so about 5 s on the full 248K rows.

- One epoch over 16K positions is about 21 s with `--vocab 32768` (10 minutes for 30
  epochs), or about 160 s on every row (80 minutes). Early stopping saves little: the tiny
  r = 16 runs went 22 to 30 epochs.
- Collecting x is one quantized pass over the text, minutes.
- Memory: x is 128 MiB, the top-256 targets 32 MiB, and the reference is mapped and read
  in place.

How much data: on the tiny model the gain was still growing at about 2 positions per trained
value. r = 64 at H = 2048 has 262K values, which suggests far more than 16K positions. A
real position carries a 248K-way distribution, so that ratio may not carry over: watch
validation KL against train KL. Going past ~64K positions needs a top-k teacher file
(`zn kld --save-topk`, ~2 KiB a position at k = 256); qch-train reads only Q4ZL today.

What would change the plan:

- The tiny model's quantization error is error on random weights. On the real model the
  error that `n(x)` can predict may be larger (systematic outlier channels) or smaller.
  Run the r = 64 step first and read its validation line before collecting more.
- If gate KL drops less than 2%, stop. GPTQ and mixed precision (docs/30) are the bigger
  levers.

## What next

- Variant C in the engine, if A's real-model gain is too small: per-expert B A beside
  the bitplanes for the hottest experts, applied in `expertBp`/`bpBatch` and the VRAM
  expert cache. Measure the real model's rank-16 leftover error first (the sweep's "leaves"
  line on real calibration inputs): real weights may have more low-rank error than random
  ones. Budget about 11% more expert bytes a token for the hottest quarter at r = 16.
- End-to-end training through the trunk (B with KL) needs backward passes for GDN and PLE
  in `train/`.
- A closed-form start for qch-train needs BF16 hidden states: a `--save-x` on `kld --save`
  (8 KiB a position). On the tiny model it adds at most 1 point over KL alone.
