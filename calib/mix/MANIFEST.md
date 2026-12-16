# Balanced calibration mix

Calibration text for re-quantizing Zinc's routed experts (`scripts/recal.sh`, and `zn compile`'s
default). This in-repo copy is the 40K-token seed; the default token count is 131072 (docs/04:
measured prose KL 0.161 default -> 0.145 full 40K -> 0.127 at 128K). Bigger corpora are fetched
on demand (not kept in git): `tools/calib/mix_fetch.py calib/mix-fetch --tokens 262144` then
`tools/calib/mix_build.py calib/mix-fetch TOKENIZER_JSON OUTDIR --tokens 262144`; the build
records sources, licenses and per-source sha256 in manifest.tsv.

Why: `zn quant` keeps the first `--tokens` (16384) tokens of the `--text` files, and the first 16384
tokens of `calib.txt` are Zinc's design docs only (no Zig, no prose, no chat, no math).

## Files (tokens with Qwen4's tokenizer; `--text FILE:W` shares of `--tokens`)

| file | tokens | W | contents |
|---|---|---|---|
| prose.txt | 8188 | 3 | Wikipedia (4643), Gutenberg fiction (2114), Wikinews (1431), rotated |
| chat.txt | 8215 | 3 | UltraChat multi-turn, Qwen4 chat template, `<think></think>` |
| code.txt | 10185 | 4 | Zig 2128, Python 1421, Rust 1115, TS 921, shell 885, JS 813, SQL 765, Go 750, C++ 694, C 693 |
| math.txt | 5066 | 2 | MATH worked solutions (2303), one OpenR1 reasoning trace in `<think>` (2763) |
| tools.txt | 5271 | 2 | Glaive function calls rendered in the checkpoint's `<tool_call>` format |
| multi.txt | 3274 | 1 | Wikipedia in de, es, fr, it, ja, pt, ru, zh |

Each file rotates its sub-types (by relative position), so any prefix is mixed. With `--tokens 16384`
and these weights each file holds at least twice its share (room for `--balance 2`).

Seed file sha256 (prefix): chat 6d160d83f766d7c4, code 1220080210371166, math 9b47d44870feb951,
multi 2c67f89d6bc62895, prose 2ed8beded19261fb, tools 7946627b76cf9be2.

## Sources and licences (per segment: `manifest.tsv`)

Wikipedia and Wikinews extracts at pinned revisions (CC BY-SA 4.0, CC BY 2.5; url = attribution);
Project Gutenberg (public domain); code at pinned commits (MIT, Apache-2.0, BSD-2/3, MIT OR
Unlicense; licence headers cut); UltraChat 200k (MIT); MATH via EleutherAI/hendrycks_math (MIT);
OpenR1-Math-220k (Apache-2.0); glaive-function-calling-v2 (Apache-2.0). None of the held-out KL
sources (wikitext-2, OASST, GSM8K, Hermes function calling, click) is used.

Rebuild: `tools/calib/mix_fetch.py DIR` then `tools/calib/mix_build.py DIR TOKENIZER_JSON calib/mix`.
Chat rendering is tested byte for byte against `tools/gate/tools.txt` (`tools/calib/test_mixfmt.py`).

## Contamination

13-gram check (`src/eval/ngram.zig`'s rule): `tools/calib/mix_check.py`, and a unit test in ngram.zig.
Against tools/gate/*.txt, evals/**/*.jsonl, docs/04, `~/.zinc/evals/kl/*.txt`, GSM8K test, BFCL,
HumanEval+, LCB: 0 shared, except the tool-call preamble (the template's own text), 36 with
gate/tools.txt and 1 with kl/tools.txt; with the preambles removed, 0.

## Limits

Only the OpenR1 trace has real reasoning in `<think>` (R1-style, not Qwen4's own); chat and tool
turns use `<think></think>`. Tool replies are Glaive's, short. A model-written set is `zn calib-gen`'s job.
