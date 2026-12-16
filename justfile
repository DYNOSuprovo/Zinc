# ZInC tasks. `just` lists them. Recipes marked (real model) map the 112 GB checkpoint.
# One command to chat in the browser: `just serve`, then open http://127.0.0.1:8080.

data_dir := if path_exists(home_directory() / ".zinc") == "true" { home_directory() / ".zinc" } else if path_exists(home_directory() / ".q4z") == "true" { home_directory() / ".q4z" } else { home_directory() / ".zinc" }

model := env("ZINC_MODEL", data_dir / "models/raw")
experts := env("ZINC_EXPERTS", data_dir / "models/experts.q4x")
# GPTQ calibration text; never one of the KL or gate texts
calib_text := env("ZINC_CALIB_TEXT", data_dir / "calib.txt")
port := env("ZINC_PORT", "8080")
ref := env("ZINC_REF", data_dir / "ref.logits")
imatrix := env("ZINC_IMATRIX", data_dir / "imatrix.cal")
gate_refs := env("ZINC_GATE_REFS", data_dir / "gate")
bin_dir := env("ZINC_BIN_DIR", home_directory() / ".local/bin")
bin := "./zig-out/bin/zn"

default:
    @just --list

# check the tools: zig (needed), nvcc and clang++ (only for `just ptx`), bun (for the chat UI)
setup:
    #!/usr/bin/env bash
    have() { command -v "$1" >/dev/null; }
    if have zig; then echo "zig   $(zig version)"; else echo "zig   MISSING: install Zig 0.17 (or run ./install.sh)"; exit 1; fi
    nvcc=${NVCC:-/opt/cuda/bin/nvcc}
    if have "$nvcc" || have nvcc; then echo "nvcc  found (just ptx)"; else echo "nvcc  none (optional: the PTX is committed)"; fi
    if have "${CLANG:-clang++}"; then echo "clang found (just ptx: the sm_61 PTX)"; else echo "clang none (optional: the PTX is committed)"; fi
    bun=$(command -v bun || echo "$HOME/.bun/bin/bun")
    if [[ -x "$bun" ]]; then echo "bun   $("$bun" --version) (the chat UI)"; else echo "bun   none (optional: zn serves its built-in page; https://bun.sh)"; fi

# build the chat UI in ui/ (our llama.cpp fork) into build/ui (needs bun)
ui:
    scripts/get-ui.sh build/ui

# release build, chat UI compiled in when bun is here (else the built-in page)
build:
    #!/usr/bin/env bash
    set -euo pipefail
    if command -v bun >/dev/null || [[ -x "$HOME/.bun/bin/bun" ]]; then scripts/get-ui.sh build/ui || echo "just: chat UI build failed; zn gets the built-in page"; fi
    zig build --release=fast -Dcpu=native

# the fast unit tier, while iterating: no GPU, no spawned servers (docs/TESTING.md)
test:
    nice -n 19 zig build test --release=fast --summary all --test-timeout 10m

# the GPU tier (ZINC_REQUIRE_GPU=1: a skip fails)
test-gpu:
    nice -n 19 zig build test-gpu --release=fast --summary all --test-timeout 10m

# forked serve, eval and shutdown tests
test-e2e:
    nice -n 19 zig build test-e2e --release=fast --summary all --test-timeout 10m

# every test, before reporting work done
test-all:
    nice -n 19 zig build test-all --release=fast --summary all --test-timeout 10m

# the unit tier in debug (bounds checks on)
test-debug:
    nice -n 19 zig build test --summary all --test-timeout 10m

# compile tests and binary without running
check:
    zig build check

# format the sources
fmt:
    zig fmt src build.zig tools/uipack.zig tools/test_runner

# fail if anything is not formatted
fmt-check:
    zig fmt --check src build.zig tools/uipack.zig tools/test_runner

# rebuild src/gpu/matvec.ptx (nvcc, sm_75), matvec_sm80.ptx (nvcc, Ampere+) and matvec_sm61.ptx (clang++, Pascal) from matvec.cu
ptx:
    NVCC="${NVCC:-/opt/cuda/bin/nvcc}" zig build ptx

# rebuild src/gpu/vk/spv/*.spv (the Vulkan kernels) from src/gpu/vk/*.comp with glslc
spirv:
    zig build spirv

# before a push: format, every test (GPU ones must run where there is a GPU, also on sm_61 PTX), release + aarch64 builds
ci: fmt-check
    #!/usr/bin/env bash
    set -euo pipefail
    gpu=0
    if nvidia-smi -L >/dev/null 2>&1; then gpu=1; export ZINC_REQUIRE_GPU=1; fi
    nice -n 19 zig build test-all --release=fast --summary all --test-timeout 10m
    if [[ $gpu == 1 ]]; then ZINC_PTX=61 nice -n 19 zig build test-gpu --release=fast --summary all --test-timeout 10m; fi
    nice -n 19 zig build --release=fast
    for t in aarch64-macos aarch64-linux; do nice -n 19 zig build -Dtarget=$t --release=fast --prefix .zig-cache/cross/$t; done
    nice -n 19 zig build -Dtarget=x86_64-windows --release=fast --prefix .zig-cache/cross/x86_64-windows

# copy zn to ~/.local/bin (or ZINC_BIN_DIR)
install: build
    install -Dm755 {{bin}} {{bin_dir}}/zn
    @echo "installed {{bin_dir}}/zn"

# remove build outputs (keeps the chat UI bundle; `rm -rf build/ui` for that)
clean:
    rm -rf zig-out .zig-cache

# kernel benchmarks without a model: gpu, experts or mtp
bench which="gpu": build
    {{bin}} bench {{which}}

# (real model) the perf suite: decode short/8K, prefill 8K, KL vs ref; appends ~/.zinc/perf/history.jsonl
perf *flags: build
    {{bin}} bench model --model {{model}} {{flags}}

# (real model) the perf suite, then the change vs the last valid record on this machine
perf-compare *flags: build
    {{bin}} bench model --model {{model}} --compare {{flags}}

# the perf harness end to end on the tiny model (no real model; its own history file)
perf-dry *flags: build
    {{bin}} bench model --dry --compare {{flags}}

# (real model) task evals through a running `zn serve` (--quick ~5-10 min; default full ~1 h)
eval *flags: build
    {{bin}} eval --compare {{flags}}

# download the benchmark and KL datasets (~200 MB, sha256-checked) into ~/.zinc/evals/data
eval-fetch: build
    {{bin}} eval fetch

# the benchmark scorers on reference answers (canonical solutions, ground truths); no model
eval-check *flags: build
    {{bin}} eval check {{flags}}

# (real model) quality gate, ~20 min: a subset of every benchmark against a running `zn serve`
eval-quick *flags: build
    {{bin}} eval --suite quick --baseline {{data_dir}}/evals/baseline-quick.json {{flags}}

# (real model) quality gate, overnight: every benchmark item
eval-full *flags: build
    {{bin}} eval --suite full --baseline {{data_dir}}/evals/baseline-full.json {{flags}}

# the benchmark harness end to end on the tiny model (two items a suite, short replies)
eval-dry *flags: build
    {{bin}} eval --suite dry {{flags}}

# (real model) one chat reply; pass extra flags after the message
gen msg="What is 17 * 3?" *flags: build
    {{bin}} gen --model {{model}} --user "{{msg}}" {{flags}}

# (real model) interactive chat in the terminal; flags after, e.g. just chat --think low
chat *flags: build
    {{bin}} chat --model {{model}} {{flags}}

# (real model) chat UI and API on http://127.0.0.1:8080 (ZINC_PORT); extra flags pass through
serve *flags: build
    {{bin}} serve --model {{model}} --port {{port}} {{flags}}

# (real model) serve with the experts file named explicitly (serve uses experts.q4x by default)
serve-q *flags: build
    {{bin}} serve --model {{model}} --experts {{experts}} {{flags}}

# (real model) GPU vs CPU on the same prompt
speed msg="What is 17 * 3?": build
    {{bin}} gen --model {{model}} --user "{{msg}}" --gpu off
    {{bin}} gen --model {{model}} --user "{{msg}}" --gpu 0

# (real model) weight error of each format on one layer (~200 MiB read)
measure layer="10": build
    {{bin}} quant --model {{model}} --measure {{layer}}

# (real model) expert input statistics for quant; never calibrate on the KL text
calib +texts: build
    {{bin}} calib --model {{model}} --out {{imatrix}} {{prepend("--text ", texts)}}

# (real model) bitplane experts, GPTQ over calib_text, Hadamard-rotated; reads 60 GiB
quant *flags: build
    mkdir -p "{{parent_directory(experts)}}"
    {{bin}} quant --gptq --bitplane --rotate --model {{model}} --out {{experts}} --text {{calib_text}} {{flags}}

# (real model) imatrix experts file, no GPTQ; reads 60 GiB, writes 8-16 GiB (uses the imatrix if present)
quant-imatrix gate_up="3" down="3": build
    mkdir -p "{{parent_directory(experts)}}"
    {{bin}} quant --model {{model}} --out {{experts}} --gate-up {{gate_up}} --down {{down}} {{ if path_exists(imatrix) == "true" { "--imatrix " + imatrix } else { "" } }}

# (real model) save the original weights' logits over a text (1 MB a token)
kld-ref text="docs/04-quality-pipeline.md" tokens="256": build
    {{bin}} kld --model {{model}} --text {{text}} --save {{ref}} --tokens {{tokens}}

# (real model) KL of the experts file against the saved reference
kld: build
    {{bin}} kld --model {{model}} --experts {{experts}} --ref {{ref}}

# Maps the 112 GB checkpoint with BF16 experts (needs RAM to cache most of it, else slow);
# ~1 MB a scored token on disk, ~2.5 GB in all. The chat text (tools) is read whole and
# keeps only its assistant turns. Held out: never pass them to `just calib`.
# (real model) BF16 gate references, one per tools/gate/*.txt
gate-refs tokens="512": build
    mkdir -p {{gate_refs}}
    for t in tools/gate/*.txt; do n={{tokens}}; [ "$(basename $t)" = tools.txt ] && n=all; {{bin}} kld --model {{model}} --text $t --save {{gate_refs}}/$(basename $t .txt).logits --tokens $n || exit 1; done

# (real model) the quality gate on the experts file; exit 3 on a hard fail (docs/04)
gate: build
    #!/usr/bin/env bash
    set -o pipefail
    {{bin}} gate --model {{model}} --experts {{experts}} --refs {{gate_refs}} --thresholds tools/gate/thresholds.json --json {{gate_refs}}/report.json | tee {{gate_refs}}/report.txt

# (real model) long-context gate references: BF16 logits over tools/gate/long*.txt (~1 MB a token, docs/04)
gate-long-refs:
    mkdir -p {{gate_refs}}-long
    {{bin}} kld --model {{model}} --text tools/gate/long.txt --save {{gate_refs}}-long/longprose.logits --tokens 16384 || exit 1
    {{bin}} kld --model {{model}} --text tools/gate/longneedle.txt --save {{gate_refs}}-long/longneedle.logits --tokens 32768 || exit 1

# (real model) long-context gate: KL per position bucket on ~/.zinc/gate-long (docs/04)
gate-long: build
    #!/usr/bin/env bash
    set -o pipefail
    {{bin}} gate --long --model {{model}} --experts {{experts}} --refs {{gate_refs}}-long --json {{gate_refs}}-long/report.json | tee {{gate_refs}}-long/report.txt

# (real model) long-context check: a fact hidden at DEPTH (0-1) in CHARS of text (~4 chars a token)
needle chars="40000" depth="0.5": build
    python3 tools/needle.py {{chars}} {{depth}} > /tmp/zinc-needle.txt
    {{bin}} gen --model {{model}} --user "$(cat /tmp/zinc-needle.txt)" --max-tokens 400 | tail -8

# launch a coding agent against a running server (claude, codex, pi, hermes)
agent name="claude": build
    {{bin}} {{name}}

# peak RSS and tok/s at --ram 8, 12, 16 (real model; BUDGETS="8 12" to pick)
lite-bench *args:
    scripts/lite_bench.sh {{args}}
