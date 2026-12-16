# Plane-split vs whole-expert VRAM slots on synthetic Qwen-skew route traces, replayed through
# the engine's own cache policy (`zn bench xcache`). Same VRAM: N whole slots a layer or
# ~3.1N two-plane gate_up slots (or ~2.1N slots with the top 2 planes of a 4-plane down too).
# usage: python3 planesplit_traces.py ZN TRACE...   (traces: zn bench xcache --gen F --seed S)
# ZN needs `bench xcache --slots` (local main of 2026-12-08 has it; docs/36 §6 used that build).
import re, subprocess, sys

zn, traces = sys.argv[1], sys.argv[2:]
L, K = 40, 8
WHOLE = (1.62, 1.36)    # VRAM MB a slot, CPU MB saved a hit
PLANE2 = (0.52, 0.46)   # top 2 of 3 gate_up planes; after reading 64 KB of partials
PLANE22 = (0.78, 0.70)  # + top 2 of 4 down planes (needs a second handoff in the layer)
NS = [4, 8, 12, 16, 25]
ROW = {"lfu f3": r"uniform lfu f3 h64 +([\d.]+)", "lfu f8": r"uniform lfu f8 h64 +([\d.]+)",
       "belady": r"uniform belady \(bound\) +([\d.]+)"}

def hits(t, n):
    out = subprocess.run([zn, "bench", "xcache", "--trace", t, "--slots", str(n * L)],
                         capture_output=True, text=True).stdout
    return {k: float(re.search(p, out).group(1)) / 100 for k, p in ROW.items()}

def cpu_mb(h, kind):  # CPU expert MB a token, hit-weighted
    return L * K * (WHOLE[1] - h * kind[1])

for t in traces:
    cache = {}
    get = lambda n: cache.setdefault(n, hits(t, n))
    print(f"{t}: CPU expert MB a token (all on the CPU: {L * K * WHOLE[1]:.0f})")
    print(" N whole | whole f3 | 2-plane at 3.1N f3, f8 | 2+2-plane at 2.1N f3 | belady whole, 2-plane | hits(3.1N)/hits(N) (need 2.96)")
    for n in NS:
        n2 = round(n * WHOLE[0] / PLANE2[0])
        n22 = round(n * WHOLE[0] / PLANE22[0])
        w, p, q = get(n), get(n2), get(n22)
        print(f"{n:3d} -> {n2:3d}, {n22:3d} | {cpu_mb(w['lfu f3'], WHOLE):6.0f} | {cpu_mb(p['lfu f3'], PLANE2):6.0f} {cpu_mb(p['lfu f8'], PLANE2):6.0f}"
              f" | {cpu_mb(q['lfu f3'], PLANE22):6.0f} | {cpu_mb(w['belady'], WHOLE):6.0f} {cpu_mb(p['belady'], PLANE2):6.0f}"
              f" | {p['lfu f3'] / w['lfu f3']:.2f}")
