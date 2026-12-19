#!/usr/bin/env python3
# Per-text KL from a ZINC_KLD_POS dump: all positions, and only positions whose next token is assistant text.
import re, sys
IM_START, IM_END, ASSIST, NL = 248045, 248046, 74455, 198
names = ['chat', 'code', 'math', 'tools', 'wiki']
blocks = []
for l in open(sys.argv[1]):
    for m in re.finditer(r'kpos (\d+) (\d+) (\d+) ([\d.]+) ([-\d.]+) ([-\d.]+)', l):
        if int(m[1]) == 0: blocks.append([])
        blocks[-1].append((int(m[2]), int(m[3]), float(m[4]), float(m[5])))
def p99(x):
    x = sorted(x); return x[min(len(x) - 1, int(0.99 * len(x)))] if x else float('nan')
allm, allk = [], []
for d in range(5):
    b = blocks[d]
    ids = [r[0] for r in b] + [b[-1][1]]
    inside, mask = d in (1, 2, 4), []
    for i in range(len(b)):
        if i >= 2 and ids[i - 2] == IM_START and ids[i - 1] == ASSIST and ids[i] == NL: inside = True
        if ids[i] == IM_START: inside = False if d in (0, 3) else inside
        mask.append(inside)
        if ids[i + 1] == IM_END and inside: pass
    kl = [r[2] for r in b]; mk = [k for k, m in zip(kl, mask) if m]
    allk += kl; allm += mk
    print(f"{names[d]:6} all: mean {sum(kl)/len(kl):.4f} p99 {p99(kl):.3f} | assistant-only ({len(mk):3} pos): " + (f"mean {sum(mk)/len(mk):.4f} p99 {p99(mk):.3f}" if mk else "none"))
print(f"ALL    all: mean {sum(allk)/len(allk):.4f} p99 {p99(allk):.3f} | assistant-only ({len(allm)} pos): mean {sum(allm)/len(allm):.4f} p99 {p99(allm):.3f}")
