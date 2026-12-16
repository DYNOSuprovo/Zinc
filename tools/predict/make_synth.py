#!/usr/bin/env python3
"""Tiny synthetic .zpt trace: L=3 E=16 K=3 H=12 hc=2, 240 tokens. Layer l+1 routing is
a noisy rotation of layer l's, so router-next has real (imperfect) signal and the
learned predictor can beat it. Deterministic (seed 7)."""
import struct, sys
import numpy as np

rng = np.random.default_rng(7)
L, E, K, H, hc, N = 3, 16, 3, 12, 2, 240
routers = rng.normal(0, 1, (L, E, H)).astype(np.float32)
# next-layer expert scoring: permute expert axes + mix hidden dims
perm = rng.permutation(E)
mix = rng.normal(0, .4, (H, H)) + np.eye(H)

def topk(scores):
    idx = np.argpartition(-scores, K - 1, axis=-1)[:, :K]
    order = np.argsort(-np.take_along_axis(scores, idx, 1), axis=1)
    return np.take_along_axis(idx, order, 1)

X = rng.normal(0, 1, (N, L, H)).astype(np.float32)
sel = np.zeros((N, L, K), np.uint16); wts = np.zeros((N, L, K), np.float32)
for t in range(N):
    if t:
        X[t, 1:] = X[t, :-1] @ mix.T + 0.3 * rng.normal(0, 1, (L - 1, H))
    for li in range(L):
        s = X[t, li] @ routers[li].T
        if li:
            s2 = X[t, li - 1] @ routers[li][perm].T  # today's predictor's view
            s = 0.55 * s + 0.45 * s2
        sel[t, li] = topk(s[None])[0]
        w = np.exp(s[sel[t, li]] - s.max()); wts[t, li] = w / w.sum()
heads = X[:, -1:].repeat(hc, 1).reshape(N, hc * H) + 0.1 * rng.normal(0, 1, (N, hc * H))

out = sys.argv[1] if len(sys.argv) > 1 else "synth.zpt"
with open(out, "wb") as f:
    f.write(b"ZPT1"); f.write(struct.pack("<6HIIIQ", L, E, K, H, hc, 1 | 2, 999, 32, 32, 0))
    f.write(routers.astype("<f2").tobytes())
    for t in range(N):
        f.write(b"H"); f.write(struct.pack("<I", 1)); f.write(heads[t].astype("<f2").tobytes())
        f.write(b"T"); f.write(struct.pack("<I", L))
        for li in range(L):  # interleaved per layer, as the writer does
            f.write(X[t, li].astype("<f2").tobytes())
            f.write(sel[t, li].astype("<u2").tobytes()); f.write(wts[t, li].astype("<f2").tobytes())
        f.write(b"M"); f.write(struct.pack("<III", 1, int(sel[t, 0, 0]), t))
        f.write(heads[t].astype("<f2").tobytes()); f.write(X[t, -1].astype("<f2").tobytes())
print(f"wrote {out}: {N} tokens L={L} E={E} K={K} H={H}")
