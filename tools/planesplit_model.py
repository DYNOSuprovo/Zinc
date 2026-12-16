# docs/36 section 6. Run: python3 tools/planesplit_model.py
# Plane-split VRAM cache vs whole-expert cache: CPU bytes saved a token for the same VRAM.
# Expert pick probability ~ Zipf(alpha) over 256, scaled to 8 picks; alpha fitted so 3.5
# slots a layer cover ~18% of uses (docs/21: 3-4 slots, 14-22%).
import numpy as np
E, K = 256, 8
def probs(a):
    p = np.arange(1, E + 1) ** -a
    for _ in range(50):
        p = np.minimum(p / p.sum() * K, 1.0)
    return p
def cov(p, n):  # uses covered by the n hottest (fractional n interpolated)
    c = np.concatenate([[0], np.cumsum(p)]) / K
    i = int(n); return c[min(i, E)] + (n - i) * (p[min(i, E - 1)] / K if i < E else 0)
lo, hi = 0.0, 3.0
for _ in range(60):
    a = (lo + hi) / 2
    (lo, hi) = (a, hi) if cov(probs(a), 3.5) < 0.18 else (lo, a)
p = probs(a)
print(f"alpha {a:.3f}: 4 slots cover {cov(p,4)*100:.1f}%, 16 {cov(p,16)*100:.1f}%, 64 {cov(p,64)*100:.1f}%")
expert = 1.36e6                     # CPU bytes of one expert (BP3 gate_up + Q4 down + scales)
slot_w = 1024 * (1024 + 32) + 2048 * (256 + 8)  # xcache slot (4-bit codes + f16 scales)
slot_p2 = 2 * 1024 * 2048 // 8      # top 2 gate_up planes
slot_p1 = 1024 * 2048 // 8          # top plane
save_p2 = 2 * 262144 - 65536        # 2 planes not read, int16 partials (64 KB) read instead
save_p1 = 262144 - 65536
print("slots/layer (whole) | whole: CPU MB saved/token | 2-plane | 1-plane | best whole+2-plane mix")
for nw in [2, 4, 8, 15, 25, 50]:
    M = nw * slot_w
    w = K * 40 * cov(p, nw) * expert / 1e6
    n2 = M / slot_p2; n1 = M / slot_p1
    s2 = K * 40 * cov(p, min(n2, E)) * save_p2 / 1e6
    s1 = K * 40 * cov(p, min(n1, E)) * save_p1 / 1e6
    best = 0
    for f in np.linspace(0, 1, 101):  # f of the budget to whole slots, rest to 2-plane slots
        a_ = f * M / slot_w; b_ = (1 - f) * M / slot_p2
        s = K * 40 / 1e6 * (cov(p, a_) * expert + (cov(p, min(a_ + b_, E)) - cov(p, a_)) * save_p2)
        if s > best: best, bf = s, f
    print(f"{nw:5d} | {w:6.1f} | {s2:6.1f} | {s1:6.1f} | {best:6.1f} (whole share {bf:.2f}); token reads {K*40*expert/1e6:.0f} MB")
