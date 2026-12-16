#!/usr/bin/env python3
"""Score expert predictors on .zpt traces. Recall is MEASURED on held-out tokens;
bytes are MODELLED (expert size is a parameter). docs/35-predictor-lab.md."""
import argparse, json, sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from trace import load, NONE

BUDGETS = (8, 12, 16, 24)


def topk_ids(s, b):
    b = min(b, s.shape[-1])
    return np.argpartition(-s, b - 1, axis=-1)[:, :b]


def recall(pred, actual):
    ok = actual != NONE
    hit = np.zeros(actual.shape, bool)
    for j in range(pred.shape[1]):
        hit |= (pred[:, j:j + 1] == actual) & ok
    return float(hit.sum() / max(int(ok.sum()), 1))


def z(a):
    return (a - a.mean(0, keepdims=True)) / (a.std(0, keepdims=True) + 1e-6)


def multihot(sel_layer, E):
    T = np.zeros((len(sel_layer), E), np.float32)
    idx = np.arange(len(sel_layer))
    for j in range(sel_layer.shape[1]):
        m = sel_layer[:, j] != NONE
        T[idx[m], sel_layer[m, j]] = 1
    return T


def train_mlp(Xtr, Ytr, E, hidden, epochs, lr, rng):
    d = Xtr.shape[1]
    T = multihot(Ytr, E)
    p = [rng.normal(0, 1 / np.sqrt(d), (d, hidden)).astype(np.float32), np.zeros(hidden, np.float32),
         rng.normal(0, 1 / np.sqrt(hidden), (hidden, E)).astype(np.float32), np.zeros(E, np.float32)]
    m = [np.zeros_like(w) for w in p]; v = [np.zeros_like(w) for w in p]
    for ep in range(epochs):
        h = np.tanh(Xtr @ p[0] + p[1]); s = h @ p[2] + p[3]
        g = (1 / (1 + np.exp(-s)) - T) / len(Xtr)
        d2 = g @ p[2].T * (1 - h * h)
        grads = [Xtr.T @ d2, d2.sum(0), h.T @ g, g.sum(0)]
        for i in range(4):
            m[i] = 0.9 * m[i] + 0.1 * grads[i]; v[i] = 0.999 * v[i] + 0.001 * grads[i] ** 2
            p[i] -= lr * m[i] / (np.sqrt(v[i]) + 1e-8)
    return p


def mlp_apply(p, X):
    return np.tanh(X @ p[0] + p[1]) @ p[2] + p[3]


def ridge(Xtr, Ytr, E, lam=1.0):
    d = Xtr.shape[1]
    return np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(d), Xtr.T @ multihot(Ytr, E))


def table(res, name, rows, budgets=BUDGETS):
    res[name] = [{str(B): r[B] for B in budgets} for r in rows]
    mean = {B: round(float(np.mean([r[B] for r in rows])), 4) for B in budgets}
    print(f"{name:40s} " + " ".join(f"B{B}={mean[B]:.3f}" for B in budgets))
    return mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--json", default=None)
    ap.add_argument("--expert-bytes", type=int, default=1_000_000)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lookahead", type=int, default=3)
    ap.add_argument("--no-learned", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = {}
    for path in a.traces:
        tr = load(path)
        L, E, K, H, hc = tr["L"], tr["E"], tr["K"], tr["H"], tr["hc"]
        N = len(tr["X"])
        if N < 8:
            print(f"{path}: only {N} tokens, skipped"); continue
        lo = int(N * 0.7); hold = slice(lo, N)
        X, sel, w = tr["X"], tr["sel"], tr["w"]
        R = tr["routers"]
        print(f"\n{path}: {N} tokens L={L} E={E} K={K} H={H} hc={hc} "
              f"mtp={'Y' if tr['flags'] & 1 else 'n'} held-out={N - lo}")
        res = {}

        def last_scores(tgt, sl):
            # previous token's top-k (weights +1) as scores, for rows sl (sl.start>=1)
            n = sl.stop - sl.start
            s = np.zeros((n, E), np.float32)
            prev = sel[sl.start - 1:sl.stop - 1, tgt]; pw = w[sl.start - 1:sl.stop - 1, tgt]
            idx = np.arange(n)
            for j in range(K):
                m = prev[:, j] != NONE
                s[idx[m], prev[m, j]] = pw[m, j] + 1
            return s

        def rscores(src, tgt, sl):
            return X[sl, src] @ R[tgt].T

        def rec_rows(score_fn):
            return [{B: round(recall(topk_ids(score_fn(li), B), sel[hold, li]), 4) for B in BUDGETS} for li in range(L)]

        table(res, "last-token", rec_rows(lambda li: last_scores(li, hold)))
        for look in range(1, a.lookahead + 1):
            table(res, f"router-next look{look}", rec_rows(
                lambda li, lk=look: rscores(max(li - lk, 0), li, hold) if li >= lk else last_scores(li, hold)))
            # blend: alpha per layer tuned on the last 20% of train, scored held-out
            vlo = int(lo * 0.8); vsl = slice(vlo, lo)
            brows = []
            for li in range(L):
                src = max(li - look, 0)
                best, alpha = -1, 0.0
                if li >= look:
                    rs_v, ls_v = z(rscores(src, li, vsl)), z(last_scores(li, vsl))
                    for al in np.arange(0, 1.01, 0.1):
                        r = recall(topk_ids(al * rs_v + (1 - al) * ls_v, 8), sel[vsl, li])
                        if r > best: best, alpha = r, float(al)
                mix = alpha * z(rscores(src, li, hold)) + (1 - alpha) * z(last_scores(li, hold)) if li >= look else z(last_scores(li, hold))
                brows.append({B: round(recall(topk_ids(mix, B), sel[hold, li]), 4) for B in BUDGETS})
            table(res, f"blend look{look}", brows)

        if not a.no_learned:
            for look in range(1, a.lookahead + 1):
                lin, mlp = [], []
                for li in range(L):
                    src = max(li - look, 0)
                    Xtr, Xte = X[:lo, src].astype(np.float32), X[hold, src].astype(np.float32)
                    W = ridge(Xtr, sel[:lo, li], E)
                    lin.append({B: round(recall(topk_ids(Xte @ W, B), sel[hold, li]), 4) for B in BUDGETS})
                    p = train_mlp(Xtr, sel[:lo, li], E, a.hidden, a.epochs, a.lr, rng)
                    mlp.append({B: round(recall(topk_ids(mlp_apply(p, Xte), B), sel[hold, li]), 4) for B in BUDGETS})
                table(res, f"learned-linear look{look}", lin)
                table(res, f"learned-mlp{a.hidden} look{look}", mlp)

        # MTP routing. H rows pair in order with T rows (both recorded per token, H queued
        # after its token, flushed before the next): H[i] is token i's final streams.
        # M rows were consumed in file order by a loader variant only if the trace carried
        # ordinals; it does not, so drafts are paired via H (the head's exact input):
        # token t's routing predicted from token t-1's final streams (a token early).
        hd = tr["heads"]
        if len(hd) >= N and N - lo >= 4:
            mean_tr = hd[:lo - 1].reshape(lo - 1, hc, H).mean(1).astype(np.float32)
            mean_te = hd[lo - 1:N - 1].reshape(N - lo, hc, H).mean(1).astype(np.float32)
            table(res, "mtp-router (prev final streams)",
                  [{B: round(recall(topk_ids(mean_te @ R[li].T, B), sel[hold, li]), 4) for B in BUDGETS} for li in range(L)])
            if not a.no_learned:
                rows = []
                for li in range(L):
                    p = train_mlp(mean_tr, sel[1:lo, li], E, a.hidden, a.epochs, a.lr, rng)
                    rows.append({B: round(recall(topk_ids(mlp_apply(p, mean_te), B), sel[hold, li]), 4) for B in BUDGETS})
                table(res, f"mtp-learned-mlp{a.hidden} (prev final streams)", rows)
        if tr["mtp"]:
            # Direct draft rows: hs = head streams after its layer, mx = head MoE input.
            # Pair by draft token id against the token stream is impossible (T rows carry
            # no ids), so pair in file order: the i-th M row drafted for a token whose T
            # record follows it in a later round; ordinals are not stored. Report count
            # and score mx through each layer's router against held-out tokens in order
            # (documented approximation; the H-based rows above are the exact pairing).
            mx = np.stack([m[3] for m in tr["mtp"]]).astype(np.float32)
            hs = np.stack([m[2] for m in tr["mtp"]]).reshape(len(tr["mtp"]), hc, H).mean(1).astype(np.float32)
            n = min(len(mx), N - lo)
            if n >= 4:
                for nm, feats in (("mtp-draft-router (draft MoE input, in-order)", mx),
                                  ("mtp-draft-learned (draft streams, in-order)", hs)):
                    rows = []
                    off = len(mx) - n
                    for li in range(L):
                        if "learned" in nm and not a.no_learned:
                            mtr = min(len(mx) - n, lo)
                            p = train_mlp(feats[:mtr], sel[lo - mtr:lo, li] if mtr else sel[:0, li], E, a.hidden, a.epochs, a.lr, rng) if mtr >= 4 else None
                            s = mlp_apply(p, feats[off:off + n]) if p else feats[off:off + n] @ R[li].T
                        else:
                            s = feats[off:off + n] @ R[li].T
                        rows.append({B: round(recall(topk_ids(s, B), sel[lo:lo + n, li]), 4) for B in BUDGETS})
                    table(res, nm, rows)

        eb = a.expert_bytes
        for name, rows in res.items():
            for B in BUDGETS:
                useful = float(np.mean([r[str(B)] for r in rows])) * K
                print(f"  MODELLED {name} B={B}: useful {useful:.2f}/tok/layer wasted {B - useful:.2f} "
                      f"fetched {B * eb / 1e6:.2f} MB useful {useful * eb / 1e6:.2f} MB")
        print(f"learned-mlp{a.hidden}: {(H * a.hidden + a.hidden * E + E + a.hidden + a.hidden + E)} params/layer "
              f"({2 * (H * a.hidden + a.hidden * E + E + a.hidden + a.hidden + E)} B f16), "
              f"~{2 * (H * a.hidden + a.hidden * E):,} MACs/token/layer; linear {H * E} params, ~{2 * H * E:,} MACs")
        out[path] = res
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
