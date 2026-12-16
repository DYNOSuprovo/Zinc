#!/usr/bin/env python3
"""Train the tiny dense drafter (docs/39) on `zn draft-dump` data; write a ZDR1 file.

Model (must match src/engine/drafter.zig exactly):
  feat = Wh @ rms(hidden) + We @ rms(embed(token))      (embed/lm_head frozen from target)
  y_k  = feat + sum of L residual blocks (rms -> W1 -> silu -> W2), chained on y_{k-1}
  logits = lm_head_subset(Wo @ rms(y))                  (mode=target)
         | Whead @ rms(y)                               (mode=own)

Loss: cross-entropy at every chain step k=0..K-1 against the target's next token
(teacher-forced on the dumped sequence; the dumped `target` column is the greedy
next token, and --target-col next uses the sequence's own next token instead).
Reports held-out top-1 acceptance per draft step and chained tokens/round.

Needs torch (any recent CPU/GPU build). Writes ZDR1 with qmat 4-bit packing that
matches src/engine/qmat.zig/quantize.zig group-64 packing exactly.
"""
import argparse, json, math, struct, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_zdd(path):
    raw = open(path, "rb").read()
    assert raw[:4] == b"ZDD1", path
    hlen = struct.unpack("<I", raw[4:8])[0]
    hdr = json.loads(raw[8:8 + hlen])
    w, n = hdr["w"], hdr["n"]
    rec = 12 + 4 * w
    body = raw[8 + hlen:8 + hlen + n * rec]
    assert len(body) == n * rec, (len(body), n * rec)
    ints = np.frombuffer(body, dtype="<u4").reshape(n, 3 + w)
    toks = ints[:, 1].astype(np.int64)
    targets = ints[:, 2].astype(np.int64)
    hidden = ints[:, 3:].view("<f4").copy()
    return hdr, toks, targets, hidden


def load_target_safetensors(model_dir):
    """embed_tokens [V][h] and lm_head [V][h] as float32, from the shards."""
    import glob, os
    from safetensors import safe_open
    for name in ("model.safetensors.index.json",):
        idx_path = os.path.join(model_dir, name)
        if os.path.exists(idx_path):
            wm = json.load(open(idx_path))["weight_map"]
            files = sorted(set(wm.values()))
            break
    else:
        files = [f for f in glob.glob(os.path.join(model_dir, "*.safetensors"))]
    want = {}
    for fn in files:
        with safe_open(os.path.join(model_dir, fn), framework="numpy") as f:
            for k in f.keys():
                if k.endswith("embed_tokens.weight") or k == "lm_head.weight":
                    want[k] = f.get_tensor(k).astype(np.float32)
                    print("[drafter] loaded", k, want[k].shape)
    emb = next(v for k, v in want.items() if k.endswith("embed_tokens.weight"))
    lm = want.get("lm_head.weight", emb)
    return emb, lm


def pack_q4_rows(w):
    """Match engine quantize.row(fmt4, clips={1,.9,.8}, refit=2): group 64, f16 scale,
    codes c in [0,15] packed byte j = c[j] | c[j+32]<<4 (qmat packBlock 4-bit)."""
    rows, cols = w.shape
    pc = ((cols + 63) // 64) * 64
    wp = np.zeros((rows, pc), np.float32)
    wp[:, :cols] = w
    out = np.zeros((rows, pc // 64 * (2 + 32)), np.uint8)
    for r in range(rows):
        for g in range(0, pc, 64):
            grp = wp[r, g:g + 64]
            amax = np.abs(grp).max()
            best = None
            for clip in (1.0, 0.9, 0.8):
                d = clip * amax / 15.0
                for _ in range(2):
                    c = np.clip(np.round((grp / d + 15) / 2), 0, 15)
                    q = 2 * c - 15
                    den = float((q * q).sum())
                    if den == 0: break
                    d = float((grp * q).sum() / den)
                d16 = np.float16(d)
                df = float(d16)
                if df == 0: continue
                c = np.clip(np.round((grp / df + 15) / 2), 0, 15)
                q = 2 * c - 15
                err = float(((grp - df * q) ** 2).sum())
                if best is None or err < best[0]:
                    best = (err, df, c.astype(np.uint8))
            if best is None:
                d16 = np.float16(0.0); c = np.full(64, 7, np.uint8)
            else:
                _, df, c = best
                d16 = np.float16(df)
            o = out[r, (g // 64) * 34:(g // 64) * 34 + 34]
            o[0:2] = np.frombuffer(d16.tobytes(), np.uint8)
            blk2 = np.zeros(32, np.uint8)
            for j in range(32):
                blk2[j] = c[j] | (c[j + 32] << 4)
            o[2:34] = blk2
    return out.tobytes()


class RMS(nn.Module):
    def __init__(self, n, eps):
        super().__init__()
        self.w = nn.Parameter(torch.ones(n))
        self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


class Drafter(nn.Module):
    def __init__(self, w, h, d, layers, vocab, subset, mode, embed, lm_head, eps):
        super().__init__()
        self.w, self.h, self.d, self.layers = w, h, d, layers
        self.subset = subset
        self.mode = mode
        self.register_buffer("embed", embed.clone())
        self.register_buffer("lm_head", lm_head.clone())
        self.n_hidden = RMS(w, eps)
        self.n_emb = RMS(h, eps)
        self.n_blocks = nn.ParameterList([nn.Parameter(torch.ones(d)) for _ in range(layers)])
        self.n_out = RMS(d, eps)
        self.Wh = nn.Parameter(torch.empty(d, w)); nn.init.normal_(self.Wh, std=0.02)
        self.We = nn.Parameter(torch.empty(d, h)); nn.init.normal_(self.We, std=0.02)
        self.W1 = nn.ParameterList([nn.Parameter(torch.empty(d, d)) for _ in range(layers)])
        self.W2 = nn.ParameterList([nn.Parameter(torch.empty(d, d)) for _ in range(layers)])
        for m in list(self.W1) + list(self.W2):
            nn.init.normal_(m.data, std=0.02)
        if mode == "own":
            self.Whead = nn.Parameter(torch.empty(len(subset), d)); nn.init.normal_(self.Whead, std=0.02)
        else:
            self.Wo = nn.Parameter(torch.empty(h, d)); nn.init.normal_(self.Wo, std=0.02)

    def step(self, hidden_or_y, token, first):
        if first:
            feat = F.linear(self.n_hidden(hidden_or_y), self.Wh)
        else:
            feat = hidden_or_y
        emb = self.embed[token]
        feat = feat + F.linear(self.n_emb(emb), self.We)
        y = feat
        for l in range(self.layers):
            z = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.n_hidden.eps) * self.n_blocks[l]
            y = y + F.linear(F.silu(F.linear(z, self.W1[l])), self.W2[l])
        r = self.n_out(y)
        if self.mode == "own":
            return y, F.linear(r, self.Whead)
        full = F.linear(r, self.Wo)          # [B][h]
        sub = self.lm_head[self.subset]     # [S][h]
        return y, full @ sub.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="ZDD1 file(s), comma separated; last 10% held out")
    ap.add_argument("--model-dir", default=None, help="target dir for embed/lm_head (needed to train)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--subset-n", type=int, default=32768)
    ap.add_argument("--mode", choices=["target", "own"], default="target")
    ap.add_argument("--chain", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target-col", choices=["greedy", "next"], default="greedy")
    ap.add_argument("--synthetic", action="store_true", help="toy ZDD1 with a learnable rule (tests only)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save-f32", default=None, help="also save f32 safetensors (debug)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = a.device

    hdrs, toks_all, tg_all, hid_all = [], [], [], []
    if not a.synthetic:
        for path in a.data.split(","):
            hdr0, t, g, hid = load_zdd(path)
            hdrs.append(hdr0); toks_all.append(t); tg_all.append(g); hid_all.append(hid)
            print(f"[drafter] {path}: {hdr0['n']} records w={hdr0['w']} vocab={hdr0['vocab']}")
        hdr = hdrs[0]
        toks = np.concatenate(toks_all); greedy = np.concatenate(tg_all); hidden = np.concatenate(hid_all)
        n = len(toks)
    if a.synthetic:
        rng = np.random.default_rng(7)
        N, V0, W0, h0 = 4000, 320, 192, 48
        toks = rng.integers(0, V0, N).astype(np.int64)
        hidden = rng.normal(size=(N, W0)).astype(np.float32)
        greedy = ((toks * 7 + 3) % V0).astype(np.int64)  # learnable: greedy = 7t+3 mod V
        hdr = {"w": W0, "h": h0, "hc": 4, "vocab": V0, "eps": 1e-6, "n": N}
        emb_np = lm_np = None
        emb_np = hidden[:0]  # placeholder replaced below
        emb_np = rng.normal(scale=0.5, size=(V0, h0)).astype(np.float32)
        lm_np = rng.normal(scale=0.5, size=(V0, h0)).astype(np.float32)
        n = N
    elif a.model_dir is None:
        print("[drafter] --model-dir (or --synthetic) required", file=sys.stderr)
        return 2
    else:
        emb_np, lm_np = load_target_safetensors(a.model_dir)
        assert emb_np.shape == (V, h) and lm_np.shape == (V, h), (emb_np.shape, lm_np.shape)
    nxt = np.empty(n, np.int64); nxt[:-1] = toks[1:]; nxt[-1] = greedy[-1]
    tgt0 = greedy if a.target_col == "greedy" else nxt
    W, V = hdr["w"], hdr["vocab"]
    h = hdr["h"]
    counts = np.bincount(toks, minlength=V)
    order = np.argsort(-counts, kind="stable")
    subset = np.sort(order[:a.subset_n]).astype(np.int64)
    # coverage: fraction of targets inside the subset (an upper bound on draft-1 hits)
    pos = {int(t): i for i, t in enumerate(subset[:200000])}
    in_sub = np.array([pos.get(int(t), -1) for t in tgt0[:20000]])
    print(f"[drafter] subset {len(subset)} covers {100*(in_sub>=0).mean():.1f}% of sampled targets")

    hold = max(1, n // 10)
    idx = np.arange(n - hold)
    np.random.default_rng(a.seed).shuffle(idx)
    tr, va = idx, np.arange(n - hold, n)

    m = Drafter(W, h, a.d, a.layers, V, torch.tensor(subset, device=dev),
                a.mode, torch.tensor(emb_np, device=dev), torch.tensor(lm_np, device=dev), hdr["eps"]).to(dev)
    print(f"[drafter] params={sum(p.numel() for p in m.parameters())} packed~"
          f"{sum(p.numel() for p in m.parameters())//2/1e6:.1f} MB at 4-bit (+scales)")
    H = torch.tensor(hidden, dtype=torch.float32)
    T = torch.tensor(toks); G = torch.tensor(tgt0); NX = torch.tensor(nxt)

    def sub_index(t):
        # map token -> subset position or -1 (targets outside the subset: loss on nearest? skip via mask)
        return torch.tensor([pos.get(int(x), -1) for x in t.tolist()], device=dev)

    def run_eval(ix):
        m.eval(); hits = np.zeros(a.chain); tot = 0
        with torch.no_grad():
            for s in range(0, len(ix), a.batch):
                b = ix[s:s + a.batch]
                b = b[b + a.chain - 1 < n]
                if len(b) == 0: continue
                hh = H[b].to(dev); tt = T[b].to(dev)
                y = None; ok = np.ones(len(b), bool)
                for k in range(a.chain):
                    y, lg = m.step(hh if k == 0 else y, tt if k == 0 else tt, k == 0)
                    pred = m.subset[lg.argmax(-1)] if False else subset[lg.argmax(-1).detach().cpu().numpy()]
                    want = (G[b].numpy() if k == 0 else NX[b + k].numpy())
                    hits[k] += (ok & (pred == want)).sum()
                    ok = ok & (pred == want)
                    tt = torch.tensor(np.array([subset[j] for j in lg.argmax(-1).detach().cpu().numpy()]), device=dev)
                tot += len(b)
        acc = hits / max(tot, 1)
        # chained acceptance (position given previous held) and tokens/round
        cond = [acc[0]] + [acc[k] / acc[k - 1] if acc[k - 1] > 0 else 0 for k in range(1, a.chain)]
        toks_round = 1 + sum(float(np.prod(cond[:k + 1])) for k in range(a.chain))
        return acc, cond, toks_round

    opt = torch.optim.AdamW(m.parameters(), lr=a.lr)
    for ep in range(a.epochs):
        m.train(); perm = tr[np.random.default_rng(a.seed + ep).permutation(len(tr))]
        tot_loss = 0.0
        for s in range(0, len(perm), a.batch):
            b = perm[s:s + a.batch]
            b = b[b + a.chain - 1 < n]
            if len(b) == 0: continue
            hh = H[b].to(dev); tt = T[b].to(dev)
            loss = 0.0; y = None
            for k in range(a.chain):
                y, lg = m.step(hh if k == 0 else y, tt, k == 0)
                want = G[b] if k == 0 else NX[b + k]
                widx = sub_index(want)
                mask = widx >= 0
                if mask.any():
                    loss = loss + F.cross_entropy(lg[mask], widx[mask])
                # teacher forcing: next input token is the sequence's own token
                tt = T[b + k + 1].to(dev) if k + 1 < a.chain else tt
            if isinstance(loss, float): continue
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step(); tot_loss += float(loss.detach()) / a.chain
        acc, cond, tpr = run_eval(va)
        print(f"[drafter] epoch {ep+1}: loss {tot_loss/max(1,len(perm)//a.batch):.3f} "
              f"held-out cum-acc {'/'.join(f'{x:.3f}' for x in acc)} "
              f"cond {'/'.join(f'{x:.3f}' for x in cond)} tok/round {tpr:.3f}")

    # ---- write ZDR1 (qmat 4-bit packing must match the Zig loader exactly) ----
    def para(name):
        return m.state_dict()[name].detach().cpu().numpy().astype(np.float32)
    def norm(name):
        return m.state_dict()[name].detach().cpu().numpy().astype(np.float32)
    with torch.no_grad():
        norms = {
            "hidden": norm("n_hidden.w"), "emb": norm("n_emb.w"), "out": norm("n_out.w"),
            "blocks": np.concatenate([norm(f"n_blocks.{l}") for l in range(a.layers)]),
        }
        mats = {"w_hidden": para("Wh"), "w_emb": para("We"),
                "w1": [para(f"W1.{l}") for l in range(a.layers)],
                "w2": [para(f"W2.{l}") for l in range(a.layers)]}
        if a.mode == "own":
            mats["w_head"] = para("Whead")
        else:
            mats["w_out"] = para("Wo")
    hdr_out = {"w": W, "h": h, "d": a.d, "layers": a.layers, "vocab": V, "eps": hdr["eps"],
               "mode": a.mode, "subset_n": int(len(subset))}
    hj = json.dumps(hdr_out).encode()
    blob = bytearray(b"ZDR1" + struct.pack("<I", len(hj)) + hj)
    for key in ("hidden", "emb", "blocks", "out"):
        blob += norms[key].astype("<f4").tobytes()
    blob += pack_q4_rows(mats["w_hidden"])
    blob += pack_q4_rows(mats["w_emb"])
    for l in range(a.layers): blob += pack_q4_rows(mats["w1"][l])
    for l in range(a.layers): blob += pack_q4_rows(mats["w2"][l])
    if a.mode == "own":
        blob += pack_q4_rows(mats["w_head"])
    else:
        blob += pack_q4_rows(mats["w_out"])
    blob += subset.astype("<u4").tobytes()
    open(a.out, "wb").write(blob)
    npar = sum(x.size for x in [mats["w_hidden"], mats["w_emb"]] + mats["w1"] + mats["w2"] +
               ([mats["w_head"]] if a.mode == "own" else [mats["w_out"]]))
    print(f"[drafter] wrote {a.out}: {len(blob)} bytes, {npar} packed params, "
          f"{npar*0.5 + npar/64*2:.0f} packed bytes approx (4-bit + f16 scales)")
    if a.save_f32:
        from safetensors.torch import save_file
        sd = {"w_hidden": torch.tensor(mats["w_hidden"]), "w_emb": torch.tensor(mats["w_emb"])}
        for l in range(a.layers):
            sd[f"w1.{l}"] = torch.tensor(mats["w1"][l]); sd[f"w2.{l}"] = torch.tensor(mats["w2"][l])
        save_file(sd, a.save_f32)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
