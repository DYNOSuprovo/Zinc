"""Loader for ZINC_TRACE_DUMP .zpt files (docs/35). numpy only."""
import struct
import numpy as np

MAGIC = b"ZPT1"
NONE = 0xFFFF


def load(path):
    b = open(path, "rb").read()
    if b[:4] != MAGIC:
        raise ValueError(f"{path}: bad magic")
    L, E, K, H, hc, flags = struct.unpack_from("<6H", b, 4)
    vocab, mie, sie, _ = struct.unpack_from("<IIIQ", b, 16)
    off = 36
    nrout = L * E * H
    routers = np.frombuffer(b, "<f2", nrout, off).astype(np.float32).reshape(L, E, H).copy()
    off += 2 * nrout
    lb = 2 * H + 4 * K  # one layer of a token record
    toks_x, toks_sel, toks_w, mtp, heads = [], [], [], [], []
    while off < len(b):
        kind = chr(b[off]); n, = struct.unpack_from("<I", b, off + 1); off += 5
        if kind == "T":
            # interleaved per layer: [x H f16][K ids u16][K w f16] per layer
            x = np.empty((L, H), np.float32); sel = np.empty((L, K), np.uint16); w = np.empty((L, K), np.float32)
            lb = 2 * H + 4 * K
            for li in range(L):
                base = off + li * lb
                x[li] = np.frombuffer(b, "<f2", H, base).astype(np.float32)
                sel[li] = np.frombuffer(b, "<u2", K, base + 2 * H)
                w[li] = np.frombuffer(b, "<f2", K, base + 2 * H + 2 * K).astype(np.float32)
            off += n * lb
            toks_x.append(x); toks_sel.append(sel); toks_w.append(w)
        elif kind == "M":
            tok, pos = struct.unpack_from("<II", b, off); off += 8
            hs = np.frombuffer(b, "<f2", hc * H, off).astype(np.float32).copy(); off += 2 * hc * H
            mx = np.frombuffer(b, "<f2", H, off).astype(np.float32).copy(); off += 2 * H
            mtp.append((tok, pos, hs, mx))
        elif kind == "H":
            hh = np.frombuffer(b, "<f2", n * hc * H, off).astype(np.float32).reshape(n, hc * H).copy()
            off += 2 * n * hc * H; heads.append(hh)
        else:
            raise ValueError(f"{path}: unknown record {kind!r} at {off - 5}")
    return dict(L=L, E=E, K=K, H=H, hc=hc, flags=flags, vocab=vocab, mie=mie, sie=sie,
                routers=routers,
                X=np.stack(toks_x) if toks_x else np.zeros((0, L, H), np.float32),
                sel=np.stack(toks_sel) if toks_sel else np.zeros((0, L, K), np.uint16),
                w=np.stack(toks_w) if toks_w else np.zeros((0, L, K), np.float32),
                mtp=mtp, heads=np.concatenate(heads) if heads else np.zeros((0, hc * H), np.float32))
