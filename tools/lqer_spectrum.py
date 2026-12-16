# docs/36. Run: python3 tools/lqer_spectrum.py LAYER N_EXPERTS [EXPERTS_FILE]
# Kill test for low-rank error correction on real experts: E = W R^T - deq(Q) (rotated
# basis, same spectrum as unrotated). Energy share of the top r singular values vs an iid
# matrix of the same shape. Also the relative weight error as a sanity check.
import json, struct, sys
import numpy as np

RAW = '/home/brook/.zinc/models/raw/'
XF = sys.argv[3] if len(sys.argv) > 3 else '/home/brook/.zinc/models/experts-gptq-rot.q4x'
L, E, H, I, G = 40, 256, 2048, 512, 128
guPl = (2 * I // 8) * (H // G) * 384; guSc = (2 * I // 8) * (H // G) * 8
dnDa = (H // 8) * (I // G) * 512; dnSc = (H // 8) * (I // G) * 8
LB = E * (guPl + 2 * guSc + dnDa + 2 * dnSc)
M32 = 0xffffffff

def mix32(x):
    x ^= x >> 16; x = (x * 0x7feb352d) & M32; x ^= x >> 15; x = (x * 0x846ca68b) & M32; x ^= x >> 16
    return x

def seed_for(base, li, k):
    lo, hi = base & M32, base >> 32
    return mix32(lo ^ mix32((hi + ((2 * li + k) * 0x9E3779B9)) & M32))

def signs(seed, n):
    return np.array([-1.0 if mix32((seed + i * 0x9E3779B9) & M32) & 1 else 1.0 for i in range(n)])

def fwht(a):  # rows
    a = a.copy(); n = a.shape[1]; h = 1
    while h < n:
        a = a.reshape(a.shape[0], -1, 2, h)
        x, y = a[:, :, 0, :].copy(), a[:, :, 1, :].copy()
        a[:, :, 0, :], a[:, :, 1, :] = x + y, x - y
        a = a.reshape(a.shape[0], n); h *= 2
    return a

def tensor(name, e):
    idx = json.load(open(RAW + 'model.safetensors.index.json'))['weight_map']
    f = RAW + idx[name]
    with open(f, 'rb') as fh:
        n = struct.unpack('<Q', fh.read(8))[0]; hd = json.loads(fh.read(n))[name]
        shp = hd['shape']; per = shp[1] * shp[2] * 2
        fh.seek(8 + n + hd['data_offsets'][0] + e * per)
        b = np.frombuffer(fh.read(per), dtype=np.uint16).astype(np.uint32) << 16
    return b.view(np.float32).reshape(shp[1], shp[2]).astype(np.float64)

def deq(buf, scales, rows, cols, kind):
    ng = cols // G; out = np.zeros((rows, cols))
    tb = 384 if kind == 'bp3' else 512
    t = np.frombuffer(buf, dtype=np.uint8).reshape(rows // 8, ng, tb)
    sc = np.frombuffer(scales, dtype=np.float16).astype(np.float64).reshape(rows // 8, ng, 8)
    codes = np.zeros((rows // 8, ng, 8, G))
    for step in range(16):
        for b in range(8):
            if kind == 'bp3':
                for half in range(2):
                    s = t[:, :, step * 24 + half * 12: step * 24 + half * 12 + 12]
                    for lr in range(4):
                        c = ((s[:, :, lr] >> b) & 1) | (((s[:, :, 4 + lr] >> b) & 1) << 1) | (((s[:, :, 8 + lr] >> b) & 1) << 2)
                        codes[:, :, half * 4 + lr, step * 8 + b] = c
            else:
                for rr in range(8):
                    codes[:, :, rr, step * 8 + b] = (t[:, :, step * 32 + rr * 4 + b // 2] >> (4 * (b & 1))) & 15
    zp = 3.5 if kind == 'bp3' else 7.5
    w = sc[..., None] * (codes - zp)  # [rt, g, 8, G]
    return w.transpose(0, 2, 1, 3).reshape(rows, cols)

def share(Em, ranks):
    s = np.linalg.svd(Em, compute_uv=False) ** 2
    return [s[:r].sum() / s.sum() for r in ranks]

li = int(sys.argv[1]) if len(sys.argv) > 1 else 20
ne = int(sys.argv[2]) if len(sys.argv) > 2 else 2
f = open(XF, 'rb'); hdr = f.read(48)
base = struct.unpack('<Q', hdr[40:48])[0]
lo = 4096 + li * LB
ranks = [1, 4, 8, 16]
rng = np.random.default_rng(0)
for e in [3, 101, 200][:ne]:
    W = tensor(f'model.language_model.layers.{li}.mlp.experts.gate_up_proj', e)
    sg = signs(seed_for(base, li, 0), H)
    Wr = fwht(W * sg) / np.sqrt(H)
    f.seek(lo + e * guPl); pl = f.read(guPl)
    f.seek(lo + E * guPl + e * 2 * guSc); sc = f.read(2 * guSc)
    Q = deq(pl, sc, 2 * I, H, 'bp3')
    Eg = Wr - Q
    Wd = tensor(f'model.language_model.layers.{li}.mlp.experts.down_proj', e)
    sd = signs(seed_for(base, li, 1), I)
    Wdr = fwht(Wd * sd) / np.sqrt(I)
    f.seek(lo + E * (guPl + 2 * guSc) + e * dnDa); dd = f.read(dnDa)
    f.seek(lo + E * (guPl + 2 * guSc + dnDa) + e * 2 * dnSc); ds = f.read(2 * dnSc)
    Qd = deq(dd, ds, H, I, 'q4')
    Ed = Wdr - Qd
    rnd = rng.standard_normal(Eg.shape)
    print(f'layer {li} expert {e}: rel err gate_up {np.linalg.norm(Eg)/np.linalg.norm(Wr):.3f} down {np.linalg.norm(Ed)/np.linalg.norm(Wdr):.3f}')
    for nm, m in [('gate', Eg[:I]), ('up', Eg[I:]), ('down', Ed), ('iid 512x2048', rnd[:I])]:
        print(f'  {nm:13s} top-r energy share r={ranks}: ' + ' '.join(f'{x*100:.2f}%' for x in share(m, ranks)))
