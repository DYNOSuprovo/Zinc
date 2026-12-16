# docs/36 section 7. Run from the repo root: python3 tools/lsbdrop_error.py
# Precision by router weight: gate_up error if the LSB plane is not read (codes & 6, the
# missing bit taken as its mean 0.5) vs the stored 3 bits, on real experts (rotated basis).
import sys, struct
import numpy as np
sys.argv = ['x', '20', '0']
src = open('tools/lqer_spectrum.py').read().split("li = int")[0]
exec(src)
f = open(XF, 'rb'); base = struct.unpack('<Q', f.read(48)[40:48])[0]
for li in [5, 20, 35]:
    lo = 4096 + li * LB
    for e in [3, 101]:
        W = tensor(f'model.language_model.layers.{li}.mlp.experts.gate_up_proj', e)
        Wr = fwht(W * signs(seed_for(base, li, 0), H)) / np.sqrt(H)
        f.seek(lo + e * guPl); pl = f.read(guPl)
        f.seek(lo + E * guPl + e * 2 * guSc); sc = f.read(2 * guSc)
        Q = deq(pl, sc, 2 * I, H, 'bp3')
        # recover codes from Q: code = Q / s + 3.5; drop bit 0, add its mean
        s = np.frombuffer(sc, dtype=np.float16).astype(np.float64).reshape(2 * I // 8, H // G, 8).transpose(0, 2, 1).reshape(2 * I, H // G)
        S = np.repeat(s, G, axis=1)
        codes = np.rint(Q / np.where(S == 0, 1, S) + 3.5)
        Qt = S * (((codes.astype(int) & 6) + 0.5) - 3.5)
        r3 = np.linalg.norm(Wr - Q) / np.linalg.norm(Wr)
        r2 = np.linalg.norm(Wr - Qt) / np.linalg.norm(Wr)
        print(f"layer {li} expert {e}: gate_up rel err 3 planes {r3:.3f}, top 2 planes {r2:.3f} (energy x{(r2/r3)**2:.1f})")
