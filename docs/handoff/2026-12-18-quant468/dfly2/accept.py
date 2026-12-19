#!/usr/bin/env python3
"""DFly2-QSA acceptance gate: CPU forward of the drafter over a ZINC_DFLY_DUMP dump (no GPU).

    python3 -I accept.py DUMP_DIR [--stride N] [--max-anchors N] [--tf] [--sweep] [--json OUT]
    python3 -I accept.py --selftest [--quick]

-I drops the user site, where numpy lives, so the script appends that one directory itself.
Every detail the report does not state is a GUESS, marked "GUESS[n]" below and listed, ranked
by risk, in reports/2026-12-18-42-dfly2-gate.md. The variants are switches (VARIANT) so a real dump
can discriminate them: a wrong guess gives low agreement, the right one gives a jump.

Definitions (as reports/draftunion): anchor a = history index of the pending sample; the target
has processed positions 0..a-1; slot j (1..7) proposes token a+j; accepted = leading slots that
equal the target's greedy tokens; tokens per round = 1 + accepted (the bonus token).
"""
import argparse, json, mmap, os, struct, sys, time, site

sys.path.append(site.getusersitepackages())
import numpy as np

DRAFTER = '/mnt/AI_Drive/Models/hub/Qwen4-35B-A3B/DFly2-QSA'
TARGET = '/home/ava/.zinc/models/raw'
QSA = (23, 27, 31, 35, 39)
H, HC, NH, NKV, HD, ROT, B, FF, CFF = 2048, 4, 16, 2, 256, 64, 8, 6144, 2048
MASK_ID, THETA, EPS = 248077, 1e7, 1e-6

# GUESS switches (default first). See the report for the ranking.
VARIANT = dict(
    hid='mix',        # GUESS[1] target hidden = lm_head input (HC mixer output); 'mean' = mean of the 4 streams
    fusion='lin',     # GUESS[2] slot0 = e + gate*eh_proj(..); 'tanh' = e + tanh(gate)*..; 'replace' = eh_proj(..) only
    corr='par',       # correction: h + attn(h,e) + SwiGLU(h,e), both read the same input (AngelSpec HiddenStatesCorrection); 'seq' | 'attn' | 'swiglu' | 'off'
    corr_rope=1,      # GUESS[4] RoPE on the correction attention's q/k (target positions / slot positions)
    qgate='head',     # GUESS[5] q_proj rows per head [q|gate]; 'block' = all q then all gates
    order='eh',       # MTPFusion eh_proj concat: (embed, hidden) per AngelSpec dflash.py MTPFusion.fuse; 'he' swaps
    corr_order='he', # correction concat (attention q_in and SwiGLU): (hidden, embed) per AngelSpec HiddenStatesCorrection; 'eh' swaps
    norm='plain',     # drafter RMSNorm: plain w*x (AngelSpec DFlashRMSNorm / LlamaRMSNorm); 'rms1p' = (1+w)*x (old)
    tnorm='mixer',    # target hidden before MTP fusion: 'mixer' = hid as is (already the final hidden fed to lm_head); 'rms' = extra unit-weight RMSNorm
)


class ST:
    """Minimal safetensors reader (mmap, no dependency)."""
    def __init__(self, path):
        self.f = open(path, 'rb')
        n = struct.unpack('<Q', self.f.read(8))[0]
        self.h = json.loads(self.f.read(n)); self.h.pop('__metadata__', None)
        self.base = 8 + n
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)

    def keys(self): return self.h.keys()
    def shape(self, k): return tuple(self.h[k]['shape'])

    def _f32(self, raw, dt):
        if dt == 'BF16': return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        if dt == 'F32': return np.frombuffer(raw, dtype=np.float32)
        if dt == 'F16': return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        raise ValueError(dt)

    def get(self, k):
        e = self.h[k]; a, b = e['data_offsets']
        return self._f32(self.mm[self.base + a:self.base + b], e['dtype']).reshape(e['shape'])

    def rows(self, k, ids):
        e = self.h[k]; a, _ = e['data_offsets']; r, c = e['shape']; rb = c * 2
        out = np.empty((len(ids), c), np.float32)
        for i, t in enumerate(ids):
            o = self.base + a + int(t) * rb
            out[i] = self._f32(self.mm[o:o + rb], e['dtype'])
        return out


# ---------------------------------------------------------------- numerics
def rms1p(x, w):
    """Gemma-style RMSNorm, weight stored as w and applied as 1+w (the drafter's norm weights are
    centred on 0, as ZInC's target norms; see report). x [..., d]."""
    x = x.astype(np.float32)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * (1.0 + w)

def rmsn(x, w, mode):
    """RMSNorm of the drafter: 'plain' applies w * x (AngelSpec DFlashRMSNorm), 'rms1p' applies (1 + w) * x."""
    x = x.astype(np.float32)
    n = x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)
    return n * (w if mode == 'plain' else 1.0 + w)

def silu(x): return x * sigmoid(x)
def sigmoid(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))

_inv = 1.0 / THETA ** (np.arange(ROT // 2, dtype=np.float32) * 2.0 / ROT)

def rope(x, pos):
    """NeoX half-split RoPE on the first ROT dims (attn.zig rotate); text-only MRoPE has equal axes, so
    the interleaved sections change nothing. x [..., HD], pos broadcast against x[..., 0]."""
    ang = np.asarray(pos, np.float32)[..., None] * _inv
    c, s = np.cos(ang), np.sin(ang)
    a, b = x[..., :ROT // 2], x[..., ROT // 2:ROT]
    out = x.copy()
    out[..., :ROT // 2] = a * c - b * s
    out[..., ROT // 2:ROT] = b * c + a * s
    return out

def attend(q, K, V):
    """q [S,NH,HD], K/V [L,NKV,HD] -> [S,NH,HD]; GQA: q head h uses kv head h // (NH/NKV). No mask."""
    S, L = q.shape[0], K.shape[0]
    qg = q.reshape(S, NKV, NH // NKV, HD)
    sc = np.einsum('sghd,lgd->sghl', qg, K) / np.sqrt(HD)
    sc -= sc.max(-1, keepdims=True)
    p = np.exp(sc); p /= p.sum(-1, keepdims=True)
    return np.einsum('sghl,lgd->sghd', p, V).reshape(S, NH, HD)


# ---------------------------------------------------------------- weights
class Drafter:
    def __init__(self, path=DRAFTER + '/drafter_best.safetensors'):
        t = ST(path); self.t = t
        g = t.get
        self.layers = []
        for i in range(5):
            p = f'layers.{i}.'
            self.layers.append({n: g(p + n + '.weight') for n in [
                'input_layernorm', 'post_attention_layernorm', 'self_attn.q_proj', 'self_attn.k_proj',
                'self_attn.v_proj', 'self_attn.o_proj', 'self_attn.q_norm', 'self_attn.k_norm',
                'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']})
        hc = 'hidden_correction.'
        self.hc = {n: g(hc + n + '.weight') for n in [
            'attention.q_in', 'attention.k_in', 'attention.v_in', 'attention.o_proj', 'attention.q_norm',
            'attention.k_norm', 'gate_proj', 'up_proj', 'down_proj', 'embed_norm', 'hidden_norm']}
        self.fu = {n: g('mtp_fusion.' + n + ('' if n == 'gate' else '.weight')) for n in ['eh_proj', 'enorm', 'hnorm', 'gate']}
        self.norm = g('norm.weight')
        self.conf_w = g('confidence_head.proj.weight'); self.conf_b = g('confidence_head.proj.bias')

    def check_shapes(self):
        """Every tensor against the shape the architecture summary implies; returns (n_tensors, n_params)."""
        want = {}
        for i in range(5):
            p = f'layers.{i}.'
            want.update({p + 'input_layernorm.weight': (H,), p + 'post_attention_layernorm.weight': (H,),
                         p + 'self_attn.q_proj.weight': (NH * HD * 2, H), p + 'self_attn.k_proj.weight': (NKV * HD, H),
                         p + 'self_attn.v_proj.weight': (NKV * HD, H), p + 'self_attn.o_proj.weight': (H, NH * HD),
                         p + 'self_attn.q_norm.weight': (HD,), p + 'self_attn.k_norm.weight': (HD,),
                         p + 'mlp.gate_proj.weight': (FF, H), p + 'mlp.up_proj.weight': (FF, H), p + 'mlp.down_proj.weight': (H, FF)})
        hc = 'hidden_correction.'
        want.update({hc + 'attention.q_in.weight': (NH * HD, 2 * H), hc + 'attention.k_in.weight': (NKV * HD, H),
                     hc + 'attention.v_in.weight': (NKV * HD, H), hc + 'attention.o_proj.weight': (H, NH * HD),
                     hc + 'attention.q_norm.weight': (HD,), hc + 'attention.k_norm.weight': (HD,),
                     hc + 'gate_proj.weight': (CFF, 2 * H), hc + 'up_proj.weight': (CFF, 2 * H), hc + 'down_proj.weight': (H, CFF),
                     hc + 'embed_norm.weight': (H,), hc + 'hidden_norm.weight': (H,),
                     'mtp_fusion.eh_proj.weight': (H, 2 * H), 'mtp_fusion.enorm.weight': (H,), 'mtp_fusion.hnorm.weight': (H,),
                     'mtp_fusion.gate': (H,), 'norm.weight': (H,), 'confidence_head.proj.weight': (1, H), 'confidence_head.proj.bias': (1,)})
        have = {k: self.t.shape(k) for k in self.t.keys()}
        assert set(have) == set(want), (sorted(set(have) ^ set(want)))
        for k, s in want.items(): assert have[k] == s, (k, have[k], s)
        n = sum(int(np.prod(s)) for s in have.values())
        assert n == 381_719_553, n  # the report's parameter count
        return len(have), n


class Target:
    """Embedding rows, lm_head and the output HC mixer of the target (only these tensors are read)."""
    def __init__(self, root=TARGET, lm_head=True):
        idx = json.load(open(root + '/model.safetensors.index.json'))['weight_map']
        shards = {}
        def tensor(k):
            f = idx[k]
            if f not in shards: shards[f] = ST(root + '/' + f)
            return shards[f], k
        self.emb = tensor('model.language_model.embed_tokens.weight')
        m = 'model.language_model.hyper_connection_mixer.'
        self.mx_norm = 1.0 + tensor(m + 'hc_norm.weight')[0].get(m + 'hc_norm.weight')
        self.mx_down = tensor(m + 'input_mix_weight_down.weight')[0].get(m + 'input_mix_weight_down.weight')
        self.mx_up = tensor(m + 'input_mix_weight_up.weight')[0].get(m + 'input_mix_weight_up.weight')
        self.lm = None
        if lm_head:
            s, k = tensor('lm_head.weight'); self.lm = s.get(k)

    def embed(self, ids): return self.emb[0].rows(self.emb[1], ids)

    def mixer(self, streams):
        """hyper.pre(mixer): groupRms with 1+hc_norm, rank = silu((down x)/hc), gate = up rank, mean_s sigmoid(gate)*normed."""
        n = streams.shape[0]
        x = streams.reshape(n, HC, H)
        nx = (x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * self.mx_norm.reshape(HC, H)).reshape(n, HC * H)
        r = silu((nx @ self.mx_down.T) / HC)
        gate = (r @ self.mx_up.T).reshape(n, HC, H)
        return (sigmoid(gate) * nx.reshape(n, HC, H)).mean(1)

    def argmax(self, h, chunk=64):
        return np.concatenate([(h[i:i + chunk] @ self.lm.T).argmax(-1) for i in range(0, len(h), chunk)])


# ---------------------------------------------------------------- dump
class Dump:
    def __init__(self, d):
        self.meta = json.load(open(d + '/meta.json'))
        m = self.meta
        assert m['version'] == 1 and m['hidden'] == H and m['hc'] == HC and m['kv_heads'] == NKV and m['head_dim'] == HD
        if m['layers'] != list(QSA): raise SystemExit(f"dump holds KV layers {m['layers']}, need {list(QSA)} (BF16 KV: do not pass --kv nvfp4/int8)")
        self.tokens = np.fromfile(d + '/tokens.u32', dtype=np.uint32).astype(np.int64)
        self.streams = np.fromfile(d + '/streams.f32', dtype=np.float32).reshape(-1, HC * H)
        assert len(self.tokens) == m['n_tokens'] and len(self.streams) == m['n_streams']
        n = m['kv_len']
        self.K, self.V = {}, {}
        for li in QSA:
            raw = np.fromfile(d + f'/kv_L{li}.bf16', dtype=np.uint16)
            assert raw.size == 2 * n * NKV * HD, (li, raw.size)
            f = (raw.astype(np.uint32) << 16).view(np.float32).reshape(2, n, NKV, HD)
            self.K[li], self.V[li] = f[0], f[1]
        self.prompt_len = m['prompt_len']

def write_dump(d, tokens, streams, K, V, prompt_len):
    """Same format as src/engine/dfly_dump.zig (used by the self-test)."""
    os.makedirs(d, exist_ok=True)
    np.asarray(tokens, np.uint32).tofile(d + '/tokens.u32')
    np.asarray(streams, np.float32).tofile(d + '/streams.f32')
    for li in QSA:
        kv = np.stack([K[li], V[li]]).astype(np.float32)
        ((kv.view(np.uint32) >> 16).astype(np.uint16)).tofile(d + f'/kv_L{li}.bf16')
    kv_len = len(K[QSA[0]])
    json.dump(dict(version=1, hidden=H, hc=HC, kv_heads=NKV, head_dim=HD, layers=list(QSA), n_tokens=len(tokens),
                   n_streams=len(streams), prompt_len=prompt_len, kv_len=kv_len, kv_codec='bf16', idx_budget=2048,
                   idx_group=4, sel_complete=kv_len <= 2048, vocab=248320), open(d + '/meta.json', 'w'))


# ---------------------------------------------------------------- forward
def block_forward(dr, tg, dump, hid, anchors, var, chunk=48):
    """Draft trunk for each anchor: returns [A, 8, H] after the final norm (slot 0 unused downstream)."""
    out = np.empty((len(anchors), B, H), np.float32)
    mask_e = tg.embed([MASK_ID])[0]
    f = dr.fu
    for c0 in range(0, len(anchors), chunk):
        a = np.asarray(anchors[c0:c0 + chunk]); A = len(a)
        ea = tg.embed(dump.tokens[a])
        hp = hid[a - 1]
        if var['tnorm'] == 'rms': hp = rmsn(hp, np.ones(H, np.float32), 'plain')
        en, hn = rmsn(ea, f['enorm'], var['norm']), rmsn(hp, f['hnorm'], var['norm'])
        cat = np.concatenate([en, hn], 1) if var['order'] == 'eh' else np.concatenate([hn, en], 1)
        fused = cat @ f['eh_proj'].T
        if var['fusion'] == 'lin': s0 = ea + f['gate'] * fused
        elif var['fusion'] == 'tanh': s0 = ea + np.tanh(f['gate']) * fused
        else: s0 = fused
        x = np.broadcast_to(mask_e, (A, B, H)).copy(); x[:, 0] = s0
        pos = a[:, None] + np.arange(B)[None]
        for i, li in enumerate(QSA):
            w = dr.layers[i]
            xn = rmsn(x.reshape(-1, H), w['input_layernorm'], var['norm'])
            qg = xn @ w['self_attn.q_proj'].T
            if var['qgate'] == 'head':
                qg = qg.reshape(-1, NH, 2 * HD); q, gt = qg[..., :HD], qg[..., HD:]
            else:
                q, gt = qg[:, :NH * HD].reshape(-1, NH, HD), qg[:, NH * HD:].reshape(-1, NH, HD)
            q = rope(rmsn(q, w['self_attn.q_norm'], var['norm']), pos.reshape(-1, 1))
            k = rope(rmsn((xn @ w['self_attn.k_proj'].T).reshape(-1, NKV, HD), w['self_attn.k_norm'], var['norm']), pos.reshape(-1, 1))
            v = (xn @ w['self_attn.v_proj'].T).reshape(-1, NKV, HD)
            o = np.empty((A, B, NH, HD), np.float32)
            for j in range(A):
                lo = max(0, int(a[j]) - 2048)  # the indexer's top-2048; whole prefix while a <= 2048
                Kc = np.concatenate([dump.K[li][lo:a[j]], k[j * B:(j + 1) * B]])
                Vc = np.concatenate([dump.V[li][lo:a[j]], v[j * B:(j + 1) * B]])
                o[j] = attend(q[j * B:(j + 1) * B], Kc, Vc)
            o = (o.reshape(-1, NH, HD) * sigmoid(gt)).reshape(-1, NH * HD)
            x = x + (o @ w['self_attn.o_proj'].T).reshape(A, B, H)
            xm = rmsn(x.reshape(-1, H), w['post_attention_layernorm'], var['norm'])
            x = x + ((silu(xm @ w['mlp.gate_proj'].T) * (xm @ w['mlp.up_proj'].T)) @ w['mlp.down_proj'].T).reshape(A, B, H)
        out[c0:c0 + A] = rmsn(x, dr.norm, var['norm'])
    return out


def correct_and_draft(dr, tg, dump, hid, anchors, hs, var, teacher_forced):
    """The 7 sequential correction steps + lm_head argmax. Returns drafts [A, 7]."""
    a = np.asarray(anchors); A = len(a); c = dr.hc
    n = len(hid)
    mode = var['corr']
    if mode != 'off' and mode != 'swiglu':
        ht = rmsn(hid, c['hidden_norm'], var['norm'])   # GUESS[7]: target L39 hidden goes through hidden_norm before k_in/v_in
        kc = rmsn((ht @ c['attention.k_in'].T).reshape(n, NKV, HD), c['attention.k_norm'], var['norm'])
        if var['corr_rope']: kc = rope(kc, np.arange(n)[:, None])
        vc = (ht @ c['attention.v_in'].T).reshape(n, NKV, HD)
    drafts = np.zeros((A, 7), np.int64)
    prev = dump.tokens[a].copy()                         # d_0 = the anchor token
    for j in range(1, 8):
        h = hs[:, j]
        e = tg.embed(prev); en = rmsn(e, c['embed_norm'], var['norm'])
        def cat(hh):
            hn = rmsn(hh, c['hidden_norm'], var['norm'])
            return np.concatenate([hn, en], 1) if var['corr_order'] == 'he' else np.concatenate([en, hn], 1)
        h1 = h
        if mode in ('seq', 'par', 'attn'):
            q = (cat(h) @ c['attention.q_in'].T).reshape(A, NH, HD)
            q = rmsn(q, c['attention.q_norm'], var['norm'])
            if var['corr_rope']: q = rope(q, (a + j)[:, None])
            o = np.empty((A, NH, HD), np.float32)
            for i in range(A):
                lo = max(0, int(a[i]) - 2048)
                o[i] = attend(q[i:i + 1], kc[lo:a[i]], vc[lo:a[i]])[0]   # causal: target positions < a
            attn_out = o.reshape(A, NH * HD) @ c['attention.o_proj'].T
            h1 = h + attn_out
        if mode in ('seq', 'par', 'swiglu'):
            src = h1 if mode in ('seq', 'swiglu') else h
            s = cat(src)
            ff = (silu(s @ c['gate_proj'].T) * (s @ c['up_proj'].T)) @ c['down_proj'].T
            h2 = h1 + ff
        else:
            h2 = h1
        d = tg.argmax(h2)
        drafts[:, j - 1] = d
        prev = dump.tokens[a + j].copy() if teacher_forced else d
    return drafts


def head_check(tg, dump, hid):
    """lm_head(hidden[p]) must equal the greedy token p+1 at decode positions: validates the dump and the mixer."""
    p = np.arange(dump.prompt_len - 1, min(len(hid), len(dump.tokens) - 1))
    p = p[:: max(1, len(p) // 96)]
    return float((tg.argmax(hid[p]) == dump.tokens[p + 1]).mean()), len(p)


def metrics(drafts, dump, anchors):
    a = np.asarray(anchors)
    truth = np.stack([dump.tokens[a + j] for j in range(1, 8)], 1)
    m = drafts == truth
    surv = np.cumprod(m, axis=1).mean(0)
    return dict(slot_match=[round(float(x), 4) for x in m.mean(0)], survival=[round(float(x), 4) for x in surv],
                mean_accepted=round(float(surv.sum()), 4), tokens_per_round=round(float(1 + surv.sum()), 4), anchors=len(a))


def run(dump, tg, dr, var, stride=1, max_anchors=None, tf=False):
    n_tok = len(dump.tokens)
    anchors = list(range(max(dump.prompt_len, 1), n_tok - 7, stride))
    if max_anchors: anchors = anchors[:max_anchors]
    hid = tg.mixer(dump.streams) if var['hid'] == 'mix' else dump.streams.reshape(-1, HC, H).mean(1)
    hs = block_forward(dr, tg, dump, hid, anchors, var)
    res = dict(own_chain=metrics(correct_and_draft(dr, tg, dump, hid, anchors, hs, var, False), dump, anchors))
    if tf: res['teacher_forced_prev'] = metrics(correct_and_draft(dr, tg, dump, hid, anchors, hs, var, True), dump, anchors)
    return res, hid


# ---------------------------------------------------------------- self-test
def naive_attend(q, K, V):
    out = np.zeros_like(q)
    for s in range(q.shape[0]):
        for h in range(NH):
            g = h // (NH // NKV)
            sc = K[:, g] @ q[s, h] / np.sqrt(HD)
            p = np.exp(sc - sc.max()); p /= p.sum()
            out[s, h] = p @ V[:, g]
    return out

def selftest(quick):
    rs = np.random.RandomState(0)
    t0 = time.time()
    dr = Drafter(); nt, npar = dr.check_shapes()
    print(f'[ok] shapes: {nt} tensors, {npar} params match the report (381,719,553) and the derived layout')
    q = rs.randn(8, NH, HD).astype(np.float32); K = rs.randn(37, NKV, HD).astype(np.float32); V = rs.randn(37, NKV, HD).astype(np.float32)
    assert np.abs(attend(q, K, V) - naive_attend(q, K, V)).max() < 1e-4
    print('[ok] batched GQA attention == naive loop')
    x = rs.randn(5, HD).astype(np.float32)
    assert np.allclose(rope(x, np.zeros(5)), x) and np.allclose((rope(x, np.arange(5)) ** 2).sum(-1), (x ** 2).sum(-1), rtol=1e-4)
    print('[ok] rope: identity at 0, norm preserving')
    tg = Target()
    print(f'[ok] target embed/lm_head/mixer read ({tg.lm.shape}); {time.time() - t0:.0f}s')
    # synthetic dump: random but well-formed (chance-level agreement is the expected outcome)
    n, pl = (40, 16) if quick else (96, 32)
    toks = rs.randint(0, 248320, n)
    streams = (rs.randn(n - 1, HC * H) * 3).astype(np.float32)
    K = {li: rs.randn(n - 1, NKV, HD).astype(np.float32) for li in QSA}
    V = {li: rs.randn(n - 1, NKV, HD).astype(np.float32) for li in QSA}
    d = os.path.dirname(os.path.abspath(__file__)) + '/selftest_dump'
    write_dump(d, toks, streams, K, V, pl)
    dump = Dump(d)
    assert dump.K[23].shape == (n - 1, NKV, HD) and np.allclose(dump.K[23], K[23], rtol=1e-2, atol=1e-2)  # BF16 round trip
    print(f'[ok] dump round trip ({n} tokens, {n - 1} positions) in {d}')
    res, hid = run(dump, tg, dr, VARIANT, stride=2, max_anchors=6, tf=True)
    r = res['own_chain']
    assert r['anchors'] == 6 and len(r['slot_match']) == 7 and all(0 <= v <= 1 for v in r['survival']) and r['tokens_per_round'] >= 1
    assert all(r['survival'][i] >= r['survival'][i + 1] for i in range(6))
    print('[ok] accept pipeline on the synthetic dump:', json.dumps(res))
    assert hid.shape == (n - 1, H) and np.isfinite(hid).all()
    # variants all run
    for k, alt in (('hid', 'mean'), ('fusion', 'tanh'), ('corr', 'par'), ('corr', 'off'), ('qgate', 'block'), ('order', 'he'), ('corr_rope', 0)):
        run(dump, tg, dr, dict(VARIANT, **{k: alt}), stride=8, max_anchors=2)
    print('[ok] every variant switch runs')
    print(f'SELFTEST PASSED in {time.time() - t0:.0f}s. This proves plumbing and shapes only: real acceptance is NOT measured.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dump', nargs='?'); ap.add_argument('--stride', type=int, default=1); ap.add_argument('--max-anchors', type=int)
    ap.add_argument('--tf', action='store_true', help='also run with the true previous token in the correction (diagnostic)')
    ap.add_argument('--sweep', action='store_true', help='one-at-a-time GUESS variants on --sweep-anchors anchors')
    ap.add_argument('--sweep-anchors', type=int, default=24); ap.add_argument('--json'); ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--quick', action='store_true')
    for k, v in VARIANT.items(): ap.add_argument('--' + k.replace('_', '-'), default=None)
    a = ap.parse_args()
    if a.selftest: return selftest(a.quick)
    if not a.dump: ap.error('DUMP_DIR or --selftest')
    var = dict(VARIANT)
    for k in var:
        v = getattr(a, k)
        if v is not None: var[k] = int(v) if isinstance(VARIANT[k], int) else v
    dump = Dump(a.dump); dr = Drafter(); tg = Target()
    m = dump.meta
    print(f"dump: {m['n_tokens']} tokens, prompt {dump.prompt_len}, kv_len {m['kv_len']}, sel_complete {m['sel_complete']}")
    if not m['sel_complete']: print('WARNING: context past the indexer budget; using the most recent 2048 tokens, not the target indexer top-2048 (approximate)')
    ok, npos = head_check(tg, dump, tg.mixer(dump.streams))
    print(f'head check: lm_head(mixer(streams[p])) == greedy token p+1 on {ok:.3f} of {npos} decode positions (expect ~1.0; low = dump or mixer wrong)')
    t0 = time.time()
    res, _ = run(dump, tg, dr, var, a.stride, a.max_anchors, a.tf)
    res['variant'] = var; res['seconds'] = round(time.time() - t0, 1)
    if a.sweep:
        res['sweep'] = {}
        for k, alt in (('hid', 'mean'), ('fusion', 'tanh'), ('fusion', 'replace'), ('corr', 'par'), ('corr', 'attn'), ('corr', 'swiglu'), ('corr', 'off'),
                       ('corr_rope', 0), ('qgate', 'block'), ('order', 'he')):
            r, _ = run(dump, tg, dr, dict(var, **{k: alt}), max(1, a.stride), a.sweep_anchors)
            res['sweep'][f'{k}={alt}'] = r['own_chain']['tokens_per_round']
        base, _ = run(dump, tg, dr, var, max(1, a.stride), a.sweep_anchors)
        res['sweep']['default'] = base['own_chain']['tokens_per_round']
    for kk, r in res.items():
        if isinstance(r, dict) and 'tokens_per_round' in r:
            print(f'{kk}: anchors {r["anchors"]}  per-slot top-1 {r["slot_match"]}  prefix survival {r["survival"]}')
            print(f'{kk}: tokens per round incl. bonus = {r["tokens_per_round"]}   (DFlash2 on ZInC: 1.82 prose, 5.78 code; authors DFly2 offline: 3.55 prose, 3.94 code)')
    if a.sweep: print('sweep (tokens/round on', a.sweep_anchors, 'anchors):', json.dumps(res['sweep']))
    if a.json: json.dump(res, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
