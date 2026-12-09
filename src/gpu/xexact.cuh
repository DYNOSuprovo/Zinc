// The VRAM expert cache, bit for bit the CPU's experts (moe.expertBp, gemv_q4_oracle.c):
// int8 per 64 rounded half away (quant_bp3.c), one int32 dot per 64-column half, then
// (as ws)(dot - zp sum) folded in group order into two sums, silu by xeExp (math.zig expX),
// the k outputs summed in routing order. Float ops are _rn intrinsics: nothing contracts.
// Included by matvec.cu after rotSign.

// math.zig expX: Cody-Waite, Cephes polynomial, 2^k by bits; x clamped to [-87, 88]
__device__ __forceinline__ float xeExp(float x) {
    if (x != x) return x;
    x = x > 88.f ? 88.f : x;
    x = x < -87.f ? -87.f : x;
    float kf = __fsub_rn(__fadd_rn(__fmul_rn(x, 0x1.715476p+0f), 12582912.f), 12582912.f);
    float r = __fsub_rn(__fsub_rn(x, __fmul_rn(kf, 0x1.63p-1f)), __fmul_rn(kf, -0x1.bd0106p-13f));
    float p = 0x1.a0d2cep-13f;
    p = __fadd_rn(__fmul_rn(p, r), 0x1.6e879cp-10f);
    p = __fadd_rn(__fmul_rn(p, r), 0x1.111210p-7f);
    p = __fadd_rn(__fmul_rn(p, r), 0x1.555382p-5f);
    p = __fadd_rn(__fmul_rn(p, r), 0x1.555554p-3f);
    p = __fadd_rn(__fmul_rn(p, r), 0x1p-1f);
    float y = __fadd_rn(__fadd_rn(__fmul_rn(p, __fmul_rn(r, r)), r), 1.f);
    return __fmul_rn(y, __int_as_float((__float2int_rn(kf) + 127) << 23));
}

__device__ __forceinline__ float xeSilu(float x) { return __fmul_rn(x, __fdiv_rn(1.f, __fadd_rn(1.f, xeExp(-x)))); }

// roundf(v * inv) clamped to +-127, as quant_bp3.c
__device__ __forceinline__ signed char xeQ(float v, float inv) {
    float x = __fmul_rn(v, inv), t = truncf(x);
    if (fabsf(__fsub_rn(x, t)) >= 0.5f) t = __fadd_rn(t, copysignf(1.f, x));
    t = t < -127.f ? -127.f : t > 127.f ? 127.f : t;
    return (signed char)(int)t;
}

// a warp's 64 values (a, b: lane, 32 + lane) into q and their scale (times k if k != 1)
__device__ __forceinline__ void xeQuant64(float a, float b, signed char *q, float *qs, float k) {
    unsigned lane = threadIdx.x & 31;
    float m = fmaxf(fabsf(a), fabsf(b));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float inv = m == 0.f ? 0.f : __fdiv_rn(127.f, m);
    q[lane] = xeQ(a, inv);
    q[32 + lane] = xeQ(b, inv);
    float s = __fdiv_rn(m, 127.f);
    if (lane == 0) *qs = k == 1.f ? s : __fmul_rn(s, k);
}

// x [cols] as zinc_quantize_act_g64 does it (one warp per 64)
extern "C" __global__ void k_xe_quant(const float *x, signed char *xq, float *xs, unsigned cols) {
    unsigned g = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (g * 64 >= cols) return;
    xeQuant64(x[g * 64 + lane], x[g * 64 + 32 + lane], xq + g * 64, xs + g, 1.f);
}

// One cached matrix's rows for the hits i < count[0] (grid.y), in the file's own layout:
// 8x128 tiles (F = 2 BP2, 3 BP3, 4 Q4) at moff, their f16 scales at soff. A warp takes half
// a row tile (XE_RW = 4 rows); terms (one int32 dot per 64 columns) go L = 32 / P at a time
// (L = min(32, cols / 64)): lane s takes term t0 + s for rows p, p + P, ... and loads only
// their words (Q4: a word a row and step; BP2/BP3: the half's plane words); the terms go to
// shared memory and lane r folds row r's in order into acc[t & 1], as the CPU's acc[h].
#define XE_RW 4

// code bytes of 4 columns from a nibble of one bit plane
__device__ __forceinline__ unsigned xeSpread(unsigned p) { return (p * 0x00204081u) & 0x01010101u; }

template <int F, int P>
__device__ __forceinline__ void xeRows(const unsigned char *tiles, const unsigned short *scales, const signed char *a8,
                                       const float *as, float *out, unsigned rows, unsigned cols, float zp, unsigned row0,
                                       float *T) {
    constexpr unsigned L = 32 / P, R = P >= XE_RW ? 1 : XE_RW / P, TB = F * 128;
    unsigned lane = threadIdx.x & 31, s = lane % L, p = lane / L;
    bool act = p < XE_RW; // (P > 4: lanes past the half's rows idle, reading row 0)
    unsigned pr = act ? p : 0;
    unsigned ng = cols / 128, nt = cols / 64, rt = row0 / 8, hr = (row0 / 4) & 1;
    float acc0 = 0.f, acc1 = 0.f;
    for (unsigned t0 = 0; t0 < nt; t0 += L) {
        unsigned t = t0 + s, g = t / 2, h = t % 2;
        bool tv = act && t < nt; // (cols / 64 not a power of two)
        if (!tv) t = g = h = 0;
        // x: 64 bytes, 16 words (A[2j], A[2j + 1]: columns of step j); Q4 takes them even/odd
        unsigned A[16];
        int sx = 0;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            int4 v = ((const int4 *)(a8 + 64 * t))[q];
            A[4 * q] = v.x, A[4 * q + 1] = v.y, A[4 * q + 2] = v.z, A[4 * q + 3] = v.w;
        }
#pragma unroll
        for (int j = 0; j < 16; j++) sx = __dp4a(0x01010101, (int)A[j], sx);
        if constexpr (F == 4)
#pragma unroll
            for (int j = 0; j < 8; j++) {
                unsigned e = __byte_perm(A[2 * j], A[2 * j + 1], 0x6420), o = __byte_perm(A[2 * j], A[2 * j + 1], 0x7531);
                A[2 * j] = e, A[2 * j + 1] = o;
            }
        float xsc = as[t], off = __fmul_rn(zp, __int2float_rn(sx));
        // the half tile's words this lane's rows read, and their scales
        const unsigned char *tp = tiles + ((size_t)rt * ng + g) * TB + h * (TB / 2);
        const unsigned short *sp = scales + ((size_t)rt * ng + g) * 8 + hr * 4;
        unsigned W[8][F == 4 ? R : F]; // step j: Q4 a word a row; BP2/BP3 the half's planes
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if constexpr (F == 4) {
                const unsigned *w = (const unsigned *)(tp + 32 * j + 16 * hr);
                if constexpr (P == 1) {
                    uint4 v = *(const uint4 *)w;
                    W[j][0] = v.x, W[j][1] = v.y, W[j][2] = v.z, W[j][3] = v.w;
                } else
#pragma unroll
                    for (unsigned k = 0; k < R; k++) W[j][k] = w[pr + k * P];
            } else if constexpr (F == 2) {
                uint2 v = *(const uint2 *)(tp + 16 * j + 8 * hr);
                W[j][0] = v.x, W[j][1] = v.y;
            } else { // BP3: 12 bytes at 24 j + 12 hr (8-byte aligned either side)
                const unsigned char *b = tp + 24 * j + 12 * hr;
                if (hr == 0) {
                    uint2 v = *(const uint2 *)b;
                    W[j][0] = v.x, W[j][1] = v.y, W[j][2] = *(const unsigned *)(b + 8);
                } else {
                    uint2 v = *(const uint2 *)(b + 4);
                    W[j][0] = *(const unsigned *)b, W[j][1] = v.x, W[j][2] = v.y;
                }
            }
        }
#pragma unroll
        for (unsigned k = 0; k < R; k++) {
            unsigned r = pr + k * P; // the row in the half
            float term = 0.f;
            if (tv && row0 + r < rows) {
                int d = 0;
                unsigned sh = 8 * r;
#pragma unroll
                for (int j = 0; j < 8; j++) { // step j: columns 8j..8j+7 of the half
                    unsigned lo, hi;
                    if constexpr (F == 4) {
                        unsigned v = W[j][k];
                        lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu; // even, odd columns
                    } else {
                        unsigned b0 = W[j][0] >> sh, b1 = W[j][1] >> sh;
                        lo = xeSpread(b0 & 15) | xeSpread(b1 & 15) << 1;
                        hi = xeSpread((b0 >> 4) & 15) | xeSpread((b1 >> 4) & 15) << 1;
                        if constexpr (F == 3) {
                            unsigned b2 = W[j][2] >> sh;
                            lo |= xeSpread(b2 & 15) << 2;
                            hi |= xeSpread((b2 >> 4) & 15) << 2;
                        }
                    }
                    d = __dp4a((int)lo, (int)A[2 * j], d);
                    d = __dp4a((int)hi, (int)A[2 * j + 1], d);
                }
                float gs = __fmul_rn(xsc, __half2float(__ushort_as_half(sp[r])));
                term = __fmul_rn(gs, __fsub_rn(__int2float_rn(d), off));
            }
            if (act) T[r * 33 + s] = term;
        }
        __syncwarp();
        if (lane < XE_RW)
            for (unsigned j = 0; j < min(L, nt - t0); j += 2) {
                acc0 = __fadd_rn(acc0, T[lane * 33 + j]);
                acc1 = __fadd_rn(acc1, T[lane * 33 + j + 1]);
            }
        __syncwarp();
    }
    if (lane < XE_RW && row0 + lane < rows) out[row0 + lane] = __fadd_rn(acc0, acc1);
}

template <int F>
__device__ __forceinline__ void xeRowsL(const unsigned char *tiles, const unsigned short *sc, const signed char *a8, const float *as,
                                        float *o, unsigned rows, unsigned cols, float zp, unsigned L, unsigned row0, float *T) {
    switch (L) {
    case 32: xeRows<F, 1>(tiles, sc, a8, as, o, rows, cols, zp, row0, T); break;
    case 16: xeRows<F, 2>(tiles, sc, a8, as, o, rows, cols, zp, row0, T); break;
    case 8: xeRows<F, 4>(tiles, sc, a8, as, o, rows, cols, zp, row0, T); break;
    case 4: xeRows<F, 8>(tiles, sc, a8, as, o, rows, cols, zp, row0, T); break;
    default: xeRows<F, 16>(tiles, sc, a8, as, o, rows, cols, zp, row0, T); break;
    }
}

extern "C" __global__ void __launch_bounds__(256) k_xe_mv(const unsigned char *pool, const unsigned *slots, const unsigned *count,
                                                          unsigned long long slot_bytes, unsigned long long moff, unsigned long long soff,
                                                          const signed char *xq, const float *xs, unsigned long long xstride, float *out,
                                                          unsigned rows, unsigned cols, float zp, unsigned L, unsigned fmt) {
    __shared__ float tm[8][XE_RW * 33];
    unsigned i = blockIdx.y;
    if (i >= count[0]) return;
    unsigned row0 = (blockIdx.x * 8 + threadIdx.x / 32) * XE_RW;
    if (row0 >= rows) return; // the whole warp
    const unsigned char *m = pool + (size_t)slots[i] * slot_bytes;
    const unsigned short *sc = (const unsigned short *)(m + soff);
    const signed char *a8 = xq + i * xstride;
    const float *as = xs + i * (xstride / 64);
    float *o = out + (size_t)i * rows, *T = tm[threadIdx.x / 32];
    if (fmt == 2) xeRowsL<2>(m + moff, sc, a8, as, o, rows, cols, zp, L, row0, T);
    else if (fmt == 3) xeRowsL<3>(m + moff, sc, a8, as, o, rows, cols, zp, L, row0, T);
    else xeRowsL<4>(m + moff, sc, a8, as, o, rows, cols, zp, L, row0, T);
}

// Grouped rows (one launch for all rows of a layer): as xeRows, but a block is one expert
// and one weight row tile (grid.z one token tile of <= 8 occurrences), and the weight words
// a lane loads for its term chunk are reused for each of the tile's rows: the same dots and
// the same fold per row, written at out + (row * mh + hit) * rows, where k_xe_mv in the
// per-row launch writes row's hit. occ[q] packs row << 16 | hit. in_mode 0: the input rows
// are the token rows (gate_up, xstride = cols); 1: the flat row * mh + hit rows (down).
template <int F, int P>
__device__ __forceinline__ void xeRowsG(const unsigned char *tiles, const unsigned short *scales, const signed char *xq_base,
                                        const float *xs_base, float *out_base, unsigned rows, unsigned cols, float zp, unsigned row0,
                                        float *T, const unsigned *occ, unsigned qcnt, unsigned in_stride, unsigned in_mode, unsigned mh) {
    constexpr unsigned L = 32 / P, R = P >= XE_RW ? 1 : XE_RW / P, TB = F * 128;
    unsigned lane = threadIdx.x & 31, s = lane % L, p = lane / L;
    bool act = p < XE_RW; // (P > 4: lanes past the half's rows idle, reading row 0)
    unsigned pr = act ? p : 0;
    unsigned ng = cols / 128, nt = cols / 64, rt = row0 / 8, hr = (row0 / 4) & 1;
    float acc0[8] = {}, acc1[8] = {};
    for (unsigned t0 = 0; t0 < nt; t0 += L) {
        unsigned t = t0 + s, g = t / 2, h = t % 2;
        bool tv = act && t < nt; // (cols / 64 not a power of two)
        if (!tv) t = g = h = 0;
        // the half tile's words this lane's rows read, and their scales (once, for every row)
        const unsigned char *tp = tiles + ((size_t)rt * ng + g) * TB + h * (TB / 2);
        const unsigned short *sp = scales + ((size_t)rt * ng + g) * 8 + hr * 4;
        unsigned W[8][F == 4 ? R : F]; // step j: Q4 a word a row; BP2/BP3 the half's planes
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if constexpr (F == 4) {
                const unsigned *w = (const unsigned *)(tp + 32 * j + 16 * hr);
                if constexpr (P == 1) {
                    uint4 v = *(const uint4 *)w;
                    W[j][0] = v.x, W[j][1] = v.y, W[j][2] = v.z, W[j][3] = v.w;
                } else
#pragma unroll
                    for (unsigned k = 0; k < R; k++) W[j][k] = w[pr + k * P];
            } else if constexpr (F == 2) {
                uint2 v = *(const uint2 *)(tp + 16 * j + 8 * hr);
                W[j][0] = v.x, W[j][1] = v.y;
            } else { // BP3: 12 bytes at 24 j + 12 hr (8-byte aligned either side)
                const unsigned char *b = tp + 24 * j + 12 * hr;
                if (hr == 0) {
                    uint2 v = *(const uint2 *)b;
                    W[j][0] = v.x, W[j][1] = v.y, W[j][2] = *(const unsigned *)(b + 8);
                } else {
                    uint2 v = *(const uint2 *)(b + 4);
                    W[j][0] = *(const unsigned *)b, W[j][1] = v.x, W[j][2] = v.y;
                }
            }
        }
        // (no unroll over q: acc[q] would spill either way, and 8 copies of the body would
        // bloat every template instantiation; qcnt is warp-uniform)
        for (unsigned q = 0; q < 8; q++) {
            if (q >= qcnt) break; // qcnt is warp-uniform
            unsigned e = occ[q], flat = (e >> 16) * mh + (e & 0xffffu);
            unsigned ioff = in_mode ? flat * in_stride : (e >> 16) * in_stride;
            const signed char *a8 = xq_base + ioff;
            const float *as = xs_base + ioff / 64;
            // x: 64 bytes, 16 words (A[2j], A[2j + 1]: columns of step j); Q4 takes them even/odd
            unsigned A[16];
            int sx = 0;
#pragma unroll
            for (int qq = 0; qq < 4; qq++) {
                int4 v = ((const int4 *)(a8 + 64 * t))[qq];
                A[4 * qq] = v.x, A[4 * qq + 1] = v.y, A[4 * qq + 2] = v.z, A[4 * qq + 3] = v.w;
            }
#pragma unroll
            for (int j = 0; j < 16; j++) sx = __dp4a(0x01010101, (int)A[j], sx);
            if constexpr (F == 4)
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    unsigned ee = __byte_perm(A[2 * j], A[2 * j + 1], 0x6420), oo = __byte_perm(A[2 * j], A[2 * j + 1], 0x7531);
                    A[2 * j] = ee, A[2 * j + 1] = oo;
                }
            float xsc = as[t], offv = __fmul_rn(zp, __int2float_rn(sx));
#pragma unroll
            for (unsigned k = 0; k < R; k++) {
                unsigned r = pr + k * P; // the row in the half
                float term = 0.f;
                if (tv && row0 + r < rows) {
                    int d = 0;
                    unsigned sh = 8 * r;
#pragma unroll
                    for (int j = 0; j < 8; j++) { // step j: columns 8j..8j+7 of the half
                        unsigned lo, hi;
                        if constexpr (F == 4) {
                            unsigned v = W[j][k];
                            lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu; // even, odd columns
                        } else {
                            unsigned b0 = W[j][0] >> sh, b1 = W[j][1] >> sh;
                            lo = xeSpread(b0 & 15) | xeSpread(b1 & 15) << 1;
                            hi = xeSpread((b0 >> 4) & 15) | xeSpread((b1 >> 4) & 15) << 1;
                            if constexpr (F == 3) {
                                unsigned b2 = W[j][2] >> sh;
                                lo |= xeSpread(b2 & 15) << 2;
                                hi |= xeSpread((b2 >> 4) & 15) << 2;
                            }
                        }
                        d = __dp4a((int)lo, (int)A[2 * j], d);
                        d = __dp4a((int)hi, (int)A[2 * j + 1], d);
                    }
                    float gs = __fmul_rn(xsc, __half2float(__ushort_as_half(sp[r])));
                    term = __fmul_rn(gs, __fsub_rn(__int2float_rn(d), offv));
                }
                if (act) T[r * 33 + s] = term;
            }
            __syncwarp();
            if (lane < XE_RW)
                for (unsigned j = 0; j < min(L, nt - t0); j += 2) {
                    acc0[q] = __fadd_rn(acc0[q], T[lane * 33 + j]);
                    acc1[q] = __fadd_rn(acc1[q], T[lane * 33 + j + 1]);
                }
            __syncwarp();
        }
    }
    if (lane < XE_RW && row0 + lane < rows)
#pragma unroll
        for (unsigned q = 0; q < 8; q++)
            if (q < qcnt) {
                unsigned e = occ[q];
                out_base[(size_t)((e >> 16) * mh + (e & 0xffffu)) * rows + row0 + lane] = __fadd_rn(acc0[q], acc1[q]);
            }
}

template <int F>
__device__ __forceinline__ void xeRowsGL(const unsigned char *tiles, const unsigned short *sc, const signed char *a8, const float *as,
                                         float *o, unsigned rows, unsigned cols, float zp, unsigned L, unsigned row0, float *T,
                                         const unsigned *occ, unsigned qcnt, unsigned in_stride, unsigned in_mode, unsigned mh) {
    switch (L) {
    case 32: xeRowsG<F, 1>(tiles, sc, a8, as, o, rows, cols, zp, row0, T, occ, qcnt, in_stride, in_mode, mh); break;
    case 16: xeRowsG<F, 2>(tiles, sc, a8, as, o, rows, cols, zp, row0, T, occ, qcnt, in_stride, in_mode, mh); break;
    case 8: xeRowsG<F, 4>(tiles, sc, a8, as, o, rows, cols, zp, row0, T, occ, qcnt, in_stride, in_mode, mh); break;
    case 4: xeRowsG<F, 8>(tiles, sc, a8, as, o, rows, cols, zp, row0, T, occ, qcnt, in_stride, in_mode, mh); break;
    default: xeRowsG<F, 16>(tiles, sc, a8, as, o, rows, cols, zp, row0, T, occ, qcnt, in_stride, in_mode, mh); break;
    }
}

// k_xe_mv for a layer's rows at once (grid.y: the experts, grid.z: token tiles of 8): hdr
// [nu | total], uniq [nu] slots, offs [nu + 1] starts into occ (row << 16 | hit, grouped by
// expert). Blocks past nu (grid.y is the caller's hit bound) return at once.
extern "C" __global__ void __launch_bounds__(256) k_xe_g_mv(const unsigned char *pool, const unsigned *hdr, const unsigned *uniq,
                                                            const unsigned *offs, const unsigned *occ,
                                                            unsigned long long slot_bytes, unsigned long long moff, unsigned long long soff,
                                                            const signed char *xq, const float *xs, unsigned in_stride, unsigned in_mode,
                                                            float *out, unsigned rows, unsigned cols, float zp, unsigned L, unsigned fmt,
                                                            unsigned mh) {
    __shared__ float tm[8][XE_RW * 33];
    unsigned u = blockIdx.y;
    if (u >= hdr[0]) return;
    unsigned start = offs[u], q0 = blockIdx.z * 8;
    if (q0 >= offs[u + 1] - start) return;
    unsigned qcnt = min(8u, offs[u + 1] - start - q0);
    unsigned row0 = (blockIdx.x * 8 + threadIdx.x / 32) * XE_RW;
    if (row0 >= rows) return; // the whole warp
    const unsigned char *m = pool + (size_t)uniq[u] * slot_bytes;
    const unsigned short *sc = (const unsigned short *)(m + soff);
    float *T = tm[threadIdx.x / 32];
    const unsigned *oc = occ + start + q0;
    if (fmt == 2) xeRowsGL<2>(m + moff, sc, xq, xs, out, rows, cols, zp, L, row0, T, oc, qcnt, in_stride, in_mode, mh);
    else if (fmt == 3) xeRowsGL<3>(m + moff, sc, xq, xs, out, rows, cols, zp, L, row0, T, oc, qcnt, in_stride, in_mode, mh);
    else xeRowsGL<4>(m + moff, sc, xq, xs, out, rows, cols, zp, L, row0, T, oc, qcnt, in_stride, in_mode, mh);
}

// act = silu(gate) * up per hit, int8 per 64 (one warp per group of 64)
extern "C" __global__ void k_xe_act(const float *gu, const unsigned *count, signed char *aq, float *as, unsigned I) {
    unsigned i = blockIdx.y;
    if (i >= count[0]) return;
    unsigned g = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (g * 64 >= I) return;
    const float *p = gu + (size_t)i * 2 * I + g * 64;
    float v0 = __fmul_rn(xeSilu(p[lane]), p[I + lane]);
    float v1 = __fmul_rn(xeSilu(p[32 + lane]), p[I + 32 + lane]);
    xeQuant64(v0, v1, aq + (size_t)i * I + g * 64, as + (size_t)i * (I / 64) + g, 1.f);
}

// k_xe_act for every occurrence of a layer's rows (grid.y: the occurrence): occ[i] packs
// row << 16 | hit; gu/aq/as are indexed by row * mh + hit, as the grouped matvecs lay them.
extern "C" __global__ void k_xe_g_act(const float *gu, const unsigned *hdr, const unsigned *occ, signed char *aq, float *as, unsigned I,
                                      unsigned mh) {
    unsigned i = blockIdx.y;
    if (i >= hdr[1]) return;
    unsigned e = occ[i], flat = (e >> 16) * mh + (e & 0xffffu);
    unsigned g = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (g * 64 >= I) return;
    const float *p = gu + (size_t)flat * 2 * I + g * 64;
    float v0 = __fmul_rn(xeSilu(p[lane]), p[I + lane]);
    float v1 = __fmul_rn(xeSilu(p[32 + lane]), p[I + 32 + lane]);
    xeQuant64(v0, v1, aq + (size_t)flat * I + g * 64, as + (size_t)flat * (I / 64) + g, 1.f);
}

// s <- H s (rot.fwht), then int8 per 64 with the scales times 1/sqrt(n) (bpx.quantRot)
__device__ void xeRotQuant(float *s, unsigned n, signed char *q, float *qs) {
    for (unsigned h = 1; h < n; h <<= 1) {
        __syncthreads();
        for (unsigned j = threadIdx.x; j < n / 2; j += blockDim.x) {
            unsigned i = (j / h) * 2 * h + (j % h);
            float a = s[i], b = s[i + h];
            s[i] = __fadd_rn(a, b);
            s[i + h] = __fsub_rn(a, b);
        }
    }
    __syncthreads();
    float k = __fdiv_rn(1.f, __fsqrt_rn((float)n));
    for (unsigned g = threadIdx.x / 32; g < n / 64; g += blockDim.x / 32)
        xeQuant64(s[g * 64 + (threadIdx.x & 31)], s[g * 64 + 32 + (threadIdx.x & 31)], q + g * 64, qs + g, k);
}

// R x as int8 per 64 (one block, n <= ROT_MAX)
extern "C" __global__ void __launch_bounds__(1024) k_xe_rot_x(const float *x, signed char *xq, float *xs, unsigned n, unsigned seed) {
    __shared__ float s[ROT_MAX];
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) s[i] = __fmul_rn(x[i], rotSign(seed, i));
    xeRotQuant(s, n, xq, xs);
}

// k_xe_rot_x for nrows rows at once (grid.y), each row's int8 at its own slice: x is
// [nrows][n], xq/xs likewise.
extern "C" __global__ void __launch_bounds__(1024) k_xe_g_rot_x(const float *x, signed char *xq, float *xs, unsigned n, unsigned seed,
                                                                unsigned nrows) {
    __shared__ float s[ROT_MAX];
    unsigned r = blockIdx.y;
    if (r >= nrows) return;
    const float *xr = x + (size_t)r * n;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) s[i] = __fmul_rn(xr[i], rotSign(seed, i));
    xeRotQuant(s, n, xq + (size_t)r * n, xs + (size_t)r * (n / 64));
}

// k_xe_act with h rotated: one block per hit, I <= ROT_MAX
extern "C" __global__ void __launch_bounds__(1024) k_xe_act_rot(const float *gu, const unsigned *count, signed char *aq, float *as, unsigned I, unsigned seed) {
    __shared__ float s[ROT_MAX];
    unsigned i = blockIdx.x;
    if (i >= count[0]) return;
    const float *p = gu + (size_t)i * 2 * I;
    for (unsigned j = threadIdx.x; j < I; j += blockDim.x) s[j] = __fmul_rn(__fmul_rn(xeSilu(p[j]), p[I + j]), rotSign(seed, j));
    xeRotQuant(s, I, aq + (size_t)i * I, as + (size_t)i * (I / 64));
}

// k_xe_act_rot for every occurrence of a layer's rows (grid.x: the occurrence): occ[i]
// packs row << 16 | hit; gu/aq/as are indexed by row * mh + hit.
extern "C" __global__ void __launch_bounds__(1024) k_xe_g_act_rot(const float *gu, const unsigned *hdr, const unsigned *occ, signed char *aq,
                                                                  float *as, unsigned I, unsigned mh, unsigned seed) {
    __shared__ float s[ROT_MAX];
    unsigned i = blockIdx.x;
    if (i >= hdr[1]) return;
    unsigned e = occ[i], flat = (e >> 16) * mh + (e & 0xffffu);
    const float *p = gu + (size_t)flat * 2 * I;
    for (unsigned j = threadIdx.x; j < I; j += blockDim.x) s[j] = __fmul_rn(__fmul_rn(xeSilu(p[j]), p[I + j]), rotSign(seed, j));
    xeRotQuant(s, I, aq + (size_t)flat * I, as + (size_t)flat * (I / 64));
}

// y[j] = sum in routing order of w[o] * (expert o's row j): ord null, the hits in order
// (count[0] of them); else ord [n | codes], a code hit i or 0x80000000 | CPU row i (yc)
extern "C" __global__ void k_xe_sum(const float *yk, const float *yc, const unsigned *ord, const float *w, const unsigned *count,
                                    float *y, unsigned H) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) return;
    unsigned n = ord ? ord[0] : count[0];
    float s = 0.f;
    for (unsigned o = 0; o < n; o++) {
        unsigned e = ord ? ord[1 + o] : o;
        float v = e >> 31 ? yc[(size_t)(e & 0x7fffffffu) * H + j] : yk[(size_t)e * H + j];
        s = __fadd_rn(s, __fmul_rn(w[o], v));
    }
    y[j] = s;
}

// k_xe_sum for n rows (grid.y): row r's [n | codes] at ord + r (1 + mh), weights at
// w + r mh, hits' outputs at yk + r mh H; a CPU code indexes yc over every row
extern "C" __global__ void k_xe_sum_rows(const float *yk, const float *yc, const unsigned *ord, const float *w, float *y,
                                         unsigned H, unsigned mh) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (j >= H) return;
    const unsigned *o = ord + (size_t)r * (1 + mh);
    const float *wr = w + (size_t)r * mh, *yr = yk + (size_t)r * mh * H;
    float s = 0.f;
    for (unsigned i = 0; i < o[0]; i++) {
        unsigned e = o[1 + i];
        float v = e >> 31 ? yc[(size_t)(e & 0x7fffffffu) * H + j] : yr[(size_t)e * H + j];
        s = __fadd_rn(s, __fmul_rn(wr[i], v));
    }
    y[(size_t)r * H + j] = s;
}

// ---- grouped routing and grouping (one launch for all rows, then one build) ----
// k_route for n rows (grid.x): row r's [k | ids..] at tables + r (1 + mh), its weights at
// w + r mh, and its k_xe_sum_rows order (hit indices, routing order) at ord + r (1 + mh).
extern "C" __global__ void k_xe_g_route(const float *l, unsigned E, unsigned k, unsigned norm, unsigned *tables, unsigned *ord, float *w,
                                        unsigned mh) {
    unsigned r = blockIdx.x;
    unsigned *tb = tables + (size_t)r * (1 + mh), *od = ord + (size_t)r * (1 + mh);
    ad_route(l + (size_t)r * E, E, k, norm, tb + 1, w + (size_t)r * mh);
    if (threadIdx.x == 0) {
        tb[0] = k, od[0] = k;
        for (unsigned i = 0; i < k; i++) od[1 + i] = i;
    }
}

// The grouped matvecs' worklist from the rows' tables [count | slots..] (stride 1 + mh):
// hdr [nu | total], uniq [nu] distinct slots in first-use order, offs [nu + 1] starts into
// occ (row << 16 | hit, grouped by expert, each expert's rows in encounter order); cur is
// scratch. One block, thread 0: the lists hold at most n * mh entries, and the grouped
// launches that follow read them in stream order.
extern "C" __global__ void k_xe_g_build(const unsigned *tables, unsigned *hdr, unsigned *uniq, unsigned *offs, unsigned *occ,
                                        unsigned *cur, unsigned n, unsigned mh) {
    if (threadIdx.x != 0) return;
    unsigned nu = 0, total = 0;
    for (unsigned r = 0; r < n; r++) {
        const unsigned *tb = tables + (size_t)r * (1 + mh);
        for (unsigned h = 0; h < tb[0]; h++) {
            unsigned slot = tb[1 + h], u = 0;
            while (u < nu && uniq[u] != slot) u++;
            if (u == nu) uniq[nu++] = slot, offs[u] = 0;
            offs[u]++, total++;
        }
    }
    unsigned sum = 0;
    for (unsigned u = 0; u < nu; u++) {
        unsigned c = offs[u];
        offs[u] = sum, cur[u] = sum, sum += c;
    }
    offs[nu] = sum;
    for (unsigned r = 0; r < n; r++) {
        const unsigned *tb = tables + (size_t)r * (1 + mh);
        for (unsigned h = 0; h < tb[0]; h++) {
            unsigned slot = tb[1 + h], u = 0;
            while (u < nu && uniq[u] != slot) u++;
            occ[cur[u]++] = (r << 16) | h;
        }
    }
    hdr[0] = nu, hdr[1] = total;
}
