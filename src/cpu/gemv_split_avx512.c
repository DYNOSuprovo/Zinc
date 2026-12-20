/* q6 and q8s expert matrices (8x128 tiles, the lo/hi sub-tile split of xmat.zig pack): the batched
 * gemm for AVX-512 VNNI. Each (row tile, group) tile is decoded once into 8x128 codes
 * (code = lo + 16 hi, exact integers), then every token's 64-code block is one vpdpbusd, the same
 * int32 dot gemvSplit makes. The float math is gemvSplit's, term for term, so y is the same bits
 * up to the order of the exact int32 dots (none: they are exact). */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "../quant/quant_bp3.h"

#define SPLIT_CHUNK 32

/* One 8x128 tile of codes: lo = the q4-layout sub-tile (bytes 0..512), hi = bp2 layout (q6) or
 * q4 layout (q8s) at bytes 512..tb. code = lo + 16 hi. */
static void decode_tile(const uint8_t *t, int q8s, uint8_t c[8][128]) {
    for (size_t step = 0; step < 16; step++) {
        const uint8_t *p = t + step * 32;
        for (size_t rr = 0; rr < 8; rr++) for (size_t k = 0; k < 4; k++) {
            const uint8_t v = p[rr * 4 + k];
            c[rr][step * 8 + 2 * k] = v & 15;
            c[rr][step * 8 + 2 * k + 1] = v >> 4;
        }
    }
    const uint8_t *h = t + 512;
    if (q8s) {
        for (size_t step = 0; step < 16; step++) {
            const uint8_t *p = h + step * 32;
            for (size_t rr = 0; rr < 8; rr++) for (size_t k = 0; k < 4; k++) {
                const uint8_t v = p[rr * 4 + k];
                c[rr][step * 8 + 2 * k] |= (uint8_t)((v & 15) << 4);
                c[rr][step * 8 + 2 * k + 1] |= (uint8_t)((v >> 4) << 4);
            }
        }
        return;
    }
    for (size_t step = 0; step < 16; step++) for (size_t half = 0; half < 2; half++) for (size_t lr = 0; lr < 4; lr++) {
        const size_t sub = step * 16 + half * 8;
        const uint8_t p0 = h[sub + lr], p1 = h[sub + 4 + lr];
        uint8_t *row = c[half * 4 + lr] + step * 8;
        for (size_t b = 0; b < 8; b++) {
            const uint8_t code = (uint8_t)((((p0 >> b) & 1) | (((p1 >> b) & 1) << 1)) << 4);
            row[b] |= code;
        }
    }
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__F16C__)
#include <immintrin.h>

static inline int32_t dot64(const uint8_t *c, const int8_t *a) {
    const __m512i v = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_loadu_si512(c), _mm512_loadu_si512(a));
    return _mm512_reduce_add_epi32(v);
}
#else
static inline int32_t dot64(const uint8_t *c, const int8_t *a) {
    int32_t d = 0;
    for (size_t i = 0; i < 64; i++) d += (int32_t)c[i] * (int32_t)a[i];
    return d;
}
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__GFNI__) && defined(__F16C__)
#include "act64.h"

/* ---- q6 prototype: lo nibble sub-tile as q4's step, hi 2 bits bp2 plane step with the affine
 * placing code<<4 (SHUF4 bytes 2,3), OR'd into one code byte, one dpbusd per step. ---- */
static inline __m512i dec_step(const uint8_t *t, int s, __m512i mask_lo, __m512i shuf4, __m512i bsel) {
    __m512i w16 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(t + s * 32)));
    __m512i hi = _mm512_slli_epi16(_mm512_srli_epi16(w16, 4), 8);
    __m512i c = _mm512_or_si512(_mm512_and_si512(w16, mask_lo), hi);
    __m512i v = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(t + 512 + s * 16)));
    __m512i q = _mm512_shuffle_epi8(v, shuf4);
    return _mm512_or_si512(c, _mm512_gf2p8affine_epi64_epi8(bsel, q, 0));
}
static inline __attribute__((always_inline)) void q6run(int NR, int NT, const uint8_t *data, const uint16_t *scales, size_t ng, size_t rt, size_t t0,
        const int8_t *const *aq, const int32_t *const *sum, const float *const *scale, float *const *y, __m512i mask_lo, __m512i shuf4, __m512i bsel) {
    __m512 yv[4][4];
    for (int k = 0; k < NR; k++) for (int t = 0; t < NT; t++) yv[k][t] = _mm512_setzero_ps();
    const __m512 zp = _mm512_set1_ps(31.5f);
    for (size_t g = 0; g < ng; g++) {
        __m512i w[4][16];
        for (int k = 0; k < NR; k++) {
            const uint8_t *tl = data + ((rt + k) * ng + g) * 768;
            for (int p = 0; p < 12; p++) _mm_prefetch((const char *)(tl + 6144 + p * 64), _MM_HINT_T0);
            for (int s = 0; s < 16; s++) w[k][s] = dec_step(tl, s, mask_lo, shuf4, bsel);
        }
        __m512 ws[4];
        for (int k = 0; k < NR; k++) ws[k] = ws16(scales + ((rt + k) * ng + g) * 8);
        for (int t = 0; t < NT; t++) {
            const int8_t *a = aq[t0 + t] + g * 128;
            __m512i lo[4], hi[4];
            for (int k = 0; k < NR; k++) lo[k] = hi[k] = _mm512_setzero_si512();
            for (int s = 0; s < 8; s++) { __m512i a8 = _mm512_broadcastq_epi64(_mm_loadl_epi64((const __m128i *)(a + s * 8)));
                for (int k = 0; k < NR; k++) lo[k] = _mm512_dpbusd_epi32(lo[k], w[k][s], a8); }
            for (int s = 8; s < 16; s++) { __m512i a8 = _mm512_broadcastq_epi64(_mm_loadl_epi64((const __m128i *)(a + s * 8)));
                for (int k = 0; k < NR; k++) hi[k] = _mm512_dpbusd_epi32(hi[k], w[k][s], a8); }
            __m512 as = dup2f(scale[t0 + t] + 2 * g), s16 = dup2i(sum[t0 + t] + 2 * g), off = _mm512_mul_ps(zp, s16);
            for (int k = 0; k < NR; k++) {
                __m512 tf = _mm512_cvtepi32_ps(fold16(lo[k], hi[k], 0));
                __m512 gs = _mm512_mul_ps(as, ws[k]);
                yv[k][t] = _mm512_add_ps(yv[k][t], _mm512_mul_ps(gs, _mm512_sub_ps(tf, off)));
            }
        }
    }
    for (int k = 0; k < NR; k++) for (int t = 0; t < NT; t++) _mm256_storeu_ps(y[t0 + t] + (rt + k) * 8, halves(yv[k][t]));
}
static void q6_gemm(const uint8_t *data, const uint16_t *scales, size_t ng, size_t nrt, size_t n,
        const int8_t *const *aq, const int32_t *const *sum, const float *const *scale, float *const *y) {
    alignas(64) uint8_t SH[64] = {
        0x80,0x80,4,0,0x80,0x80,0x80,0x80,  0x80,0x80,5,1,0x80,0x80,0x80,0x80,
        0x80,0x80,6,2,0x80,0x80,0x80,0x80,  0x80,0x80,7,3,0x80,0x80,0x80,0x80,
        0x80,0x80,12,8,0x80,0x80,0x80,0x80, 0x80,0x80,13,9,0x80,0x80,0x80,0x80,
        0x80,0x80,14,10,0x80,0x80,0x80,0x80,0x80,0x80,15,11,0x80,0x80,0x80,0x80 };
    const __m512i shuf4 = _mm512_load_si512(SH), mask_lo = _mm512_set1_epi16(0x000F), bsel = _mm512_set1_epi64((long long)0x8040201008040201ULL);
    size_t t0 = 0;
    if (n == 1) {
        size_t rt = 0;
        for (; rt + 4 <= nrt; rt += 4) q6run(4, 1, data, scales, ng, rt, 0, aq, sum, scale, y, mask_lo, shuf4, bsel);
        for (; rt + 2 <= nrt; rt += 2) q6run(2, 1, data, scales, ng, rt, 0, aq, sum, scale, y, mask_lo, shuf4, bsel);
        for (; rt < nrt; rt++) q6run(1, 1, data, scales, ng, rt, 0, aq, sum, scale, y, mask_lo, shuf4, bsel);
        return;
    }
    while (t0 < n) {
        size_t rem = n - t0, rt = 0;
#define LOOP(NT) \
        for (; rt + 2 <= nrt; rt += 2) q6run(2, NT, data, scales, ng, rt, t0, aq, sum, scale, y, mask_lo, shuf4, bsel); \
        for (; rt < nrt; rt++) q6run(1, NT, data, scales, ng, rt, t0, aq, sum, scale, y, mask_lo, shuf4, bsel); \
        t0 += NT;
        if (rem >= 4) { LOOP(4) } else if (rem >= 2) { LOOP(2) } else { LOOP(1) }
    }
}
#endif

/* y[t][r] = sum over groups of the gemvSplit terms; n tokens, rows rows, ng groups, nrt row tiles.
 * zp = 31.5 (q6) or 127.5 (q8s): the same zero point gemvSplit takes from xmat.Kind.zp. */
void zinc_gemm_split_avx512(const uint8_t *data, const uint16_t *scales, size_t rows, size_t ng, size_t nrt, int q8s,
                            size_t n, const int8_t *const *aq, const int32_t *const *sum, const float *const *scale, float *const *y) {
    const size_t tb = q8s ? 1024 : 768;
    const float zp = q8s ? 127.5f : 31.5f;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__GFNI__) && defined(__F16C__)
    if (!q8s && rows == nrt * 8) {
        q6_gemm(data, scales, ng, nrt, n, aq, sum, scale, y);
        return;
    }
#endif
    for (size_t rt = 0; rt < nrt; rt++) {
        for (size_t t0 = 0; t0 < n; t0 += SPLIT_CHUNK) {
            const size_t nt = n - t0 < SPLIT_CHUNK ? n - t0 : SPLIT_CHUNK;
            float acc[SPLIT_CHUNK][8][2];
            memset(acc, 0, sizeof acc);
            for (size_t g = 0; g < ng; g++) {
                uint8_t c[8][128] __attribute__((aligned(64)));
                decode_tile(data + (rt * ng + g) * tb, q8s, c);
                float ws[8];
                for (size_t rr = 0; rr < 8; rr++) ws[rr] = quarry_f16_to_f32(scales[(rt * ng + g) * 8 + rr]);
                for (size_t t = 0; t < nt; t++) {
                    const int8_t *a = aq[t0 + t] + g * 128;
                    for (size_t rr = 0; rr < 8; rr++) {
                        for (size_t h = 0; h < 2; h++) {
                            const size_t si = 2 * g + h;
                            const float k = scale[t0 + t][si] * ws[rr];
                            const float d = (float)dot64(c[rr] + h * 64, a + h * 64);
                            acc[t][rr][h] = acc[t][rr][h] + k * (d - zp * (float)sum[t0 + t][si]);
                        }
                    }
                }
            }
            for (size_t t = 0; t < nt; t++) for (size_t rr = 0; rr < 8; rr++) {
                const size_t r = rt * 8 + rr;
                if (r < rows) y[t0 + t][r] = acc[t][rr][0] + acc[t][rr][1];
            }
        }
    }
}
