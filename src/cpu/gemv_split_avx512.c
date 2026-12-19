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

/* y[t][r] = sum over groups of the gemvSplit terms; n tokens, rows rows, ng groups, nrt row tiles.
 * zp = 31.5 (q6) or 127.5 (q8s): the same zero point gemvSplit takes from xmat.Kind.zp. */
void zinc_gemm_split_avx512(const uint8_t *data, const uint16_t *scales, size_t rows, size_t ng, size_t nrt, int q8s,
                            size_t n, const int8_t *const *aq, const int32_t *const *sum, const float *const *scale, float *const *y) {
    const size_t tb = q8s ? 1024 : 768;
    const float zp = q8s ? 127.5f : 31.5f;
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
