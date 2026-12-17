#include "quant_bp3.h"

#include <math.h>
#include <string.h>

float quarry_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }

    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t quarry_f32_to_f16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));

    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (((bits >> 23) & 0xFFu) == 0xFFu) {
        if (mant == 0) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | 0x7E00u | (mant >> 13));
    }

    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half = 1u << (shift - 1u);
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t rounded = (mant >> shift);
        if (rem > half || (rem == half && (rounded & 1u))) rounded++;
        return (uint16_t)(sign | rounded);
    }

    if (exp >= 31) {
        return (uint16_t)(sign | 0x7BFFu);
    }

    uint32_t rem = mant & 0x1FFFu;
    uint32_t rounded = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (rounded & 1u))) {
        rounded++;
        if (rounded == 0x0400u) {
            rounded = 0;
            exp++;
            if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | rounded);
}

void quarry_bp3_pack_group(const uint8_t codes[128], uint8_t out_planes[48]) {
    memset(out_planes, 0, 48);
    for (size_t sb = 0; sb < 4; sb++) {
        uint8_t *p0 = out_planes + sb * 12 + 0;
        uint8_t *p1 = out_planes + sb * 12 + 4;
        uint8_t *p2 = out_planes + sb * 12 + 8;
        for (size_t i = 0; i < 32; i++) {
            uint8_t c = codes[sb * 32 + i] & 7u;
            size_t byte_idx = i >> 3;
            uint8_t bit = (uint8_t)(1u << (i & 7u));
            if (c & 1u) p0[byte_idx] |= bit;
            if (c & 2u) p1[byte_idx] |= bit;
            if (c & 4u) p2[byte_idx] |= bit;
        }
    }
}

void quarry_bp3_unpack_group(const uint8_t planes[48], uint8_t out_codes[128]) {
    for (size_t sb = 0; sb < 4; sb++) {
        const uint8_t *p0 = planes + sb * 12 + 0;
        const uint8_t *p1 = planes + sb * 12 + 4;
        const uint8_t *p2 = planes + sb * 12 + 8;
        for (size_t i = 0; i < 32; i++) {
            size_t byte_idx = i >> 3;
            unsigned shift = (unsigned)(i & 7u);
            uint8_t b0 = (p0[byte_idx] >> shift) & 1u;
            uint8_t b1 = (p1[byte_idx] >> shift) & 1u;
            uint8_t b2 = (p2[byte_idx] >> shift) & 1u;
            out_codes[sb * 32 + i] = (uint8_t)(b0 | (b1 << 1) | (b2 << 2));
        }
    }
}

void quarry_bp3_set_code(QuarryBp3Matrix *mat, size_t r, size_t c, uint8_t code) {
    size_t rt   = r / QUARRY_BP3_ROW_TILE;
    size_t rr   = r % QUARRY_BP3_ROW_TILE;
    size_t g    = c / QUARRY_BP3_GROUP_SIZE;
    size_t gc   = c % QUARRY_BP3_GROUP_SIZE;
    size_t step = gc >> 3;      /* 0..15 (8 cols per step) */
    unsigned bit_idx = (unsigned)(gc & 7u);
    uint8_t mask = (uint8_t)(1u << bit_idx);

    size_t half = rr >> 2;      /* 0 for rows 0..3, 1 for rows 4..7 */
    size_t lr   = rr & 3u;      /* 0..3 */

    uint8_t *sub = mat->planes + (rt * mat->n_groups + g) * QUARRY_BP3_TILE_BYTES + step * 24u + half * 12u;
    uint8_t *p0 = sub + 0 + lr;
    uint8_t *p1 = sub + 4 + lr;
    uint8_t *p2 = sub + 8 + lr;

    code &= 7u;
    *p0 = (code & 1u) ? (uint8_t)(*p0 | mask) : (uint8_t)(*p0 & ~mask);
    *p1 = (code & 2u) ? (uint8_t)(*p1 | mask) : (uint8_t)(*p1 & ~mask);
    *p2 = (code & 4u) ? (uint8_t)(*p2 | mask) : (uint8_t)(*p2 & ~mask);
}

uint8_t quarry_bp3_get_code(const QuarryBp3Matrix *mat, size_t r, size_t c) {
    size_t rt   = r / QUARRY_BP3_ROW_TILE;
    size_t rr   = r % QUARRY_BP3_ROW_TILE;
    size_t g    = c / QUARRY_BP3_GROUP_SIZE;
    size_t gc   = c % QUARRY_BP3_GROUP_SIZE;
    size_t step = gc >> 3;
    unsigned bit_idx = (unsigned)(gc & 7u);

    size_t half = rr >> 2;
    size_t lr   = rr & 3u;

    const uint8_t *sub = mat->planes + (rt * mat->n_groups + g) * QUARRY_BP3_TILE_BYTES + step * 24u + half * 12u;
    uint8_t b0 = (sub[0 + lr] >> bit_idx) & 1u;
    uint8_t b1 = (sub[4 + lr] >> bit_idx) & 1u;
    uint8_t b2 = (sub[8 + lr] >> bit_idx) & 1u;
    return (uint8_t)(b0 | (b1 << 1) | (b2 << 2));
}

void quarry_bp3_quantize_matrix(const float *weights,
                                size_t rows,
                                size_t cols,
                                bool asymmetric,
                                uint8_t *out_planes,
                                uint16_t *out_scales_f16,
                                uint16_t *out_zeros_f16) {
    const size_t n_groups    = quarry_bp3_num_groups(cols);
    const size_t n_row_tiles = quarry_bp3_num_row_tiles(rows);

    memset(out_planes, 0, quarry_bp3_planes_bytes(rows, cols));
    memset(out_scales_f16, 0, quarry_bp3_scales_count(rows, cols) * sizeof(uint16_t));
    if (asymmetric && out_zeros_f16) {
        memset(out_zeros_f16, 0, quarry_bp3_scales_count(rows, cols) * sizeof(uint16_t));
    }

    QuarryBp3Matrix mat = { rows, cols, n_groups, n_row_tiles, out_planes, out_scales_f16, out_zeros_f16 };

    for (size_t r = 0; r < rows; r++) {
        const float *wrow = weights + r * cols;
        size_t rt = r / QUARRY_BP3_ROW_TILE;
        size_t rr = r % QUARRY_BP3_ROW_TILE;

        for (size_t g = 0; g < n_groups; g++) {
            size_t start = g * QUARRY_BP3_GROUP_SIZE;
            size_t glen = cols - start;
            if (glen > QUARRY_BP3_GROUP_SIZE) glen = QUARRY_BP3_GROUP_SIZE;

            float wmin = wrow[start];
            float wmax = wrow[start];
            for (size_t i = 1; i < glen; i++) {
                float v = wrow[start + i];
                if (v < wmin) wmin = v;
                if (v > wmax) wmax = v;
            }

            size_t sidx = (rt * n_groups + g) * QUARRY_BP3_ROW_TILE + rr;
            float scale = 0.0f;
            float zp = 3.5f;

            if (asymmetric) {
                float span = wmax - wmin;
                if (span > 0.0f) {
                    scale = span / 7.0f;
                    uint16_t s16 = quarry_f32_to_f16(scale);
                    scale = quarry_f16_to_f32(s16);
                    if (scale == 0.0f) {
                        zp = 0.0f;
                    } else {
                        zp = -wmin / scale;
                        uint16_t z16 = quarry_f32_to_f16(zp);
                        zp = quarry_f16_to_f32(z16);
                        out_scales_f16[sidx] = s16;
                        if (out_zeros_f16) out_zeros_f16[sidx] = z16;
                    }
                }
                if (scale == 0.0f) {
                    out_scales_f16[sidx] = 0;
                    if (out_zeros_f16) out_zeros_f16[sidx] = 0;
                } else {
                    float inv_s = 1.0f / scale;
                    for (size_t i = 0; i < glen; i++) {
                        float qf = roundf(wrow[start + i] * inv_s + zp);
                        if (!(qf >= 0.0f)) qf = 0.0f; /* NaN too: the cast below is UB on it */
                        if (qf > 7.0f) qf = 7.0f;
                        quarry_bp3_set_code(&mat, r, start + i, (uint8_t)qf);
                    }
                }
            } else {
                float absmax = fabsf(wmin) > fabsf(wmax) ? fabsf(wmin) : fabsf(wmax);
                if (absmax > 0.0f) {
                    scale = absmax / 3.5f;
                    uint16_t s16 = quarry_f32_to_f16(scale);
                    scale = quarry_f16_to_f32(s16);
                    out_scales_f16[sidx] = s16;
                    if (scale > 0.0f) {
                        float inv_s = 1.0f / scale;
                        for (size_t i = 0; i < glen; i++) {
                            float qf = roundf(wrow[start + i] * inv_s + 3.5f);
                            if (!(qf >= 0.0f)) qf = 0.0f; /* NaN too: the cast below is UB on it */
                            if (qf > 7.0f) qf = 7.0f;
                            quarry_bp3_set_code(&mat, r, start + i, (uint8_t)qf);
                        }
                    }
                } else {
                    out_scales_f16[sidx] = 0;
                }
            }
        }
    }
}

void quarry_bp3_dequantize_matrix(const QuarryBp3Matrix *mat, float *out_weights) {
    for (size_t r = 0; r < mat->rows; r++) {
        size_t rt = r / QUARRY_BP3_ROW_TILE;
        size_t rr = r % QUARRY_BP3_ROW_TILE;
        for (size_t g = 0; g < mat->n_groups; g++) {
            size_t start = g * QUARRY_BP3_GROUP_SIZE;
            size_t glen = mat->cols - start;
            if (glen > QUARRY_BP3_GROUP_SIZE) glen = QUARRY_BP3_GROUP_SIZE;

            size_t sidx = (rt * mat->n_groups + g) * QUARRY_BP3_ROW_TILE + rr;
            float s = quarry_f16_to_f32(mat->scales_f16[sidx]);
            float zp = mat->zeros_f16 ? quarry_f16_to_f32(mat->zeros_f16[sidx]) : 3.5f;

            for (size_t i = 0; i < glen; i++) {
                uint8_t code = quarry_bp3_get_code(mat, r, start + i);
                out_weights[r * mat->cols + start + i] = s * ((float)code - zp);
            }
        }
    }
}

float quarry_quantize_act_i8(const float *x,
                             size_t cols,
                             int8_t *out_a_q_padded,
                             int32_t *out_sum_a) {
    const size_t n_groups = quarry_bp3_num_groups(cols);
    const size_t padded_len = n_groups * QUARRY_BP3_GROUP_SIZE;

    float absmax = 0.0f;
    for (size_t i = 0; i < cols; i++) {
        float ax = fabsf(x[i]);
        if (ax > absmax) absmax = ax;
    }

    if (absmax == 0.0f) {
        memset(out_a_q_padded, 0, padded_len);
        memset(out_sum_a, 0, n_groups * sizeof(int32_t));
        return 0.0f;
    }

    float scale = absmax / 127.0f;
    float inv_scale = 127.0f / absmax;

    memset(out_a_q_padded, 0, padded_len);
    for (size_t g = 0; g < n_groups; g++) {
        size_t start = g * QUARRY_BP3_GROUP_SIZE;
        size_t glen = cols - start;
        if (glen > QUARRY_BP3_GROUP_SIZE) glen = QUARRY_BP3_GROUP_SIZE;
        int32_t sum = 0;
        for (size_t i = 0; i < glen; i++) {
            float qf = roundf(x[start + i] * inv_scale);
            if (qf < -127.0f) qf = -127.0f;
            if (qf > 127.0f)  qf = 127.0f;
            int8_t qi = (int8_t)qf;
            out_a_q_padded[start + i] = qi;
            sum += (int32_t)qi;
        }
        out_sum_a[g] = sum;
    }
    return scale;
}

/* int8 with one scale and sum per 64 values (2 per weight group), aq padded to whole groups */
void zinc_quantize_act_g64(const float *restrict x, size_t cols, int8_t *restrict aq, int32_t *restrict sum, float *restrict scale) {
    const size_t na = 2 * quarry_bp3_num_groups(cols);
    memset(aq, 0, na * 64);
    for (size_t g = 0; g < na; g++) {
        size_t s = g * 64, n = s < cols ? cols - s : 0;
        if (n > 64) n = 64;
        float m = 0.0f;
        for (size_t i = 0; i < n; i++) m = fabsf(x[s + i]) > m ? fabsf(x[s + i]) : m;
        int32_t t = 0;
        float inv = m == 0.0f ? 0.0f : 127.0f / m;
        for (size_t i = 0; i < n; i++) {
            float q = roundf(x[s + i] * inv);
            q = q < -127.0f ? -127.0f : q > 127.0f ? 127.0f : q;
            aq[s + i] = (int8_t)q;
            t += (int32_t)q;
        }
        sum[g] = t;
        scale[g] = m / 127.0f;
    }
}

void quarry_fwht_f32_inplace(float *x, size_t n) {
    for (size_t len = 1; len < n; len <<= 1) {
        for (size_t i = 0; i < n; i += (len << 1)) {
            for (size_t j = 0; j < len; j++) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
}

void quarry_fwht_ortho_f32_inplace(float *x, size_t n) {
    quarry_fwht_f32_inplace(x, n);
    float inv_sqrt_n = 1.0f / sqrtf((float)n);
    for (size_t i = 0; i < n; i++) {
        x[i] *= inv_sqrt_n;
    }
}
