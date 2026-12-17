#include "quant_q4.h"
#include "quant_bp3.h"

#include <math.h>
#include <string.h>

static inline void q4_set_code(uint8_t *nibbles, size_t n_groups, size_t r, size_t c, uint8_t code) {
    size_t rt = r / 8, rr = r % 8;
    size_t g = c / 128, gc = c % 128;
    size_t step = gc >> 3, sub = gc & 7;
    uint8_t *p = nibbles + (rt * n_groups + g) * ZINC_Q4_TILE_BYTES + step * 32 + rr * 4 + (sub >> 1);
    code &= 0x0Fu;
    if ((sub & 1) == 0) *p = (uint8_t)((*p & 0xF0u) | code);
    else                *p = (uint8_t)((*p & 0x0Fu) | (code << 4));
}

void zinc_q4_quantize_matrix(const float *w, size_t rows, size_t cols, bool asym,
                              uint8_t *out_nibbles, uint16_t *out_scales, uint16_t *out_zeros) {
    const size_t ng = zinc_q4_num_groups(cols);
    memset(out_nibbles, 0, zinc_q4_data_bytes(rows, cols));
    memset(out_scales, 0, zinc_q4_scales_count(rows, cols) * sizeof(uint16_t));
    if (asym && out_zeros) memset(out_zeros, 0, zinc_q4_scales_count(rows, cols) * sizeof(uint16_t));

    for (size_t r = 0; r < rows; r++) {
        const float *wrow = w + r * cols;
        size_t rt = r / 8, rr = r % 8;
        for (size_t g = 0; g < ng; g++) {
            size_t start = g * 128;
            size_t glen = cols - start;
            if (glen > 128) glen = 128;

            float wmin = wrow[start], wmax = wrow[start];
            for (size_t i = 1; i < glen; i++) {
                if (wrow[start + i] < wmin) wmin = wrow[start + i];
                if (wrow[start + i] > wmax) wmax = wrow[start + i];
            }

            size_t si = (rt * ng + g) * 8 + rr;
            if (asym) {
                float span = wmax - wmin;
                if (span <= 0.0f) continue;
                uint16_t s16 = quarry_f32_to_f16(span / 15.0f);
                float scale = quarry_f16_to_f32(s16);
                if (scale <= 0.0f) continue;
                uint16_t z16 = quarry_f32_to_f16(-wmin / scale);
                float zp = quarry_f16_to_f32(z16);
                out_scales[si] = s16;
                if (out_zeros) out_zeros[si] = z16;
                float inv = 1.0f / scale;
                for (size_t i = 0; i < glen; i++) {
                    float qf = roundf(wrow[start + i] * inv + zp);
                    if (!(qf >= 0.0f)) qf = 0.0f; /* NaN too: the cast below is UB on it */
                    if (qf > 15.0f) qf = 15.0f;
                    q4_set_code(out_nibbles, ng, r, start + i, (uint8_t)qf);
                }
            } else {
                float amax = fabsf(wmin) > fabsf(wmax) ? fabsf(wmin) : fabsf(wmax);
                if (amax <= 0.0f) continue;
                uint16_t s16 = quarry_f32_to_f16(amax / 7.5f);
                float scale = quarry_f16_to_f32(s16);
                if (scale <= 0.0f) continue;
                out_scales[si] = s16;
                float inv = 1.0f / scale;
                for (size_t i = 0; i < glen; i++) {
                    float qf = roundf(wrow[start + i] * inv + 7.5f);
                    if (!(qf >= 0.0f)) qf = 0.0f; /* NaN too: the cast below is UB on it */
                    if (qf > 15.0f) qf = 15.0f;
                    q4_set_code(out_nibbles, ng, r, start + i, (uint8_t)qf);
                }
            }
        }
    }
}
