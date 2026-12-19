#include "ve-repack.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#include <string.h>

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "the VE layouts are little endian"
#endif

int ggml_ve_fmt_from_type(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  return GGML_VE_FMT_F32;
        case GGML_TYPE_BF16: return GGML_VE_FMT_BF16;
        case GGML_TYPE_Q8_0: return GGML_VE_FMT_Q8_0;
        case GGML_TYPE_Q4_0: return GGML_VE_FMT_Q4_0;
        case GGML_TYPE_Q4_K: return GGML_VE_FMT_Q4_K;
        default:             return -1;
    }
}

static inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        *m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}

// row r of a group is in lane r/2, half r&1
// returns the 4 bytes of that half in word `item` of the lane
static inline uint8_t * ve_half(uint8_t * dst, int vl, int64_t item, int r) {
    return dst + 8 * (item * vl + r / 2) + 4 * (r & 1);
}

static inline void ve_set_f32(uint8_t * dst, int vl, int64_t item, int r, float v) {
    memcpy(ve_half(dst, vl, item, r), &v, sizeof(v));
}

static void repack_row_f32(const float * src, int64_t n_cols, uint8_t * dst, int vl, int r) {
    for (int64_t c = 0; c < n_cols; c++) {
        ve_set_f32(dst, vl, c, r, src[c]);
    }
}

static void repack_row_bf16(const ggml_bf16_t * src, int64_t n_cols, uint8_t * dst, int vl, int r) {
    uint16_t * out = (uint16_t *) dst;
    for (int64_t c = 0; c < n_cols; c++) {
        out[2 * c * vl + r] = src[c].bits;
    }
}

static void repack_row_q8_0(const block_q8_0 * src, int64_t n_cols, uint8_t * dst, int vl, int r) {
    for (int64_t b = 0; b < n_cols / QK8_0; b++) {
        const int64_t item = b * GGML_VE_Q8_0_WORDS;

        ve_set_f32(dst, vl, item, r, ggml_fp16_to_fp32(src[b].d));
        for (int j = 0; j < 8; j++) {
            memcpy(ve_half(dst, vl, item + 1 + j, r), src[b].qs + 4 * j, 4);
        }
    }
}

// pack 8 nibbles, lowest column in the lowest bits
static inline void ve_set_nibbles(uint8_t * out, const uint8_t * q) {
    for (int i = 0; i < 4; i++) {
        out[i] = q[2 * i] | (q[2 * i + 1] << 4);
    }
}

static void repack_row_q4_0(const block_q4_0 * src, int64_t n_cols, uint8_t * dst, int vl, int r) {
    for (int64_t b = 0; b < n_cols / QK4_0; b++) {
        const int64_t item = b * GGML_VE_Q4_0_WORDS;

        uint8_t q[QK4_0];
        for (int j = 0; j < QK4_0 / 2; j++) {
            q[j]             = src[b].qs[j] & 0x0F;
            q[j + QK4_0 / 2] = src[b].qs[j] >> 4;
        }

        ve_set_f32(dst, vl, item, r, ggml_fp16_to_fp32(src[b].d));
        for (int j = 0; j < 4; j++) {
            ve_set_nibbles(ve_half(dst, vl, item + 1 + j, r), q + 8 * j);
        }
    }
}

static void repack_row_q4_k(const block_q4_K * src, int64_t n_cols, uint8_t * dst, int vl, int r) {
    for (int64_t s = 0; s < n_cols / QK_K; s++) {
        const int64_t item = s * GGML_VE_Q4_K_WORDS;

        ve_set_f32(dst, vl, item + 0, r, ggml_fp16_to_fp32(src[s].d));
        ve_set_f32(dst, vl, item + 1, r, ggml_fp16_to_fp32(src[s].dmin));

        for (int b = 0; b < 8; b++) {
            uint8_t sc, m;
            get_scale_min_k4(b, src[s].scales, &sc, &m);
            ve_half(dst, vl, item + 2 + b / 4, r)[b % 4] = sc;
            ve_half(dst, vl, item + 4 + b / 4, r)[b % 4] = m;

            // sub-blocks 2p and 2p+1 share 32 bytes: low and high nibbles
            const uint8_t * qs = src[s].qs + 32 * (b / 2);
            uint8_t q[32];
            for (int l = 0; l < 32; l++) {
                q[l] = (b & 1) ? qs[l] >> 4 : qs[l] & 0x0F;
            }
            for (int j = 0; j < 4; j++) {
                ve_set_nibbles(ve_half(dst, vl, item + 6 + 4 * b + j, r), q + 8 * j);
            }
        }
    }
}

bool ggml_ve_repack_groups(enum ggml_type type, const void * src, int64_t n_rows, int64_t n_cols, void * dst, int64_t g0, int64_t g1) {
    const int fmt = ggml_ve_fmt_from_type(type);
    if (fmt < 0) {
        return false;
    }

    const size_t lane_size = ggml_ve_lane_size((enum ggml_ve_fmt) fmt, n_cols);
    if (lane_size == 0) {
        return false;
    }

    const size_t row_size = ggml_row_size(type, n_cols);

    for (int64_t g = g0; g < g1; g++) {
        const int rows = ggml_ve_group_rows(n_rows, g);
        const int vl   = (rows + 1) / 2;

        uint8_t * dst_g = (uint8_t *) dst + ggml_ve_group_offset((enum ggml_ve_fmt) fmt, n_cols, g);

        // also clears the missing last row
        memset(dst_g, 0, vl * lane_size);

        for (int r = 0; r < rows; r++) {
            const void * src_r = (const uint8_t *) src + (g * GGML_VE_GROUP_ROWS + r) * row_size;

            switch (fmt) {
                case GGML_VE_FMT_F32:  repack_row_f32 ((const float *)       src_r, n_cols, dst_g, vl, r); break;
                case GGML_VE_FMT_BF16: repack_row_bf16((const ggml_bf16_t *) src_r, n_cols, dst_g, vl, r); break;
                case GGML_VE_FMT_Q8_0: repack_row_q8_0((const block_q8_0 *)  src_r, n_cols, dst_g, vl, r); break;
                case GGML_VE_FMT_Q4_0: repack_row_q4_0((const block_q4_0 *)  src_r, n_cols, dst_g, vl, r); break;
                case GGML_VE_FMT_Q4_K: repack_row_q4_k((const block_q4_K *)  src_r, n_cols, dst_g, vl, r); break;
            }
        }
    }

    return true;
}

bool ggml_ve_repack(enum ggml_type type, const void * src, int64_t n_rows, int64_t n_cols, void * dst) {
    return ggml_ve_repack_groups(type, src, n_rows, n_cols, dst, 0, ggml_ve_n_groups(n_rows));
}
