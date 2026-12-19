#pragma once

// Weight layouts for the NEC Vector Engine (VE) kernels
//
// A weight matrix has n_rows outputs and n_cols inputs. The kernels add W[:, c] * x[c] one column at a time, so the layout is column-major:
// - a vector lane holds 2 rows: row 2i in bits 0..31 and row 2i+1 in bits 32..63 (packed mode)
// - a group is up to 512 consecutive rows, this fills one vector register
// - the data of a group is contiguous, each item is stored for all lanes of the group before the next item
// - a missing last row is stored as zeros
//
// VE vector loads fault if address or stride is not a multiple of 8 (4 for 32 bit loads), so an item is one 64 bit word per lane (32 bit for BF16).
//
// F32:  per column: {f32 row 2i, f32 row 2i+1}
// BF16: per column: {bf16 row 2i, bf16 row 2i+1}
// Q8_0: per 32 columns: scale word, 8 quant words. quant word j holds columns 4j..4j+3, one byte each
// Q4_0: per 32 columns: scale word, 4 quant words. quant word j holds columns 8j..8j+7, one nibble each
// Q4_K: per 256 columns: d word, dmin word, 2 scale words, 2 min words, 32 quant words
//       scale and min word u hold sub-blocks 4u..4u+3, one byte each
//       quant word 4b+j holds columns 32b+8j..32b+8j+7, one nibble each
// scale, d and dmin words are {f32 row 2i, f32 row 2i+1}
// bytes and nibbles of row 2i are in bits 0..31, of row 2i+1 in bits 32..63, lowest column in the lowest bits

#include <stddef.h>
#include <stdint.h>

enum ggml_ve_fmt {
    GGML_VE_FMT_F32  = 0,
    GGML_VE_FMT_BF16 = 1,
    GGML_VE_FMT_Q8_0 = 2,
    GGML_VE_FMT_Q4_0 = 3,
    GGML_VE_FMT_Q4_K = 4,
};

#define GGML_VE_GROUP_ROWS  512
#define GGML_VE_GROUP_LANES 256

// 64 bit words per lane
#define GGML_VE_Q8_0_WORDS 9  // per 32 columns
#define GGML_VE_Q4_0_WORDS 5  // per 32 columns
#define GGML_VE_Q4_K_WORDS 38 // per 256 columns

static inline int64_t ggml_ve_n_groups(int64_t n_rows) {
    return (n_rows + GGML_VE_GROUP_ROWS - 1) / GGML_VE_GROUP_ROWS;
}

static inline int ggml_ve_group_rows(int64_t n_rows, int64_t g) {
    const int64_t rem = n_rows - g * GGML_VE_GROUP_ROWS;
    return rem < GGML_VE_GROUP_ROWS ? (int) rem : GGML_VE_GROUP_ROWS;
}

// bytes per lane for all columns, 0 if the format cannot hold n_cols
static inline size_t ggml_ve_lane_size(enum ggml_ve_fmt fmt, int64_t n_cols) {
    switch (fmt) {
        case GGML_VE_FMT_F32:  return (size_t) n_cols * 8;
        case GGML_VE_FMT_BF16: return (size_t) n_cols * 4;
        case GGML_VE_FMT_Q8_0: return n_cols % 32 ? 0 : (size_t) (n_cols / 32) * GGML_VE_Q8_0_WORDS * 8;
        case GGML_VE_FMT_Q4_0: return n_cols % 32 ? 0 : (size_t) (n_cols / 32) * GGML_VE_Q4_0_WORDS * 8;
        case GGML_VE_FMT_Q4_K: return n_cols % 256 ? 0 : (size_t) (n_cols / 256) * GGML_VE_Q4_K_WORDS * 8;
    }
    return 0;
}

static inline size_t ggml_ve_group_offset(enum ggml_ve_fmt fmt, int64_t n_cols, int64_t g) {
    return (size_t) g * GGML_VE_GROUP_LANES * ggml_ve_lane_size(fmt, n_cols);
}

static inline size_t ggml_ve_size(enum ggml_ve_fmt fmt, int64_t n_rows, int64_t n_cols) {
    const int64_t n_lanes = (n_rows / GGML_VE_GROUP_ROWS) * GGML_VE_GROUP_LANES + (n_rows % GGML_VE_GROUP_ROWS + 1) / 2;
    return (size_t) n_lanes * ggml_ve_lane_size(fmt, n_cols);
}

// input vector workspace: n_cols words {x[c], x[c]}, then n_cols/32 words {-s, -s}, s = sum of x over 32 columns
static inline size_t ggml_ve_x_words(int64_t n_cols) {
    return (size_t) (n_cols + n_cols / 32);
}
