#include "ve-kernels.h"

#if defined(__ve__)
#include <velintrin.h>
#else
#include "velintrin-emu.h"
#endif

#define VE_INLINE static inline __attribute__((always_inline))

// lowest field of both lane halves
#define VE_MASK_4 0x0000000f0000000fL
#define VE_MASK_8 0x000000ff000000ffL

// a packed shift takes one count per lane half
#define VE_SHIFT_2(n) ((uint64_t) (n) << 32 | (uint64_t) (n))

VE_INLINE __vr ve_zero(int vl) {
    return _vel_vbrdl_vsl(0, vl);
}

VE_INLINE __vr ve_add4(__vr a, __vr b, __vr c, __vr d, int vl) {
    return _vel_pvfadd_vvvl(_vel_pvfadd_vvvl(a, b, vl), _vel_pvfadd_vvvl(c, d, vl), vl);
}

// unsigned field at bit `shift` of both lane halves, as f32
VE_INLINE __vr ve_field_f32(__vr w, int shift, __vr mask, int vl) {
    if (shift) {
        w = _vel_vsrl_vvsl(w, shift, vl);
    }
    return _vel_pvcvtsw_vvl(_vel_vand_vvvl(w, mask, vl), vl);
}

// signed byte k of both lane halves, as f32
VE_INLINE __vr ve_byte_f32(__vr w, int k, int vl) {
    if (k < 3) {
        w = _vel_pvsll_vvsl(w, VE_SHIFT_2(24 - 8 * k), vl);
    }
    return _vel_pvcvtsw_vvl(_vel_pvsra_vvsl(w, VE_SHIFT_2(24), vl), vl);
}

VE_INLINE void ve_store_rows(__vr acc, float * y, int rows) {
    _vel_vstl_vssl(acc, 8, y, (rows + 1) / 2);
    if (rows > 1) {
        _vel_vstu_vssl(acc, 8, y + 1, rows / 2);
    }
}

// sum of q * x over 32 columns, q are nibbles in 4 words
VE_INLINE __vr ve_dot32_q4(const uint64_t * w, const uint64_t * xx, __vr mask, int vl) {
    __vr acc0, acc1, acc2, acc3;
    {
        const __vr w0 = _vel_vld_vssl(8, w, vl);
        acc0 = _vel_pvfmul_vsvl(xx[0], ve_field_f32(w0, 0, mask, vl), vl);
        acc1 = _vel_pvfmul_vsvl(xx[1], ve_field_f32(w0, 4, mask, vl), vl);
        acc2 = _vel_pvfmul_vsvl(xx[2], ve_field_f32(w0, 8, mask, vl), vl);
        acc3 = _vel_pvfmul_vsvl(xx[3], ve_field_f32(w0, 12, mask, vl), vl);
        acc0 = _vel_pvfmad_vvsvl(acc0, xx[4], ve_field_f32(w0, 16, mask, vl), vl);
        acc1 = _vel_pvfmad_vvsvl(acc1, xx[5], ve_field_f32(w0, 20, mask, vl), vl);
        acc2 = _vel_pvfmad_vvsvl(acc2, xx[6], ve_field_f32(w0, 24, mask, vl), vl);
        acc3 = _vel_pvfmad_vvsvl(acc3, xx[7], ve_field_f32(w0, 28, mask, vl), vl);
    }
    for (int j = 1; j < 4; j++) {
        const __vr       wj = _vel_vld_vssl(8, w + (int64_t) j * vl, vl);
        const uint64_t * xj = xx + 8 * j;
        acc0 = _vel_pvfmad_vvsvl(acc0, xj[0], ve_field_f32(wj, 0, mask, vl), vl);
        acc1 = _vel_pvfmad_vvsvl(acc1, xj[1], ve_field_f32(wj, 4, mask, vl), vl);
        acc2 = _vel_pvfmad_vvsvl(acc2, xj[2], ve_field_f32(wj, 8, mask, vl), vl);
        acc3 = _vel_pvfmad_vvsvl(acc3, xj[3], ve_field_f32(wj, 12, mask, vl), vl);
        acc0 = _vel_pvfmad_vvsvl(acc0, xj[4], ve_field_f32(wj, 16, mask, vl), vl);
        acc1 = _vel_pvfmad_vvsvl(acc1, xj[5], ve_field_f32(wj, 20, mask, vl), vl);
        acc2 = _vel_pvfmad_vvsvl(acc2, xj[6], ve_field_f32(wj, 24, mask, vl), vl);
        acc3 = _vel_pvfmad_vvsvl(acc3, xj[7], ve_field_f32(wj, 28, mask, vl), vl);
    }
    return ve_add4(acc0, acc1, acc2, acc3, vl);
}

// sum of q * x over 32 columns, q are signed bytes in 8 words
VE_INLINE __vr ve_dot32_q8(const uint64_t * w, const uint64_t * xx, int vl) {
    __vr acc0, acc1, acc2, acc3;
    {
        const __vr w0 = _vel_vld_vssl(8, w, vl);
        acc0 = _vel_pvfmul_vsvl(xx[0], ve_byte_f32(w0, 0, vl), vl);
        acc1 = _vel_pvfmul_vsvl(xx[1], ve_byte_f32(w0, 1, vl), vl);
        acc2 = _vel_pvfmul_vsvl(xx[2], ve_byte_f32(w0, 2, vl), vl);
        acc3 = _vel_pvfmul_vsvl(xx[3], ve_byte_f32(w0, 3, vl), vl);
    }
    for (int j = 1; j < 8; j++) {
        const __vr       wj = _vel_vld_vssl(8, w + (int64_t) j * vl, vl);
        const uint64_t * xj = xx + 4 * j;
        acc0 = _vel_pvfmad_vvsvl(acc0, xj[0], ve_byte_f32(wj, 0, vl), vl);
        acc1 = _vel_pvfmad_vvsvl(acc1, xj[1], ve_byte_f32(wj, 1, vl), vl);
        acc2 = _vel_pvfmad_vvsvl(acc2, xj[2], ve_byte_f32(wj, 2, vl), vl);
        acc3 = _vel_pvfmad_vvsvl(acc3, xj[3], ve_byte_f32(wj, 3, vl), vl);
    }
    return ve_add4(acc0, acc1, acc2, acc3, vl);
}

static void ve_matvec_f32(const uint64_t * w, int rows, int64_t n_cols, const uint64_t * xx, float * y) {
    const int vl = (rows + 1) / 2;

    __vr acc0 = ve_zero(vl);
    __vr acc1 = ve_zero(vl);
    __vr acc2 = ve_zero(vl);
    __vr acc3 = ve_zero(vl);

    int64_t c = 0;
    for (; c + 4 <= n_cols; c += 4) {
        const uint64_t * p = w + c * vl;
        acc0 = _vel_pvfmad_vvsvl(acc0, xx[c + 0], _vel_vld_vssl(8, p, vl), vl);
        acc1 = _vel_pvfmad_vvsvl(acc1, xx[c + 1], _vel_vld_vssl(8, p + vl, vl), vl);
        acc2 = _vel_pvfmad_vvsvl(acc2, xx[c + 2], _vel_vld_vssl(8, p + 2 * vl, vl), vl);
        acc3 = _vel_pvfmad_vvsvl(acc3, xx[c + 3], _vel_vld_vssl(8, p + 3 * vl, vl), vl);
    }
    for (; c < n_cols; c++) {
        acc0 = _vel_pvfmad_vvsvl(acc0, xx[c], _vel_vld_vssl(8, w + c * vl, vl), vl);
    }

    ve_store_rows(ve_add4(acc0, acc1, acc2, acc3, vl), y, rows);
}

// a 32 bit load to the upper half gets {row 2i+1, row 2i} as its 16 bit halves
// move row 2i to the top of the lower half, the low 16 bits of each f32 are zero
VE_INLINE __vr ve_load_bf16(const uint32_t * p, __vr mask_lo, __vr mask_hi, int vl) {
    const __vr v  = _vel_vldu_vssl(4, p, vl);
    const __vr lo = _vel_vand_vvvl(_vel_vsrl_vvsl(v, 16, vl), mask_lo, vl);
    return _vel_vor_vvvl(_vel_vand_vvvl(v, mask_hi, vl), lo, vl);
}

static void ve_matvec_bf16(const uint32_t * w, int rows, int64_t n_cols, const uint64_t * xx, float * y) {
    const int vl = (rows + 1) / 2;

    const __vr mask_lo = _vel_vbrdl_vsl(0x00000000ffff0000L, vl);
    const __vr mask_hi = _vel_vbrdl_vsl((long) 0xffff000000000000UL, vl);

    __vr acc0 = ve_zero(vl);
    __vr acc1 = ve_zero(vl);
    __vr acc2 = ve_zero(vl);
    __vr acc3 = ve_zero(vl);

    int64_t c = 0;
    for (; c + 4 <= n_cols; c += 4) {
        const uint32_t * p = w + c * vl;
        acc0 = _vel_pvfmad_vvsvl(acc0, xx[c + 0], ve_load_bf16(p, mask_lo, mask_hi, vl), vl);
        acc1 = _vel_pvfmad_vvsvl(acc1, xx[c + 1], ve_load_bf16(p + vl, mask_lo, mask_hi, vl), vl);
        acc2 = _vel_pvfmad_vvsvl(acc2, xx[c + 2], ve_load_bf16(p + 2 * vl, mask_lo, mask_hi, vl), vl);
        acc3 = _vel_pvfmad_vvsvl(acc3, xx[c + 3], ve_load_bf16(p + 3 * vl, mask_lo, mask_hi, vl), vl);
    }
    for (; c < n_cols; c++) {
        acc0 = _vel_pvfmad_vvsvl(acc0, xx[c], ve_load_bf16(w + c * vl, mask_lo, mask_hi, vl), vl);
    }

    ve_store_rows(ve_add4(acc0, acc1, acc2, acc3, vl), y, rows);
}

// w = d * q
static void ve_matvec_q8_0(const uint64_t * w, int rows, int64_t n_cols, const uint64_t * xx, float * y) {
    const int vl = (rows + 1) / 2;

    __vr acc = ve_zero(vl);

    for (int64_t b = 0; b < n_cols / 32; b++) {
        const uint64_t * p = w + b * GGML_VE_Q8_0_WORDS * vl;

        const __vr d   = _vel_vld_vssl(8, p, vl);
        const __vr dot = ve_dot32_q8(p + vl, xx + 32 * b, vl);

        acc = _vel_pvfmad_vvvvl(acc, d, dot, vl);
    }

    ve_store_rows(acc, y, rows);
}

// w = d * (q - 8)
static void ve_matvec_q4_0(const uint64_t * w, int rows, int64_t n_cols, const uint64_t * xw, float * y) {
    const int vl = (rows + 1) / 2;

    const uint64_t * xx  = xw;
    const uint64_t * nsx = xw + n_cols;

    const __vr mask = _vel_vbrdl_vsl(VE_MASK_4, vl);
    const __vr c8   = _vel_pvcvtsw_vvl(_vel_vbrdl_vsl(0x0000000800000008L, vl), vl);

    __vr acc = ve_zero(vl);

    for (int64_t b = 0; b < n_cols / 32; b++) {
        const uint64_t * p = w + b * GGML_VE_Q4_0_WORDS * vl;

        const __vr d   = _vel_vld_vssl(8, p, vl);
        const __vr dot = ve_dot32_q4(p + vl, xx + 32 * b, mask, vl);

        // sum((q - 8) * x) = sum(q * x) - 8 * sum(x)
        acc = _vel_pvfmad_vvvvl(acc, d, _vel_pvfmad_vvsvl(dot, nsx[b], c8, vl), vl);
    }

    ve_store_rows(acc, y, rows);
}

// w = d * sc * q - dmin * m, sc and m are per 32 columns
static void ve_matvec_q4_k(const uint64_t * w, int rows, int64_t n_cols, const uint64_t * xw, float * y) {
    const int vl = (rows + 1) / 2;

    const uint64_t * xx  = xw;
    const uint64_t * nsx = xw + n_cols;

    const __vr mask4 = _vel_vbrdl_vsl(VE_MASK_4, vl);
    const __vr mask8 = _vel_vbrdl_vsl(VE_MASK_8, vl);

    __vr acc = ve_zero(vl);

    for (int64_t s = 0; s < n_cols / 256; s++) {
        const uint64_t * p = w + s * GGML_VE_Q4_K_WORDS * vl;

        const __vr d    = _vel_vld_vssl(8, p, vl);
        const __vr dmin = _vel_vld_vssl(8, p + vl, vl);

        for (int u = 0; u < 2; u++) {
            const __vr sc = _vel_vld_vssl(8, p + (2 + u) * vl, vl);
            const __vr mn = _vel_vld_vssl(8, p + (4 + u) * vl, vl);

            for (int k = 0; k < 4; k++) {
                const int b = 4 * u + k;

                const __vr scale = _vel_pvfmul_vvvl(d, ve_field_f32(sc, 8 * k, mask8, vl), vl);
                const __vr min   = _vel_pvfmul_vvvl(dmin, ve_field_f32(mn, 8 * k, mask8, vl), vl);
                const __vr dot   = ve_dot32_q4(p + (6 + 4 * b) * vl, xx + 256 * s + 32 * b, mask4, vl);

                acc = _vel_pvfmad_vvvvl(acc, scale, dot, vl);
                acc = _vel_pvfmad_vvsvl(acc, nsx[8 * s + b], min, vl);
            }
        }
    }

    ve_store_rows(acc, y, rows);
}

void ggml_ve_matvec_groups(enum ggml_ve_fmt fmt, const void * w, int64_t n_rows, int64_t n_cols, const uint64_t * xw, float * y, int64_t g0, int64_t g1) {
    for (int64_t g = g0; g < g1; g++) {
        const int    rows = ggml_ve_group_rows(n_rows, g);
        const void * wg   = (const char *) w + ggml_ve_group_offset(fmt, n_cols, g);
        float *      yg   = y + g * GGML_VE_GROUP_ROWS;

        switch (fmt) {
            case GGML_VE_FMT_F32:  ve_matvec_f32 ((const uint64_t *) wg, rows, n_cols, xw, yg); break;
            case GGML_VE_FMT_BF16: ve_matvec_bf16((const uint32_t *) wg, rows, n_cols, xw, yg); break;
            case GGML_VE_FMT_Q8_0: ve_matvec_q8_0((const uint64_t *) wg, rows, n_cols, xw, yg); break;
            case GGML_VE_FMT_Q4_0: ve_matvec_q4_0((const uint64_t *) wg, rows, n_cols, xw, yg); break;
            case GGML_VE_FMT_Q4_K: ve_matvec_q4_k((const uint64_t *) wg, rows, n_cols, xw, yg); break;
        }
    }
}
