#include "ve-kernels.h"

// no vector intrinsics in this file: build it with the compiler that provides the OpenMP runtime

static uint64_t ve_pack_f32(float v) {
    union {
        float    f;
        uint32_t u;
    } bits;
    bits.f = v;
    return (uint64_t) bits.u << 32 | bits.u;
}

void ggml_ve_x_prep(const float * x, int64_t n_cols, uint64_t * xw) {
    for (int64_t c = 0; c < n_cols; c++) {
        xw[c] = ve_pack_f32(x[c]);
    }
    for (int64_t b = 0; b < n_cols / 32; b++) {
        double sum = 0.0;
        for (int c = 0; c < 32; c++) {
            sum += (double) x[32 * b + c];
        }
        xw[n_cols + b] = ve_pack_f32((float) -sum);
    }
}

void ggml_ve_matvec(enum ggml_ve_fmt fmt, const void * w, int64_t n_rows, int64_t n_cols, const float * x, uint64_t * xw, float * y) {
    ggml_ve_x_prep(x, n_cols, xw);

    const int64_t n_groups = ggml_ve_n_groups(n_rows);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int64_t g = 0; g < n_groups; g++) {
        ggml_ve_matvec_groups(fmt, w, n_rows, n_cols, xw, y, g, g + 1);
    }
}
