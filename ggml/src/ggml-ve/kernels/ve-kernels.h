#pragma once

// Kernels that run on the Vector Engine. No dependency on ggml, see ve-layout.h for the weight layouts.

#include "../ve-layout.h"

#ifdef __cplusplus
extern "C" {
#endif

// fill the input vector workspace, xw has ggml_ve_x_words(n_cols) words
void ggml_ve_x_prep(const float * x, int64_t n_cols, uint64_t * xw);

// y[r] = dot(W[r, :], x) for the rows of groups [g0, g1)
// w is 8 byte aligned and has the layout of fmt, xw is filled by ggml_ve_x_prep
void ggml_ve_matvec_groups(enum ggml_ve_fmt fmt, const void * w, int64_t n_rows, int64_t n_cols, const uint64_t * xw, float * y, int64_t g0, int64_t g1);

// y = W x, the groups run in parallel when built with OpenMP
void ggml_ve_matvec(enum ggml_ve_fmt fmt, const void * w, int64_t n_rows, int64_t n_cols, const float * x, uint64_t * xw, float * y);

#ifdef __cplusplus
}
#endif
