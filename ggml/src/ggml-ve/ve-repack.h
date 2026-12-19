#pragma once

// Host side: convert ggml tensor data to the Vector Engine layouts of ve-layout.h

#include "ggml.h"
#include "ve-layout.h"

#ifdef __cplusplus
extern "C" {
#endif

// VE layout for a ggml type, -1 if there is none
int ggml_ve_fmt_from_type(enum ggml_type type);

// convert the rows of groups [g0, g1), groups do not overlap in dst so callers can run ranges in parallel
// src: n_rows rows of n_cols values, as in a ggml tensor
// dst: ggml_ve_size() bytes
// returns false if the type or n_cols is not supported
bool ggml_ve_repack_groups(enum ggml_type type, const void * src, int64_t n_rows, int64_t n_cols, void * dst, int64_t g0, int64_t g1);

bool ggml_ve_repack(enum ggml_type type, const void * src, int64_t n_rows, int64_t n_cols, void * dst);

#ifdef __cplusplus
}
#endif
