// Times the VE kernels on random weights. No dependency on ggml.
//
// Build for the VE and run on a Vector Engine:
//   clang --target=ve-linux -O3 -fPIC -ffreestanding -c kernels/ve-kernels.c
//   ncc -O3 -fopenmp -I. tests/bench-ve-kernels.c kernels/ve-dispatch.c ve-kernels.o -o bench-ve-kernels
//   ./bench-ve-kernels [n_rows] [n_cols] [n_iter]

#include "kernels/ve-kernels.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + 1e-9 * (double) ts.tv_nsec;
}

static uint64_t rng_state = 88172645463325252ULL;

static uint64_t rng_u64(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}

// in [-1, 1)
static float rng_f32(void) {
    return (float) (rng_u64() >> 40) * (1.0f / 8388608.0f) - 1.0f;
}

static uint64_t pack_f32(float lo, float hi) {
    uint32_t u[2];
    memcpy(&u[0], &lo, 4);
    memcpy(&u[1], &hi, 4);
    return (uint64_t) u[1] << 32 | u[0];
}

// random quants, constant scales: the values do not change the timing
static void fill(enum ggml_ve_fmt fmt, void * w, int64_t n_rows, int64_t n_cols) {
    const uint64_t scale = pack_f32(1.0f / 64, 1.0f / 64);

    for (int64_t g = 0; g < ggml_ve_n_groups(n_rows); g++) {
        const int64_t vl      = (ggml_ve_group_rows(n_rows, g) + 1) / 2;
        const int64_t n_words = vl * (int64_t) ggml_ve_lane_size(fmt, n_cols) / 8;
        uint64_t *    p       = (uint64_t *) ((char *) w + ggml_ve_group_offset(fmt, n_cols, g));

        if (fmt == GGML_VE_FMT_F32) {
            for (int64_t i = 0; i < n_words; i++) {
                p[i] = pack_f32(rng_f32(), rng_f32());
            }
            continue;
        }
        if (fmt == GGML_VE_FMT_BF16) {
            // bf16 is the upper 16 bits of an f32
            uint16_t * q = (uint16_t *) p;
            for (int64_t i = 0; i < 2 * vl * n_cols; i++) {
                q[i] = (uint16_t) (pack_f32(rng_f32(), 0.0f) >> 16);
            }
            continue;
        }

        for (int64_t i = 0; i < n_words; i++) {
            p[i] = rng_u64();
        }

        // scale words, see ve-layout.h
        const int64_t block_words = fmt == GGML_VE_FMT_Q8_0 ? GGML_VE_Q8_0_WORDS : fmt == GGML_VE_FMT_Q4_0 ? GGML_VE_Q4_0_WORDS : GGML_VE_Q4_K_WORDS;
        const int64_t scale_words = fmt == GGML_VE_FMT_Q4_K ? 2 : 1;
        for (int64_t i = 0; i < n_words; i++) {
            if (i / vl % block_words < scale_words) {
                p[i] = scale;
            }
        }
    }
}

int main(int argc, char ** argv) {
    const int64_t n_rows = argc > 1 ? atoll(argv[1]) : 4096;
    const int64_t n_cols = argc > 2 ? atoll(argv[2]) : 4096;
    const int     n_iter = argc > 3 ? atoi(argv[3]) : 20;

    static const struct {
        enum ggml_ve_fmt fmt;
        const char *     name;
    } fmts[] = {
        { GGML_VE_FMT_F32,  "f32"  },
        { GGML_VE_FMT_BF16, "bf16" },
        { GGML_VE_FMT_Q8_0, "q8_0" },
        { GGML_VE_FMT_Q4_0, "q4_0" },
        { GGML_VE_FMT_Q4_K, "q4_k" },
    };

    float *    x  = malloc(n_cols * sizeof(float));
    float *    y  = malloc(n_rows * sizeof(float));
    uint64_t * xw = malloc(ggml_ve_x_words(n_cols) * sizeof(uint64_t));
    for (int64_t c = 0; c < n_cols; c++) {
        x[c] = rng_f32();
    }

    printf("%lld rows, %lld cols, %d iterations\n", (long long) n_rows, (long long) n_cols, n_iter);
    printf("%-5s %10s %12s %14s %10s\n", "fmt", "MiB", "ms/matvec", "Gweights/s", "GB/s");

    for (size_t i = 0; i < sizeof(fmts) / sizeof(fmts[0]); i++) {
        const size_t size = ggml_ve_size(fmts[i].fmt, n_rows, n_cols);
        if (size == 0) {
            printf("%-5s skipped: n_cols is not a multiple of the block size\n", fmts[i].name);
            continue;
        }

        void * w = NULL;
        if (posix_memalign(&w, 64, size) != 0) {
            printf("%-5s skipped: out of memory\n", fmts[i].name);
            continue;
        }
        fill(fmts[i].fmt, w, n_rows, n_cols);

        // first run is not timed
        ggml_ve_matvec(fmts[i].fmt, w, n_rows, n_cols, x, xw, y);

        const double t0 = now_s();
        for (int it = 0; it < n_iter; it++) {
            ggml_ve_matvec(fmts[i].fmt, w, n_rows, n_cols, x, xw, y);
        }
        const double t = (now_s() - t0) / n_iter;

        double sum = 0.0;
        for (int64_t r = 0; r < n_rows; r++) {
            sum += (double) y[r];
        }

        printf("%-5s %10.1f %12.3f %14.3f %10.2f   (sum %g)\n", fmts[i].name, (double) size / (1024.0 * 1024.0), 1e3 * t,
               1e-9 * (double) n_rows * (double) n_cols / t, 1e-9 * (double) size / t, sum);

        free(w);
    }

    free(x);
    free(y);
    free(xw);
    return 0;
}
