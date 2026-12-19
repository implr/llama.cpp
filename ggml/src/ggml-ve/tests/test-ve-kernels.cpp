// Tests the VE layouts and kernels on the host: repack a ggml tensor, run the kernel on emulated VE intrinsics, compare with the dequantized weights.

#include "ggml.h"

#include "kernels/ve-kernels.h"
#include "ve-repack.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

// also catches writes after the end: the VE needs 8 byte alignment for the weights
template <typename T> struct aligned_buf {
    T *    data;
    size_t n;

    explicit aligned_buf(size_t n) : n(n) {
        const size_t size = ((n + 1) * sizeof(T) + 63) / 64 * 64;
        data = (T *) aligned_alloc(64, size);
        memset(data, 0xA5, size);
    }
    ~aligned_buf() { free(data); }

    bool guard_ok() const {
        const uint8_t * p = (const uint8_t *) (data + n);
        for (size_t i = 0; i < sizeof(T); i++) {
            if (p[i] != 0xA5) {
                return false;
            }
        }
        return true;
    }
};

static bool test_matvec(ggml_type type, int64_t n_rows, int64_t n_cols, std::mt19937 & rng) {
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> w(n_rows * n_cols);
    std::vector<float> x(n_cols);
    for (auto & v : w) {
        v = 0.05f * dist(rng);
    }
    for (auto & v : x) {
        v = dist(rng);
    }

    // tensor data as ggml stores it
    const size_t         row_size = ggml_row_size(type, n_cols);
    std::vector<uint8_t> data(n_rows * row_size);
    if (type == GGML_TYPE_F32) {
        memcpy(data.data(), w.data(), data.size());
    } else if (type == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row(w.data(), (ggml_bf16_t *) data.data(), n_rows * n_cols);
    } else {
        const size_t size = ggml_quantize_chunk(type, w.data(), data.data(), 0, n_rows, n_cols, nullptr);
        if (size != data.size()) {
            printf("  quantize: got %zu bytes, expected %zu\n", size, data.size());
            return false;
        }
    }

    const ggml_ve_fmt fmt = (ggml_ve_fmt) ggml_ve_fmt_from_type(type);

    aligned_buf<uint8_t> w_ve(ggml_ve_size(fmt, n_rows, n_cols));
    if (!ggml_ve_repack(type, data.data(), n_rows, n_cols, w_ve.data)) {
        printf("  repack failed\n");
        return false;
    }

    aligned_buf<uint64_t> xw(ggml_ve_x_words(n_cols));
    aligned_buf<float>    y(n_rows);
    ggml_ve_matvec(fmt, w_ve.data, n_rows, n_cols, x.data(), xw.data, y.data);

    if (!w_ve.guard_ok() || !xw.guard_ok() || !y.guard_ok()) {
        printf("  write after the end of a buffer\n");
        return false;
    }

    const auto *       traits = ggml_get_type_traits(type);
    std::vector<float> w_row(n_cols);
    double             max_err = 0.0;
    for (int64_t r = 0; r < n_rows; r++) {
        const uint8_t * src = data.data() + r * row_size;
        if (type == GGML_TYPE_F32) {
            memcpy(w_row.data(), src, n_cols * sizeof(float));
        } else {
            traits->to_float(src, w_row.data(), n_cols);
        }

        double ref = 0.0;
        double mag = 0.0;
        for (int64_t c = 0; c < n_cols; c++) {
            ref += (double) w_row[c] * x[c];
            mag += std::fabs((double) w_row[c] * x[c]);
        }

        // the kernels sum in f32 and in a different order
        const double err = std::fabs(y.data[r] - ref) / (mag + 1e-30);
        if (!(err <= max_err)) {
            max_err = err;
        }
    }

    const bool ok = max_err < 2e-5;
    printf("  %-5s %5lld x %-5lld max rel err %.2e %s\n", ggml_type_name(type), (long long) n_rows, (long long) n_cols, max_err, ok ? "ok" : "FAILED");
    return ok;
}

int main() {
    std::mt19937 rng(1234);

    // rows: 1 lane half, odd counts, group limits (512 rows) and several groups
    const int64_t rows[] = { 1, 2, 3, 511, 512, 513, 1030, 1536 };

    struct {
        ggml_type            type;
        std::vector<int64_t> cols;
    } const cases[] = {
        { GGML_TYPE_F32,  { 1, 5, 64, 1000 } },
        { GGML_TYPE_BF16, { 1, 5, 64, 1000 } },
        { GGML_TYPE_Q8_0, { 32, 96, 1024 } },
        { GGML_TYPE_Q4_0, { 32, 96, 1024 } },
        { GGML_TYPE_Q4_K, { 256, 768, 1024 } },
    };

    bool ok = true;
    for (const auto & c : cases) {
        for (int64_t n_cols : c.cols) {
            for (int64_t n_rows : rows) {
                ok = test_matvec(c.type, n_rows, n_cols, rng) && ok;
            }
        }
    }

    // sizes the layouts cannot hold
    ok = ok && ggml_ve_lane_size(GGML_VE_FMT_Q4_0, 48) == 0 && ggml_ve_lane_size(GGML_VE_FMT_Q4_K, 32) == 0;
    ok = ok && ggml_ve_fmt_from_type(GGML_TYPE_Q6_K) < 0;

    printf("%s\n", ok ? "all tests passed" : "FAILED");
    return ok ? 0 : 1;
}
