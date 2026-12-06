#include "gemm.h"
#include "soc_swiglu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <limits>

static void run_test_kernel(const soc_gemm_word *q, const uint16_t *s,
        const uint8_t *x, float *y, uint32_t m, uint32_t nb, uint32_t n, uint32_t &status) {
#if SOC_GEMM_BLOCK64
    if (!m || !nb) {
        soc_gemm_hw(q, s, x, y, m, nb, n | SOC_GEMM_BLOCK64_FLAG, status, q, s);
        return;
    }
    size_t chunks = ((size_t)nb + 31) / 32;
    size_t half = (((size_t)m + 15) / 16) * chunks * 256;
    std::vector<soc_gemm_word> split_q(std::max<size_t>(2 * half, 2 * 4864), 0);
    std::vector<uint16_t> split_s(std::max<size_t>(2 * half, 2 * 2432), 0);
    for (uint32_t row = 0; row < m; ++row) {
        for (uint32_t block = 0; block < nb; ++block) {
            size_t i = ((size_t)(block % 32) / 16) * half +
                       (((size_t)row / 16) * chunks + block / 32) * 256 +
                       (row % 16) * 16 + block % 16;
            split_q[i] = q[(size_t)row * nb + block];
            split_s[i] = s[(size_t)row * nb + block];
        }
    }
    soc_gemm_hw(split_q.data(), split_s.data(), x, y, m, nb,
                n | SOC_GEMM_BLOCK64_FLAG, status,
                split_q.data() + half, split_s.data() + half);
#else
    soc_gemm_hw(q, s, x, y, m, nb, n, status);
#endif
}

static uint32_t rng_state = 0x12345678u;
static int failures = 0;
#if SOC_GEMM_BLOCK64
static double max_reorder_abs = 0, max_reorder_normalized = 0, max_fused_reorder_abs = 0;
static double max_fused_scaled_error = 0;
static size_t reordered_values = 0;
#endif

// Vitis co-simulation copies the complete depth declared for every m_axi
// pointer, even when a particular test shape uses fewer elements. Keep these
// values synchronized with build_hls.tcl so the instrumented C testbench never
// reads or writes beyond a host allocation.
enum {
    TB_WEIGHTS_DEPTH = 4864,
    TB_SCALES_DEPTH = 2432,
    TB_ACTIVATION_DEPTH = 41344,
    TB_OUTPUT_DEPTH = 1122,
};

static uint32_t random_u32() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static float half_to_float_ref(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = ((uint32_t)h >> 10) & 0x1fu;
    uint32_t frac = (uint32_t)h & 0x03ffu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            int shift = 0;
            while ((frac & 0x0400u) == 0) {
                frac <<= 1;
                ++shift;
            }
            frac &= 0x03ffu;
            bits = sign | ((uint32_t)(113 - shift) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

static uint32_t float_bits(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static int32_t signed_byte(uint8_t value) {
    return value < 128 ? (int32_t)value : (int32_t)value - 256;
}

static soc_gemm_word pack_16(const uint8_t *bytes) {
    soc_gemm_word word = 0;
    for (int j = 0; j < 16; ++j) {
        word |= soc_gemm_word(bytes[j]) << (8 * j);
    }
    return word;
}

static soc_gemm_word pack_q4_0(const uint8_t *values) {
    uint8_t packed[16];
    for (int j = 0; j < 16; ++j) {
        packed[j] = (uint8_t)((values[j] & 0x0fu) |
                              ((values[j + 16] & 0x0fu) << 4));
    }
    return pack_16(packed);
}

static void put_half(uint8_t *dst, uint16_t value) {
    dst[0] = (uint8_t)value;
    dst[1] = (uint8_t)(value >> 8);
}

static void run_shape(uint32_t m, uint32_t nb, uint32_t n, bool fused = false) {
    const uint32_t weight_type = SOC_GEMM_WEIGHT_BITS;
    static const uint16_t scales[] = {
        0x0001, 0x0400, 0x3000, 0x3800, 0x3c00, 0x4000, 0xb800
    };
    const float canary = -9876.5f;
    size_t blocks = (size_t)m * nb;
    std::vector<soc_gemm_word> w_quants(
        std::max<size_t>(blocks * 2, TB_WEIGHTS_DEPTH));
    std::vector<uint16_t> w_scales(
        std::max<size_t>(blocks, TB_SCALES_DEPTH));
    // Q8_0 stores raw signed bytes. Q4_0 stores decoded unsigned nibbles here;
    // pack_q4_0 applies the GGML low-half/high-half nibble layout.
    std::vector<uint8_t> w_values(blocks * 32);
    std::vector<uint8_t> x_native(
        std::max<size_t>((size_t)n * nb * 34, TB_ACTIVATION_DEPTH));
    std::vector<float> expected((size_t)n * m);
    // output.data() + 1 is passed to the DUT, so reserve the declared depth
    // between the two canaries.
    std::vector<float> output(
        std::max<size_t>((size_t)n * m, TB_OUTPUT_DEPTH) + 2, canary);

    for (size_t block = 0; block < blocks; ++block) {
        w_scales[block] = scales[random_u32() %
                                 (sizeof(scales) / sizeof(scales[0]))];
        // Include gates around zero, where sigmoid curvature matters most.
        if (fused && block % 3 && (block / nb) % 2 == 0)
            w_scales[block] = 0x1000;
        for (int j = 0; j < 32; ++j) {
            w_values[block * 32 + j] = weight_type == 4
                ? (uint8_t)(random_u32() & 0x0fu)
                : (uint8_t)random_u32();
        }
        if (weight_type == 4) {
            w_quants[block] = pack_q4_0(&w_values[block * 32]);
        } else {
            w_quants[2 * block] = pack_16(&w_values[block * 32]);
            w_quants[2 * block + 1] = pack_16(&w_values[block * 32 + 16]);
        }
    }

    for (uint32_t col = 0; col < n; ++col) {
        for (uint32_t b = 0; b < nb; ++b) {
            uint8_t *block = &x_native[((size_t)col * nb + b) * 34];
            uint16_t scale = scales[random_u32() %
                                    (sizeof(scales) / sizeof(scales[0]))];
            put_half(block, scale);
            for (int j = 0; j < 32; ++j) {
                block[2 + j] = (uint8_t)random_u32();
            }
        }
    }

#if SOC_GEMM_BLOCK64
    std::vector<float> sequential(expected.size());
#endif
    for (uint32_t col = 0; col < n; ++col) {
        for (uint32_t row = 0; row < m; ++row) {
            float sum = 0.0f;
#if SOC_GEMM_BLOCK64
            float paired = 0.0f, held = 0.0f;
            double magnitude = 0;
#endif
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t *wb = &w_values[((size_t)row * nb + b) * 32];
                const uint8_t *xb = &x_native[((size_t)col * nb + b) * 34 + 2];
                int32_t sumi = 0;
                for (int j = 0; j < 32; ++j) {
                    int32_t wv = weight_type == 4
                        ? (int32_t)wb[j] - 8
                        : signed_byte(wb[j]);
                    sumi += wv * signed_byte(xb[j]);
                }
                float scale = half_to_float_ref(w_scales[(size_t)row * nb + b]) *
                              half_to_float_ref((uint16_t)x_native[((size_t)col * nb + b) * 34] |
                                                ((uint16_t)x_native[((size_t)col * nb + b) * 34 + 1] << 8));
                float term = (float)sumi * scale;
                sum = sum + term;
#if SOC_GEMM_BLOCK64
                magnitude += std::fabs((double)term);
                if ((b & 1u) == 0) held = term;
                else paired = paired + (held + term);
#endif
            }
#if SOC_GEMM_BLOCK64
            if (nb & 1u) paired = paired + held;
            double error = std::fabs((double)paired - sum);
            double neps = nb * (double)std::numeric_limits<float>::epsilon();
            // Compare two summations of the same rounded terms; allow each its rounding bound.
            double bound = 2 * neps / (1 - neps) * magnitude;
            if (!std::isfinite(paired) || error > bound) {
                std::fprintf(stderr, "FAIL summation error=%g bound=%g\n", error, bound);
                ++failures;
            }
            max_reorder_abs = std::max(max_reorder_abs, error);
            if (magnitude) max_reorder_normalized = std::max(max_reorder_normalized, error / magnitude);
            reordered_values += float_bits(paired) != float_bits(sum);
            sequential[(size_t)col * m + row] = sum;
            expected[(size_t)col * m + row] = paired;
#else
            expected[(size_t)col * m + row] = sum;
#endif
        }
    }

    if (fused) {
        for (size_t i = 0; i < expected.size()/2; ++i) {
            float gate = expected[2*i];
            expected[i] = (gate / (1.0f + std::exp(-gate))) * expected[2*i+1];
#if SOC_GEMM_BLOCK64
            float old_gate = sequential[2*i];
            float old_value = (old_gate / (1.0f + std::exp(-old_gate))) * sequential[2*i+1];
            double fused_error = std::fabs((double)expected[i] - old_value);
            max_fused_reorder_abs = std::max(max_fused_reorder_abs, fused_error);
            max_fused_scaled_error = std::max(max_fused_scaled_error, fused_error / (1 + std::fabs((double)old_value)));
            if (!(fused_error <= SOC_SWIGLU_ATOL + SOC_SWIGLU_RTOL * std::fabs((double)old_value))) {
                std::fprintf(stderr, "FAIL fused reassociation error=%g reference=%g\n", fused_error, old_value);
                ++failures;
            }
#endif
        }
        expected.resize(expected.size()/2);
    }
    uint32_t status = 0xffffffffu;
    run_test_kernel(w_quants.data(), w_scales.data(), x_native.data(),
                output.data() + 1, m, nb, n | (fused ? SOC_SWIGLU_FLAG : 0u), status);

    int before = failures;
    if (status != SOC_GEMM_HW_OK) {
        std::fprintf(stderr, "FAIL Q%u_0 shape M=%u K=%u N=%u status=%u\n",
                     weight_type, m, 32 * nb, n, status);
        ++failures;
    }
    for (size_t i = 0; i < expected.size(); ++i) {
        if (fused ? !(std::fabs(output[i+1] - expected[i]) <=
                      SOC_SWIGLU_ATOL + SOC_SWIGLU_RTOL * std::fabs(expected[i]))
                  : float_bits(output[i + 1]) != float_bits(expected[i])) {
            if (failures - before < 5) {
                std::fprintf(stderr,
                             "FAIL Q%u_0 M=%u K=%u N=%u index=%zu got=%08x expected=%08x\n",
                             weight_type, m, 32 * nb, n, i, float_bits(output[i + 1]),
                             float_bits(expected[i]));
            }
            ++failures;
        }
    }
    if (output.front() != canary || output[expected.size()+1] != canary || output.back() != canary) {
        std::fprintf(stderr, "FAIL Q%u_0 output canary M=%u K=%u N=%u\n",
                     weight_type, m, 32 * nb, n);
        ++failures;
    }
    std::printf("Q%u_0 M=%-3u K=%-5u N=%-3u %s\n",
                weight_type, m, 32 * nb, n,
                failures == before ? "PASS" : "FAIL");
}

static void bad_shapes() {
    std::vector<soc_gemm_word> w(TB_WEIGHTS_DEPTH, 0);
    std::vector<uint16_t> s(TB_SCALES_DEPTH, 0x3c00);
    std::vector<uint8_t> x(TB_ACTIVATION_DEPTH, 0);
    std::vector<float> y(TB_OUTPUT_DEPTH, 123.0f);
    uint32_t status = 0;
    run_test_kernel(w.data(), s.data(), x.data(), y.data(),
                3, 1, SOC_SWIGLU_FLAG | 1u, status);
    if (status != SOC_GEMM_HW_BAD_SHAPE || y[0] != 123.0f) {
        std::fprintf(stderr, "FAIL odd fused row count\n");
        ++failures;
    }
    run_test_kernel(w.data(), s.data(), x.data(), y.data(),
                1, 0, 1, status);
    if (status != SOC_GEMM_HW_BAD_SHAPE || y[0] != 123.0f) {
        std::fprintf(stderr, "FAIL bad-shape rejection\n");
        ++failures;
    }
}

static void bad_scales() {
    std::vector<soc_gemm_word> w(TB_WEIGHTS_DEPTH, 0);
    std::vector<uint16_t> s(TB_SCALES_DEPTH, 0x3c00);
    std::vector<uint8_t> x(TB_ACTIVATION_DEPTH, 0);
    std::vector<float> y(TB_OUTPUT_DEPTH, 123.0f);
    for (uint32_t n = 1; n <= 2; ++n) {
        for (uint32_t row = 0; row < 2; ++row) {
            s[row] = 0x7c00;
            uint32_t status = 0;
            run_test_kernel(w.data(), s.data(), x.data(), y.data(), 2, 1, n, status);
            if (status != SOC_GEMM_HW_BAD_W_SCALE) {
                std::fprintf(stderr, "FAIL nonfinite weight scale row=%u N=%u\n", row, n);
                ++failures;
            }
            s[row] = 0x3c00;
        }
        put_half(x.data() + (n - 1) * 34, 0x7c00);
        uint32_t status = 0;
        run_test_kernel(w.data(), s.data(), x.data(), y.data(), 2, 1, n, status);
        if (status != SOC_GEMM_HW_BAD_X_SCALE) {
            std::fprintf(stderr, "FAIL nonfinite activation scale N=%u\n", n);
            ++failures;
        }
        put_half(x.data() + (n - 1) * 34, 0);
    }
}

int main() {
#if SOC_GEMM_BLOCK64 && defined(SOC_GEMM_HW_HOST)
    uint32_t abi_status = 0;
    soc_gemm_hw(nullptr, nullptr, nullptr, nullptr, 16, 32, 1, abi_status, nullptr, nullptr);
    if (abi_status != SOC_GEMM_HW_BAD_SHAPE) ++failures;
#endif
    const uint32_t shapes[][3] = {
        {1, 1, 1}, {3, 1, 2}, {4, 3, 5},
        {7, 28, 3}, {8, 33, 4}, {5, 152, 2},
        {2, 7, 8}, {3, 5, 9}, {2, 2, 17},
        {9, 5, 1}, {17, 2, 1}, {16, 152, 1}, {33, 37, 1}, {3, 31, 33},
        {31, 3, 1}, {32, 76, 1}, {65, 3, 1}, {33, 7, 17}, {3, 3, 16}
    };
    for (unsigned i = 0; i < sizeof(shapes) / sizeof(shapes[0]); ++i) {
        run_shape(shapes[i][0], shapes[i][1], shapes[i][2]);
    }
#if SOC_GEMM_WEIGHT_BITS == 4
    std::puts("Fused SwiGLU tests");
    run_shape(2, 1, 1, true);
    run_shape(34, 32, 1, true);
    run_shape(16, 152, 1, true);
    run_shape(6, 3, 17, true);
    run_shape(4, 2, 32, true);
    run_shape(30, 3, 1, true);
    run_shape(32, 3, 1, true);
    run_shape(66, 3, 1, true);
    run_shape(34, 3, 8, true);
    run_shape(34, 3, 16, true);
    run_shape(34, 3, 33, true);
    run_shape(3, 7, 2); // return to ordinary GEMM
#endif
    bad_shapes();
    bad_scales();
#if SOC_GEMM_BLOCK64
    std::printf("PAIR_ROUNDING changed=%zu max_abs=%g max_abs_over_sum_abs_terms=%g fused_max_abs=%g fused_max_abs_over_1_plus_abs_ref=%g\n",
                reordered_values, max_reorder_abs, max_reorder_normalized, max_fused_reorder_abs, max_fused_scaled_error);
#endif
    std::printf("Q%u_0 GEMM C-SIM %s; failures=%d\n",
                SOC_GEMM_WEIGHT_BITS,
                failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
