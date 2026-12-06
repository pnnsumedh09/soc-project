#include "soc-neon-kq.h"
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
#if !defined(SOC_NEON_KQ_AVAILABLE)
    std::fprintf(stderr, "NEON KQ is unavailable on this build\n");
    return 2;
#else
    const auto baseline = ggml_get_type_traits_cpu(GGML_TYPE_F16)->vec_dot;
    unsetenv("SOC_ATTN_NEON_KQ");
    const auto expected_default = SOC_ATTN_NEON_KQ_DEFAULT ? soc_neon_kq_dot : baseline;
    if (soc_select_kq_dot(GGML_TYPE_F16, baseline) != expected_default) return 3;
    setenv("SOC_ATTN_NEON_KQ", "", 1);
    if (soc_select_kq_dot(GGML_TYPE_F16, baseline) != expected_default) return 3;
    setenv("SOC_ATTN_NEON_KQ", "1", 1);
    if (soc_select_kq_dot(GGML_TYPE_F16, baseline) != soc_neon_kq_dot ||
        soc_select_kq_dot(GGML_TYPE_F32, baseline) != baseline) return 3;
    setenv("SOC_ATTN_NEON_KQ", "0", 1);
    if (soc_select_kq_dot(GGML_TYPE_F16, baseline) != baseline) return 3;
    double worst = 0;
    for (int n : {1, 3, 15, 16, 17, 31, 32, 63, 64, 65, 96, 128, 256}) {
        for (int offset : {0, 1, 3}) {
            for (int trial = 0; trial < 40; ++trial) {
                std::vector<ggml_fp16_t> x(n+offset);
                std::vector<float> y(n+offset);
                double ref = 0, magnitude = 0;
                for (int i = 0; i < n; ++i) {
                    float v = std::sin(float(i*17+trial*13)) * (trial % 2 ? 100 : 0.001f);
                    x[i+offset] = ggml_fp32_to_fp16(v);
                    y[i+offset] = std::cos(float(i*11+trial)) * (trial % 3 ? 1 : 0.0001f);
                    double term = double(ggml_fp16_to_fp32(x[i+offset]))*y[i+offset];
                    ref += term; magnitude += std::fabs(term);
                }
                float old, actual;
                ggml_vec_dot_f16_f32(n, &old, 0, x.data()+offset, 0, y.data()+offset, 0, 1);
                soc_neon_kq_dot(n, &actual, 0, x.data()+offset, 0, y.data()+offset, 0, 1);
                double error = std::fabs(actual-ref)/(1+magnitude);
                if (!std::isfinite(actual) || error > 2e-6 || std::fabs(actual-old) > 2e-6*(1+magnitude)) return 1;
                if (error > worst) worst = error;
            }
        }
    }
    std::puts("PASS: direct NEON KQ, tails, unaligned vectors, cancellation and dynamic range");
    std::printf("Maximum normalized reference error: %.9g\n", worst);
    return 0;
#endif
}
