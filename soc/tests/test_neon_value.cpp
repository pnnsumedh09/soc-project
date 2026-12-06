#include "soc-neon-value.h"
#include <cmath>
#include <vector>
int main() {
    unsetenv("SOC_ATTN_NEON_VALUE");
    if (soc_neon_value_enabled(GGML_TYPE_F16) != bool(SOC_ATTN_NEON_VALUE_DEFAULT)) return 2;
    setenv("SOC_ATTN_NEON_VALUE", "1", 1);
    if (!soc_neon_value_enabled(GGML_TYPE_F16) || soc_neon_value_enabled(GGML_TYPE_F32)) return 2;
    setenv("SOC_ATTN_NEON_VALUE", "0", 1);
    if (soc_neon_value_enabled(GGML_TYPE_F16)) return 2;
    for (int n : {1, 3, 4, 15, 16, 17, 63, 64, 96, 128, 256}) {
        for (int offset : {0, 1, 3}) {
            std::vector<ggml_fp16_t> v(n+offset);
            std::vector<float> result(n+offset, 0.0f);
            std::vector<double> ref(n, 0.0);
            for (int step = 0; step < 1024; ++step) {
                const float w = std::exp(-float(step%17));
                if (step % 31 == 0) {
                    ggml_vec_scale_f32(n, result.data()+offset, 0.5f);
                    for (double & x : ref) x *= 0.5;
                }
                for (int i = 0; i < n; ++i) {
                    v[i+offset] = ggml_fp32_to_fp16(std::sin(float(i*7+step))*3);
                    ref[i] += double(ggml_fp16_to_fp32(v[i+offset])) * w;
                }
                soc_neon_value_mad(n, result.data()+offset, v.data()+offset, w);
            }
            for (int i = 0; i < n; ++i)
                if (!std::isfinite(result[i+offset]) || std::fabs(result[i+offset]-ref[i]) > 2e-5*(1+std::fabs(ref[i]))) return 1;
        }
    }
    std::puts("PASS: FP16 V / FP32 accumulator, repeated updates, rescaling, tails and unaligned starts");
}
