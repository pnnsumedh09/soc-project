#include "soc-vector-exp.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>

static void require(bool ok, const char * message) {
    if (!ok) { std::fprintf(stderr, "%s\n", message); std::exit(1); }
}

int main() {
#ifndef SOC_REGISTER_VALUE_AVAILABLE
    std::fprintf(stderr, "Test requires AArch64 NEON without native FP16 arithmetic\n");
    return 2;
#else
    unsetenv("SOC_ATTN_VECTOR_EXP");
    require(!soc_vector_exp_enabled(true), "Default must be off");
    setenv("SOC_ATTN_VECTOR_EXP", "1", 1);
    require(soc_vector_exp_enabled(true) && !soc_vector_exp_enabled(false), "Dispatch gate failed");
    require(soc_resolve_exp_steps(nullptr, 0) == 0, "Empty input failed");
    // Catch GCC splitting a conditional multiply/add across basic blocks.
    std::vector<soc_value_step> rounding;
    float fused_sum = 0, split_sum = 0;
    for (int i = 0; i < 513; ++i) {
        const float arg = i == 0 ? -INFINITY : -float(i%17)*0.013f;
        rounding.push_back({nullptr, 0.0f, arg});
        const float ms = expf(arg);
        fused_sum = std::fma(fused_sum, ms, 1.0f);
        volatile float product = split_sum*ms;
        split_sum = product + 1.0f;
        if (fused_sum != split_sum) break;
    }
    const float staged_sum = soc_resolve_exp_steps(rounding.data(), rounding.size(), false);
    require(fused_sum != split_sum, "Rounding fixture did not distinguish FMA from separate operations");
    require(staged_sum == fused_sum, "Staged sum must preserve fused rounding");
    std::printf("Fused sum regression PASS: reference=%a staged=%a split=%a\n", double(fused_sum), double(staged_sum), double(split_sum));
    uint32_t max_ulp = 0;
    for (int i = 0; i < 1000000; i += 4) {
        soc_value_step steps[4];
        for (int j = 0; j < 4; ++j) steps[j] = {nullptr, -1, -110.0f*float(i+j)/999999};
        soc_resolve_exp_steps(steps, 4);
        for (int j = 0; j < 4; ++j) {
            const float ref = expf(-110.0f*float(i+j)/999999);
            uint32_t a, b;
            std::memcpy(&a, &ref, 4); std::memcpy(&b, &steps[j].weight, 4);
            const uint32_t error = a > b ? a-b : b-a;
            max_ulp = std::max(max_ulp, error);
            require(std::isfinite(steps[j].weight) && error <= 4, "Exp error exceeds 4 ULP test bound");
        }
    }
    for (float x : {-INFINITY, INFINITY, std::numeric_limits<float>::quiet_NaN(), -0.0f, -1000.0f}) {
        soc_value_step steps[] = {{nullptr, -1, x}, {nullptr, -1, -1}, {nullptr, -1, -2}};
        soc_resolve_exp_steps(steps, 3);
        const float ref = expf(x);
        require((std::isnan(ref) && std::isnan(steps[0].weight)) || ref == steps[0].weight, "Special-value fallback failed");
    }
    std::vector<ggml_fp16_t> values(4096*64);
    for (size_t i = 0; i < values.size(); ++i) values[i] = GGML_CPU_FP32_TO_FP16(std::sin(float(i)*0.13f));
    float max_output_error = 0, max_sum_error = 0;
    std::vector<soc_value_step> staged;
    for (int mode = 0; mode < 4; ++mode) {
        for (int n : {1,2,3,4,5,31,256,513,4096}) {
            staged.clear();
            float sum = 0, maximum = -INFINITY;
            ggml_fp16_t reference[64] = {};
            for (int i = 0; i < n; ++i) {
                const float score = mode == 0 ? std::sin(float(i)*0.127f)*10 :
                                    mode == 1 ? float(i)*0.0001f :
                                    mode == 2 ? -float(i)*0.5f : 0.0f;
                const bool rescale = score > maximum;
                const float arg = rescale ? maximum-score : score-maximum;
                if (rescale) maximum = score;
                const float ms = rescale ? expf(arg) : 1.0f;
                const float vs = rescale ? 1.0f : expf(arg);
                const ggml_fp16_t * value = values.data()+i*64;
                if (rescale) ggml_vec_scale_f16(64, reference, ms);
                ggml_vec_mad_f16(64, reference, value, vs);
                sum = std::fma(sum, ms, vs);
                staged.push_back({value, rescale ? 0.0f : -1.0f, arg});
            }
            auto scalar = staged, vector = staged;
            const float scalar_sum = soc_resolve_exp_steps(scalar.data(), scalar.size(), false);
            const float vector_sum = soc_resolve_exp_steps(vector.data(), vector.size());
            ggml_fp16_t scalar_v[64], vector_v[64];
            soc_register_value64(scalar.data(), scalar.size(), scalar_v);
            soc_register_value64(vector.data(), vector.size(), vector_v);
            if (sum != scalar_sum) {
                std::fprintf(stderr, "Scalar sum mismatch: mode=%d n=%d reference=%a staged=%a\n", mode, n, double(sum), double(scalar_sum));
                return 1;
            }
            if (std::memcmp(reference, scalar_v, sizeof(reference))) {
                for (int d = 0; d < 64; ++d) if (reference[d] != scalar_v[d]) {
                    std::fprintf(stderr, "Scalar V mismatch: mode=%d n=%d d=%d reference=%04x staged=%04x\n", mode, n, d, unsigned(reference[d]), unsigned(scalar_v[d]));
                    break;
                }
                return 1;
            }
            const float sum_error = std::fabs(vector_sum-sum)/(1+std::fabs(sum));
            max_sum_error = std::max(max_sum_error, sum_error);
            require(sum_error <= 3e-6f, "Sequential sum error exceeds test bound");
            for (int d = 0; d < 64; ++d) {
                const float ref = GGML_CPU_FP16_TO_FP32(reference[d])/sum;
                const float got = GGML_CPU_FP16_TO_FP32(vector_v[d])/vector_sum;
                const float error = std::fabs(ref-got)/(1+std::fabs(ref));
                max_output_error = std::max(max_output_error, error);
                require(error <= 1e-3f, "Normalized V error exceeds test bound");
            }
        }
    }
    staged.resize(512);
    // Use varied exp arguments and occasional new maxima for timing.
    for (size_t i = 0; i < staged.size(); ++i) {
        staged[i].scale = i%97 == 0 ? 0.0f : -1.0f;
        staged[i].weight = i == 0 ? -INFINITY : -float(i%113)*0.0625f;
    }
    volatile float checksum = 0;
    for (int mode : {0,1,1,0}) {
        auto steps = staged;
        const auto start = std::chrono::steady_clock::now();
        for (int rep = 0; rep < 128; ++rep) {
            std::copy(staged.begin(), staged.end(), steps.begin());
            checksum += soc_resolve_exp_steps(steps.data(), steps.size(), mode != 0);
        }
        const double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        std::printf("Exp plus sum microbenchmark vector=%d: %.3f ms (includes step reset)\n", mode, ms);
    }
    std::printf("Vector exp numerical PASS: max_ulp=%u max_sum_relative=%g max_normalized_V_error=%g checksum=%g\n",
                max_ulp, max_sum_error, max_output_error, float(checksum));
#endif
}
