#pragma once
#include "soc-register-value.h"
#include <cmath>

static inline bool soc_vector_exp_enabled(bool register_value) {
#if defined(SOC_REGISTER_VALUE_AVAILABLE)
    const char * flag = std::getenv("SOC_ATTN_VECTOR_EXP");
    if (register_value && flag && std::strcmp(flag, "1") == 0) {
        static const bool announced = [] {
            std::fprintf(stderr, "soc_attn: approximate NEON exp with sequential softmax updates selected\n");
            return true;
        }();
        GGML_UNUSED(announced);
        return true;
    }
#else
    GGML_UNUSED(register_value);
#endif
    return false;
}

// Input: weight holds the exp argument; scale is 0 for a new maximum, -1 otherwise.
// Output: normal V steps. Keep the original order of all sum and FP16 V updates.
static float soc_resolve_exp_steps(soc_value_step * steps, size_t count, bool vector_exp = true) {
    float sum = 0.0f;
    for (size_t i = 0; i < count; i += 4) {
        const size_t n = count - i < 4 ? count - i : 4;
        float args[4] = {}, values[4];
        bool finite = true;
        for (size_t j = 0; j < n; ++j) {
            args[j] = steps[i + j].weight;
            finite = finite && std::isfinite(args[j]);
        }
#if defined(SOC_REGISTER_VALUE_AVAILABLE)
        if (vector_exp && finite) {
            vst1q_f32(values, ggml_v_expf(vld1q_f32(args)));
        } else
#else
        GGML_UNUSED(vector_exp); GGML_UNUSED(finite);
#endif
        {
            for (size_t j = 0; j < n; ++j) values[j] = expf(args[j]);
        }
        for (size_t j = 0; j < n; ++j) {
            soc_value_step & step = steps[i + j];
            const bool rescale = step.scale == 0.0f;
            const float ms = rescale ? values[j] : 1.0f;
            const float vs = rescale ? 1.0f : values[j];
            step.scale = rescale ? ms : -1.0f;
            step.weight = vs;
            // Match the fused sum update in the board attention kernel.
            sum = std::fma(sum, ms, vs);
        }
    }
    return sum;
}
