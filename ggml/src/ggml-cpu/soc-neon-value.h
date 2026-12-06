#pragma once
#include "vec.h"
#include "soc-attn-defaults.h"
#include <cstdlib>
#include <cstdio>
#include <cstring>

// Keep attention's running sum in FP32; the V cache remains FP16.
static inline bool soc_neon_value_enabled(ggml_type type) {
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA) && defined(__ARM_FP16_FORMAT_IEEE)
    const char * flag = std::getenv("SOC_ATTN_NEON_VALUE");
    const bool enabled = (!flag || !*flag) ? SOC_ATTN_NEON_VALUE_DEFAULT != 0 : std::strcmp(flag, "1") == 0;
    if (type == GGML_TYPE_F16 && enabled) {
        static const bool announced = []() {
            std::fprintf(stderr, "soc_attn: NEON value with FP32 accumulator selected\n");
            return true;
        }();
        GGML_UNUSED(announced);
        return true;
    }
#else
    GGML_UNUSED(type);
#endif
    return false;
}

static inline void soc_neon_value_mad(int n, float * y, const ggml_fp16_t * x, float weight) {
    int i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA) && defined(__ARM_FP16_FORMAT_IEEE)
    const float32x4_t w = vdupq_n_f32(weight);
    for (; i + 16 <= n; i += 16) {
        for (int j = 0; j < 16; j += 4) {
            const float32x4_t v = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x+i+j)));
            vst1q_f32(y+i+j, vfmaq_f32(vld1q_f32(y+i+j), v, w));
        }
    }
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x+i)));
        vst1q_f32(y+i, vfmaq_f32(vld1q_f32(y+i), v, w));
    }
#endif
    for (; i < n; ++i) y[i] += GGML_CPU_FP16_TO_FP32(x[i]) * weight;
}
