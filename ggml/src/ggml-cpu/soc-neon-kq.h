#pragma once

#include "vec.h"
#include "soc-attn-defaults.h"
#include <cstdlib>
#include <cstdio>
#include <cstring>

// A53 supports half conversion and FP32 FMA, but not FP16 arithmetic.
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA) && defined(__ARM_FP16_FORMAT_IEEE)
#define SOC_NEON_KQ_AVAILABLE 1
static void soc_neon_kq_dot(int n, float * s, size_t, const void * vx, size_t,
                            const void * vy, size_t, int nrc) {
    GGML_ASSERT(nrc == 1);
    const auto * x = static_cast<const ggml_fp16_t *>(vx);
    const auto * y = static_cast<const float *>(vy);
    double total = 0.0;
    // Preserve the existing 64-element chunks and four-accumulator reduction.
    for (int base = 0; base < n; base += 64) {
        const int count = n - base < 64 ? n - base : 64;
        float32x4_t a = vdupq_n_f32(0), b = a, c = a, d = a;
        int i = 0;
        for (; i + 16 <= count; i += 16) {
            const int j = base + i;
            a = vfmaq_f32(a, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x+j))), vld1q_f32(y+j));
            b = vfmaq_f32(b, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x+j+4))), vld1q_f32(y+j+4));
            c = vfmaq_f32(c, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x+j+8))), vld1q_f32(y+j+8));
            d = vfmaq_f32(d, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x+j+12))), vld1q_f32(y+j+12));
        }
        float chunk = vaddvq_f32(vaddq_f32(vaddq_f32(a, c), vaddq_f32(b, d)));
        for (; i < count; ++i) chunk += GGML_CPU_FP16_TO_FP32(x[base+i]) * y[base+i];
        total += chunk;
    }
    *s = float(total);
}
#endif

static inline ggml_vec_dot_t soc_select_kq_dot(ggml_type type, ggml_vec_dot_t baseline) {
#if defined(SOC_NEON_KQ_AVAILABLE)
    // Evaluated outside the KV loop; explicit environment settings override the build default.
    const char * flag = std::getenv("SOC_ATTN_NEON_KQ");
    const bool enabled = (!flag || !*flag) ? SOC_ATTN_NEON_KQ_DEFAULT != 0 : std::strcmp(flag, "1") == 0;
    if (type == GGML_TYPE_F16 && enabled) {
        static const bool announced = []() {
            std::fprintf(stderr, "soc_attn: direct NEON KQ selected (F16 keys, F32 query)\n");
            return true;
        }();
        GGML_UNUSED(announced);
        return soc_neon_kq_dot;
    }
#else
    GGML_UNUSED(type);
#endif
    return baseline;
}
