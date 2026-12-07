#pragma once
#include "vec.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct soc_value_step {
    const ggml_fp16_t * value;
    float scale; // Negative means no rescaling; otherwise round after scaling.
    float weight;
};

// Match the A53 FP32 FMA plus FP16 storage path, not native FP16 arithmetic.
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA) && defined(__ARM_FP16_FORMAT_IEEE) && !defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define SOC_REGISTER_VALUE_AVAILABLE 1
#endif

static inline bool soc_register_value_enabled(ggml_type type, int64_t dim, int64_t tokens,
                                              int threads, int64_t columns) {
#if defined(SOC_REGISTER_VALUE_AVAILABLE)
    const char * flag = std::getenv("SOC_ATTN_REGISTER_VALUE");
    if (flag && std::strcmp(flag, "1") == 0 && type == GGML_TYPE_F16 && dim == 64 &&
        tokens == 1 && threads == 1 && columns > 0 && columns <= 4096) {
        static const bool announced = [] {
            std::fprintf(stderr, "soc_attn: register V64 with per-update FP16 rounding selected\n");
            return true;
        }();
        GGML_UNUSED(announced);
        return true;
    }
#else
    GGML_UNUSED(type); GGML_UNUSED(dim); GGML_UNUSED(tokens);
    GGML_UNUSED(threads); GGML_UNUSED(columns);
#endif
    return false;
}

static inline std::vector<soc_value_step> & soc_value_steps() {
    // Reuse at most 4096 entries per CPU thread; no CMA allocation.
    static thread_local std::vector<soc_value_step> steps;
    return steps;
}

#if defined(SOC_REGISTER_VALUE_AVAILABLE)
static inline uint16x8_t soc_value_scale8(uint16x8_t acc, float32x4_t scale) {
    const float16x8_t half = vreinterpretq_f16_u16(acc);
    return vreinterpretq_u16_f16(vcombine_f16(
        vcvt_f16_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(half)), scale)),
        vcvt_f16_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(half)), scale))));
}
static inline uint16x8_t soc_value_mad8(uint16x8_t acc, const ggml_fp16_t * value, float32x4_t weight) {
    const float16x8_t a = vreinterpretq_f16_u16(acc);
    const float16x8_t x = vreinterpretq_f16_u16(vld1q_u16(value));
    return vreinterpretq_u16_f16(vcombine_f16(
        vcvt_f16_f32(vfmaq_f32(vcvt_f32_f16(vget_low_f16(a)), vcvt_f32_f16(vget_low_f16(x)), weight)),
        vcvt_f16_f32(vfmaq_f32(vcvt_f32_f16(vget_high_f16(a)), vcvt_f32_f16(vget_high_f16(x)), weight))));
}
#endif

// Keep this separate from score/exp evaluation so live accumulators need no spills across calls.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void soc_register_value64(const soc_value_step * steps, size_t count, ggml_fp16_t * output) {
#if defined(SOC_REGISTER_VALUE_AVAILABLE)
    uint16x8_t a0=vdupq_n_u16(0), a1=a0, a2=a0, a3=a0, a4=a0, a5=a0, a6=a0, a7=a0;
    for (size_t i = 0; i < count; ++i) {
        const soc_value_step & step = steps[i];
        if (step.scale >= 0.0f) {
            const float32x4_t scale = vdupq_n_f32(step.scale);
            a0=soc_value_scale8(a0,scale); a1=soc_value_scale8(a1,scale);
            a2=soc_value_scale8(a2,scale); a3=soc_value_scale8(a3,scale);
            a4=soc_value_scale8(a4,scale); a5=soc_value_scale8(a5,scale);
            a6=soc_value_scale8(a6,scale); a7=soc_value_scale8(a7,scale);
        }
        const float32x4_t weight = vdupq_n_f32(step.weight);
        a0=soc_value_mad8(a0,step.value,weight);    a1=soc_value_mad8(a1,step.value+8,weight);
        a2=soc_value_mad8(a2,step.value+16,weight); a3=soc_value_mad8(a3,step.value+24,weight);
        a4=soc_value_mad8(a4,step.value+32,weight); a5=soc_value_mad8(a5,step.value+40,weight);
        a6=soc_value_mad8(a6,step.value+48,weight); a7=soc_value_mad8(a7,step.value+56,weight);
    }
    vst1q_u16(output,a0);    vst1q_u16(output+8,a1);
    vst1q_u16(output+16,a2); vst1q_u16(output+24,a3);
    vst1q_u16(output+32,a4); vst1q_u16(output+40,a5);
    vst1q_u16(output+48,a6); vst1q_u16(output+56,a7);
#else
    std::memset(output, 0, 64*sizeof(*output));
    for (size_t i = 0; i < count; ++i) {
        if (steps[i].scale >= 0) ggml_vec_scale_f16(64, output, steps[i].scale);
        ggml_vec_mad_f16(64, output, steps[i].value, steps[i].weight);
    }
#endif
}

// Keep each element's scale/add order and FP16 rounding, but use half as many
// live accumulators so the compiler has room for temporary converted values.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void soc_register_value64_tile32(const soc_value_step * steps, size_t count, ggml_fp16_t * output) {
#if defined(SOC_REGISTER_VALUE_AVAILABLE)
    for (int base = 0; base < 64; base += 32) {
        uint16x8_t a0=vdupq_n_u16(0), a1=a0, a2=a0, a3=a0;
        for (size_t i = 0; i < count; ++i) {
            const soc_value_step & step = steps[i];
            if (step.scale >= 0.0f) {
                const float32x4_t scale = vdupq_n_f32(step.scale);
                a0=soc_value_scale8(a0,scale); a1=soc_value_scale8(a1,scale);
                a2=soc_value_scale8(a2,scale); a3=soc_value_scale8(a3,scale);
            }
            const float32x4_t weight = vdupq_n_f32(step.weight);
            a0=soc_value_mad8(a0,step.value+base,weight);
            a1=soc_value_mad8(a1,step.value+base+8,weight);
            a2=soc_value_mad8(a2,step.value+base+16,weight);
            a3=soc_value_mad8(a3,step.value+base+24,weight);
        }
        vst1q_u16(output+base,a0);    vst1q_u16(output+base+8,a1);
        vst1q_u16(output+base+16,a2); vst1q_u16(output+base+24,a3);
    }
#else
    soc_register_value64(steps, count, output);
#endif
}
