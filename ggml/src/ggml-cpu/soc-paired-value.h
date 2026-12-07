#pragma once
#include "soc-register-value.h"

struct value_pair_step {
    const ggml_fp16_t * value;  // The two query heads share this KV row.
    float scale[2];
    float weight[2];
};

#if defined(SOC_REGISTER_VALUE_AVAILABLE)
static inline void mad_pair8(uint16x8_t & a, uint16x8_t & b,
                             const ggml_fp16_t * value, float32x4_t wa, float32x4_t wb) {
    const float16x8_t v = vreinterpretq_f16_u16(vld1q_u16(value));
    const float32x4_t lo = vcvt_f32_f16(vget_low_f16(v));
    const float32x4_t hi = vcvt_f32_f16(vget_high_f16(v));
    const float16x8_t ah = vreinterpretq_f16_u16(a);
    const float16x8_t bh = vreinterpretq_f16_u16(b);
    a = vreinterpretq_u16_f16(vcombine_f16(
        vcvt_f16_f32(vfmaq_f32(vcvt_f32_f16(vget_low_f16(ah)), lo, wa)),
        vcvt_f16_f32(vfmaq_f32(vcvt_f32_f16(vget_high_f16(ah)), hi, wa))));
    b = vreinterpretq_u16_f16(vcombine_f16(
        vcvt_f16_f32(vfmaq_f32(vcvt_f32_f16(vget_low_f16(bh)), lo, wb)),
        vcvt_f16_f32(vfmaq_f32(vcvt_f32_f16(vget_high_f16(bh)), hi, wb))));
}

// Two query heads with the same KV head. Each output element still receives
// the same sequence of scale, FMA, and FP16 rounding as the original kernel.
__attribute__((noinline))
static void paired_value64(const value_pair_step * steps, size_t count,
                           ggml_fp16_t * out0, ggml_fp16_t * out1) {
    for (int base = 0; base < 64; base += 32) {
        uint16x8_t a0=vdupq_n_u16(0), a1=a0, a2=a0, a3=a0;
        uint16x8_t b0=vdupq_n_u16(0), b1=b0, b2=b0, b3=b0;
        for (size_t i = 0; i < count; ++i) {
            const value_pair_step & step = steps[i];
            if (step.scale[0] >= 0.0f) {
                const float32x4_t s = vdupq_n_f32(step.scale[0]);
                a0=soc_value_scale8(a0,s); a1=soc_value_scale8(a1,s);
                a2=soc_value_scale8(a2,s); a3=soc_value_scale8(a3,s);
            }
            if (step.scale[1] >= 0.0f) {
                const float32x4_t s = vdupq_n_f32(step.scale[1]);
                b0=soc_value_scale8(b0,s); b1=soc_value_scale8(b1,s);
                b2=soc_value_scale8(b2,s); b3=soc_value_scale8(b3,s);
            }
            const float32x4_t wa = vdupq_n_f32(step.weight[0]);
            const float32x4_t wb = vdupq_n_f32(step.weight[1]);
            mad_pair8(a0,b0,step.value+base,wa,wb);
            mad_pair8(a1,b1,step.value+base+8,wa,wb);
            mad_pair8(a2,b2,step.value+base+16,wa,wb);
            mad_pair8(a3,b3,step.value+base+24,wa,wb);
        }
        vst1q_u16(out0+base,a0);    vst1q_u16(out0+base+8,a1);
        vst1q_u16(out0+base+16,a2); vst1q_u16(out0+base+24,a3);
        vst1q_u16(out1+base,b0);    vst1q_u16(out1+base+8,b1);
        vst1q_u16(out1+base+16,b2); vst1q_u16(out1+base+24,b3);
    }
}
#else
static void paired_value64(const value_pair_step *, size_t, ggml_fp16_t *, ggml_fp16_t *) {
    GGML_ABORT("paired V requires A53-compatible NEON");
}
#endif

