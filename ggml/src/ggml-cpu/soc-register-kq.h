#pragma once
#include "soc-neon-kq.h"
#include <vector>

struct soc_kq_step {
    const ggml_fp16_t * key;
    const char * value;
    float mask;
    float score;
};

static inline bool soc_register_kq_enabled(ggml_type type, int64_t dim, int64_t tokens,
                                           int threads, int64_t columns, ggml_vec_dot_t dot) {
#if defined(SOC_NEON_KQ_AVAILABLE)
    const char * flag = std::getenv("SOC_ATTN_REGISTER_KQ");
    if (flag && std::strcmp(flag, "1") == 0 && type == GGML_TYPE_F16 && dim == 64 &&
        tokens == 1 && threads == 1 && columns > 0 && columns <= 4096 && dot == soc_neon_kq_dot) {
        static const bool announced = [] {
            std::fprintf(stderr, "soc_attn: register KQ64 with original reduction order selected\n");
            return true;
        }();
        GGML_UNUSED(announced);
        return true;
    }
#else
    GGML_UNUSED(type); GGML_UNUSED(dim); GGML_UNUSED(tokens);
    GGML_UNUSED(threads); GGML_UNUSED(columns); GGML_UNUSED(dot);
#endif
    return false;
}

static inline std::vector<soc_kq_step> & soc_kq_steps() {
    static thread_local std::vector<soc_kq_step> steps;
    return steps;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void soc_register_kq64(const float * query, soc_kq_step * steps, size_t count) {
#if defined(SOC_NEON_KQ_AVAILABLE)
    if (!count) return;
    // Keep all query vectors live across keys; preserve the four original accumulators.
    const float32x4_t q0=vld1q_f32(query), q1=vld1q_f32(query+4), q2=vld1q_f32(query+8), q3=vld1q_f32(query+12);
    const float32x4_t q4=vld1q_f32(query+16), q5=vld1q_f32(query+20), q6=vld1q_f32(query+24), q7=vld1q_f32(query+28);
    const float32x4_t q8=vld1q_f32(query+32), q9=vld1q_f32(query+36), q10=vld1q_f32(query+40), q11=vld1q_f32(query+44);
    const float32x4_t q12=vld1q_f32(query+48), q13=vld1q_f32(query+52), q14=vld1q_f32(query+56), q15=vld1q_f32(query+60);
    for (size_t i=0; i<count; ++i) {
        const ggml_fp16_t * x=steps[i].key;
        float32x4_t a=vdupq_n_f32(0), b=a, c=a, d=a;
        a=vfmaq_f32(a,vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x))),q0);
        b=vfmaq_f32(b,vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x+4))),q1);
        c=vfmaq_f32(c,vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x+8))),q2);
        d=vfmaq_f32(d,vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x+12))),q3);
        a=vfmaq_f32(a,vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x+16))),q4);
        b=vfmaq_f32(b,vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x+20))),q5);
        c=vfmaq_f32(c,vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x+24))),q6);
        d=vfmaq_f32(d,vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x+28))),q7);
        a=vfmaq_f32(a,vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x+32))),q8);
        b=vfmaq_f32(b,vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x+36))),q9);
        c=vfmaq_f32(c,vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x+40))),q10);
        d=vfmaq_f32(d,vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x+44))),q11);
        a=vfmaq_f32(a,vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x+48))),q12);
        b=vfmaq_f32(b,vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x+52))),q13);
        c=vfmaq_f32(c,vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x+56))),q14);
        d=vfmaq_f32(d,vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x+60))),q15);
        const float chunk=vaddvq_f32(vaddq_f32(vaddq_f32(a,c),vaddq_f32(b,d)));
        steps[i].score=float(0.0+double(chunk));
    }
#else
    GGML_UNUSED(query); GGML_UNUSED(steps); GGML_UNUSED(count);
    GGML_ABORT("register KQ requires AArch64 NEON");
#endif
}
