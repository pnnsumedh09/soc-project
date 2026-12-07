#include "soc-register-value.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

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
#endif

int main() {
#if !defined(SOC_REGISTER_VALUE_AVAILABLE)
    std::fprintf(stderr, "Requires A53-compatible NEON\n");
    return 2;
#else
    constexpr size_t count = 256;
    std::vector<ggml_fp16_t> values(count*64);
    std::vector<value_pair_step> pairs(count);
    std::vector<soc_value_step> single0(count), single1(count);
    uint32_t state = 0x98a51f3du;
    for (auto & value : values) {
        state = state*1664525u + 1013904223u;
        value = GGML_CPU_FP32_TO_FP16((int(state >> 16) - 32768)/8192.0f);
    }
    for (size_t i = 0; i < count; ++i) {
        const float scale0 = i%31 == 0 ? 0.7f : -1.0f;
        const float scale1 = i%43 == 0 ? 0.83f : -1.0f;
        const float weight0 = std::exp(-float(i%53)*0.04f);
        const float weight1 = std::exp(-float(i%71)*0.035f);
        pairs[i] = {values.data()+i*64, {scale0,scale1}, {weight0,weight1}};
        single0[i] = {pairs[i].value, scale0, weight0};
        single1[i] = {pairs[i].value, scale1, weight1};
    }
    for (size_t n : {size_t(0),size_t(1),size_t(31),size_t(256)}) {
        ggml_fp16_t ref0[64], ref1[64], got0[64], got1[64];
        soc_register_value64(single0.data(),n,ref0);
        soc_register_value64(single1.data(),n,ref1);
        paired_value64(pairs.data(),n,got0,got1);
        if (std::memcmp(ref0,got0,sizeof(ref0)) || std::memcmp(ref1,got1,sizeof(ref1))) {
            std::fprintf(stderr,"Paired V mismatch at %zu rows\n",n);
            return 1;
        }
    }
    std::puts("Paired V bit-identical PASS: 0, 1, 31, 256 shared KV rows");
    volatile unsigned checksum = 0;
    for (int mode : {0,1,1,0}) {
        ggml_fp16_t out0[64], out1[64];
        const auto start = std::chrono::steady_clock::now();
        for (int rep = 0; rep < 256; ++rep) {
            if (mode) paired_value64(pairs.data(),count,out0,out1);
            else {
                soc_register_value64(single0.data(),count,out0);
                soc_register_value64(single1.data(),count,out1);
            }
            checksum += out0[rep%64] + out1[rep%64];
        }
        const double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        std::printf("Pair-V microbenchmark mode=%d: %.3f ms (0=sequential, 1=paired)\n",mode,ms);
    }
    std::printf("Pair-V checksum=%u\n",unsigned(checksum));
#endif
}
