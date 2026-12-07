#include "soc-register-value.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

static void baseline(const soc_value_step * steps, size_t count, ggml_fp16_t * output) {
    std::memset(output, 0, 64*sizeof(*output));
    for (size_t i = 0; i < count; ++i) {
        if (steps[i].scale >= 0) ggml_vec_scale_f16(64, output, steps[i].scale);
        ggml_vec_mad_f16(64, output, steps[i].value, steps[i].weight);
    }
}
static void check(const std::vector<soc_value_step> & steps) {
    ggml_fp16_t a[66], b[66], c[66];
    std::memset(a, 0x57, sizeof(a)); std::memset(b, 0x57, sizeof(b)); std::memset(c, 0x57, sizeof(c));
    baseline(steps.data(), steps.size(), a+1);
    soc_register_value64(steps.data(), steps.size(), b+1);
    soc_register_value64_tile32(steps.data(), steps.size(), c+1);
    if (std::memcmp(a, b, sizeof(a))) {
        for (int i = 0; i < 66; ++i) if (a[i] != b[i])
            std::fprintf(stderr, "FP16 mismatch at %d: %04x vs %04x; steps=%zu\n", i, a[i], b[i], steps.size());
        std::exit(1);
    }
    if (std::memcmp(a, c, sizeof(a))) {
        for (int i = 0; i < 66; ++i) if (a[i] != c[i])
            std::fprintf(stderr, "Tiled FP16 mismatch at %d: %04x vs %04x; steps=%zu\n", i, a[i], c[i], steps.size());
        std::exit(1);
    }
}
int main() {
#ifndef SOC_REGISTER_VALUE_AVAILABLE
    std::fprintf(stderr, "Test requires A53-compatible NEON (no native FP16 arithmetic)\n");
    return 2;
#endif
    unsetenv("SOC_ATTN_REGISTER_VALUE");
    if (soc_register_value_enabled(GGML_TYPE_F16,64,1,1,512)) return 3;
    setenv("SOC_ATTN_REGISTER_VALUE","1",1);
    if (!soc_register_value_enabled(GGML_TYPE_F16,64,1,1,512) ||
        soc_register_value_enabled(GGML_TYPE_F32,64,1,1,512) ||
        soc_register_value_enabled(GGML_TYPE_F16,128,1,1,512) ||
        soc_register_value_enabled(GGML_TYPE_F16,64,2,1,512) ||
        soc_register_value_enabled(GGML_TYPE_F16,64,1,2,512) ||
        soc_register_value_enabled(GGML_TYPE_F16,64,1,1,4097)) return 3;
    std::vector<ggml_fp16_t> values(4096*64+1);
    std::vector<soc_value_step> steps;
    uint32_t state=0x47382910;
    for (auto & v : values) {
        state=1664525u*state+1013904223u;
        v=GGML_CPU_FP32_TO_FP16((int(state>>16)-32768)/2048.0f);
    }
    check(steps);
    for (int i=0; i<4096; ++i) {
        float weight = i%17 == 0 ? 1.0f : std::exp(-float(i%127)*0.1f);
        float scale = i%17 == 0 ? std::exp(-float(i%13)*0.25f) : -1.0f;
        steps.push_back({values.data()+1+64*i,scale,weight});
        if (i<32 || i==255 || i==511 || i==4095) check(steps);
    }
    // Cover every FP16 input bit pattern, including subnormals, infinities and NaNs.
    for (unsigned base=0; base<65536; base+=64) {
        for (unsigned j=0; j<64; ++j) values[j+1]=(ggml_fp16_t)(base+j);
        for (float weight : {0.0f, 1.0f, 0.33333334f, 0.000001f}) {
            steps={{values.data()+1,-1,weight}, {values.data()+1,0,weight},
                   {values.data()+1,0.713f,weight}, {values.data()+1,1,weight}};
            check(steps);
        }
    }
    for (size_t i=0;i<values.size();++i) values[i]=GGML_CPU_FP32_TO_FP16(std::sin(float(i)*0.1f));
    steps.clear();
    for (int i=0;i<256;++i) steps.push_back({values.data()+i*64,i%31==0?0.7f:-1.0f,0.13f});
    check(steps);
    volatile unsigned checksum=0;
    for (int mode : {0,1,2,2,1,0}) {
        ggml_fp16_t output[64];
        const auto start=std::chrono::steady_clock::now();
        for (int rep=0;rep<256;++rep) {
            if (mode == 2) soc_register_value64_tile32(steps.data(),steps.size(),output);
            else if (mode == 1) soc_register_value64(steps.data(),steps.size(),output);
            else baseline(steps.data(),steps.size(),output);
            checksum+=output[rep%64];
        }
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        std::printf("V-only microbenchmark mode=%d: %.3f ms (0=baseline, 1=register64, 2=tile32; excludes score staging)\n",mode,ms);
    }
    std::printf("Register V64 bit-identical PASS; checksum=%u\n",unsigned(checksum));
}
