#include "soc-paired-value.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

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
