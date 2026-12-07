#include "soc-register-kq.h"
#include <chrono>
#include <cmath>
#include <cstdint>

#if defined(SOC_NEON_KQ_AVAILABLE)
static uint64_t nan_matches;
static void check(const float * query, std::vector<soc_kq_step> & steps) {
    soc_register_kq64(query, steps.data(), steps.size());
    for (size_t i=0; i<steps.size(); ++i) {
        float ref;
        soc_neon_kq_dot(64,&ref,0,steps[i].key,0,query,0,1);
        // NaN payload selection can vary with register allocation; require the same NaN classification.
        if (std::isnan(ref) && std::isnan(steps[i].score)) { ++nan_matches; continue; }
        if (std::memcmp(&ref,&steps[i].score,sizeof(ref))) {
            uint32_t a,b;
            std::memcpy(&a,&ref,4); std::memcpy(&b,&steps[i].score,4);
            std::fprintf(stderr,"KQ bit mismatch at key %zu: %08x vs %08x\n",i,a,b);
            std::exit(1);
        }
    }
}
#endif
int main() {
#ifndef SOC_NEON_KQ_AVAILABLE
    std::fprintf(stderr,"Test requires AArch64 NEON\n"); return 2;
#else
    unsetenv("SOC_ATTN_REGISTER_KQ");
    if (soc_register_kq_enabled(GGML_TYPE_F16,64,1,1,512,soc_neon_kq_dot)) return 3;
    setenv("SOC_ATTN_REGISTER_KQ","1",1);
    if (!soc_register_kq_enabled(GGML_TYPE_F16,64,1,1,512,soc_neon_kq_dot) ||
        soc_register_kq_enabled(GGML_TYPE_F32,64,1,1,512,soc_neon_kq_dot) ||
        soc_register_kq_enabled(GGML_TYPE_F16,128,1,1,512,soc_neon_kq_dot) ||
        soc_register_kq_enabled(GGML_TYPE_F16,64,2,1,512,soc_neon_kq_dot) ||
        soc_register_kq_enabled(GGML_TYPE_F16,64,1,2,512,soc_neon_kq_dot) ||
        soc_register_kq_enabled(GGML_TYPE_F16,64,1,1,4097,soc_neon_kq_dot) ||
        soc_register_kq_enabled(GGML_TYPE_F16,64,1,1,512,nullptr)) return 3;
    std::vector<ggml_fp16_t> keys(4096*65+1);
    float query[65];
    uint32_t state=0x57389210;
    for (auto & k:keys) {
        state=1664525u*state+1013904223u;
        k=GGML_CPU_FP32_TO_FP16((int(state>>16)-32768)/2048.0f);
    }
    for (float & q:query) {
        state=1664525u*state+1013904223u;
        q=(int(state>>16)-32768)/999.0f;
    }
    // Empty work must not read a query or keys.
    soc_register_kq64(nullptr,nullptr,0);
    std::vector<soc_kq_step> steps;
    for (int n : {1,3,16,31,256,513,4096}) {
        steps.clear();
        for (int i=0;i<n;++i) steps.push_back({keys.data()+1+65*(n-1-i),nullptr,0,0});
        check(query+1,steps);
    }
    for (unsigned i=0;i<65536;++i) keys[i+1]=(ggml_fp16_t)i;
    steps.clear();
    for (int i=0;i<1024;++i) steps.push_back({keys.data()+1+64*i,nullptr,0,0});
    check(query+1,steps);
    for (float & q:query) q=0.0f;
    check(query+1,steps);
    for (float & q:query) q=-0.0f;
    check(query+1,steps);
    for (size_t i=0;i<keys.size();++i) keys[i]=GGML_CPU_FP32_TO_FP16(std::sin(float(i)*0.1f));
    for (int i=0;i<65;++i) query[i]=std::cos(float(i)*0.12f);
    steps.resize(256);
    volatile ggml_vec_dot_t dot=soc_neon_kq_dot;
    volatile float checksum=0;
    for (int mode : {0,1,1,0}) {
        const auto start=std::chrono::steady_clock::now();
        for (int rep=0;rep<256;++rep) {
            if (mode) soc_register_kq64(query+1,steps.data(),steps.size());
            else for (auto & step:steps) dot(64,&step.score,0,step.key,0,query+1,0,1);
            checksum+=steps[rep%steps.size()].score;
        }
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        std::printf("KQ-only microbenchmark register=%d: %.3f ms (excludes mask/staging pass)\n",mode,ms);
    }
    std::printf("Register KQ64 non-NaN bits PASS; NaN classifications=%llu; checksum=%.8g\n",(unsigned long long)nan_matches,double(checksum));
#endif
}
