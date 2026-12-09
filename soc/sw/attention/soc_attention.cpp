#include "soc_attention.h"
#include "soc_gemv.h"
extern "C" {
#include "soc_layer_profile.h"
}
#include "ggml.h"
#include "ggml-backend.h"
#define SOC_ATTN_HOST_TEST 1
#include "../../hw/attention/attention_math.h"
#include <algorithm>
#include <array>
#include <vector>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <cmath>

namespace {
constexpr size_t row_bytes=1024;
struct dma { void *cpu=nullptr,*handle=nullptr; uint64_t address=0; size_t bytes=0; };
struct mirror { const void *source=nullptr; dma data; std::vector<unsigned char> dirty; };
std::vector<mirror> mirrors;
std::mutex mirror_mutex;
dma query_dma, columns_dma, output_dma;
uint64_t calls=0, fallbacks=0, uploaded=0, copies_ns=0, device_ns=0, total_ns=0;
float max_error=0; uint64_t verified=0;
uint64_t ns() { timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return uint64_t(t.tv_sec)*1000000000+t.tv_nsec; }
bool flag(const char *name) {const char *s=std::getenv(name);return s && !std::strcmp(s,"1");}
[[noreturn]] void fatal(const char *where) {std::perror(where);std::abort();}
void report() {
    ggml_soc_set_write_observer(nullptr);
    std::fprintf(stderr,"soc_attention: calls=%llu fallbacks=%llu verified=%llu max_error=%g kv_uploaded_bytes=%llu total_ms=%.3f copy_sync_ms=%.3f submit_wait_ms=%.3f\n",
        (unsigned long long)calls,(unsigned long long)fallbacks,(unsigned long long)verified,max_error,
        (unsigned long long)uploaded,total_ns/1e6,copies_ns/1e6,device_ns/1e6);
}
void changed(const void *data,size_t bytes) {
    std::lock_guard<std::mutex> lock(mirror_mutex);
    uintptr_t begin=(uintptr_t)data;
    for(auto &m:mirrors) {
        uintptr_t base=(uintptr_t)m.source;
        if(begin>=base+m.data.bytes || base>=begin+bytes) continue;
        size_t lo=begin>base?(begin-base)/row_bytes:0;
        size_t hi=std::min(m.dirty.size(),size_t((begin+bytes-base+row_bytes-1)/row_bytes));
        std::fill(m.dirty.begin()+lo,m.dirty.begin()+hi,1);
    }
}
void ensure(dma &b,size_t bytes) {
    if(b.bytes>=bytes) return;
    if(b.handle) soc_attention_dma_free(b.handle);
    b={};
    if(soc_attention_dma_alloc(bytes,&b.cpu,&b.address,&b.handle)) fatal("attention DMA allocation");
    b.bytes=bytes;
}
mirror &get_mirror(const void *src,size_t rows) {
    for(auto &m:mirrors) if(m.source==src) {
        if(m.dirty.size()<rows) {ensure(m.data,rows*row_bytes);m.dirty.assign(rows,1);}
        return m;
    }
    // Bound stale allocations across model reloads / repeated sessions.
    if(mirrors.size()>=32) {
        for(auto &m:mirrors) soc_attention_dma_free(m.data.handle);
        mirrors.clear();
    }
    mirrors.push_back({});auto &m=mirrors.back();m.source=src;
    ensure(m.data,rows*row_bytes);m.dirty.assign(rows,1);return m;
}
void sync_mirror(mirror &m,size_t rows) {
    for(size_t i=0;i<rows;) {
        if(!m.dirty[i]) {++i;continue;}
        size_t first=i;while(i<rows && m.dirty[i]) ++i;
        size_t offset=first*row_bytes,bytes=(i-first)*row_bytes;
        memcpy((char *)m.data.cpu+offset,(const char *)m.source+offset,bytes);
        if(soc_attention_dma_sync(m.data.handle,offset,bytes,0)) fatal("attention KV sync");
        std::fill(m.dirty.begin()+first,m.dirty.begin()+i,0);uploaded+=bytes;
    }
}
}
int soc_attention_verify(void) {return flag("SOC_ATTN_FPGA_VERIFY");}
void soc_attention_check(const float *actual,const float *ref,size_t n) {
    float worst=0;
    for(size_t i=0;i<n;++i) {
        if(!std::isfinite(actual[i]) || !std::isfinite(ref[i])) fatal("attention nonfinite output");
        worst=std::max(worst,std::fabs(actual[i]-ref[i])/(1+std::fabs(ref[i])));
    }
    max_error=std::max(max_error,worst);++verified;
    if(worst>0.002f) {std::fprintf(stderr,"attention verification FAILED error=%g\n",worst);std::abort();}
}
int soc_attention_try(ggml_tensor *dst) {
    if(!flag("SOC_ATTN_FPGA")) return 0;
    const ggml_tensor *q=dst->src[0],*k=dst->src[1],*v=dst->src[2],*mask=dst->src[3],*rows=dst->src[5];
    float scale,bias,cap;memcpy(&scale,dst->op_params,4);memcpy(&bias,(char *)dst->op_params+4,4);memcpy(&cap,(char *)dst->op_params+8,4);
    const int64_t ncols=rows?rows->ne[0]:k->ne[1];
    bool supported=q->type==GGML_TYPE_F32 && k->type==GGML_TYPE_F16 && v->type==GGML_TYPE_F16 &&
        q->ne[0]==64 && q->ne[1]==1 && q->ne[2]==32 && q->ne[3]==1 && q->nb[0]==4 &&
        k->ne[0]==64 && k->ne[2]==8 && k->ne[3]==1 && k->ne[1]>0 && k->ne[1]<=4096 &&
        v->ne[0]==64 && v->ne[1]==k->ne[1] && v->ne[2]==8 && v->ne[3]==1 &&
        k->nb[0]==2 && k->nb[1]==row_bytes && k->nb[2]==128 &&
        v->nb[0]==2 && v->nb[1]==row_bytes && v->nb[2]==128 &&
        dst->type==GGML_TYPE_F32 && ggml_is_contiguous(dst) && ggml_nelements(dst)==2048 &&
        !dst->src[4] && bias==0 && cap==0 && std::isfinite(scale) && ncols>=0 && ncols<=4096 &&
        (!mask || (mask->type==GGML_TYPE_F16 && mask->nb[0]==2 && mask->ne[0]>=ncols && mask->ne[2]==1 && mask->ne[3]==1)) &&
        (!rows || (rows->type==GGML_TYPE_I32 && rows->nb[0]==4 && rows->ne[1]==1 && rows->ne[2]==1 && rows->ne[3]==1));
    if(!supported) {++fallbacks;return 0;}
    static bool initialized=[](){mirrors.reserve(32);ggml_soc_set_write_observer(changed);std::atexit(report);return true;}();
    (void)initialized;
    uint64_t begin=ns();
    // Same process lock as GEMV, including BO allocation and synchronization.
    soc_engine_lock();
    std::lock_guard<std::mutex> lock(mirror_mutex);
    ensure(query_dma,8192);ensure(columns_dma,4096*8);ensure(output_dma,8192);
    // Acquire both before taking references: vector allocation can move entries.
    get_mirror(k->data,k->ne[1]);get_mirror(v->data,v->ne[1]);
    mirror &km=get_mirror(k->data,k->ne[1]),&vm=get_mirror(v->data,v->ne[1]);
    sync_mirror(km,k->ne[1]);sync_mirror(vm,v->ne[1]);
    for(int h=0;h<32;++h) memcpy((float *)query_dma.cpu+64*h,(const char *)q->data+h*q->nb[2],256);
    auto *desc=(uint64_t *)columns_dma.cpu;
    for(int64_t c=0;c<ncols;++c) {
        int32_t row=rows?((int32_t *)rows->data)[c]:int32_t(c);
        float m=mask?attn_half(((uint16_t *)mask->data)[c]):0;
        if(row>=k->ne[1] || (!std::isfinite(m) && m!=-INFINITY)) fatal("attention row or mask invalid");
        desc[c]=uint64_t(attn_bits(m))<<32 | uint32_t(row);
    }
    if(soc_attention_dma_sync(query_dma.handle,0,8192,0) ||
       (ncols && soc_attention_dma_sync(columns_dma.handle,0,ncols*8,0)) ||
       soc_attention_dma_sync(output_dma.handle,0,8192,0)) fatal("attention input sync");
    uint64_t before=ns();copies_ns+=before-begin;
    uint64_t ptrs[]={km.data.address,vm.data.address,query_dma.address,columns_dma.address,output_dma.address};
    if(soc_attention_submit(ptrs,unsigned(ncols),unsigned(k->ne[1]),scale)) fatal("attention submit");
    device_ns+=ns()-before;
    if(soc_attention_dma_sync(output_dma.handle,0,8192,1)) fatal("attention output sync");
    memcpy(dst->data,output_dma.cpu,8192);
    soc_engine_unlock();
    soc_layer_profile_mark_fpga();++calls;total_ns+=ns()-begin;
    return 1;
}
