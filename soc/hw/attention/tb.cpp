#include "attention.h"
#include "attention_math.h"
#include <vector>
#include <cstdio>
#include <cmath>
#include <cstdlib>
static void put(attn_word &w,int i,uint16_t x) {
#ifdef SOC_ATTN_HOST_TEST
    w.x[i]=x;
#else
    w.range(i*16+15,i*16)=x;
#endif
}
// Independent head-major scalar reference, preserving the CPU's 16 partial sums.
static void reference(const std::vector<attn_word> &k,const std::vector<attn_word> &v,
        const float *q,const uint64_t *cols,int count,float *y) {
    for(int h=0;h<SOC_ATTN_Q_HEADS;++h) {
        uint16_t a[64]={};float max=-INFINITY,sum=0;
        for(int c=0;c<count;++c) {
            int r=int(uint32_t(cols[c]));float mask=attn_float(cols[c]>>32);
            if(r<0 || mask==-INFINITY) continue;
            float partial[16]={};
            for(int d=0;d<64;++d) {
                float key=attn_half(attn_get(k[r*64+(h/4)*8+d/8],d%8));
                partial[d%16]=fmaf(key,q[h*64+d],partial[d%16]);
            }
            float t[4];for(int j=0;j<4;++j)t[j]=(partial[j]+partial[j+8])+(partial[j+4]+partial[j+12]);
            float s=((t[0]+t[1])+(t[2]+t[3]))*0.125f+mask;
            float ms=1,vs=1;
            if(s>max) {ms=expf(max-s);max=s;for(int d=0;d<64;++d)a[d]=attn_round_half(attn_half(a[d])*ms);}
            else vs=expf(s-max);
            for(int d=0;d<64;++d) a[d]=attn_round_half(fmaf(attn_half(attn_get(v[r*64+(h/4)*8+d/8],d%8)),vs,attn_half(a[d])));
            sum=fmaf(sum,ms,vs);
        }
        float inv=sum?1/sum:0;
        for(int d=0;d<64;++d)y[h*64+d]=attn_half(a[d])*inv;
    }
}
int main() {
    unsigned seed=7;auto rnd=[&](){seed=seed*1664525+1013904223;return float(int(seed>>16)-32768)/32768;};
    float q[SOC_ATTN_OUTPUT_ELEMENTS],out[SOC_ATTN_OUTPUT_ELEMENTS],ref[SOC_ATTN_OUTPUT_ELEMENTS];for(float &x:q)x=rnd();
    // The co-simulation wrapper snapshots the declared m_axi interface depths,
    // even when a smoke case uses fewer rows or descriptors.
    constexpr int capacity=513;
#ifdef SOC_ATTN_RTL_SMOKE
    for(int n: {0,1,8}) {
#else
    for(int n: {0,1,31,256,513}) {
#endif
        int rows=n?n:1;
        std::vector<attn_word> k(capacity*64),v(capacity*64);
        for(size_t i=0;i<k.size();++i)for(int j=0;j<8;++j){put(k[i],j,attn_round_half(rnd()));put(v[i],j,attn_round_half(rnd()));}
        std::vector<uint64_t> cols(capacity);
        for(int i=0;i<n;++i) {
            int r=(i*17)%rows;float m=i%11==3?-INFINITY:(i%5==1?-0.25f:0);
            if(i%13==6)r=-1;
            cols[i]=uint64_t(attn_bits(m))<<32|uint32_t(r);
        }
        unsigned status=99,sig=0;soc_attention_hw(k.data(),v.data(),q,cols.data(),out,n,rows,0.125f,status,sig);
        if(status || sig!=SOC_ATTN_SIGNATURE)return 1;
        reference(k,v,q,cols.data(),n,ref);
        float worst=0;for(int i=0;i<SOC_ATTN_OUTPUT_ELEMENTS;++i){if(!isfinite(out[i]))return 2;worst=fmaxf(worst,fabsf(out[i]-ref[i])/(1+fabsf(ref[i])));}
        printf("Attention rows=%d relative_scaled_error=%g\n",n,worst);
        if(worst>0.002f)return 3;
        for(int i=0;i<n;++i)cols[i]=uint64_t(attn_bits(-INFINITY))<<32;
        soc_attention_hw(k.data(),v.data(),q,cols.data(),out,n,rows,0.125f,status,sig);
        for(float y:out)if(y!=0)return 4;
        cols[0]=rows; // invalid physical row must report an error before DMA
        soc_attention_hw(k.data(),v.data(),q,cols.data(),out,1,rows,0.125f,status,sig);
        if(status!=2)return 5;
    }
    puts("Attention kernel numerical/mask/row tests PASS");
}
