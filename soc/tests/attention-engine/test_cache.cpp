#include "soc_attention.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "../../hw/attention/attention.h"
#include "../../hw/attention/attention_math.h"
#include <cassert>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <vector>
#include <unordered_map>
struct buffer {void *p;size_t n;uint64_t a;};
static std::unordered_map<uint64_t,buffer *> buffers;
static uint64_t next_addr=0x100000,bytes_uploaded=0;
static ggml_soc_write_observer observer;
extern "C" {
void ggml_soc_set_write_observer(ggml_soc_write_observer cb){observer=cb;}
void soc_engine_lock(){} void soc_engine_unlock(){} void soc_layer_profile_mark_fpga(){}
bool ggml_is_contiguous(const ggml_tensor *){return true;}
int64_t ggml_nelements(const ggml_tensor *t){return t->ne[0]*t->ne[1]*t->ne[2]*t->ne[3];}
int soc_attention_dma_alloc(size_t n,void **p,uint64_t *a,void **h){
    buffer *b=new buffer{calloc(1,n),n,next_addr};next_addr+=0x1000000;buffers[b->a]=b;*p=b->p;*a=b->a;*h=b;return 0;
}
void soc_attention_dma_free(void *h){auto *b=(buffer *)h;buffers.erase(b->a);free(b->p);delete b;}
int soc_attention_dma_sync(void *h,size_t off,size_t n,int from){auto *b=(buffer *)h;assert(off+n<=b->n);if(!from)bytes_uploaded+=n;return 0;}
int soc_attention_submit(const uint64_t p[5],unsigned cols,unsigned rows,float scale){
    unsigned status,sig;soc_attention_hw((attn_word *)buffers.at(p[0])->p,(attn_word *)buffers.at(p[1])->p,
        (float *)buffers.at(p[2])->p,(uint64_t *)buffers.at(p[3])->p,(float *)buffers.at(p[4])->p,cols,rows,scale,status,sig);
    return status? -1:0;
}
}
static ggml_tensor tensor(ggml_type type,void *data,int d0,int d1,int d2,int d3){
    ggml_tensor t={};t.type=type;t.data=data;t.ne[0]=d0;t.ne[1]=d1;t.ne[2]=d2;t.ne[3]=d3;
    t.nb[0]=type==GGML_TYPE_F16?2:4;for(int i=1;i<4;++i)t.nb[i]=t.nb[i-1]*t.ne[i-1];return t;
}
int main(){
    setenv("SOC_ATTN_FPGA","1",1);
    float q[SOC_ATTN_OUTPUT_ELEMENTS]={},out[SOC_ATTN_OUTPUT_ELEMENTS]={};std::vector<uint16_t> k(8*512),v(8*512,attn_round_half(0.25f)),mask(8,0);
    auto Q=tensor(GGML_TYPE_F32,q,64,1,SOC_ATTN_Q_HEADS,1),K=tensor(GGML_TYPE_F16,k.data(),64,8,8,1),V=tensor(GGML_TYPE_F16,v.data(),64,8,8,1);
    K.nb[1]=V.nb[1]=1024;K.nb[2]=V.nb[2]=128;
    auto M=tensor(GGML_TYPE_F16,mask.data(),8,1,1,1),Y=tensor(GGML_TYPE_F32,out,64,SOC_ATTN_Q_HEADS,1,1);
    Y.src[0]=&Q;Y.src[1]=&K;Y.src[2]=&V;Y.src[3]=&M;float scale=.125;memcpy(Y.op_params,&scale,4);
    assert(soc_attention_try(&Y));for(float x:out)assert(x==.25f);
    auto initial=bytes_uploaded;assert(soc_attention_try(&Y));auto clean=bytes_uploaded-initial;
    observer(v.data()+512,1024);for(int i=512;i<1024;++i)v[i]=attn_round_half(.5f);
    auto before=bytes_uploaded;assert(soc_attention_try(&Y));assert(bytes_uploaded-before==clean+1024);for(float x:out)assert(x==.28125f);
    // Clear / session restore must invalidate every row.
    observer(v.data(),v.size()*2);for(auto &x:v)x=attn_round_half(-.25f);
    before=bytes_uploaded;assert(soc_attention_try(&Y));assert(bytes_uploaded-before==clean+v.size()*2);for(float x:out)assert(x==-.25f);
    // Noncontiguous physical rows and a mask hole.
    int32_t idx[]={7,-1,2};auto I=tensor(GGML_TYPE_I32,idx,3,1,1,1);Y.src[5]=&I;mask[2]=0xfc00;
    assert(soc_attention_try(&Y));for(float x:out)assert(x==-.25f);
    Q.ne[1]=2;assert(!soc_attention_try(&Y));Q.ne[1]=1;
    // Exhaustive finite half round trips, including subnormals and signed zero.
    for(unsigned h=0;h<65536;++h)if((h&0x7c00)!=0x7c00)assert(attn_round_half(attn_half(h))==h);
    puts("Attention mirror: warm reuse / dirty row / reset / row map / unsupported prefill PASS");
}
