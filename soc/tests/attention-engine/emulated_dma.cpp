// Test adapter only: exercise real ggml dispatch and invalidation with native kernel execution.
#include "soc_attention.h"
#include "../../hw/attention/attention.h"
#include <cstdlib>
#include <unordered_map>
struct emu_buffer {void *data;size_t size;uint64_t address;};
static std::unordered_map<uint64_t,emu_buffer *> allocations;
static uint64_t next_address=0x100000;
extern "C" {
int soc_attention_dma_alloc(size_t n,void **p,uint64_t *address,void **handle){
    auto *b=new emu_buffer{calloc(1,n),n,next_address};next_address+=0x1000000;
    allocations[b->address]=b;*p=b->data;*address=b->address;*handle=b;return 0;
}
void soc_attention_dma_free(void *h){auto *b=(emu_buffer *)h;allocations.erase(b->address);free(b->data);delete b;}
int soc_attention_dma_sync(void *h,size_t offset,size_t n,int){auto *b=(emu_buffer *)h;return offset<=b->size && n<=b->size-offset?0:-1;}
int soc_attention_submit(const uint64_t p[5],unsigned cols,unsigned rows,float scale){
    unsigned status,sig;
    soc_attention_hw((attn_word *)allocations.at(p[0])->data,(attn_word *)allocations.at(p[1])->data,
        (float *)allocations.at(p[2])->data,(uint64_t *)allocations.at(p[3])->data,
        (float *)allocations.at(p[4])->data,cols,rows,scale,status,sig);
    return status? -1:0;
}
}
