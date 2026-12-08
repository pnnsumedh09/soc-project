#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
struct ggml_tensor;
int soc_attention_try(struct ggml_tensor *dst);
int soc_attention_verify(void);
void soc_attention_check(const float *actual,const float *ref,size_t n);
// Caller holds the shared GEMV/attention engine lock. Errors before submission
// return -1. Unknown completion quarantines the process and its DMA buffers.
int soc_attention_dma_alloc(size_t bytes,void **cpu,uint64_t *device,void **handle);
void soc_attention_dma_free(void *handle);
int soc_attention_dma_sync(void *handle,size_t offset,size_t bytes,int from_device);
int soc_attention_submit(const uint64_t ptrs[5],unsigned cols,unsigned rows,float scale);
#ifdef __cplusplus
}
#endif
