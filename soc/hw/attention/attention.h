#pragma once
#include <stdint.h>
#ifdef SOC_ATTN_HOST_TEST
struct attn_word { uint16_t x[8]; };
static inline uint16_t attn_get(attn_word w,int i) {return w.x[i];}
#else
#include <ap_int.h>
typedef ap_uint<128> attn_word;
static inline uint16_t attn_get(attn_word w,int i) {return w.range(i*16+15,i*16);}
#endif
#define SOC_ATTN_SIGNATURE 0x41545432u
#define SOC_ATTN_MAX_ROWS 4096
#define SOC_ATTN_Q_HEADS 32
#define SOC_ATTN_KV_HEADS 8
#define SOC_ATTN_HEAD_DIM 64
#define SOC_ATTN_OUTPUT_ELEMENTS (SOC_ATTN_Q_HEADS * SOC_ATTN_HEAD_DIM)
// Keys/values are [physical_row][8 KV heads][64 half elements].
// Columns contain physical row in low 32 bits and F32 mask bits in high 32.
void soc_attention_hw(const attn_word *keys, const attn_word *values,
    const float *query, const uint64_t *columns, float *output,
    unsigned ncols, unsigned nrows, float scale,
    unsigned &status, unsigned &signature);
