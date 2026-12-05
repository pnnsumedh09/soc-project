#ifndef SOC_HW_GEMM_H
#define SOC_HW_GEMM_H

#include <stdint.h>

#ifdef SOC_GEMM_HW_HOST
typedef unsigned __int128 soc_gemm_word;
#else
#include <ap_int.h>
typedef ap_uint<128> soc_gemm_word;
#endif

#ifndef SOC_GEMM_WEIGHT_BITS
#define SOC_GEMM_WEIGHT_BITS 8
#endif

#if SOC_GEMM_WEIGHT_BITS != 4 && SOC_GEMM_WEIGHT_BITS != 8
#error "SOC_GEMM_WEIGHT_BITS must be 4 (Q4_0) or 8 (Q8_0)"
#endif

#ifndef SOC_GEMM_BLOCK64
#define SOC_GEMM_BLOCK64 0
#endif
#define SOC_GEMM_BLOCK64_FLAG 0x40000000u

// Independent outputs share one adder. Revisit each sum after this
// many slots, preserving its original block order.
#ifndef SOC_GEMM_LANES
#define SOC_GEMM_LANES 8
#endif

// Each PE has a separate dot product and FP32 accumulator pipeline.
#ifndef SOC_GEMM_PES
#define SOC_GEMM_PES 1
#endif
#if SOC_GEMM_PES != 1 && SOC_GEMM_PES != 2
#error "SOC_GEMM_PES must be 1 or 2"
#endif
#if SOC_GEMM_PES == 2 && SOC_GEMM_WEIGHT_BITS != 4
#error "Two PEs currently require Q4_0 weights"
#endif

#if SOC_GEMM_BLOCK64 && (SOC_GEMM_WEIGHT_BITS != 4 || SOC_GEMM_PES != 1 || SOC_GEMM_LANES != 16)
#error "Block64 requires Q4, 16 contexts and one row pipeline"
#endif

enum {
    SOC_GEMM_HW_MAX_NB = 152,
    SOC_GEMM_HW_MAX_M = 151936,
    SOC_GEMM_HW_N_TILE = SOC_GEMM_LANES,
    SOC_GEMM_HW_ROW_TILE = SOC_GEMM_PES * SOC_GEMM_LANES,
    SOC_GEMM_HW_PREFETCH_ROWS = 16,
    // Provisional until the benchmark shape logger gives the real maximum N.
    SOC_GEMM_HW_MAX_N = 4096,
    SOC_GEMM_HW_OK = 0,
    SOC_GEMM_HW_BAD_SHAPE = 1,
    SOC_GEMM_HW_BAD_X_SCALE = 2,
    SOC_GEMM_HW_BAD_W_SCALE = 3,
};

// W is M x K in repacked Q4_0 or Q8_0 form. K = 32 * nb.
// Both formats keep one FP16 scale per 32-value block in w_scales.
// Q4_0: one 128-bit quant word/block; Q8_0: two words/block.
// X contains N native Q8_0 columns, each nb * 34 bytes.
// Y is column-major by token: Y[n * M + m].
void soc_gemm_hw(const soc_gemm_word *w_quants,
                 const uint16_t *w_scales,
                 const uint8_t *x_native,
                 float *y,
                 uint32_t m,
                 uint32_t nb,
                 uint32_t n,
                 uint32_t &status
#if SOC_GEMM_BLOCK64
                 , const soc_gemm_word *w_quants_hp1, const uint16_t *w_scales_b
#endif
                 );

#endif
