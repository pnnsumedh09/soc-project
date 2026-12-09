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

// Independent outputs share one adder. Revisit each sum after this
// many slots, preserving its original block order.
#ifndef SOC_GEMM_LANES
#define SOC_GEMM_LANES 8
#endif

#ifndef SOC_GEMM_HW_GEMV_ONLY
#define SOC_GEMM_HW_GEMV_ONLY 0
#endif

#if SOC_GEMM_HW_GEMV_ONLY && (SOC_GEMM_WEIGHT_BITS != 4 || SOC_GEMM_LANES != 16)
#error "GEMV-only hardware requires Q4_0 and 16 lanes"
#endif

enum {
    SOC_GEMM_HW_MAX_NB = 152,
    SOC_GEMM_HW_MAX_M = 151936,
    SOC_GEMM_HW_N_TILE = SOC_GEMM_LANES,
    SOC_GEMM_HW_X_COLUMNS = SOC_GEMM_HW_GEMV_ONLY ? 1 : SOC_GEMM_HW_N_TILE,
    SOC_GEMM_HW_PREFETCH_ROWS = 16,
    SOC_GEMM_HW_PREFETCH_BLOCKS = SOC_GEMM_HW_PREFETCH_ROWS * 152,
    // Provisional until the benchmark shape logger gives the real maximum N.
    SOC_GEMM_HW_MAX_N = 4096,
    SOC_GEMM_HW_OK = 0,
    SOC_GEMM_HW_BAD_SHAPE = 1,
    SOC_GEMM_HW_BAD_X_SCALE = 2,
    SOC_GEMM_HW_BAD_W_SCALE = 3,
    SOC_GEMM_HW_PREFETCH_NORMAL = 0,
    SOC_GEMM_HW_PREFETCH_FILL = 1,
    SOC_GEMM_HW_PREFETCH_USE = 2,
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
                 uint32_t &status,
                 uint32_t command,
                 uint64_t quant_identity,
                 uint64_t scale_identity,
                 uint32_t &prefetch_result);

#endif
