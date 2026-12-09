/*
 * soc_gemv.h - GEMV offload entry point called from llama.cpp (plan task P2.2)
 *
 * The hook in ggml/src/ggml-cpu/ggml-cpu.c (ggml_compute_forward_mul_mat)
 * calls soc_gemm_q4_0() or soc_gemm_q8_0() for eligible model weights.
 * columns=1 is GEMV; columns>1 is GEMM. This layer:
 *   - keeps a cache of repacked weight matrices, keyed by the weight pointer
 *     (repack happens on first use; the HAL/backend provides the memory),
 *   - sends the work to the selected backend (FPGA by default in an FPGA-enabled build),
 *   - falls back to llama.cpp's own vec_dot on any failure,
 *   - optionally verifies results against vec_dot and prints statistics.
 *
 * It does not include any ggml header; the hook passes plain pointers.
 *
 * Runtime environment variables (read once):
 *   SOC_GEMV=0            disable offload (everything runs on llama.cpp's CPU path)
 *   SOC_GEMV_DECODE_ONLY=1  offload N=1 GEMV and fused SwiGLU; use llama.cpp CPU matmul for N>1
 *   SOC_GEMV_COLUMNWISE=1   split N>1 work into N FPGA GEMV jobs using the decode weight cache
 *   SOC_GEMV_BACKEND=emul override backend (default fpga with FPGA support, else emul)
 *   SOC_GEMV_VERIFY=1     recompute every offloaded GEMV with llama.cpp's vec_dot and
 *                         record the difference (slow; for testing)
 *   SOC_GEMV_STATS=1      print statistics to stdout at exit
 *   SOC_GEMV_STRICT=1     abort instead of falling back to the CPU on backend errors
 *   SOC_GEMV_TRACE=0      disable verbose dispatch and FPGA tracing (default: on)
 *   SOC_GEMV_BANDWIDTH=0  disable estimated per-port payload bandwidth (default: on)
 */
#ifndef SOC_GEMV_H
#define SOC_GEMV_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Same signature as ggml_vec_dot_t (ggml/include/ggml-cpu.h). */
typedef void (*soc_vec_dot_fn)(int n, float *s, size_t bs, const void *x, size_t bx,
                               const void *y, size_t by, int nrc);

/* 1 if offload is compiled in, enabled by the environment and the backend
 * initialized. Thread-safe; the answer never changes after the first call,
 * so every compute thread takes the same branch. */
int soc_gemv_enabled(void);
int soc_gemv_decode_only(void);
int soc_gemv_columnwise(void);
int soc_gemv_early_prefetch_enabled(void);
/* Announce the next decode matrix before its activation is available.
 * `up` is non-NULL for a fused gate/up pair. Returns 1 if started. */
int soc_gemv_prefetch_next(const void *weight, const void *up,
                           size_t stride, int64_t rows, int64_t k);
void soc_gemv_prefetch_observe(void);
void soc_engine_lock(void);
void soc_engine_unlock(void);

#define SOC_GEMM_MAX_COLUMNS 4096
/* Mirrors SOC_GEMM_HW_N_TILE in the current shared GEMM kernel. */
#define SOC_GEMM_COLUMN_TILE 8

#ifndef SOC_GEMM_WEIGHT_BITS
#define SOC_GEMM_WEIGHT_BITS 8
#endif

/*
 * Y = W X for one Q8_0 weight matrix and one or more activation columns.
 * Always produces Y (offloaded, or on the CPU if anything fails).
 *   w            first byte of row 0 (tensor->data), native Q8_0 blocks
 *   w_row_stride bytes between rows (tensor->nb[1])
 *   rows         output rows (tensor->ne[1])
 *   k            input length (tensor->ne[0]), multiple of 32
 *   columns      number of activation columns (tensor->ne[1])
 *   x            columns*k/32 native Q8_0 blocks
 *   y            columns*rows floats, column-major
 *   ref_vec_dot  llama.cpp's Q8_0 vec_dot (fallback and verification); may be NULL
 */
#if SOC_GEMM_WEIGHT_BITS == 4
int soc_swiglu_enabled(void);
// Returns 1 only if the fused result was written. Otherwise run the original graph.
int soc_try_swiglu(const void *gate, const void *up, size_t stride, int64_t rows,
                   int64_t k, int64_t columns, const void *x, float *y);
void soc_gemm_q4_0(const void *w, size_t w_row_stride, int64_t rows, int64_t k,
                   int64_t columns, const void *x, float *y,
                   soc_vec_dot_fn ref_vec_dot);
void soc_gemv_q4_0(const void *w, size_t w_row_stride, int64_t rows, int64_t n,
                   const void *x, float *y, soc_vec_dot_fn ref_vec_dot);
#elif SOC_GEMM_WEIGHT_BITS == 8
void soc_gemm_q8_0(const void *w, size_t w_row_stride, int64_t rows, int64_t k,
                   int64_t columns, const void *x, float *y,
                   soc_vec_dot_fn ref_vec_dot);

/* Compatibility entry point. A GEMV is the N=1 case of GEMM. */
void soc_gemv_q8_0(const void *w, size_t w_row_stride, int64_t rows, int64_t n,
                   const void *x, float *y, soc_vec_dot_fn ref_vec_dot);
#else
#error "SOC_GEMM_WEIGHT_BITS must be 4 or 8"
#endif

typedef struct soc_gemv_stats {
    uint64_t fused_decode, fused_prefill, fused_verified;
    uint64_t columnwise_calls, columnwise_columns, columnwise_fused;
    uint64_t calls;            /* offloaded calls (backend run succeeded) */
    uint64_t gemv_calls;       /* successful calls with N == 1             */
    uint64_t gemm_calls;       /* successful calls with N > 1              */
    uint32_t max_columns;      /* largest successful N                     */
    uint64_t rows;             /* rows computed by the backend            */
    uint64_t weight_bytes;     /* repacked weight bytes the backend read  */
    uint64_t backend_ns;       /* time inside backend run()               */
    uint64_t fallback_calls;   /* GEMVs computed on the CPU instead        */
    uint64_t tensors;          /* weight matrices in the cache             */
    uint64_t repack_bytes;     /* bytes allocated for repacked weights     */
    uint64_t repack_ns;        /* time spent repacking                     */
    uint64_t stale_repacks;    /* cache hits whose weight bytes had changed */
    uint64_t verified;         /* GEMVs checked against ref_vec_dot        */
    uint64_t verified_rows;
    uint64_t exact_rows;       /* rows bit-identical to ref_vec_dot        */
    double   max_abs_diff;     /* max |y - y_ref|                          */
    double   max_norm_diff;    /* max over GEMVs of max|y-y_ref| / max|y_ref| */
} soc_gemv_stats;

void soc_gemv_get_stats(soc_gemv_stats *out);
void soc_gemv_print_stats(void);

/* Free all cached matrices (also called at exit). */
void soc_gemv_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif /* SOC_GEMV_H */
