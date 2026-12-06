#define _POSIX_C_SOURCE 200809L
#include "soc_repack.h"
#include "soc_gemv.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// This standalone cache test does not create a GGML graph.
void soc_layer_profile_mark_fpga(void) {}

static void fill(unsigned char *p, size_t blocks, size_t bytes, unsigned salt) {
    for (size_t b = 0; b < blocks; ++b) {
        p[b*bytes] = (unsigned char)(b % 31);
        p[b*bytes+1] = 0x20;
        for (size_t j = 2; j < bytes; ++j) p[b*bytes+j] = (unsigned char)(b*13+j*7+salt);
    }
}

static void layout_test(uint32_t rows, uint32_t nb, int fused) {
    size_t stride = (size_t)nb * SOC_WEIGHT_BLOCK_BYTES + 8;
    unsigned char *src = calloc(rows, stride), *up = calloc(rows, stride);
    unsigned char *x = malloc((size_t)nb * SOC_Q8_0_BLOCK_BYTES);
    assert(src && up && x);
    for (uint32_t r = 0; r < rows; ++r) {
        fill(src + r*stride, nb, SOC_WEIGHT_BLOCK_BYTES, r);
        fill(up + r*stride, nb, SOC_WEIGHT_BLOCK_BYTES, r+17);
    }
    fill(x, nb, SOC_Q8_0_BLOCK_BYTES, 3);
    soc_q8r_mat mat;
    uint32_t physical_rows = fused ? rows*2 : rows;
    assert(soc_q8r_alloc_host(&mat, physical_rows, nb) == 0);
    assert(soc_q8r_from_compute_order(&mat, src, fused ? up : NULL, stride) == 0);
    for (uint32_t r = 0; r < physical_rows; ++r) {
        const unsigned char *row = (fused && (r & 1) ? up : src) + (fused ? r/2 : r)*stride;
        uint32_t first = r/16*16;
        uint32_t count = physical_rows-first < 16 ? physical_rows-first : 16;
        for (uint32_t b = 0; b < nb; ++b) {
            size_t index = (size_t)first*nb + (size_t)b*count + r-first;
            assert(!memcmp(&mat.scales[index], row+b*SOC_WEIGHT_BLOCK_BYTES, 2));
            assert(!memcmp(&mat.quants[index*SOC_WEIGHT_QUANT_BYTES], row+b*SOC_WEIGHT_BLOCK_BYTES+2, SOC_WEIGHT_QUANT_BYTES));
        }
        float expected = soc_q8_0_row_dot_native(row, x, nb);
        float got = soc_q8r_row_dot(&mat, r, x);
        assert(!memcmp(&got, &expected, sizeof(float)));
    }
    soc_q8r_free_host(&mat);
    free(src); free(up); free(x);
}

static void cache_test(void) {
    enum { ROWS = 17, NB = 144, COLS = 17 };
    const size_t stride = NB * SOC_WEIGHT_BLOCK_BYTES;
    unsigned char *w = malloc(ROWS*stride), *up = malloc(ROWS*stride);
    unsigned char *x = malloc(COLS*NB*SOC_Q8_0_BLOCK_BYTES);
    float *y = malloc(COLS*ROWS*sizeof(float));
    assert(w && up && x && y);
    fill(w, ROWS*NB, SOC_WEIGHT_BLOCK_BYTES, 1);
    fill(up, ROWS*NB, SOC_WEIGHT_BLOCK_BYTES, 11);
    fill(x, COLS*NB, SOC_Q8_0_BLOCK_BYTES, 2);
    soc_gemv_stats first = {0}, stats;
    for (unsigned trial = 0; trial < 3; ++trial) {
        if (trial == 2) { w[2] ^= 1; up[2] ^= 2; }
        const unsigned columns[] = {1, COLS, 1, COLS};
        for (unsigned i = 0; i < 4; ++i) {
            unsigned n = columns[i];
            soc_gemm_q4_0(w, stride, ROWS, NB*32, n, x, y, NULL);
            for (unsigned c = 0; c < n; ++c) {
                for (unsigned r = 0; r < ROWS; ++r) {
                    float expected = soc_q8_0_row_dot_native(w+r*stride, x+c*NB*34, NB);
                    assert(!memcmp(&y[c*ROWS+r], &expected, sizeof(float)));
                }
            }
            assert(soc_try_swiglu(w, up, stride, ROWS, NB*32, n, x, y));
            for (unsigned c = 0; c < n; ++c) {
                for (unsigned r = 0; r < ROWS; ++r) {
                    float gate = soc_q8_0_row_dot_native(w+r*stride, x+c*NB*34, NB);
                    float u = soc_q8_0_row_dot_native(up+r*stride, x+c*NB*34, NB);
                    float expected = (gate / (1.f+expf(-gate))) * u;
                    assert(fabsf(y[c*ROWS+r]-expected) <= 1e-6f);
                }
            }
        }
        soc_gemv_get_stats(&stats);
        assert(stats.tensors == 4 && stats.fallback_calls == 0);
        if (trial == 0) first = stats;
        if (trial == 1) assert(stats.repack_ns == first.repack_ns && stats.repack_bytes == first.repack_bytes);
        assert(stats.stale_repacks == (trial == 2 ? 4 : 0));
    }
    soc_gemv_shutdown();
    free(w); free(up); free(x); free(y);
}

int main(void) {
    setenv("SOC_GEMV", "1", 1);
    setenv("SOC_GEMV_BACKEND", "emul", 1);
    setenv("SOC_GEMV_TRACE", "0", 1);
    setenv("SOC_GEMV_STATS", "0", 1);
    setenv("SOC_GEMV_BANDWIDTH", "0", 1);
    setenv("SOC_SWIGLU", "1", 1);
    setenv("SOC_GEMV_STRICT", "1", 1);
    const unsigned rows[] = {1, 15, 16, 17, 32, 33};
    for (unsigned i = 0; i < sizeof(rows)/sizeof(rows[0]); ++i) {
        layout_test(rows[i], 32, 0);
        layout_test(rows[i], 144, 0);
        layout_test(rows[i], 144, 1);
    }
    cache_test();
    puts("compute-order PASS: byte layout, partial groups, fused rows, both caches, warm reuse, stale refresh");
    return 0;
}
