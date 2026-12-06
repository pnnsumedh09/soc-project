#include "soc_repack.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void)
{
    enum { ROWS = 17, NB = 33 };
    size_t qb = soc_q8r_block64_quants_bytes(ROWS, NB);
    size_t sb = soc_q8r_block64_scales_bytes(ROWS, NB);
    size_t half = soc_q8r_block64_half_blocks(ROWS, NB);
    assert(half == 1024 && qb >= 2 * half * 16 && sb >= 2 * half * 2);
    void *q = aligned_alloc(SOC_REPACK_ALIGN, qb);
    void *s = aligned_alloc(SOC_REPACK_ALIGN, sb);
    assert(q && s);
    soc_q8r_mat mat;
    assert(soc_q8r_init(&mat, ROWS, NB, q, qb, s, sb) == 0);
    assert(soc_q8r_prepare_block64(&mat, qb, sb) == 0);

    unsigned char native[ROWS][NB * SOC_WEIGHT_BLOCK_BYTES];
    unsigned char x[NB * SOC_Q8_0_BLOCK_BYTES];
    memset(native, 0, sizeof native);
    memset(x, 0, sizeof x);
    for (unsigned b = 0; b < NB; ++b) {
        x[b * SOC_Q8_0_BLOCK_BYTES] = 0x00;
        x[b * SOC_Q8_0_BLOCK_BYTES + 1] = 0x3c;
        memset(x + b * SOC_Q8_0_BLOCK_BYTES + 2, 1, SOC_QK);
    }
    for (unsigned r = 0; r < ROWS; ++r) {
        for (unsigned b = 0; b < NB; ++b) {
            unsigned char *src = native[r] + b * SOC_WEIGHT_BLOCK_BYTES;
            src[0] = 0x00;
            src[1] = 0x3c;
            memset(src + 2, (int)((r + b) & 15u), SOC_WEIGHT_QUANT_BYTES);
        }
        assert(soc_q8r_pack_block64_row(&mat, r, native[r]) == 0);
    }
    for (unsigned r = 0; r < ROWS; ++r) {
        for (unsigned b = 0; b < NB; ++b) {
            size_t i = soc_q8r_block64_index(ROWS, NB, r, b);
            assert(i < 2 * half);
            assert(mat.scales[i] == 0x3c00);
            assert(!memcmp(mat.quants + i * SOC_WEIGHT_QUANT_BYTES,
                           native[r] + b * SOC_WEIGHT_BLOCK_BYTES + 2,
                           SOC_WEIGHT_QUANT_BYTES));
        }
        assert(soc_q8r_row_dot(&mat, r, x) ==
               soc_q8_0_row_dot_native(native[r], x, NB));
    }
    size_t padded = soc_q8r_block64_index(ROWS, NB, 31, 63);
    assert(mat.scales[padded] == 0);
    for (unsigned j = 0; j < SOC_WEIGHT_QUANT_BYTES; ++j)
        assert(mat.quants[padded * SOC_WEIGHT_QUANT_BYTES + j] == 0);
    free(q);
    free(s);
    puts("block64 contiguous layout PASS");
    return 0;
}
