/*
 * soc_gemv_backend_emul.c - CPU emulation backend (plan task P2.3)
 *
 * Heap memory stands in for contiguous DMA memory, and run() is the golden
 * arithmetic (soc_q8r_gemv_ref): same data layout and operation order the
 * hardware engine must implement. Used to validate the hook, the repack and
 * the weight cache end to end before any FPGA exists.
 */
#include "soc_gemv_backend.h"

#include <stdlib.h>
#include <math.h>

static int emul_init(void)
{
    return 0;
}

static void emul_shutdown(void)
{
}

static int emul_alloc(size_t bytes, void **cpu, uint64_t *dev_addr, void **handle)
{
    if (bytes == 0 || bytes % SOC_REPACK_ALIGN)
        return -1;
    void *p = aligned_alloc(SOC_REPACK_ALIGN, bytes);
    if (!p)
        return -1;
    *cpu = p;
    *dev_addr = (uint64_t)(uintptr_t)p;   /* no separate device address space */
    *handle = p;
    return 0;
}

static void emul_free(void *handle)
{
    free(handle);
}

static int emul_sync_to_device(void *handle, size_t bytes)
{
    (void)handle;
    (void)bytes;
    return 0;
}

static int emul_run(const soc_q8r_mat *m, uint64_t q_dev, uint64_t s_dev,
                    const void *x_q8_0, float *y, uint32_t columns)
{
    (void)q_dev;
    (void)s_dev;
    int fused = (columns & SOC_SWIGLU_FLAG) != 0;
    columns &= ~SOC_SWIGLU_FLAG;
    if (fused && (SOC_GEMM_WEIGHT_BITS != 4 || (m->rows & 1u))) return -1;
    for (uint32_t col = 0; col < columns; ++col) {
        const unsigned char *x = (const unsigned char *)x_q8_0 +
                                 (size_t)col * m->nb * SOC_Q8_0_BLOCK_BYTES;
        if (fused) {
            for (uint32_t r = 0; r < m->rows; r += 2) {
                float gate = soc_q8r_row_dot(m, r, x);
                float up = soc_q8r_row_dot(m, r+1, x);
                y[((size_t)col*m->rows+r)/2] = (gate / (1.f + expf(-gate))) * up;
            }
        } else {
            soc_q8r_gemv_ref(m, x, y + (size_t)col * m->rows);
        }
    }
    return 0;
}

const soc_gemv_backend soc_gemv_backend_emul = {
    .name     = "emul",
    .init     = emul_init,
    .shutdown = emul_shutdown,
    .alloc    = emul_alloc,
    .free     = emul_free,
    .sync_to_device = emul_sync_to_device,
    .run      = emul_run,
};
