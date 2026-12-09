#ifndef SOC_GEMV_HAL_H
#define SOC_GEMV_HAL_H
#include <stddef.h>
#include <stdint.h>

/* Matches gemm.cpp and the reviewed HLS register map. Offsets, not PS addresses. */
enum {
    SOC_GEMV_REG_CTRL = 0x00,
    SOC_GEMV_REG_GIE = 0x04,
    SOC_GEMV_REG_W = 0x10,
    SOC_GEMV_REG_S = 0x20,
    SOC_GEMV_REG_X = 0x30,
    SOC_GEMV_REG_Y = 0x40,
    SOC_GEMV_REG_ROWS = 0x50,
    SOC_GEMV_REG_NB = 0x58,
    SOC_GEMV_REG_N = 0x60,
    SOC_GEMV_REG_STATUS = 0x68,
    SOC_GEMV_REG_STATUS_VALID = 0x6c,
    SOC_GEMV_REG_PREFETCH_COMMAND = 0x70,
    SOC_GEMV_REG_QUANT_IDENTITY = 0x78,
    SOC_GEMV_REG_SCALE_IDENTITY = 0x88,
    SOC_GEMV_REG_PREFETCH_RESULT = 0x98,
    SOC_GEMV_REG_PREFETCH_RESULT_VALID = 0x9c,
    SOC_GEMV_REG_BYTES = 0x10000,
    SOC_GEMV_START = 1, SOC_GEMV_DONE = 2, SOC_GEMV_IDLE = 4,
    SOC_GEMV_AUTO_RESTART = 128,
    SOC_GEMV_MAX_ROWS = 151936, SOC_GEMV_MAX_NB = 152,
    SOC_GEMV_MAX_N = 4096
};

enum { SOC_GEMV_PREFETCH_NORMAL = 0, SOC_GEMV_PREFETCH_FILL = 1,
       SOC_GEMV_PREFETCH_USE = 2 };

typedef struct {
    void *ctx;
    uint32_t (*read32)(void *ctx, uint32_t offset);
    void (*write32)(void *ctx, uint32_t offset, uint32_t value);
    uint64_t (*now_ns)(void *ctx);
    /* Platform DMA ownership/order hooks. Noncached adapter uses barriers. */
    void (*to_device)(void *ctx);
    void (*to_cpu)(void *ctx);
} soc_gemv_io;

typedef struct {
    soc_gemv_io io;
    int poisoned; /* Unknown completion: prohibit further jobs until external reset. */
    int prefetch_pending, prefetch_ready, prefetch_done_seen;
    uint64_t prefetch_q, prefetch_s, prefetch_started_ns, prefetch_ready_ns;
    uint32_t prefetch_rows, prefetch_nb, prefetch_layout;
    uint64_t prefetch_count, prefetch_hits, prefetch_misses;
    uint64_t prefetch_duration_ns, prefetch_lead_ns;
    uint64_t last_prefetch_duration_ns, last_prefetch_lead_ns;
    uint32_t last_prefetch_hit;
} soc_gemv_hal;

typedef struct {
    uint64_t quants, scales, x, y;
    uint32_t rows, nb, n;
} soc_gemv_job;

/* Serialized caller; returns 0, or -1 with errno. No retries after a timeout.
 * Buffers must remain mapped/allocated and untouched while DMA may be active. */
int soc_gemv_hal_run(soc_gemv_hal *hal, const soc_gemv_job *job,
                     uint64_t timeout_ns, uint32_t *kernel_status);
/* Start an activation-free first-tile DMA, then observe its completion later. */
int soc_gemv_hal_prefetch_start(soc_gemv_hal *hal, uint64_t quants,
                                uint64_t scales, uint32_t rows, uint32_t nb,
                                uint32_t layout);
/* Returns 1 when ready, 0 when still running, -1 on error. */
int soc_gemv_hal_prefetch_poll(soc_gemv_hal *hal);
int soc_gemv_hal_prefetch_finish(soc_gemv_hal *hal, uint64_t timeout_ns);
#endif
