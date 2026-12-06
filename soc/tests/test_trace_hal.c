#include "soc_gemv_hal.h"
#include "soc_swiglu.h"
#include "soc_trace.h"
#include "soc_repack.h"
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>

#if SOC_GEMM_BLOCK64
enum { expected_writes = 17 };
#else
enum { expected_writes = 13 };
#endif

typedef struct {
    int started, polls, status_reads, valid_reads, writes, timeout, invalid;
    uint32_t kernel_status;
    uint32_t regs[0x88/4];
    uint64_t tick;
} mock;

static uint32_t read32(void *ctx, uint32_t reg) {
    mock *m = ctx;
    if (reg == SOC_GEMV_REG_CTRL) {
        if (!m->started) return SOC_GEMV_IDLE;
        if (m->timeout || ++m->polls == 1) return 0;
        return SOC_GEMV_IDLE | SOC_GEMV_DONE;
    }
    if (reg == SOC_GEMV_REG_STATUS_VALID) { m->valid_reads++; return !m->invalid; }
    if (reg == SOC_GEMV_REG_STATUS) { m->status_reads++; return m->kernel_status; }
    assert(0);
    return 0;
}
static void write32(void *ctx, uint32_t reg, uint32_t value) {
    mock *m = ctx;
    m->writes++;
    assert(reg < sizeof(m->regs));
    m->regs[reg/4] = value;
    if (reg == SOC_GEMV_REG_CTRL) { assert(value == SOC_GEMV_START); m->started = 1; }
}
static uint64_t now(void *ctx) { mock *m = ctx; return ++m->tick; }
static void barrier(void *ctx) { (void)ctx; }

int main(void) {
    mock m = {0};
    soc_gemv_hal hal = {{&m, read32, write32, now, barrier, barrier}, 0};
    soc_gemv_job job = {0x10000, 0x20000, 0x30000, 0x40000, 2, 1, 1};
    uint32_t status;
    soc_trace_begin();
    errno = EACCES;
    soc_trace_log("TEST_ERRNO", "preserve=1");
    assert(errno == EACCES);
    assert(soc_gemv_hal_run(&hal, &job, 10, &status) == 0);
    assert(status == 0 && m.polls == 2 && m.valid_reads == 2 && m.status_reads == 1);
    assert(m.writes == expected_writes); // GIE, four addresses, M/NB/N, START.
#if SOC_GEMM_BLOCK64
    size_t half = soc_q8r_block64_half_blocks(job.rows, job.nb);
    assert(m.regs[0x70/4] == job.quants + half * SOC_WEIGHT_QUANT_BYTES && m.regs[0x74/4] == 0);
    assert(m.regs[0x80/4] == job.scales + half * sizeof(uint16_t) && m.regs[0x84/4] == 0);
    assert(m.regs[SOC_GEMV_REG_N/4] == (job.n | 0x40000000u));
#endif
    const unsigned columns[] = {8, 9, 17};
    for (unsigned i = 0; i < sizeof(columns) / sizeof(columns[0]); ++i) {
        memset(&m, 0, sizeof(m)); job.n = columns[i];
        assert(soc_gemv_hal_run(&hal, &job, 10, &status) == 0);
        assert(m.polls == 2 && m.valid_reads == 2 && m.status_reads == 1 && m.writes == expected_writes);
    }
    memset(&m, 0, sizeof(m)); job.n = SOC_SWIGLU_FLAG | 1u;
    assert(soc_gemv_hal_run(&hal, &job, 10, &status) == 0);
    assert(m.polls == 2 && m.valid_reads == 2 && m.status_reads == 1 && m.writes == expected_writes);
    job.n = 1;
    memset(&m, 0, sizeof(m)); m.timeout = 1;
    assert(soc_gemv_hal_run(&hal, &job, 3, &status) == -1 && errno == ETIMEDOUT && hal.poisoned);
    assert(m.valid_reads == 1 && m.status_reads == 0);
    memset(&m, 0, sizeof(m)); hal.poisoned = 0; m.kernel_status = 4;
    assert(soc_gemv_hal_run(&hal, &job, 10, &status) == -1 && errno == EDOM && status == 4);
    memset(&m, 0, sizeof(m)); hal.poisoned = 0; m.invalid = 1;
    assert(soc_gemv_hal_run(&hal, &job, 10, &status) == -1 && errno == EPROTO && hal.poisoned);
    memset(&m, 0, sizeof(m)); hal.poisoned = 0; job.n = 0;
    assert(soc_gemv_hal_run(&hal, &job, 10, &status) == -1 && errno == EINVAL && !m.started);
    soc_trace_end();
    puts("trace HAL PASS: N=1/8/9/17, completion, timeout, invalid status, kernel error, shape rejection, register read counts");
}
