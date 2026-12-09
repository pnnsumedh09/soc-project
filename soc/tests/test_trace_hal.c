#include "soc_gemv_hal.h"
#include "soc_swiglu.h"
#include "soc_trace.h"
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    int started, polls, status_reads, valid_reads, writes, timeout, invalid;
    uint32_t kernel_status, wire_n, command;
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
    if (reg == SOC_GEMV_REG_PREFETCH_RESULT_VALID) return 1;
    if (reg == SOC_GEMV_REG_PREFETCH_RESULT) return m->command == SOC_GEMV_PREFETCH_FILL ? 2 : 1;
    assert(0);
    return 0;
}
static void write32(void *ctx, uint32_t reg, uint32_t value) {
    mock *m = ctx;
    m->writes++;
    if (reg == SOC_GEMV_REG_N) m->wire_n = value;
    if (reg == SOC_GEMV_REG_PREFETCH_COMMAND) m->command = value;
    if (reg == SOC_GEMV_REG_CTRL) { assert(value == SOC_GEMV_START); m->started = 1; }
}
static uint64_t now(void *ctx) { mock *m = ctx; return ++m->tick; }
static void barrier(void *ctx) { (void)ctx; }

int main(void) {
    mock m = {0};
    soc_gemv_hal hal = {0};
    hal.io = (soc_gemv_io){&m, read32, write32, now, barrier, barrier};
    soc_gemv_job job = {0x10000, 0x20000, 0x30000, 0x40000, 2, 1, 1};
    uint32_t status;
    soc_trace_begin();
    errno = EACCES;
    soc_trace_log("TEST_ERRNO", "preserve=1");
    assert(errno == EACCES);
    assert(soc_gemv_hal_run(&hal, &job, 10, &status) == 0);
    assert(status == 0 && m.polls == 2 && m.valid_reads == 2 && m.status_reads == 1);
    assert(m.writes == 18); // GIE, addresses, shape, prefetch mode/tag, START.
    const unsigned columns[] = {8, 9, 17};
    for (unsigned i = 0; i < sizeof(columns) / sizeof(columns[0]); ++i) {
        memset(&m, 0, sizeof(m)); job.n = columns[i];
        assert(soc_gemv_hal_run(&hal, &job, 10, &status) == 0);
        assert(m.polls == 2 && m.valid_reads == 2 && m.status_reads == 1 && m.writes == 18);
    }
    memset(&m, 0, sizeof(m)); job.n = SOC_SWIGLU_FLAG | 1u;
    assert(soc_gemv_hal_run(&hal, &job, 10, &status) == 0);
    assert(m.polls == 2 && m.valid_reads == 2 && m.status_reads == 1 && m.writes == 18);
    memset(&m, 0, sizeof(m)); job.n = SOC_COMPUTE_ORDER_FLAG | SOC_SWIGLU_FLAG | 1u;
    assert(soc_gemv_hal_run(&hal, &job, 10, &status) == 0);
    assert(m.wire_n == job.n);
    memset(&m, 0, sizeof(m)); job.rows = 16;
    assert(soc_gemv_hal_prefetch_start(&hal, job.quants, job.scales, 16, 1, 1) == 0);
    assert(soc_gemv_hal_prefetch_start(&hal, job.quants, job.scales, 16, 1, 1) == -1 && errno == EBUSY);
    assert(soc_gemv_hal_prefetch_finish(&hal, 100) == 0 && hal.prefetch_ready);
    memset(&m, 0, sizeof(m));
    assert(soc_gemv_hal_run(&hal, &job, 100, &status) == 0);
    assert(hal.prefetch_hits == 1 && !hal.prefetch_ready);
    memset(&m, 0, sizeof(m));
    assert(soc_gemv_hal_prefetch_start(&hal, job.quants, job.scales, 16, 1, 1) == 0);
    assert(soc_gemv_hal_prefetch_finish(&hal, 100) == 0);
    memset(&m, 0, sizeof(m)); job.quants += 16;
    assert(soc_gemv_hal_run(&hal, &job, 100, &status) == 0);
    assert(hal.prefetch_misses == 1 && !hal.prefetch_ready);
    job.quants -= 16;
    job.rows = 2;
    memset(&m, 0, sizeof(m)); job.n = SOC_COMPUTE_ORDER_FLAG | 2u;
    assert(soc_gemv_hal_run(&hal, &job, 10, &status) == -1 && errno == EINVAL && !m.writes);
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
