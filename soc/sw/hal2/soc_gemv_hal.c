#include "soc_gemv_hal.h"
#include "soc_repack.h"
#include "soc_trace.h"
#include <errno.h>

static int overlap(uint64_t a, uint64_t n, uint64_t b, uint64_t m) {
    return a < b + m && b < a + n;
}
static void address(soc_gemv_hal *h, uint32_t reg, uint64_t value) {
    h->io.write32(h->io.ctx, reg, (uint32_t)value);
    h->io.write32(h->io.ctx, reg + 4, (uint32_t)(value >> 32));
}
int soc_gemv_hal_prefetch_poll(soc_gemv_hal *h) {
    if (!h || h->poisoned) { errno = EIO; return -1; }
    if (!h->prefetch_pending) return h->prefetch_ready ? 1 : 0;
    uint32_t ctrl = h->io.read32(h->io.ctx, SOC_GEMV_REG_CTRL);
    h->prefetch_done_seen |= !!(ctrl & SOC_GEMV_DONE);
    if (!h->prefetch_done_seen || !(ctrl & SOC_GEMV_IDLE)) return 0;
    if (!(h->io.read32(h->io.ctx, SOC_GEMV_REG_STATUS_VALID) & 1) ||
        h->io.read32(h->io.ctx, SOC_GEMV_REG_STATUS) != 0 ||
        !(h->io.read32(h->io.ctx, SOC_GEMV_REG_PREFETCH_RESULT_VALID) & 1) ||
        h->io.read32(h->io.ctx, SOC_GEMV_REG_PREFETCH_RESULT) != 2) {
        h->poisoned = 1;
        errno = EPROTO;
        return -1;
    }
    h->prefetch_pending = 0;
    h->prefetch_ready = 1;
    h->prefetch_ready_ns = h->io.now_ns(h->io.ctx);
    h->last_prefetch_duration_ns = h->prefetch_ready_ns - h->prefetch_started_ns;
    h->prefetch_duration_ns += h->last_prefetch_duration_ns;
    return 1;
}
int soc_gemv_hal_prefetch_finish(soc_gemv_hal *h, uint64_t timeout_ns) {
    if (!h || !timeout_ns) { errno = EINVAL; return -1; }
    while (h->prefetch_pending) {
        int ready = soc_gemv_hal_prefetch_poll(h);
        if (ready < 0) return -1;
        if (h->io.now_ns(h->io.ctx) - h->prefetch_started_ns >= timeout_ns) {
            h->poisoned = 1;
            errno = ETIMEDOUT;
            return -1;
        }
    }
    return 0;
}
int soc_gemv_hal_prefetch_start(soc_gemv_hal *h, uint64_t q, uint64_t s,
                                uint32_t rows, uint32_t nb, uint32_t layout) {
    if (!h || !h->io.read32 || !h->io.write32 || !h->io.now_ns ||
        !h->io.to_device || !q || !s || q % 16 || s % 2 ||
        rows < 16 || rows > SOC_GEMV_MAX_ROWS || !nb || nb > SOC_GEMV_MAX_NB ||
        layout != 1) { errno = EINVAL; return -1; }
    if (h->poisoned) { errno = EIO; return -1; }
    if (h->prefetch_pending) { errno = EBUSY; return -1; }
    uint32_t ctrl = h->io.read32(h->io.ctx, SOC_GEMV_REG_CTRL);
    if (!(ctrl & SOC_GEMV_IDLE) || (ctrl & (SOC_GEMV_START | SOC_GEMV_AUTO_RESTART))) {
        errno = EBUSY; return -1;
    }
    (void)h->io.read32(h->io.ctx, SOC_GEMV_REG_STATUS_VALID);
    (void)h->io.read32(h->io.ctx, SOC_GEMV_REG_PREFETCH_RESULT_VALID);
    h->io.write32(h->io.ctx, SOC_GEMV_REG_GIE, 0);
    address(h, SOC_GEMV_REG_W, q);
    address(h, SOC_GEMV_REG_S, s);
    h->io.write32(h->io.ctx, SOC_GEMV_REG_ROWS, rows);
    h->io.write32(h->io.ctx, SOC_GEMV_REG_NB, nb);
    h->io.write32(h->io.ctx, SOC_GEMV_REG_N, 1u | SOC_COMPUTE_ORDER_FLAG);
    h->io.write32(h->io.ctx, SOC_GEMV_REG_PREFETCH_COMMAND, SOC_GEMV_PREFETCH_FILL);
    address(h, SOC_GEMV_REG_QUANT_IDENTITY, q);
    address(h, SOC_GEMV_REG_SCALE_IDENTITY, s);
    h->io.to_device(h->io.ctx);
    h->prefetch_ready = 0;
    h->prefetch_pending = 1;
    h->prefetch_done_seen = 0;
    h->prefetch_q = q; h->prefetch_s = s;
    h->prefetch_rows = rows; h->prefetch_nb = nb; h->prefetch_layout = layout;
    h->prefetch_started_ns = h->io.now_ns(h->io.ctx);
    h->prefetch_count++;
    h->io.write32(h->io.ctx, SOC_GEMV_REG_CTRL, SOC_GEMV_START);
    return 0;
}
int soc_gemv_hal_run(soc_gemv_hal *h, const soc_gemv_job *j,
                     uint64_t timeout, uint32_t *status) {
    if (!h || !j || !status || !h->io.read32 || !h->io.write32 ||
        !h->io.now_ns || !h->io.to_device || !h->io.to_cpu || !timeout)
        return soc_trace_fail("HAL_ARGUMENT_ERROR", EINVAL, "missing HAL/job/status/callback or timeout=0");
    soc_trace_log("HAL_ENTER", "M=%u blocks=%u N=%u timeout_ns=%llu", j->rows, j->nb, j->n, (unsigned long long)timeout);
    *status = UINT32_MAX;
    h->last_prefetch_hit = 0;
    h->last_prefetch_lead_ns = 0;
    if (h->poisoned) return soc_trace_fail("HAL_POISONED", EIO, "previous_completion_unknown=1");
    if (h->prefetch_pending && soc_gemv_hal_prefetch_finish(h, timeout))
        return soc_trace_fail("PREFETCH_TIMEOUT_OR_ERROR", errno, "poisoned=%d", h->poisoned);
    uint32_t columns = j->n & ~(SOC_SWIGLU_FLAG | SOC_COMPUTE_ORDER_FLAG);
    if ((j->n & SOC_COMPUTE_ORDER_FLAG) && (SOC_GEMM_WEIGHT_BITS != 4 || columns != 1))
        return soc_trace_fail("HAL_SHAPE_ERROR", EINVAL, "compute-order requires Q4 N=1");
    int fused = (j->n & SOC_SWIGLU_FLAG) != 0;
    if (fused && (SOC_GEMM_WEIGHT_BITS != 4 || (j->rows & 1u)))
        return soc_trace_fail("HAL_SHAPE_ERROR", EINVAL, "fused=%d rows=%u", fused, j->rows);
    if (!j->rows || j->rows > SOC_GEMV_MAX_ROWS || !j->nb || j->nb > SOC_GEMV_MAX_NB ||
        !columns || columns > SOC_GEMV_MAX_N)
        return soc_trace_fail("HAL_SHAPE_ERROR", EINVAL, "M=%u max_M=%u blocks=%u max_blocks=%u N=%u max_N=%u",
                              j->rows, SOC_GEMV_MAX_ROWS, j->nb, SOC_GEMV_MAX_NB, columns, SOC_GEMV_MAX_N);
    uint64_t a[] = {j->quants, j->scales, j->x, j->y};
    uint64_t n[] = {(uint64_t)j->rows * j->nb * SOC_WEIGHT_QUANT_BYTES,
                    (uint64_t)j->rows * j->nb * 2,
                    (uint64_t)columns * j->nb * 34,
                    (uint64_t)columns * (fused ? j->rows / 2 : j->rows) * 4};
    const unsigned align[] = {16, 2, 1, 4};
    for (unsigned i = 0; i < 4; ++i) {
        if (a[i] % align[i] || a[i] > UINT64_MAX - n[i])
            return soc_trace_fail("HAL_ADDRESS_ERROR", EINVAL, "buffer=%u address=0x%llx bytes=%llu alignment=%u",
                                  i, (unsigned long long)a[i], (unsigned long long)n[i], align[i]);
        for (unsigned k = 0; k < i; ++k)
            if (overlap(a[i], n[i], a[k], n[k]))
                return soc_trace_fail("HAL_OVERLAP_ERROR", EINVAL, "buffer=%u overlaps=%u", i, k);
    }
    uint32_t ctrl = h->io.read32(h->io.ctx, SOC_GEMV_REG_CTRL);
    soc_trace_log("HW_CONTROL_BEFORE", "ctrl=0x%08x idle=%u done=%u start=%u", ctrl,
                  !!(ctrl & SOC_GEMV_IDLE), !!(ctrl & SOC_GEMV_DONE), !!(ctrl & SOC_GEMV_START));
    if (!(ctrl & SOC_GEMV_IDLE) || (ctrl & (SOC_GEMV_AUTO_RESTART | SOC_GEMV_START)))
        return soc_trace_fail("HAL_BUSY_ERROR", EBUSY, "ctrl=0x%08x no_start_written=1", ctrl);
    /* Reading CTRL clears stale DONE; reading VALID clears stale output-valid. */
    (void)h->io.read32(h->io.ctx, SOC_GEMV_REG_STATUS_VALID);
    h->io.write32(h->io.ctx, SOC_GEMV_REG_GIE, 0); /* Polling, no interrupts. */
    address(h, SOC_GEMV_REG_W, j->quants);
    address(h, SOC_GEMV_REG_S, j->scales);
    address(h, SOC_GEMV_REG_X, j->x);
    address(h, SOC_GEMV_REG_Y, j->y);
    h->io.write32(h->io.ctx, SOC_GEMV_REG_ROWS, j->rows);
    h->io.write32(h->io.ctx, SOC_GEMV_REG_NB, j->nb);
    h->io.write32(h->io.ctx, SOC_GEMV_REG_N, j->n);
    uint32_t command = SOC_GEMV_PREFETCH_NORMAL;
    if (h->prefetch_ready && h->prefetch_q == j->quants &&
        h->prefetch_s == j->scales && h->prefetch_rows == j->rows &&
        h->prefetch_nb == j->nb && h->prefetch_layout ==
            !!(j->n & SOC_COMPUTE_ORDER_FLAG)) {
        command = SOC_GEMV_PREFETCH_USE;
        h->last_prefetch_lead_ns = h->io.now_ns(h->io.ctx) - h->prefetch_ready_ns;
        h->prefetch_lead_ns += h->last_prefetch_lead_ns;
    }
    if (h->prefetch_ready) {
        if (command == SOC_GEMV_PREFETCH_USE) h->prefetch_hits++;
        else h->prefetch_misses++;
    }
    h->prefetch_ready = 0;
    h->io.write32(h->io.ctx, SOC_GEMV_REG_PREFETCH_COMMAND, command);
    address(h, SOC_GEMV_REG_QUANT_IDENTITY, j->quants);
    address(h, SOC_GEMV_REG_SCALE_IDENTITY, j->scales);
    soc_trace_log("HW_REGISTERS_WRITTEN", "W=0x%llx S=0x%llx X=0x%llx Y=0x%llx M=%u NB=%u N=%u",
                  (unsigned long long)j->quants, (unsigned long long)j->scales,
                  (unsigned long long)j->x, (unsigned long long)j->y, j->rows, j->nb, j->n);
    h->io.to_device(h->io.ctx);
    soc_trace_log("HW_START_REQUEST", "next=write_start_and_poll timing_window_has_no_prints=1");
    soc_poll_profile profile;
    soc_poll_profile_begin(&profile);
    uint64_t start = h->io.now_ns(h->io.ctx);
    h->io.write32(h->io.ctx, SOC_GEMV_REG_CTRL, SOC_GEMV_START);
    int done = 0;
    int timed_out = 0;
    uint64_t polls = 0;
    uint32_t first_ctrl = 0;
    for (;;) {
        ctrl = h->io.read32(h->io.ctx, SOC_GEMV_REG_CTRL);
        if (++polls == 1) first_ctrl = ctrl;
        done |= !!(ctrl & SOC_GEMV_DONE);
        if (done && (ctrl & SOC_GEMV_IDLE)) break;
        if (h->io.now_ns(h->io.ctx) - start >= timeout) {
            timed_out = 1;
            break;
        }
    }
    uint64_t elapsed_ns = h->io.now_ns(h->io.ctx) - start;
    soc_decode_profile_poll(start, elapsed_ns, polls, timed_out);
    soc_poll_profile_end(&profile, j->rows, j->nb, j->n, polls, elapsed_ns, timed_out);
    // Emit stored observations after the timing window; no extra AXI register reads.
    soc_trace_log("HW_START_WRITTEN", "offset=0x00 value=0x01 deferred_log=1");
    soc_trace_log("HW_FIRST_POLL", "ctrl=0x%08x idle=%u done=%u start=%u deferred_log=1", first_ctrl,
                  !!(first_ctrl & SOC_GEMV_IDLE), !!(first_ctrl & SOC_GEMV_DONE), !!(first_ctrl & SOC_GEMV_START));
    if (timed_out) {
        h->poisoned = 1;
        return soc_trace_fail("HW_TIMEOUT", ETIMEDOUT, "last_ctrl=0x%08x done_seen=%d polls=%llu timeout_ns=%llu poisoned=1",
                              ctrl, done, (unsigned long long)polls, (unsigned long long)timeout);
    }
    soc_trace_log("HW_DONE_OBSERVED", "ctrl=0x%08x done_seen=1 idle=1 polls=%llu start_to_done_ns=%llu", ctrl,
                  (unsigned long long)polls, (unsigned long long)elapsed_ns);
    h->io.to_cpu(h->io.ctx);
    uint32_t valid = h->io.read32(h->io.ctx, SOC_GEMV_REG_STATUS_VALID);
    if (!(valid & 1)) {
        h->poisoned = 1;
        return soc_trace_fail("HW_STATUS_INVALID", EPROTO, "valid=0x%08x poisoned=1", valid);
    }
    *status = h->io.read32(h->io.ctx, SOC_GEMV_REG_STATUS);
    if (*status != 0) return soc_trace_fail("HW_KERNEL_ERROR", EDOM, "kernel_status=%u", *status);
    if (command == SOC_GEMV_PREFETCH_USE) {
        if (!(h->io.read32(h->io.ctx, SOC_GEMV_REG_PREFETCH_RESULT_VALID) & 1) ||
            h->io.read32(h->io.ctx, SOC_GEMV_REG_PREFETCH_RESULT) != 1) {
            h->poisoned = 1;
            return soc_trace_fail("PREFETCH_TAG_MISMATCH", EPROTO,
                                  "expected_hardware_prefetch_hit=1 poisoned=1");
        }
        h->last_prefetch_hit = 1;
    }
    soc_trace_log("HW_STATUS_OK", "kernel_status=0 output_sync_pending=1");
    soc_trace_bandwidth(j->rows, j->nb, columns, fused, elapsed_ns);
    return 0;
}
