#include "soc_gemv_hal.h"
#include "soc_repack.h"
#include "soc_trace.h"
#include <errno.h>
#include <stdlib.h>

static int overlap(uint64_t a, uint64_t n, uint64_t b, uint64_t m) {
    return a < b + m && b < a + n;
}
static void address(soc_gemv_hal *h, uint32_t reg, uint64_t value) {
    h->io.write32(h->io.ctx, reg, (uint32_t)value);
    h->io.write32(h->io.ctx, reg + 4, (uint32_t)(value >> 32));
}
int soc_gemv_hal_run(soc_gemv_hal *h, const soc_gemv_job *j,
                     uint64_t timeout, uint32_t *status) {
    if (!h || !j || !status || !h->io.read32 || !h->io.write32 ||
        !h->io.now_ns || !h->io.to_device || !h->io.to_cpu || !timeout)
        return soc_trace_fail("HAL_ARGUMENT_ERROR", EINVAL, "missing HAL/job/status/callback or timeout=0");
    soc_trace_log("HAL_ENTER", "M=%u blocks=%u N=%u timeout_ns=%llu", j->rows, j->nb, j->n, (unsigned long long)timeout);
    *status = UINT32_MAX;
    if (h->poisoned) return soc_trace_fail("HAL_POISONED", EIO, "previous_completion_unknown=1");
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
    const char *diag = getenv("SOC_GEMV_DIAG");
    if (diag && diag[0] == '1' && diag[1] == '\0' && columns == 1 &&
        ((fused && j->rows == 9216 && j->nb == 32) ||
         (!fused && j->rows == 1024 && j->nb == 144) ||
         (!fused && j->rows == 65536 && j->nb == 32))) {
        static unsigned samples[3];
        unsigned shape = fused ? 0 : (j->nb == 144 ? 1 : 2);
        if (samples[shape]++ < 8) {
            uint32_t count[19];
            for (uint32_t i = 0; i < 19; ++i) {
                h->io.write32(h->io.ctx, SOC_GEMV_REG_DIAG_SELECT, i);
                count[i] = h->io.read32(h->io.ctx, SOC_GEMV_REG_DIAG_DATA);
            }
            if (count[0] != 0x46324433u)
                return soc_trace_fail("HW_DIAG_MISMATCH", EPROTO,
                                      "expected=F2D3 observed=0x%08x; load the matching counter overlay", count[0]);
            soc_trace_printf("soc_gemv hw_diag M=%u nb=%u fused=%d elapsed_ns=%llu "
                             "cycles=%u q_full=%u s_full=%u q_empty=%u s_empty=%u out_full=%u slots=%u "
                             "w_ar_stall=%u w_r_beats=%u w_r_gap=%u "
                             "s_ar_stall=%u s_r_beats=%u s_r_gap=%u "
                             "x_ar_stall=%u x_r_beats=%u x_r_gap=%u act_cycles=%u compute_cycles=%u\n",
                             j->rows, j->nb, fused, (unsigned long long)elapsed_ns,
                             count[1], count[2], count[3], count[4], count[5], count[6], count[7],
                             count[8], count[9], count[10], count[11], count[12], count[13],
                             count[14], count[15], count[16], count[17], count[18]);
        }
    }
    soc_trace_log("HW_STATUS_OK", "kernel_status=0 output_sync_pending=1");
    soc_trace_bandwidth(j->rows, j->nb, columns, fused, elapsed_ns);
    return 0;
}
