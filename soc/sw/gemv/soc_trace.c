#define _POSIX_C_SOURCE 200809L
#include "soc_trace.h"
#include "soc_gemv.h"
#include "soc_repack.h"

#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static pthread_once_t trace_once = PTHREAD_ONCE_INIT;
static pthread_once_t build_once = PTHREAD_ONCE_INIT;
static int trace_on;
static int bandwidth_on;
static atomic_uint_fast64_t next_call;
static _Thread_local uint64_t current_call;

enum { BW_WEIGHTS, BW_SCALES, BW_ACTIVATION, BW_OUTPUT,
#if SOC_GEMM_BLOCK64
       BW_WEIGHTS_B, BW_SCALES_B,
#endif
       BW_PORTS };
typedef struct {
    uint64_t jobs, elapsed_ns, bytes[BW_PORTS];
} bandwidth_stats;
static bandwidth_stats bandwidth[4]; // GEMV, GEMM, fused GEMV, fused GEMM.
static pthread_mutex_t bandwidth_lock = PTHREAD_MUTEX_INITIALIZER;
static void print_bandwidth_summary(void);

static void trace_init(void) {
    const char *value = getenv("SOC_GEMV_TRACE");
    trace_on = !value || strcmp(value, "0") != 0;
    value = getenv("SOC_GEMV_BANDWIDTH");
    bandwidth_on = !value || strcmp(value, "0") != 0;
    if (bandwidth_on) atexit(print_bandwidth_summary);
}

int soc_trace_enabled(void) {
    int saved = errno;
    pthread_once(&trace_once, trace_init);
    errno = saved;
    return trace_on;
}

static void emit(const char *event, int error, const char *format, va_list args) {
    struct timespec ts = {0, 0};
    (void)clock_gettime(CLOCK_MONOTONIC, &ts);
    flockfile(stdout);
    fprintf(stdout, "[soc-fpga] pid=%ld call=%" PRIu64 " time=%lld.%09ld event=%s ",
            (long)getpid(), current_call, (long long)ts.tv_sec, ts.tv_nsec, event);
    if (error >= 0) fprintf(stdout, "rc=-1 errno=%d (%s) ", error, error ? strerror(error) : "not supplied by failing operation");
    vfprintf(stdout, format, args);
    fputc('\n', stdout);
    fflush(stdout);
    funlockfile(stdout);
}

void soc_trace_printf(const char *format, ...) {
    int saved = errno;
    va_list args;
    va_start(args, format);
    flockfile(stdout);
    vfprintf(stdout, format, args);
    // Preserve diagnostics when strict mode aborts with stdout redirected.
    fflush(stdout);
    funlockfile(stdout);
    va_end(args);
    errno = saved;
}

void soc_trace_log(const char *event, const char *format, ...) {
    int saved = errno;
    if (soc_trace_enabled()) {
        va_list args;
        va_start(args, format);
        emit(event, -1, format, args);
        va_end(args);
    }
    errno = saved;
}

int soc_trace_fail(const char *stage, int error, const char *format, ...) {
    va_list args;
    va_start(args, format);
    emit(stage, error, format, args);
    va_end(args);
    errno = error;
    return -1;
}

static void print_build(void) {
#ifdef SOC_GEMV_WITH_FPGA
    const int fpga = 1;
#else
    const int fpga = 0;
#endif
    soc_trace_log("BUILD_HOOK", "ggml_soc_hook=1 weight_bits=%d fpga_compiled=%d trace_default=1 trace=%d",
                  SOC_GEMM_WEIGHT_BITS, fpga, soc_trace_enabled());
}

void soc_trace_build(void) {
    int saved = errno;
    pthread_once(&build_once, print_build);
    errno = saved;
}

uint64_t soc_trace_begin(void) {
    current_call = atomic_fetch_add_explicit(&next_call, 1, memory_order_relaxed) + 1;
    return current_call;
}

uint64_t soc_trace_id(void) { return current_call; }
void soc_trace_end(void) { current_call = 0; }

static void metric(const char *event, const char *format, ...) {
    int saved = errno;
    va_list args;
    va_start(args, format);
    emit(event, -1, format, args);
    va_end(args);
    errno = saved;
}

static void print_bandwidth(const char *scope, const char *mode, const bandwidth_stats *s) {
    #if SOC_GEMM_BLOCK64
    static const char *ports[] = {"m_axi_weights", "m_axi_scales", "m_axi_activation", "m_axi_output_r", "m_axi_weights_b", "m_axi_scales_b"};
    static const char *paths[] = {"HP0", "HP2", "HP2", "HP3", "HP1", "HP2"};
#else
    static const char *ports[] = {"m_axi_weights", "m_axi_scales", "m_axi_activation", "m_axi_output_r"};
    static const char *paths[] = {"HP0", "HP1", "HP2", "HP3"};
#endif
    uint64_t total = 0;
    for (unsigned p = 0; p < BW_PORTS; ++p) {
        total += s->bytes[p];
        metric("PORT_BANDWIDTH", "scope=%s mode=%s port=%s mapped_to=%s direction=%s jobs=%" PRIu64
               " estimated_payload_bytes=%" PRIu64 " elapsed_ns=%" PRIu64 " effective_GBps=%.6f byte_source=compiled_HLS_payload_model timing=host_start_to_done axi_counters=0",
               scope, mode, ports[p], paths[p], p == BW_OUTPUT ? "write" : "read", s->jobs,
               s->bytes[p], s->elapsed_ns, (double)s->bytes[p] / (double)s->elapsed_ns);
    }
    metric("PORT_BANDWIDTH", "scope=%s mode=%s port=all jobs=%" PRIu64
           " estimated_payload_bytes=%" PRIu64 " elapsed_ns=%" PRIu64 " effective_GBps=%.6f byte_source=compiled_HLS_payload_model timing=host_start_to_done axi_counters=0",
           scope, mode, s->jobs, total, s->elapsed_ns, (double)total / (double)s->elapsed_ns);
}

void soc_trace_bandwidth(uint32_t rows, uint32_t blocks, uint32_t columns,
                         int fused, uint64_t elapsed_ns) {
    int saved = errno;
    (void)soc_trace_enabled();
    if (!bandwidth_on) { errno = saved; return; }
    if (!elapsed_ns) {
        metric("PORT_BANDWIDTH_UNAVAILABLE", "reason=zero_elapsed_time M=%u blocks=%u N=%u", rows, blocks, columns);
        errno = saved;
        return;
    }
    // The 250 MHz overlay uses 16 scheduling contexts. M is the physical
    // row count, including both gate and up rows in a fused job.
    const uint32_t tile_width = 16;
    uint64_t tiles = ((uint64_t)columns + tile_width - 1) / tile_width;
    bandwidth_stats sample = {1, elapsed_ns, {
        (uint64_t)rows * blocks * SOC_WEIGHT_QUANT_BYTES * tiles,
        (uint64_t)rows * blocks * 2 * tiles,
        (uint64_t)columns * blocks * SOC_Q8_0_BLOCK_BYTES,
        (uint64_t)columns * (fused ? rows / 2 : rows) * sizeof(float)
    }};
#if SOC_GEMM_BLOCK64
    uint64_t first_blocks, second_blocks;
    if (columns == 1) {
        // Decode reads both complete padded half streams from DDR.
        first_blocks = second_blocks = soc_q8r_block64_half_blocks(rows, blocks);
    } else {
        // GEMM skips padded blocks in the conditional indexed loader.
        first_blocks = (uint64_t)rows * tiles *
                       ((blocks / 32) * 16 + ((blocks % 32) < 16 ? blocks % 32 : 16));
        second_blocks = (uint64_t)rows * tiles * blocks - first_blocks;
    }
    sample.bytes[BW_WEIGHTS] = first_blocks * SOC_WEIGHT_QUANT_BYTES;
    sample.bytes[BW_WEIGHTS_B] = second_blocks * SOC_WEIGHT_QUANT_BYTES;
    sample.bytes[BW_SCALES] = first_blocks * 2;
    sample.bytes[BW_SCALES_B] = second_blocks * 2;
#endif
    pthread_mutex_lock(&bandwidth_lock);
    unsigned mode = (fused ? 2u : 0u) + (columns == 1 ? 0u : 1u);
    bandwidth_stats *sum = &bandwidth[mode];
    ++sum->jobs;
    sum->elapsed_ns += elapsed_ns;
    for (unsigned p = 0; p < BW_PORTS; ++p) sum->bytes[p] += sample.bytes[p];
    pthread_mutex_unlock(&bandwidth_lock);
    static const char *names[] = {"GEMV", "GEMM", "FUSED_GEMV", "FUSED_GEMM"};
    if (trace_on) print_bandwidth("job", names[mode], &sample);
    errno = saved;
}

static void print_bandwidth_summary(void) {
    bandwidth_stats snapshot[4], total = {0};
    pthread_mutex_lock(&bandwidth_lock);
    memcpy(snapshot, bandwidth, sizeof(snapshot));
    pthread_mutex_unlock(&bandwidth_lock);
    static const char *names[] = {"GEMV", "GEMM", "FUSED_GEMV", "FUSED_GEMM"};
    for (unsigned mode = 0; mode < 4; ++mode) {
        if (!snapshot[mode].jobs) continue;
        print_bandwidth("summary", names[mode], &snapshot[mode]);
        total.jobs += snapshot[mode].jobs;
        total.elapsed_ns += snapshot[mode].elapsed_ns;
        for (unsigned p = 0; p < BW_PORTS; ++p) total.bytes[p] += snapshot[mode].bytes[p];
    }
    if (total.jobs) print_bandwidth("summary", "ALL", &total);
    else metric("PORT_BANDWIDTH_UNAVAILABLE", "reason=no_successful_timed_FPGA_jobs");
}
