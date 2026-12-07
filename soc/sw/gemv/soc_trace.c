#define _GNU_SOURCE 1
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
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

static pthread_once_t trace_once = PTHREAD_ONCE_INIT;
static pthread_once_t build_once = PTHREAD_ONCE_INIT;
static int trace_on;
static int bandwidth_on;
static int poll_profile_on;
static atomic_uint_fast64_t next_profile_job;
static atomic_uint_fast64_t next_call;
static _Thread_local uint64_t current_call;

enum { BW_WEIGHTS, BW_SCALES, BW_ACTIVATION, BW_OUTPUT, BW_PORTS };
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
    value = getenv("SOC_GEMV_PROFILE");
    poll_profile_on = value && value[0] && strcmp(value, "0") != 0;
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

static int profile_clock(clockid_t clock_id, uint64_t *ns) {
    struct timespec ts;
    if (clock_gettime(clock_id, &ts)) return errno;
    *ns = (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
    return 0;
}

static int profile_switches(soc_poll_profile *s) {
#if defined(__linux__) && defined(RUSAGE_THREAD)
    struct rusage usage;
    if (getrusage(RUSAGE_THREAD, &usage)) return errno;
    s->voluntary = usage.ru_nvcsw;
    s->involuntary = usage.ru_nivcsw;
    return 0;
#else
    (void)s;
    return ENOTSUP;
#endif
}

void soc_poll_profile_begin(soc_poll_profile *s) {
    int saved = errno;
    (void)soc_trace_enabled();
    memset(s, 0, sizeof(*s));
    if (poll_profile_on) {
        s->enabled = 1;
        s->job = atomic_fetch_add_explicit(&next_profile_job, 1, memory_order_relaxed) + 1;
        s->switches_error = profile_switches(s);
        s->cpu_error = profile_clock(CLOCK_THREAD_CPUTIME_ID, &s->cpu_ns);
        s->wall_error = profile_clock(CLOCK_MONOTONIC, &s->wall_ns);
    }
    errno = saved;
}

void soc_poll_profile_end(const soc_poll_profile *s, uint32_t rows,
                          uint32_t blocks, uint32_t wire_n,
                          uint64_t polls, uint64_t start_to_done_ns, int timed_out) {
    if (!s->enabled) return;
    int saved = errno;
    soc_poll_profile end = {0};
    end.wall_error = profile_clock(CLOCK_MONOTONIC, &end.wall_ns);
    end.cpu_error = profile_clock(CLOCK_THREAD_CPUTIME_ID, &end.cpu_ns);
    end.switches_error = profile_switches(&end);
    int wall_error = s->wall_error ? s->wall_error : end.wall_error;
    int cpu_error = s->cpu_error ? s->cpu_error : end.cpu_error;
    int switches_error = s->switches_error ? s->switches_error : end.switches_error;
    uint64_t wall = wall_error ? 0 : end.wall_ns - s->wall_ns;
    uint64_t cpu = cpu_error ? 0 : end.cpu_ns - s->cpu_ns;
    // The CPU clock brackets the wall clock. Keep small negative differences
    // visible; this estimate is not an FPGA cycle count or exact off-CPU time.
    int64_t gap = wall_error || cpu_error ? 0 : (int64_t)wall - (int64_t)cpu;
    metric("POLL_PROFILE", "job=%" PRIu64 " M=%u blocks=%u N=%u fused=%u compute_order=%u"
           " completion=%s polls=%" PRIu64 " start_to_done_ns=%" PRIu64
           " wall_ns=%" PRIu64 " thread_cpu_ns=%" PRIu64 " wall_minus_cpu_ns=%" PRId64
           " voluntary_csw=%" PRId64 " involuntary_csw=%" PRId64
           " wall_errno=%d cpu_errno=%d csw_errno=%d",
           s->job, rows, blocks, wire_n & 0x3fffffffu,
           (wire_n >> 31) & 1u, (wire_n >> 30) & 1u,
           timed_out ? "timeout" : "done", polls, start_to_done_ns,
           wall, cpu, gap,
           switches_error ? 0 : end.voluntary - s->voluntary,
           switches_error ? 0 : end.involuntary - s->involuntary,
           wall_error, cpu_error, switches_error);
    errno = saved;
}

static void print_bandwidth(const char *scope, const char *mode, const bandwidth_stats *s) {
    static const char *ports[] = {"m_axi_weights", "m_axi_scales", "m_axi_activation", "m_axi_output_r"};
    static const char *paths[] = {"HP0", "HP1", "HP2", "HP3"};
    uint64_t total = 0;
    for (unsigned p = 0; p < BW_PORTS; ++p) {
        total += s->bytes[p];
        metric("PORT_BANDWIDTH", "scope=%s mode=%s port=%s mapped_to=%s direction=%s jobs=%" PRIu64
               " estimated_payload_bytes=%" PRIu64 " elapsed_ns=%" PRIu64 " effective_GBps=%.6f byte_source=HLS_Q4_L16_model timing=host_start_to_done axi_counters=0",
               scope, mode, ports[p], paths[p], p == BW_OUTPUT ? "write" : "read", s->jobs,
               s->bytes[p], s->elapsed_ns, (double)s->bytes[p] / (double)s->elapsed_ns);
    }
    metric("PORT_BANDWIDTH", "scope=%s mode=%s port=all jobs=%" PRIu64
           " estimated_payload_bytes=%" PRIu64 " elapsed_ns=%" PRIu64 " effective_GBps=%.6f byte_source=HLS_Q4_L16_model timing=host_start_to_done axi_counters=0",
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

/* Optional per-job decode measurements. Logging happens after the timed call. */
static pthread_once_t decode_once = PTHREAD_ONCE_INIT;
static FILE *decode_file;
static atomic_uint_fast64_t decode_sequence;
static _Thread_local struct {
    int active, rc, clock_error, timed_out;
    uint32_t rows, blocks;
    int fused;
    uint64_t seq, polls, stamp[SOC_DP_POINTS];
    char name[128];
} decode_sample;
static const char *decode_phase_names[SOC_DP_POINTS - 1] = {
    "quantize", "dispatch_pre", "cache_lookup", "backend_entry", "buffer_setup",
    "activation_copy", "activation_sync", "output_prepare", "ownership_before", "register_submit",
    "poll_wait", "completion_status", "ownership_after", "output_sync",
    "output_copy", "backend_tail", "dispatch_tail"
};

static void decode_close(void) {
    if (decode_file) fclose(decode_file);
    decode_file = NULL;
}
static void decode_init(void) {
    const char *path = getenv("SOC_DECODE_PROFILE_PATH");
    if (!path || !*path) return;
    decode_file = fopen(path, "w");
    if (!decode_file) { perror("SOC_DECODE_PROFILE_PATH"); abort(); }
    fprintf(decode_file, "seq,name,M,nb,N,fused,rc,complete,clock_error,polls");
    for (unsigned i = 0; i < SOC_DP_POINTS - 1; ++i)
        fprintf(decode_file, ",%s_ns", decode_phase_names[i]);
    fprintf(decode_file, ",total_ns\n");
    fflush(decode_file);
    atexit(decode_close);
}
int soc_decode_profile_enabled(void) {
    int saved = errno;
    pthread_once(&decode_once, decode_init);
    errno = saved;
    return decode_file != NULL;
}
void soc_decode_profile_mark(enum soc_decode_point point) {
    if (!decode_sample.active) return;
    int saved = errno;
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) decode_sample.clock_error = errno;
    else decode_sample.stamp[point] = (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
    errno = saved;
}
void soc_decode_profile_begin(const char *name, uint32_t rows, uint32_t blocks,
                              uint32_t columns, int fused) {
    if (columns != 1 || !soc_decode_profile_enabled()) return;
    memset(&decode_sample, 0, sizeof(decode_sample));
    decode_sample.active = 1;
    decode_sample.rc = -1;
    decode_sample.rows = rows;
    decode_sample.blocks = blocks;
    decode_sample.fused = fused;
    decode_sample.seq = atomic_fetch_add(&decode_sequence, 1) + 1;
    snprintf(decode_sample.name, sizeof(decode_sample.name), "%s", name ? name : "unknown");
    for (char *p = decode_sample.name; *p; ++p)
        if (*p == ',' || *p == '\n' || *p == '\r' || *p == '"') *p = '_';
    soc_decode_profile_mark(SOC_DP_BEGIN);
}
void soc_decode_profile_poll(uint64_t start_ns, uint64_t elapsed_ns,
                             uint64_t polls, int timed_out) {
    if (!decode_sample.active) return;
    decode_sample.stamp[SOC_DP_START] = start_ns;
    decode_sample.stamp[SOC_DP_DONE] = start_ns + elapsed_ns;
    decode_sample.polls = polls;
    decode_sample.timed_out = timed_out;
}
void soc_decode_profile_backend_end(int rc) {
    if (!decode_sample.active) return;
    decode_sample.rc = rc;
    soc_decode_profile_mark(SOC_DP_BACKEND_END);
}
void soc_decode_profile_end(void) {
    if (!decode_sample.active) return;
    int saved = errno;
    soc_decode_profile_mark(SOC_DP_END);
    decode_sample.active = 0;
    int complete = !decode_sample.clock_error && !decode_sample.timed_out && decode_sample.rc == 0;
    int64_t durations[SOC_DP_POINTS - 1];
    for (unsigned i = 0; i < SOC_DP_POINTS - 1; ++i) {
        uint64_t a = decode_sample.stamp[i], b = decode_sample.stamp[i + 1];
        durations[i] = a && b >= a ? (int64_t)(b - a) : -1;
        if (durations[i] < 0) complete = 0;
    }
    uint64_t first = decode_sample.stamp[SOC_DP_BEGIN], last = decode_sample.stamp[SOC_DP_END];
    int64_t total = first && last >= first ? (int64_t)(last - first) : -1;
    flockfile(decode_file);
    fprintf(decode_file, "%" PRIu64 ",%s,%u,%u,1,%d,%d,%d,%d,%" PRIu64,
            decode_sample.seq, decode_sample.name, decode_sample.rows, decode_sample.blocks,
            decode_sample.fused, decode_sample.rc, complete, decode_sample.clock_error, decode_sample.polls);
    for (unsigned i = 0; i < SOC_DP_POINTS - 1; ++i)
        fprintf(decode_file, ",%" PRId64, durations[i]);
    fprintf(decode_file, ",%" PRId64 "\n", total);
    fflush(decode_file);
    int failed = ferror(decode_file);
    funlockfile(decode_file);
    if (failed) { fputs("decode profile write failed\n", stderr); abort(); }
    errno = saved;
}
