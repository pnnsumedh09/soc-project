/*
 * soc_gemv.c - weight cache, backend dispatch, fallback, verification, stats
 * (plan tasks P2.2 / P2.3). See soc_gemv.h.
 */
#define _POSIX_C_SOURCE 200809L

#include "soc_gemv.h"
#include "soc_gemv_backend.h"
#include "soc_layer_profile.h"
#include "soc_repack.h"
#include "soc_trace.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ------------------------------------------------------------------------- */
/* Weight cache                                                               */
/* ------------------------------------------------------------------------- */

/* Qwen2.5-0.5B has 169 offloadable matrices; leave plenty of headroom.
 * Must be a power of two. When full, extra matrices run on the CPU. */
#define CACHE_SLOTS 1024
#ifndef SOC_GEMM_COMPUTE_ORDER
#define SOC_GEMM_COMPUTE_ORDER 0
#endif
#if SOC_GEMM_COMPUTE_ORDER && SOC_GEMM_WEIGHT_BITS != 4
#error "Compute-order cache requires Q4 weights"
#endif

enum { SLOT_EMPTY = 0, SLOT_READY, SLOT_CPU_ONLY };

typedef struct {
    int           state;
    const void   *w;                         /* key: weight pointer ...       */
    size_t        stride;                    /* ... plus shape                */
    uint32_t      rows, nb;
    int           compute_order;
    unsigned char head[SOC_Q8_0_BLOCK_BYTES];/* first and last block, to detect */
    unsigned char tail[SOC_Q8_0_BLOCK_BYTES];/* reuse of the address for new data */
    const void   *up; // optional second key; rows counts both matrices
    unsigned char up_head[SOC_WEIGHT_BLOCK_BYTES], up_tail[SOC_WEIGHT_BLOCK_BYTES];
    soc_q8r_mat   mat;
    void         *q_handle, *s_handle;
    uint64_t      q_dev, s_dev;
} slot_t;

static slot_t g_slots[CACHE_SLOTS];

/* ------------------------------------------------------------------------- */
/* Global state                                                               */
/* ------------------------------------------------------------------------- */

static pthread_once_t  g_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;

static int g_enabled, g_verify, g_print_stats, g_strict, g_fused, g_decode_only, g_columnwise;
static int g_early_prefetch, g_prefetch_inflight;
static const soc_gemv_backend *g_be;
static soc_gemv_stats g_st;

static float  *g_ref_buf;          /* scratch for verification */
static size_t  g_ref_cap;

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static int env_flag(const char *name, int dflt)
{
    const char *v = getenv(name);
    if (!v || !*v)
        return dflt;
    return !(v[0] == '0' && v[1] == '\0');
}

static void at_exit_handler(void)
{
    if (g_print_stats)
        soc_gemv_print_stats();
    soc_gemv_shutdown();
    if (g_enabled && g_be)
        g_be->shutdown();
}

static void init_once(void)
{
    g_enabled     = env_flag("SOC_GEMV", 1);
    g_decode_only = env_flag("SOC_GEMV_DECODE_ONLY", 0);
    g_columnwise  = env_flag("SOC_GEMV_COLUMNWISE", 0);
    g_early_prefetch = env_flag("SOC_GEMV_EARLY_PREFETCH", 0);
    g_fused       = env_flag("SOC_SWIGLU", 0);
    g_verify      = env_flag("SOC_GEMV_VERIFY", 0);
    g_print_stats = env_flag("SOC_GEMV_STATS", 1);
    g_strict      = env_flag("SOC_GEMV_STRICT", 1);
    soc_trace_log("CONFIG", "enabled=%d verify=%d stats=%d strict=%d weight_bits=%d",
                  g_enabled, g_verify, g_print_stats, g_strict, SOC_GEMM_WEIGHT_BITS);

    const char *name = getenv("SOC_GEMV_BACKEND");
    if (!name || !*name) {
#ifdef SOC_GEMV_WITH_FPGA
        name = "fpga";
#else
        name = "emul";
#endif
    }

    if (strcmp(name, soc_gemv_backend_emul.name) == 0) {
        g_be = &soc_gemv_backend_emul;
#ifdef SOC_GEMV_WITH_FPGA
    } else if (strcmp(name, soc_gemv_backend_fpga.name) == 0) {
        g_be = &soc_gemv_backend_fpga;
#endif
    } else {
        soc_trace_fail("BACKEND_SELECT_ERROR", EINVAL, "requested=%s strict=%d", name, g_strict);
        soc_trace_printf("soc_gemv: unknown backend '%s'\n", name);
        if (g_strict)
            abort();
        g_enabled = 0;
    }

    soc_trace_log("BACKEND_SELECTED", "backend=%s enabled=%d", g_be ? g_be->name : "none", g_enabled);
    if (g_enabled) {
        soc_trace_log("BACKEND_INIT_BEGIN", "backend=%s", g_be->name);
        errno = 0;
        int rc = g_be->init();
        if (rc != 0) {
            int saved = errno;
            soc_trace_fail("BACKEND_INIT_ERROR", saved, "backend=%s backend_rc=%d action=%s",
                           g_be->name, rc, g_strict ? "abort" : "disable_offload_use_CPU");
            soc_trace_printf("soc_gemv: backend '%s' init failed: rc=%d errno=%d (%s)\n",
                    g_be->name, rc, saved, strerror(saved));
            if (g_strict) abort();
            g_enabled = 0;
        } else {
            soc_trace_log("BACKEND_INIT_OK", "backend=%s jobs_not_started_yet=1", g_be->name);
        }
    }
    if (!g_enabled) soc_trace_log("CPU_ONLY", "offload_enabled=0 backend=%s", g_be ? g_be->name : "none");

    soc_trace_printf("soc_gemv: %s (backend=%s verify=%d stats=%d strict=%d)\n",
            g_enabled ? "enabled" : "disabled", g_be ? g_be->name : "none",
            g_verify, g_print_stats, g_strict);

    atexit(at_exit_handler);
}

int soc_gemv_enabled(void)
{
    pthread_once(&g_once, init_once);
    return g_enabled;
}

int soc_gemv_decode_only(void)
{
    pthread_once(&g_once, init_once);
    return g_decode_only;
}

int soc_gemv_columnwise(void)
{
    pthread_once(&g_once, init_once);
    return g_columnwise;
}

int soc_gemv_early_prefetch_enabled(void)
{
    pthread_once(&g_once, init_once);
    return g_enabled && g_early_prefetch && g_be && g_be->prefetch_start;
}

/* ------------------------------------------------------------------------- */
/* CPU path (fallback and verification reference)                             */
/* ------------------------------------------------------------------------- */

static void cpu_gemv(const void *w, size_t stride, uint32_t rows, uint32_t nb,
                     const void *x, float *y, soc_vec_dot_fn ref)
{
    const unsigned char *wb = (const unsigned char *)w;
    for (uint32_t r = 0; r < rows; r++) {
        const void *row = wb + (size_t)r * stride;
        if (ref)
            ref((int)(nb * SOC_QK), &y[r], 0, row, 0, x, 0, 1);
        else
            y[r] = soc_q8_0_row_dot_native(row, x, nb);
    }
}

static void cpu_gemm(const void *w, size_t stride, uint32_t rows, uint32_t nb,
                     uint32_t columns, const void *x, float *y, soc_vec_dot_fn ref)
{
    for (uint32_t col = 0; col < columns; ++col) {
        const unsigned char *xc = (const unsigned char *)x +
                                  (size_t)col * nb * SOC_Q8_0_BLOCK_BYTES;
        cpu_gemv(w, stride, rows, nb, xc, y + (size_t)col * rows, ref);
    }
}

/* ------------------------------------------------------------------------- */
/* Cache management (caller holds g_lock)                                     */
/* ------------------------------------------------------------------------- */

static size_t hash_ptr(const void *p)
{
    uint64_t h = (uint64_t)(uintptr_t)p;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return (size_t)h & (CACHE_SLOTS - 1);
}

static void fingerprint(const void *w, size_t stride, uint32_t rows, uint32_t nb,
                        unsigned char *head, unsigned char *tail)
{
    const unsigned char *wb = (const unsigned char *)w;
    memcpy(head, wb, SOC_WEIGHT_BLOCK_BYTES);
    memcpy(tail, wb + (size_t)(rows - 1) * stride +
           (size_t)(nb - 1) * SOC_WEIGHT_BLOCK_BYTES, SOC_WEIGHT_BLOCK_BYTES);
}

static void free_slot(slot_t *s)
{
    if (s->q_handle)
        g_be->free(s->q_handle);
    if (s->s_handle)
        g_be->free(s->s_handle);
    memset(s, 0, sizeof(*s));
}

static int repack_into(slot_t *s)
{
    soc_trace_log("WEIGHT_REPACK_BEGIN", "weight=%p rows=%u blocks=%u compute_order=%d", s->w, s->rows, s->nb, s->compute_order);
    uint64_t t0 = now_ns();
    int rc = 0;
    if (s->compute_order) {
        rc = soc_q8r_from_compute_order(&s->mat, s->w, s->up, s->stride);
    } else if (s->up) {
        for (uint32_t r = 0; r < s->rows && rc == 0; ++r) {
            const unsigned char *base = (r & 1u) ? s->up : s->w;
            size_t off = (size_t)r * s->nb;
            rc = soc_q8r_pack(base + (size_t)(r/2)*s->stride, s->stride, 1, s->nb,
                              s->mat.quants + off*SOC_WEIGHT_QUANT_BYTES, s->mat.scales + off);
        }
    } else {
        rc = soc_q8r_from_q8_0(&s->mat, s->w, s->stride);
    }
    g_st.repack_ns += now_ns() - t0;
    if (rc == 0) {
        size_t qb = soc_q8r_quants_bytes(s->rows, s->nb);
        size_t sb = soc_q8r_scales_bytes(s->rows, s->nb);
        soc_trace_log("WEIGHT_SYNC_BEGIN", "quant_bytes=%zu scale_bytes=%zu", qb, sb);
        if (g_be->sync_to_device(s->q_handle, qb) != 0 ||
            g_be->sync_to_device(s->s_handle, sb) != 0) {
            soc_trace_fail("WEIGHT_SYNC_ERROR", errno, "weight=%p", s->w);
            rc = -1;
        }
    } else {
        soc_trace_fail("WEIGHT_REPACK_ERROR", errno, "weight=%p repack_rc=%d", s->w, rc);
    }
    if (rc == 0) {
        fingerprint(s->w, s->stride, s->up ? s->rows/2 : s->rows, s->nb, s->head, s->tail);
        if (s->up) fingerprint(s->up, s->stride, s->rows/2, s->nb, s->up_head, s->up_tail);
        soc_trace_log("WEIGHT_READY", "weight=%p quants=0x%llx scales=0x%llx", s->w,
                      (unsigned long long)s->q_dev, (unsigned long long)s->s_dev);
    }
    return rc;
}

/* Allocate engine memory for a new matrix and repack it. On failure the slot
 * is marked CPU-only so we do not retry every token. */
static void fill_slot(slot_t *s)
{
    size_t qb = soc_q8r_quants_bytes(s->rows, s->nb);
    size_t sb = soc_q8r_scales_bytes(s->rows, s->nb);
    void *qcpu = NULL, *scpu = NULL;
    const char *failed = NULL;
    soc_trace_log("CACHE_MISS", "weight=%p rows=%u blocks=%u quant_bytes=%zu scale_bytes=%zu", s->w, s->rows, s->nb, qb, sb);
    errno = 0;
    if (!qb || !sb) failed = "invalid_buffer_sizes";
    else if (g_be->alloc(qb, &qcpu, &s->q_dev, &s->q_handle) != 0) failed = "allocate_weight_quants";
    else if (g_be->alloc(sb, &scpu, &s->s_dev, &s->s_handle) != 0) failed = "allocate_weight_scales";
    else if (soc_q8r_init(&s->mat, s->rows, s->nb, qcpu, qb, scpu, sb) != 0) failed = "initialize_repacked_matrix";
    else if (repack_into(s) != 0) failed = "repack_or_sync_weights";
    if (failed) {
        soc_trace_fail("CACHE_ERROR", errno, "stage=%s weight=%p action=mark_CPU_ONLY", failed, s->w);
        soc_trace_printf("soc_gemv: could not cache %u x %u matrix at %p (%zu + %zu B); using CPU for it\n",
                s->rows, s->nb * SOC_QK, s->w, qb, sb);
        if (s->q_handle) { g_be->free(s->q_handle); s->q_handle = NULL; }
        if (s->s_handle) { g_be->free(s->s_handle); s->s_handle = NULL; }
        s->state = SLOT_CPU_ONLY;
        return;
    }
    s->state = SLOT_READY;
    g_st.tensors++;
    g_st.repack_bytes += qb + sb;
}

/* Layout is part of the key; switching prefill/decode never overwrites a cached layout. */
static slot_t *lookup(const void *w, const void *up, size_t stride, uint32_t rows, uint32_t nb, uint32_t columns)
{
    int compute_order = SOC_GEMM_COMPUTE_ORDER && columns == 1;
    size_t i = hash_ptr(w);
    for (size_t probe = 0; probe < CACHE_SLOTS; probe++, i = (i + 1) & (CACHE_SLOTS - 1)) {
        slot_t *s = &g_slots[i];
        if (s->state == SLOT_EMPTY) {
            s->compute_order = compute_order;
            s->up = up;
            s->w = w;
            s->stride = stride;
            s->rows = rows;
            s->nb = nb;
            fill_slot(s);
            return s;
        }
        if (s->compute_order == compute_order && s->up == up && s->w == w && s->stride == stride && s->rows == rows && s->nb == nb) {
            soc_trace_log("CACHE_HIT", "weight=%p state=%s compute_order=%d", w, s->state == SLOT_READY ? "READY" : "CPU_ONLY", compute_order);
            if (s->state == SLOT_READY) {
                unsigned char head[SOC_WEIGHT_BLOCK_BYTES], tail[SOC_WEIGHT_BLOCK_BYTES];
                fingerprint(w, stride, up ? rows/2 : rows, nb, head, tail);
                int stale = memcmp(head, s->head, sizeof head) || memcmp(tail, s->tail, sizeof tail);
                if (up) {
                    fingerprint(up, stride, rows/2, nb, head, tail);
                    stale |= memcmp(head, s->up_head, sizeof head) || memcmp(tail, s->up_tail, sizeof tail);
                }
                if (stale) {
                    /* Same address, different contents: repack in place. */
                    g_st.stale_repacks++;
                    soc_trace_log("CACHE_STALE", "weight=%p action=repack", w);
                    if (repack_into(s) != 0)
                        s->state = SLOT_CPU_ONLY;
                }
            }
            return s;
        }
    }
    soc_trace_fail("CACHE_FULL", ENOSPC, "slots=%d weight=%p action=CPU_fallback", CACHE_SLOTS, w);
    return NULL;
}

int soc_gemv_prefetch_next(const void *w, const void *up, size_t stride,
                           int64_t rows, int64_t k)
{
    if (!soc_gemv_early_prefetch_enabled() || !w || rows < 16 ||
        rows > 151936 || k <= 0 || k % SOC_QK ||
        k / SOC_QK > 152 ||
        stride < (size_t)(k / SOC_QK) * SOC_WEIGHT_BLOCK_BYTES) return 0;
    pthread_mutex_lock(&g_lock);
    int started = 0;
    if (!g_prefetch_inflight) {
        slot_t *s = lookup(w, up, stride, (uint32_t)rows,
                           (uint32_t)(k / SOC_QK), 1);
        if (s && s->state == SLOT_READY && s->mat.group_rows == 16 &&
            g_be->prefetch_start(&s->mat, s->q_dev, s->s_dev) == 0) {
            g_prefetch_inflight = 1;
            started = 1;
        }
    }
    pthread_mutex_unlock(&g_lock);
    return started;
}

void soc_gemv_prefetch_observe(void)
{
    if (!soc_gemv_early_prefetch_enabled()) return;
    pthread_mutex_lock(&g_lock);
    if (g_prefetch_inflight && g_be->prefetch_poll)
        (void)g_be->prefetch_poll();
    pthread_mutex_unlock(&g_lock);
}

/* ------------------------------------------------------------------------- */
/* Verification (caller holds g_lock)                                         */
/* ------------------------------------------------------------------------- */

static void verify(const void *w, size_t stride, uint32_t rows, uint32_t nb,
                   uint32_t columns, const void *x, const float *y, soc_vec_dot_fn ref)
{
    size_t outputs = (size_t)rows * columns;
    if (g_ref_cap < outputs) {
        float *nb_buf = realloc(g_ref_buf, sizeof(float) * outputs);
        if (!nb_buf) {
            soc_trace_fail("VERIFY_ERROR", errno, "reason=reference_buffer_allocation outputs=%zu", outputs);
            return;
        }
        g_ref_buf = nb_buf;
        g_ref_cap = outputs;
    }
    soc_trace_log("CPU_VERIFY_BEGIN", "reference_recompute=1 hardware_result_retained=1");
    cpu_gemm(w, stride, rows, nb, columns, x, g_ref_buf, ref);

    double max_diff = 0.0, max_ref = 0.0;
    uint64_t exact = 0;
    for (size_t r = 0; r < outputs; r++) {
        double d = fabs((double)y[r] - (double)g_ref_buf[r]);
        double a = fabs((double)g_ref_buf[r]);
        if (d > max_diff) max_diff = d;
        if (a > max_ref) max_ref = a;
        if (memcmp(&y[r], &g_ref_buf[r], sizeof(float)) == 0)
            exact++;
    }
    double norm = max_ref > 0 ? max_diff / max_ref : max_diff;
    soc_trace_log("CPU_VERIFY_DONE", "outputs=%zu max_abs_diff=%.9g max_norm_diff=%.9g", outputs, max_diff, norm);

    g_st.verified++;
    g_st.verified_rows += outputs;
    g_st.exact_rows += exact;
    if (max_diff > g_st.max_abs_diff) g_st.max_abs_diff = max_diff;
    if (norm > g_st.max_norm_diff) {
        if (norm > 1e-3 && g_st.max_norm_diff <= 1e-3)
            soc_trace_printf("soc_gemv: WARNING verify: %u x %u x %u GEMM differs by %.3g of max|y|\n",
                    rows, nb * SOC_QK, columns, norm);
        g_st.max_norm_diff = norm;
    }
}

/* ------------------------------------------------------------------------- */
/* Entry point                                                                */
/* ------------------------------------------------------------------------- */

#if SOC_GEMM_WEIGHT_BITS == 4
void soc_gemm_q4_0(const void *w, size_t w_row_stride, int64_t rows64, int64_t k64,
#else
void soc_gemm_q8_0(const void *w, size_t w_row_stride, int64_t rows64, int64_t k64,
#endif
                   int64_t columns64, const void *x, float *y, soc_vec_dot_fn ref_vec_dot)
{
    soc_decode_profile_mark(SOC_DP_DISPATCH);
    int own_trace = soc_trace_enabled() && !soc_trace_id();
    if (own_trace) soc_trace_begin();
    soc_trace_log("SOC_ENTRY", "mode=%s M=%lld K=%lld N=%lld", columns64 == 1 ? "GEMV" : "GEMM",
                  (long long)rows64, (long long)k64, (long long)columns64);
    pthread_once(&g_once, init_once);

    int shape_ok = w && x && y && rows64 > 0 && rows64 <= (int64_t)UINT32_MAX &&
                   k64 > 0 && k64 % SOC_QK == 0 && k64 / SOC_QK <= (int64_t)UINT32_MAX &&
                   columns64 > 0 && columns64 <= SOC_GEMM_MAX_COLUMNS &&
                   w_row_stride >= (size_t)(k64 / SOC_QK) * SOC_WEIGHT_BLOCK_BYTES;
    uint32_t rows = shape_ok ? (uint32_t)rows64 : 0;
    uint32_t nb   = shape_ok ? (uint32_t)(k64 / SOC_QK) : 0;
    uint32_t columns = shape_ok ? (uint32_t)columns64 : 0;

    if (shape_ok && g_enabled && g_columnwise && columns > 1) {
        size_t x_stride = (size_t)nb * SOC_Q8_0_BLOCK_BYTES;
        for (uint32_t col = 0; col < columns; ++col) {
#if SOC_GEMM_WEIGHT_BITS == 4
            soc_gemm_q4_0(w, w_row_stride, rows, k64, 1,
                          (const unsigned char *)x + (size_t)col * x_stride,
                          y + (size_t)col * rows, ref_vec_dot);
#else
            soc_gemm_q8_0(w, w_row_stride, rows, k64, 1,
                          (const unsigned char *)x + (size_t)col * x_stride,
                          y + (size_t)col * rows, ref_vec_dot);
#endif
        }
        pthread_mutex_lock(&g_lock);
        g_st.columnwise_calls++;
        g_st.columnwise_columns += columns;
        pthread_mutex_unlock(&g_lock);
        if (own_trace) soc_trace_end();
        return;
    }

    if (!shape_ok || !g_enabled) {
        if (!shape_ok) soc_trace_fail("SOC_SHAPE_ERROR", EINVAL, "M=%lld K=%lld N=%lld stride=%zu output_not_computed=1",
                                     (long long)rows64, (long long)k64, (long long)columns64, w_row_stride);
        if (shape_ok) {
            soc_trace_log("CPU_FALLBACK", "reason=backend_disabled M=%u K=%u N=%u", rows, nb * SOC_QK, columns);
            cpu_gemm(w, w_row_stride, rows, nb, columns, x, y, ref_vec_dot);
            soc_trace_log("CPU_FALLBACK_DONE", "result_available=1");
        }
        pthread_mutex_lock(&g_lock);
        g_st.fallback_calls++;
        pthread_mutex_unlock(&g_lock);
        if (own_trace) soc_trace_end();
        return;
    }

    /* One engine, one request at a time: hold the lock across run(). */
    soc_trace_log("ENGINE_LOCK_WAIT", "serialized_backend=1");
    pthread_mutex_lock(&g_lock);
    soc_trace_log("ENGINE_LOCK_ACQUIRED", "serialized_backend=1");

    slot_t *s = lookup(w, NULL, w_row_stride, rows, nb, columns);
    soc_decode_profile_mark(SOC_DP_CACHE_DONE);
    int rc = -1;
    if (s && s->state == SLOT_READY) {
        soc_trace_log("BACKEND_SUBMIT", "backend=%s mode=%s M=%u K=%u N=%u", g_be->name,
                      columns == 1 ? "GEMV" : "GEMM", rows, nb * SOC_QK, columns);
        uint64_t t0 = now_ns();
        errno = 0;
        rc = g_be->run(&s->mat, s->q_dev, s->s_dev, x, y, columns);
        g_prefetch_inflight = 0;
        int backend_errno = errno;
        uint64_t dt = now_ns() - t0;
        if (rc == 0) {
            if (strcmp(g_be->name, "fpga") == 0) soc_layer_profile_mark_fpga();
            soc_trace_log("BACKEND_SUCCESS", "executed_on=%s outputs=%llu elapsed_ns=%llu",
                          strcmp(g_be->name, "fpga") == 0 ? "FPGA" : "CPU_EMULATION",
                          (unsigned long long)rows * columns, (unsigned long long)dt);
            g_st.calls++;
            if (columns == 1)
                g_st.gemv_calls++;
            else
                g_st.gemm_calls++;
            if (columns > g_st.max_columns)
                g_st.max_columns = columns;
            g_st.rows += rows;
            g_st.weight_bytes +=
                (uint64_t)rows * nb * (SOC_WEIGHT_QUANT_BYTES + 2) *
                (((uint64_t)columns + SOC_GEMM_COLUMN_TILE - 1) / SOC_GEMM_COLUMN_TILE);
            g_st.backend_ns += dt;
        } else {
            soc_trace_fail("BACKEND_RUN_ERROR", backend_errno, "backend=%s backend_rc=%d M=%u K=%u N=%u action=%s",
                           g_be->name, rc, rows, nb * SOC_QK, columns, g_strict ? "abort" : "CPU_fallback");
            soc_trace_printf("soc_gemv: backend run failed (%d) for %u x %u x %u\n",
                    rc, rows, nb * SOC_QK, columns);
            if (g_strict)
                abort();
        }
    }

    if (rc != 0) {
        soc_trace_log("CPU_FALLBACK", "reason=%s strict=%d", !s ? "cache_full" : s->state != SLOT_READY ? "cache_CPU_ONLY" : "backend_run_failed", g_strict);
        cpu_gemm(w, w_row_stride, rows, nb, columns, x, y, ref_vec_dot);
        soc_trace_log("CPU_FALLBACK_DONE", "result_available=1");
        g_st.fallback_calls++;
    } else if (g_verify) {
        verify(w, w_row_stride, rows, nb, columns, x, y, ref_vec_dot);
    }

    pthread_mutex_unlock(&g_lock);
    soc_trace_log("SOC_RETURN", "engine_lock_released=1");
    if (own_trace) soc_trace_end();
}

#if SOC_GEMM_WEIGHT_BITS == 4
int soc_swiglu_enabled(void)
{
    return soc_gemv_enabled() && g_fused;
}

int soc_try_swiglu(const void *gate, const void *up, size_t stride, int64_t rows,
                   int64_t k, int64_t columns, const void *x, float *y)
{
    if (!soc_swiglu_enabled() || !gate || !up || !x || !y || rows < 1 || rows > 151936/2 ||
        k < 1 || k % SOC_QK || k/SOC_QK > 152 || columns < 1 || columns > SOC_GEMM_MAX_COLUMNS ||
        stride < (size_t)(k/SOC_QK)*SOC_WEIGHT_BLOCK_BYTES) return 0;

    if (g_columnwise && columns > 1) {
        if (columns > 64) return 0;
        size_t count = (size_t)columns * (size_t)rows;
        float *result = malloc(count * sizeof(float));
        if (!result) return 0;
        size_t x_stride = (size_t)(k/SOC_QK) * SOC_Q8_0_BLOCK_BYTES;
        int completed = 0;
        for (int64_t col = 0; col < columns; ++col) {
            if (!soc_try_swiglu(gate, up, stride, rows, k, 1,
                                (const unsigned char *)x + (size_t)col * x_stride,
                                result + (size_t)col * rows)) break;
            completed++;
        }
        int ok = completed == columns;
        if (ok) memcpy(y, result, count * sizeof(float));
        free(result);
        pthread_mutex_lock(&g_lock);
        g_st.fused_decode -= completed;
        if (ok) {
            g_st.fused_prefill++;
            g_st.columnwise_calls++;
            g_st.columnwise_columns += columns;
            g_st.columnwise_fused++;
        }
        pthread_mutex_unlock(&g_lock);
        return ok;
    }

    soc_decode_profile_mark(SOC_DP_DISPATCH);
    uint32_t nb = (uint32_t)(k/SOC_QK);
    soc_trace_log("SWIGLU_ENTER", "rows_per_matrix=%lld K=%lld N=%lld gate=%p up=%p",
                  (long long)rows, (long long)k, (long long)columns, gate, up);
    pthread_mutex_lock(&g_lock);
    slot_t *s = lookup(gate, up, stride, (uint32_t)rows*2, nb, (uint32_t)columns);
    soc_decode_profile_mark(SOC_DP_CACHE_DONE);
    // A graph allocator may reuse a dead input buffer for GLU output.
    // Keep it intact on a failed verification so the original ops can run.
    size_t bytes = (size_t)columns * rows * sizeof(float);
    float *result = g_verify ? malloc(bytes) : y;
    uint64_t start = now_ns();
    int ok = result && s && s->state == SLOT_READY &&
             g_be->run(&s->mat, s->q_dev, s->s_dev, x, result,
                       (uint32_t)columns | SOC_SWIGLU_FLAG) == 0;
    if (result && s && s->state == SLOT_READY) g_prefetch_inflight = 0;
    uint64_t elapsed = now_ns() - start;
    if (ok) soc_trace_log("SWIGLU_HW_DONE", "backend=%s physical_rows=%lld output_rows=%lld elapsed_ns=%llu",
                          g_be->name, (long long)(2*rows), (long long)rows,
                          (unsigned long long)elapsed);

    if (ok && g_verify) {
        for (int64_t c = 0; c < columns && ok; ++c) {
            const unsigned char *xc = (const unsigned char *)x + c*nb*SOC_Q8_0_BLOCK_BYTES;
            for (int64_t r = 0; r < rows; ++r) {
                float a = soc_q8_0_row_dot_native((const unsigned char *)gate + r*stride, xc, nb);
                float b = soc_q8_0_row_dot_native((const unsigned char *)up + r*stride, xc, nb);
                float ref = (a / (1.f + expf(-a))) * b;
                float got = result[c*rows+r];
                if (!isfinite(got) || !isfinite(ref) ||
                    fabsf(got-ref) > SOC_SWIGLU_ATOL + SOC_SWIGLU_RTOL*fabsf(ref)) {
                    fprintf(stderr, "SwiGLU verification failed: got %g expected %g\n", (double)got, (double)ref);
                    ok = 0;
                    break;
                }
            }
        }
        if (ok) {
            memcpy(y, result, bytes);
            g_st.fused_verified++;
        }
    }
    if (g_verify) free(result);
    if (ok) {
        if (strcmp(g_be->name, "fpga") == 0) soc_layer_profile_mark_fpga();
        soc_trace_log("SWIGLU_SUCCESS", "executed_on=%s outputs=%lld elapsed_ns=%llu",
                      strcmp(g_be->name, "fpga") == 0 ? "FPGA" : "CPU_EMULATION",
                      (long long)(columns*rows), (unsigned long long)elapsed);
        g_st.calls++;
        if (columns == 1) { g_st.gemv_calls++; g_st.fused_decode++; }
        else { g_st.gemm_calls++; g_st.fused_prefill++; }
        if (columns > g_st.max_columns) g_st.max_columns = (uint32_t)columns;
        g_st.rows += rows;
        g_st.weight_bytes += (uint64_t)(2*rows)*nb*(SOC_WEIGHT_QUANT_BYTES + 2);
        g_st.backend_ns += elapsed;
    } else {
        g_st.fallback_calls++;
        soc_trace_fail("SWIGLU_ERROR", errno, "backend=%s gate=%p up=%p action=%s",
                       g_be->name, gate, up, g_strict ? "abort" : "CPU_fallback");
        soc_trace_printf("soc_gemv: fused SwiGLU failed; check overlay and paired cache\n");
        if (g_strict) abort();
    }
    pthread_mutex_unlock(&g_lock);
    return ok;
}

void soc_gemv_q4_0(const void *w, size_t stride, int64_t rows, int64_t k,
                   const void *x, float *y, soc_vec_dot_fn ref)
{
    soc_gemm_q4_0(w, stride, rows, k, 1, x, y, ref);
}
#else
void soc_gemv_q8_0(const void *w, size_t stride, int64_t rows, int64_t k,
                   const void *x, float *y, soc_vec_dot_fn ref)
{
    soc_gemm_q8_0(w, stride, rows, k, 1, x, y, ref);
}
#endif

/* ------------------------------------------------------------------------- */
/* Stats and shutdown                                                         */
/* ------------------------------------------------------------------------- */

void soc_gemv_get_stats(soc_gemv_stats *out)
{
    pthread_mutex_lock(&g_lock);
    *out = g_st;
    pthread_mutex_unlock(&g_lock);
}

void soc_gemv_print_stats(void)
{
    soc_gemv_stats s;
    soc_gemv_get_stats(&s);
    double bt = s.backend_ns * 1e-9;
    soc_trace_printf(
            "soc_gemv stats: backend=%s\n"
            "  offloaded calls   %llu: N=1 %llu, N>1 %llu, max N %u\n"
            "  output rows       %llu, CPU fallbacks %llu\n"
            "  weights streamed  %.1f MB in %.3f s backend time (%.2f GB/s)\n"
            "  weight cache      %llu entries, %.1f MB, repack %.3f s, stale repacks %llu\n"
            "  columnwise GEMM   %llu calls, %llu columns, fused %llu\n",
            g_be ? g_be->name : "none",
            (unsigned long long)s.calls,
            (unsigned long long)s.gemv_calls,
            (unsigned long long)s.gemm_calls,
            s.max_columns,
            (unsigned long long)s.rows,
            (unsigned long long)s.fallback_calls,
            s.weight_bytes / 1e6, bt, bt > 0 ? s.weight_bytes / bt / 1e9 : 0.0,
            (unsigned long long)s.tensors, s.repack_bytes / 1e6, s.repack_ns * 1e-9,
            (unsigned long long)s.stale_repacks,
            (unsigned long long)s.columnwise_calls,
            (unsigned long long)s.columnwise_columns,
            (unsigned long long)s.columnwise_fused);
    fprintf(stderr, "  fused SwiGLU      decode %llu, prefill %llu, verified %llu\n",
            (unsigned long long)s.fused_decode, (unsigned long long)s.fused_prefill,
            (unsigned long long)s.fused_verified);
    if (s.verified)
        soc_trace_printf(
                "  verify            %llu GEMVs, %llu rows, bit-exact rows %.2f%%, "
                "max|diff| %.3g, max diff/max|y| %.3g\n",
                (unsigned long long)s.verified, (unsigned long long)s.verified_rows,
                s.verified_rows ? 100.0 * s.exact_rows / s.verified_rows : 0.0,
                s.max_abs_diff, s.max_norm_diff);
}

void soc_gemv_shutdown(void)
{
    pthread_mutex_lock(&g_lock);
    if (g_be) {
        for (size_t i = 0; i < CACHE_SLOTS; i++)
            if (g_slots[i].state != SLOT_EMPTY)
                free_slot(&g_slots[i]);
    }
    free(g_ref_buf);
    g_ref_buf = NULL;
    g_ref_cap = 0;
    pthread_mutex_unlock(&g_lock);
}

void soc_engine_lock(void) { pthread_once(&g_once, init_once); pthread_mutex_lock(&g_lock); }
void soc_engine_unlock(void) { pthread_mutex_unlock(&g_lock); }
