/* PYNQ/ZynqMP adapter: /dev/mem control registers and XRT DDR buffers. */
#define _DEFAULT_SOURCE 1
#define _DARWIN_C_SOURCE 1
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include "soc_gemv_backend.h"
#include "soc_gemv_hal.h"
#include "soc_trace.h"
#include <xrt.h>
#include <xrt_mem.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

typedef struct buffer {
    struct buffer *next;
    unsigned int bo;
    void *cpu;
    uint64_t device;
    size_t bytes;
    unsigned flags;
} buffer;

#ifdef GGML_SOC_ATTENTION
static volatile uint32_t *attn_regs;
#endif
static FILE *prefetch_csv;

enum {
    PROFILE_X_COPY, PROFILE_X_SYNC, PROFILE_Y_PREPARE,
    PROFILE_OWNERSHIP, PROFILE_HAL, PROFILE_Y_SYNC, PROFILE_Y_COPY, PROFILE_PHASES
};

static struct {
    void *library;
    xclDeviceHandle device;
    __typeof__(&xclOpen) open;
    __typeof__(&xclClose) close;
    __typeof__(&xclAllocBO) alloc;
    __typeof__(&xclFreeBO) free;
    __typeof__(&xclMapBO) map;
    __typeof__(&xclGetBOProperties) properties;
    __typeof__(&xclSyncBO) sync;
    buffer *buffers, *x, *y;
    size_t x_capacity, y_capacity;
    size_t used;
    int control_fd, lock, ready;
    void *register_mapping;
    volatile uint32_t *registers;
    soc_gemv_hal hal;
    uint64_t timeout;
    int profile, output_cacheable;
    uint64_t attempts, successful, failed, run_ns, phase_ns[PROFILE_PHASES];
} g = {.control_fd = -1, .lock = -1};

#define fail(error) soc_trace_fail("XRT_ERROR", (error), "function=%s line=%d", __func__, __LINE__)
static const char *setting(const char *name, const char *fallback) {
    const char *value = getenv(name);
    return value && *value ? value : fallback;
}
static int number(const char *value, uint64_t *result) {
    if (!value || !*value || *value == '-') return fail(EINVAL);
    char *end;
    errno = 0;
    unsigned long long n = strtoull(value, &end, 0);
    if (errno || end == value) return fail(EINVAL);
    while (*end == ' ' || *end == '\n' || *end == '\t') ++end;
    if (*end) return fail(EINVAL);
    *result = n;
    return 0;
}
static void barrier(void *unused) {
    (void)unused;
#if defined(__aarch64__)
    __asm__ __volatile__("dsb sy" ::: "memory");
#else
    __sync_synchronize();
#endif
}
static uint32_t read32(void *unused, uint32_t offset) {
    (void)unused;
    uint32_t value = g.registers[offset / 4];
    barrier(NULL);
    return value;
}
static void write32(void *unused, uint32_t offset, uint32_t value) {
    (void)unused;
    barrier(NULL);
    g.registers[offset / 4] = value;
    barrier(NULL);
}
static uint64_t now_ns(void *unused) {
    (void)unused;
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) {
        soc_trace_fail("XRT_CLOCK_ERROR", errno, "action=abort");
        abort();
    }
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
static uint64_t profile_start(void) {
    return g.profile ? now_ns(NULL) : 0;
}
static void profile_end(unsigned phase, uint64_t start) {
    if (g.profile) {
        int saved = errno;
        g.phase_ns[phase] += now_ns(NULL) - start;
        errno = saved;
    }
}
static void print_profile(void) {
    if (!g.profile || !g.attempts) return;
    static const char *names[] = {
        "activation_copy", "activation_sync", "output_prepare",
        "ownership_checks", "hal_submit_wait", "output_sync", "output_copy"
    };
    soc_trace_printf("soc_gemv XRT profile: attempts=%llu successful=%llu failed=%llu\n",
            (unsigned long long)g.attempts, (unsigned long long)g.successful,
            (unsigned long long)g.failed);
    soc_trace_printf("  run_total %.6f s\n", g.run_ns * 1e-9);
    uint64_t accounted = 0;
    for (unsigned i = 0; i < PROFILE_PHASES; ++i) {
        accounted += g.phase_ns[i];
        soc_trace_printf("  %-20s %.6f s %6.2f%%\n", names[i], g.phase_ns[i] * 1e-9,
                g.run_ns ? 100.0 * (double)g.phase_ns[i] / (double)g.run_ns : 0.0);
    }
    uint64_t other = g.run_ns > accounted ? g.run_ns - accounted : 0;
    soc_trace_printf("  %-20s %.6f s %6.2f%%\n", "other", other * 1e-9,
            g.run_ns ? 100.0 * (double)other / (double)g.run_ns : 0.0);
    soc_trace_printf("  HAL timing includes register programming and CPU polling; not pure FPGA compute time.\n");
    g.attempts = g.successful = g.failed = g.run_ns = 0;
    memset(g.phase_ns, 0, sizeof(g.phase_ns));
}
static int marker(char value) {
    ssize_t rc = pwrite(g.lock, &value, 1, 0);
    if (rc != 1) return soc_trace_fail("DMA_MARKER_ERROR", rc < 0 ? errno : EIO, "value=%c rc=%zd", value, rc);
    soc_trace_log("DMA_MARKER", "value=%c", value);
    return 0;
}
static void quarantine(void) {
    soc_trace_fail("DMA_QUARANTINE", EIO, "completion_unknown=1 no_CPU_fallback=1 buffers_retained=1");
    soc_trace_printf("soc_gemv XRT: unknown completion; retaining process, locks and DMA buffers.\n"
                    "Do not kill this process or reuse the accelerator. Capture UART output; shut down/reset the board.\n");
    for (;;) pause();
}
static buffer *lookup(const void *cpu, uint64_t device, size_t bytes) {
    for (buffer *b = g.buffers; b; b = b->next)
        if (b->cpu == cpu && b->device == device && bytes <= b->bytes) return b;
    return NULL;
}
static void release(buffer *b) {
    buffer **link = &g.buffers;
    while (*link && *link != b) link = &(*link)->next;
    if (!*link) return;
    *link = b->next;
    munmap(b->cpu, b->bytes);
    g.free(g.device, b->bo);
    g.used -= b->bytes;
    free(b);
}
static int allocate_buffer(size_t bytes, unsigned flags, buffer **out) {
    soc_trace_log("XRT_ALLOC_BEGIN", "requested_bytes=%zu used_bytes=%zu", bytes, g.used);
    if (!bytes || bytes > SIZE_MAX - 4095) return fail(EINVAL);
    bytes = (bytes + 4095) & ~(size_t)4095;
    buffer *b = calloc(1, sizeof(*b));
    if (!b) return soc_trace_fail("XRT_ALLOC_METADATA_ERROR", errno, "bytes=%zu", bytes);
    /* Bank 0; only the output work buffer may request CPU caching. */
    b->flags = flags;
    b->bo = g.alloc(g.device, bytes, 0, flags);
    if (b->bo >= 0x80000000u) {
        soc_trace_fail("XRT_ALLOC_BO_ERROR", ENOMEM, "bo=0x%x bytes=%zu xrt_errno=%d", b->bo, bytes, errno);
        free(b); return -1;
    }
    struct xclBOProperties properties;
    memset(&properties, 0, sizeof(properties));
    int rc = g.properties(g.device, b->bo, &properties);
    soc_trace_log("XRT_BO_PROPERTIES", "bo=%u rc=%d address=0x%llx size=%llu requested=%zu",
                  b->bo, rc, (unsigned long long)properties.paddr, (unsigned long long)properties.size, bytes);
    if (rc || properties.size < bytes ||
        properties.size > SIZE_MAX || properties.paddr % 4096 ||
        properties.paddr >= 0x80000000ull ||
        properties.size > 0x80000000ull - properties.paddr) {
        soc_trace_fail("XRT_BO_PROPERTIES_ERROR", EINVAL, "bo=%u rc=%d address=0x%llx size=%llu requested=%zu required_DDR_end=0x80000000",
                       b->bo, rc, (unsigned long long)properties.paddr, (unsigned long long)properties.size, bytes);
        g.free(g.device, b->bo); free(b); errno = EINVAL; return -1;
    }
    if (flags & XCL_BO_FLAGS_CACHEABLE) {
        soc_trace_printf("soc_gemv XRT output BO: requested_flags=0x%x reported_flags=0x%x bytes=%zu\n",
                         flags, properties.flags, bytes);
        /* Properties report user flags, not the actual page-table attributes. */
        if (!(properties.flags & XCL_BO_FLAGS_CACHEABLE)) {
            g.free(g.device, b->bo); free(b); return fail(ENOTSUP);
        }
    }
    b->bytes = (size_t)properties.size;
    b->device = properties.paddr;
    for (buffer *other = g.buffers; other; other = other->next) {
        if (b->device < other->device + other->bytes && other->device < b->device + b->bytes) {
            soc_trace_fail("XRT_BO_OVERLAP_ERROR", EINVAL, "bo=%u other_bo=%u", b->bo, other->bo);
            g.free(g.device, b->bo); free(b); return fail(EINVAL);
        }
    }
    b->cpu = g.map(g.device, b->bo, true);
    if (!b->cpu || b->cpu == MAP_FAILED || (uintptr_t)b->cpu % 4096) {
        soc_trace_fail("XRT_BO_MAP_ERROR", EIO, "bo=%u cpu=%p xrt_errno=%d", b->bo, b->cpu, errno);
        if (b->cpu && b->cpu != MAP_FAILED) munmap(b->cpu, b->bytes);
        g.free(g.device, b->bo); free(b); return fail(EIO);
    }
    b->next = g.buffers;
    g.buffers = b;
    g.used += b->bytes;
    *out = b;
    soc_trace_log("XRT_ALLOC_OK", "bo=%u cpu=%p device=0x%llx bytes=%zu used_bytes=%zu",
                  b->bo, b->cpu, (unsigned long long)b->device, b->bytes, g.used);
    return 0;
}
static int synchronize(buffer *b, enum xclBOSyncDirection direction, size_t bytes) {
    const char *name = direction == XCL_BO_SYNC_BO_TO_DEVICE ? "CPU_to_device" : "device_to_CPU";
    soc_trace_log("XRT_SYNC_BEGIN", "bo=%u direction=%s bytes=%zu", b->bo, name, bytes);
    int rc = g.sync(g.device, b->bo, direction, bytes, 0);
    if (rc) return soc_trace_fail("XRT_SYNC_ERROR", EIO, "bo=%u direction=%s bytes=%zu xrt_rc=%d xrt_errno=%d", b->bo, name, bytes, rc, errno);
    soc_trace_log("XRT_SYNC_OK", "bo=%u direction=%s bytes=%zu", b->bo, name, bytes);
    return 0;
}
static int ensure_work_buffers(size_t xb, size_t yb) {
    if (xb > g.x_capacity) {
        buffer *next;
        if (allocate_buffer(xb, 0, &next)) return -1;
        if (g.x) release(g.x);
        g.x = next;
        g.x_capacity = next->bytes;
    }
    if (yb > g.y_capacity) {
        buffer *next;
        if (allocate_buffer(yb, g.output_cacheable ? XCL_BO_FLAGS_CACHEABLE : 0, &next)) return -1;
        if (g.y) release(g.y);
        g.y = next;
        g.y_capacity = next->bytes;
    }
    return 0;
}
static void shutdown_backend(void) {
    soc_trace_log("XRT_SHUTDOWN", "ready=%d poisoned=%d used_bytes=%zu", g.ready, g.hal.poisoned, g.used);
    if (g.hal.poisoned) quarantine();
    if (g.hal.prefetch_pending && soc_gemv_hal_prefetch_finish(&g.hal, g.timeout))
        quarantine();
    if (g.hal.prefetch_count) {
        soc_trace_printf("soc_gemv prefetch: fills=%llu hits=%llu misses=%llu "
                         "fill_ms=%.3f ready_lead_ms=%.3f\n",
                         (unsigned long long)g.hal.prefetch_count,
                         (unsigned long long)g.hal.prefetch_hits,
                         (unsigned long long)g.hal.prefetch_misses,
                         g.hal.prefetch_duration_ns * 1e-6,
                         g.hal.prefetch_lead_ns * 1e-6);
        marker('0');
    }
    if (prefetch_csv) { fclose(prefetch_csv); prefetch_csv = NULL; }
    print_profile();
    g.ready = 0;
#ifdef GGML_SOC_ATTENTION
    if(attn_regs) munmap((void *)attn_regs,65536);
    attn_regs=NULL;
#endif
    while (g.buffers) release(g.buffers);
    g.x = g.y = NULL;
    g.x_capacity = g.y_capacity = 0;
    if (g.register_mapping) munmap(g.register_mapping, SOC_GEMV_REG_BYTES);
    g.register_mapping = NULL; g.registers = NULL;
    if (g.control_fd >= 0) close(g.control_fd);
    if (g.device) g.close(g.device);
    g.device = NULL; g.control_fd = -1;
    if (g.library) dlclose(g.library);
    g.library = NULL;
    if (g.lock >= 0) close(g.lock);
    g.lock = -1;
}
static int init_backend(void) {
    soc_trace_log("XRT_INIT_BEGIN", "uid=%ld euid=%ld gid=%ld device_index=0 bank=0", (long)getuid(), (long)geteuid(), (long)getgid());
#if !defined(SOC_GEMV_XRT_TEST) && (!defined(__linux__) || !defined(__aarch64__) || defined(__AARCH64EB__))
    soc_trace_printf("soc_gemv XRT: little-endian Linux/AArch64 required\n");
    return soc_trace_fail("XRT_PLATFORM_ERROR", ENOTSUP, "requires=little_endian_Linux_AArch64");
#endif
    if (g.ready) return 0;
    g.profile = strcmp(setting("SOC_GEMV_PROFILE", "0"), "0") != 0;
    const char *prefetch_path = getenv("SOC_GEMV_PREFETCH_PROFILE_PATH");
    if (prefetch_path && *prefetch_path) {
        prefetch_csv = fopen(prefetch_path, "w");
        if (!prefetch_csv) return fail(errno);
        fputs("rows,nb,fused,hit,fill_ns,ready_lead_ns\n", prefetch_csv);
    }
    uint64_t timeout;
    const char *lock_path = setting("SOC_GEMV_LOCK_FILE", "/run/soc-gemv-a0000000.lock");
    const char *library = setting("SOC_GEMV_XRT_LIBRARY", "libxrt_core.so");
    const char *stage = "parse_timeout";
#ifdef SOC_GEMV_XRT_TEST
    const char *memory_device = setting("SOC_GEMV_TEST_DEVMEM", "/dev/mem");
#else
    const char *memory_device = "/dev/mem";
#endif
    soc_trace_log("XRT_CONFIG", "control=%s phys=0xa0000000 lock=%s library=%s timeout_ms=%s",
                  memory_device, lock_path, library,
                  setting("SOC_GEMV_TIMEOUT_MS", "10000"));
    if (number(setting("SOC_GEMV_TIMEOUT_MS", "10000"), &timeout) || !timeout || timeout > 600000) {
        soc_trace_fail("XRT_TIMEOUT_CONFIG_ERROR", EINVAL, "value=%s allowed_ms=1..600000", setting("SOC_GEMV_TIMEOUT_MS", "10000"));
        goto bad;
    }
    stage = "parse_output_cacheable";
    const char *cached = setting("SOC_GEMV_OUTPUT_CACHEABLE", "0");
    if (strcmp(cached, "0") && strcmp(cached, "1")) { errno = EINVAL; goto bad; }
    g.output_cacheable = !strcmp(cached, "1");
    g.timeout = timeout * 1000000ull;
    stage = "open_lock_file";
    soc_trace_log("XRT_INIT_STEP", "step=%s path=%s", stage, lock_path);
    g.lock = open(lock_path, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (g.lock < 0) goto bad;
    stage = "flock_lock_file";
    if (flock(g.lock, LOCK_EX | LOCK_NB)) goto bad;
    soc_trace_log("XRT_LOCK_OK", "path=%s", lock_path);
    stage = "read_previous_dma_marker";
    char previous = 0;
    ssize_t got = pread(g.lock, &previous, 1, 0);
    soc_trace_log("DMA_PREVIOUS_MARKER", "bytes=%zd value=0x%02x", got, (unsigned char)previous);
    if (got < 0) goto bad;
    if (got < 0 || (got == 1 && previous != '0')) {
        soc_trace_printf("soc_gemv XRT: uncleared DMA marker; establish hardware reset before clearing it\n");
        errno = EBUSY; goto bad;
    }
    stage = "dlopen_xrt";
    soc_trace_log("XRT_INIT_STEP", "step=%s library=%s", stage, library);
    g.library = dlopen(library, RTLD_NOW | RTLD_LOCAL);
    if (!g.library) { soc_trace_fail("XRT_LIBRARY_ERROR", ENOENT, "library=%s detail=%s", library, dlerror()); goto bad; }
#define LOAD(member, symbol) do { \
    stage = "dlsym_" #symbol; \
    void *symbol_address = dlsym(g.library, #symbol); \
    _Static_assert(sizeof(g.member) == sizeof(symbol_address), "Function pointer size"); \
    memcpy(&g.member, &symbol_address, sizeof(symbol_address)); \
    if (!g.member) { errno = ENOSYS; goto bad; } \
    soc_trace_log("XRT_SYMBOL_OK", "symbol=%s", #symbol); \
} while (0)
    LOAD(open, xclOpen); LOAD(close, xclClose);
    LOAD(alloc, xclAllocBO); LOAD(free, xclFreeBO); LOAD(map, xclMapBO);
    LOAD(properties, xclGetBOProperties); LOAD(sync, xclSyncBO);
#undef LOAD
    stage = "xclOpen_device_0";
    soc_trace_log("XRT_INIT_STEP", "step=%s", stage);
    errno = 0;
    g.device = g.open(0, NULL, 0);
    if (!g.device) soc_trace_log("XRT_OPEN_FAILED", "xrt_errno=%d", errno);
    if (!g.device) { errno = ENODEV; goto bad; }
    soc_trace_log("XRT_DEVICE_OK", "device_index=0");
    stage = "open_devmem";
    soc_trace_log("XRT_INIT_STEP", "step=%s path=%s", stage, memory_device);
    g.control_fd = open(memory_device, O_RDWR | O_SYNC | O_CLOEXEC);
    if (g.control_fd < 0) goto bad;
    stage = "mmap_devmem_registers";
    off_t map_offset = (off_t)0xa0000000ull;
    soc_trace_log("XRT_INIT_STEP", "step=%s phys=0x%llx bytes=%u", stage,
                  (unsigned long long)map_offset, SOC_GEMV_REG_BYTES);
    g.register_mapping = mmap(NULL, SOC_GEMV_REG_BYTES, PROT_READ | PROT_WRITE,
                              MAP_SHARED, g.control_fd, map_offset);
    if (g.register_mapping == MAP_FAILED) { g.register_mapping = NULL; goto bad; }
    g.registers = g.register_mapping;
    stage = "check_initial_control_register";
    soc_trace_log("CONTROL_MMAP_OK", "mode=devmem cpu_address=%p next=read_control", g.register_mapping);
    uint32_t ctrl = read32(NULL, SOC_GEMV_REG_CTRL);
    soc_trace_log("CONTROL_INITIAL", "ctrl=0x%08x idle=%u done=%u start=%u", ctrl,
                  !!(ctrl & SOC_GEMV_IDLE), !!(ctrl & SOC_GEMV_DONE), !!(ctrl & SOC_GEMV_START));
    if (!(ctrl & SOC_GEMV_IDLE) || (ctrl & (SOC_GEMV_START | SOC_GEMV_AUTO_RESTART))) {
        errno = EBUSY; goto bad;
    }
    g.hal = (soc_gemv_hal){0};
    g.hal.io = (soc_gemv_io){NULL, read32, write32, now_ns, barrier, barrier};
    stage = "clear_dma_marker";
    if (marker('0')) goto bad;
    g.ready = 1;
    soc_trace_log("XRT_INIT_OK", "control=%s mode=devmem register_access=OK xrt_device_open=1 FPGA_job_not_started=1",
                  memory_device);
    soc_trace_printf("soc_gemv XRT: control=%s, bank=0, no software allocation cap, output_cacheable=%d\n", memory_device, g.output_cacheable);
    return 0;
bad: {
    int saved = errno;
    soc_trace_fail("XRT_INIT_ERROR", saved, "stage=%s control=%s mode=devmem lock=%s library=%s",
                   stage, memory_device, lock_path, library);
    shutdown_backend(); errno = saved; return -1;
}}
static int alloc_backend(size_t bytes, void **cpu, uint64_t *device, void **handle) {
    if (!g.ready || !cpu || !device || !handle) return fail(EINVAL);
    buffer *b;
    if (allocate_buffer(bytes, 0, &b)) return -1;
    *cpu = b->cpu; *device = b->device; *handle = b;
    return 0;
}
static void free_backend(void *handle) {
    if (g.hal.poisoned) quarantine();
    if (g.hal.prefetch_pending) {
        if (soc_gemv_hal_prefetch_finish(&g.hal, g.timeout)) quarantine();
        if (marker('0')) quarantine();
    }
    if (g.ready && handle) release(handle);
}
static int sync_to_device_backend(void *handle, size_t bytes) {
    if (!g.ready || !handle || !bytes) return fail(EINVAL);
    buffer *b = (buffer *)handle;
    if (bytes > b->bytes) return fail(EINVAL);
    return synchronize(b, XCL_BO_SYNC_BO_TO_DEVICE, bytes);
}
static int prefetch_start_backend(const soc_q8r_mat *m, uint64_t q, uint64_t s) {
    if (!g.ready || !m || m->group_rows != 16 || m->rows < 16 ||
        m->nb == 0 || m->nb > SOC_GEMV_MAX_NB) return fail(EINVAL);
    if (g.hal.prefetch_pending) return fail(EBUSY);
    if (marker('1')) return -1;
    if (soc_gemv_hal_prefetch_start(&g.hal, q, s, m->rows, m->nb, 1)) {
        marker('0');
        return -1;
    }
    return 0;
}
static int prefetch_poll_backend(void) {
    if (!g.ready) return fail(ENODEV);
    int rc = soc_gemv_hal_prefetch_poll(&g.hal);
    if (rc < 0 && g.hal.poisoned) quarantine();
    return rc;
}
static int run_job(const soc_q8r_mat *m, uint64_t q, uint64_t s, const void *x, float *y,
                   uint32_t columns) {
    uint32_t wire_n = columns;
    int fused = (columns & SOC_SWIGLU_FLAG) != 0;
    columns &= ~SOC_SWIGLU_FLAG;
    if (m && m->group_rows) {
        if (SOC_GEMM_WEIGHT_BITS != 4 || m->group_rows != 16 || columns != 1) return fail(EINVAL);
        wire_n |= SOC_COMPUTE_ORDER_FLAG;
    }
    if (fused && (SOC_GEMM_WEIGHT_BITS != 4 || !m || (m->rows & 1u))) return fail(EINVAL);
    soc_trace_log("XRT_JOB_ENTER", "ready=%d M=%u blocks=%u N=%u fused=%d", g.ready, m ? m->rows : 0, m ? m->nb : 0, columns, fused);
    if (!g.ready || !m || !x || !y || !m->rows || m->rows > SOC_GEMV_MAX_ROWS ||
        !m->nb || m->nb > SOC_GEMV_MAX_NB || !columns || columns > SOC_GEMV_MAX_N)
        return soc_trace_fail("XRT_JOB_SHAPE_ERROR", EINVAL, "ready=%d M=%u max_M=%u blocks=%u max_blocks=%u N=%u max_N=%u x=%p y=%p",
                              g.ready, m ? m->rows : 0, SOC_GEMV_MAX_ROWS, m ? m->nb : 0, SOC_GEMV_MAX_NB, columns, SOC_GEMV_MAX_N, x, (void *)y);
    size_t qb = (size_t)m->rows * m->nb * SOC_WEIGHT_QUANT_BYTES;
    size_t sb = (size_t)m->rows * m->nb * 2;
    size_t xb = (size_t)columns * m->nb * 34;
    size_t yb = (size_t)columns * (fused ? m->rows / 2 : m->rows) * sizeof(float);
    buffer *w = lookup(m->quants, q, qb), *scales = lookup(m->scales, s, sb);
    if (!w || !scales) return soc_trace_fail("XRT_WEIGHT_LOOKUP_ERROR", EINVAL, "quants_found=%d scales_found=%d q=0x%llx s=0x%llx", !!w, !!scales,
                                           (unsigned long long)q, (unsigned long long)s);
    soc_trace_log("XRT_WORK_BUFFERS", "activation_bytes=%zu output_bytes=%zu", xb, yb);
    if (ensure_work_buffers(xb, yb)) return -1;
    soc_decode_profile_mark(SOC_DP_BUFFERS);
    uint64_t tick = profile_start();
    memcpy(g.x->cpu, x, xb);
    soc_trace_log("ACTIVATION_COPY_DONE", "bytes=%zu bo=%u", xb, g.x->bo);
    profile_end(PROFILE_X_COPY, tick);
    soc_decode_profile_mark(SOC_DP_X_COPY);
    tick = profile_start();
    int sync_rc = synchronize(g.x, XCL_BO_SYNC_BO_TO_DEVICE, xb);
    profile_end(PROFILE_X_SYNC, tick);
    soc_decode_profile_mark(SOC_DP_X_SYNC);
    if (sync_rc) return -1;
    tick = profile_start();
    /* Clean before handing a cached buffer to DMA; never clean after DMA writes.
       CPU only reads this BO. FROM_DEVICE below invalidates before each copy. */
    if (g.y->flags & XCL_BO_FLAGS_CACHEABLE)
        sync_rc = synchronize(g.y, XCL_BO_SYNC_BO_TO_DEVICE, yb);
    profile_end(PROFILE_Y_PREPARE, tick);
    soc_decode_profile_mark(SOC_DP_Y_READY);
    if (sync_rc) return -1;
    soc_gemv_job job = {q, s, g.x->device, g.y->device, m->rows, m->nb, wire_n};
    tick = profile_start();
    int marker_rc = marker('1');
    profile_end(PROFILE_OWNERSHIP, tick);
    if (marker_rc) return -1;
    uint32_t status = UINT32_MAX;
    soc_trace_log("HAL_SUBMIT", "mode=%s", columns == 1 ? "GEMV" : "GEMM");
    tick = profile_start();
    soc_decode_profile_mark(SOC_DP_HAL_BEGIN);
    int rc = soc_gemv_hal_run(&g.hal, &job, g.timeout, &status);
    if (prefetch_csv) {
        fprintf(prefetch_csv, "%u,%u,%d,%u,%llu,%llu\n", m->rows, m->nb, fused,
                g.hal.last_prefetch_hit,
                (unsigned long long)(g.hal.last_prefetch_hit ? g.hal.last_prefetch_duration_ns : 0),
                (unsigned long long)g.hal.last_prefetch_lead_ns);
    }
    int saved = errno;
    soc_trace_log("HAL_RETURN", "rc=%d errno=%d kernel_status=%u poisoned=%d", rc, rc ? saved : 0, status, g.hal.poisoned);
    profile_end(PROFILE_HAL, tick);
    soc_decode_profile_mark(SOC_DP_HAL_END);
    if (g.hal.poisoned) quarantine();
    tick = profile_start();
    uint32_t ctrl = read32(NULL, SOC_GEMV_REG_CTRL);
    soc_trace_log("XRT_POST_CONTROL", "ctrl=0x%08x", ctrl);
    if (!(ctrl & SOC_GEMV_IDLE) || (ctrl & (SOC_GEMV_START | SOC_GEMV_AUTO_RESTART))) {
        soc_trace_fail("XRT_POST_CONTROL_ERROR", EBUSY, "ctrl=0x%08x", ctrl);
        g.hal.poisoned = 1; quarantine();
    }
    if (marker('0')) { g.hal.poisoned = 1; quarantine(); }
    profile_end(PROFILE_OWNERSHIP, tick);
    if (rc) { errno = saved; return -1; }
    tick = profile_start();
    soc_decode_profile_mark(SOC_DP_Y_SYNC_BEGIN);
    sync_rc = synchronize(g.y, XCL_BO_SYNC_BO_FROM_DEVICE, yb);
    profile_end(PROFILE_Y_SYNC, tick);
    soc_decode_profile_mark(SOC_DP_Y_SYNC);
    if (sync_rc) return -1;
    tick = profile_start();
    memcpy(y, g.y->cpu, yb);
    soc_trace_log("OUTPUT_COPY_DONE", "bytes=%zu outputs=%zu result_in_ggml_memory=1", yb, yb / sizeof(float));
    profile_end(PROFILE_Y_COPY, tick);
    soc_decode_profile_mark(SOC_DP_Y_COPY);
    return 0;
}
static int run_backend(const soc_q8r_mat *m, uint64_t q, uint64_t s, const void *x, float *y,
                       uint32_t columns) {
    soc_decode_profile_mark(SOC_DP_BACKEND);
    uint64_t start = g.profile ? now_ns(NULL) : 0;
    int rc = run_job(m, q, s, x, y, columns);
    int saved = errno;
    soc_decode_profile_backend_end(rc);
    if (g.profile) {
        g.run_ns += now_ns(NULL) - start;
        ++g.attempts;
        if (rc) ++g.failed;
        else ++g.successful;
    }
    errno = saved;
    return rc;
}
const soc_gemv_backend soc_gemv_backend_fpga = {
    "fpga", init_backend, shutdown_backend, alloc_backend, free_backend,
    sync_to_device_backend, run_backend, prefetch_start_backend,
    prefetch_poll_backend
};

#ifdef GGML_SOC_ATTENTION
#include "soc_attention.h"

int soc_attention_dma_alloc(size_t bytes,void **cpu,uint64_t *device,void **handle) {
    if(!g.ready) return fail(ENODEV);
    buffer *b;
    if(allocate_buffer(bytes,XCL_BO_FLAGS_CACHEABLE,&b)) return -1;
    *cpu=b->cpu; *device=b->device; *handle=b; return 0;
}
void soc_attention_dma_free(void *handle) { if(handle) release((buffer *)handle); }
int soc_attention_dma_sync(void *handle,size_t offset,size_t bytes,int from_device) {
    buffer *b=(buffer *)handle;
    if(!b || offset>b->bytes || bytes>b->bytes-offset) return fail(EINVAL);
    barrier(NULL);
    int rc=g.sync(g.device,b->bo,from_device?XCL_BO_SYNC_BO_FROM_DEVICE:XCL_BO_SYNC_BO_TO_DEVICE,bytes,offset);
    barrier(NULL); return rc?fail(EIO):0;
}
static uint32_t attn_read(unsigned reg) { uint32_t v=attn_regs[reg/4];barrier(NULL);return v; }
static void attn_write(unsigned reg,uint32_t v) {barrier(NULL);attn_regs[reg/4]=v;barrier(NULL);}
int soc_attention_submit(const uint64_t ptrs[5],unsigned cols,unsigned rows,float scale) {
    if(!g.ready || !rows || rows>4096 || cols>4096) return fail(EINVAL);
    if(!attn_regs) {
        void *p=mmap(NULL,65536,PROT_READ|PROT_WRITE,MAP_SHARED,g.control_fd,0xa0010000ull);
        if(p==MAP_FAILED) return fail(errno);
        attn_regs=p;
    }
    uint32_t ctrl=attn_read(0);
    if(!(ctrl&4) || (ctrl&129)) return fail(EBUSY);
    const unsigned offsets[5]={0x10,0x1c,0x28,0x34,0x40};
    for(unsigned i=0;i<5;++i) {
        if(!ptrs[i] || ptrs[i]>=0x80000000ull || ptrs[i]%64) return fail(EINVAL);
        attn_write(offsets[i],(uint32_t)ptrs[i]);attn_write(offsets[i]+4,0);
    }
    uint32_t scale_bits;memcpy(&scale_bits,&scale,4);
    attn_write(0x4c,cols);attn_write(0x54,rows);attn_write(0x5c,scale_bits);
    (void)attn_read(0x74); (void)attn_read(0x7c);
    if(marker('1')) return -1;
    uint64_t start=now_ns(NULL);attn_write(0,1);
    int done=0;
    for(;;) {
        ctrl=attn_read(0);done|=!!(ctrl&2);
        if(done && (ctrl&4) && !(ctrl&1)) break;
        if(now_ns(NULL)-start>g.timeout) {g.hal.poisoned=1;quarantine();}
    }
    if(marker('0')) {g.hal.poisoned=1;quarantine();}
    if(!(attn_read(0x74)&1) || !(attn_read(0x7c)&1) || attn_read(0x78)!=0x41545431u || attn_read(0x70)!=0) return fail(EPROTO);
    return 0;
}
#endif
