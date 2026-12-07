/* Real adapter and HAL with separate CPU/device views for cached BOs. */
#include "../sw/hal2/soc_gemv_backend_fpga_xrt.c"
#include <assert.h>

static struct { size_t bytes; unsigned flags; void *cpu, *dma; int live; } bos[64];
static unsigned allocated, released, starts, generation;
static int prepared, completed, fail_pre, fail_post, drop_flags, fail_alloc;
static size_t output_bytes;
static uint32_t registers[SOC_GEMV_REG_BYTES / 4];

static unsigned mock_alloc(xclDeviceHandle d, size_t bytes, int unused, unsigned flags) {
    (void)d; (void)unused;
    if (fail_alloc) return UINT32_MAX;
    unsigned bo = ++allocated;
    assert(bo < 64 && !(bytes % 4096));
    bos[bo].bytes = bytes; bos[bo].flags = flags; bos[bo].live = 1;
    bos[bo].cpu = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(bos[bo].cpu != MAP_FAILED);
    bos[bo].dma = flags ? calloc(1, bytes) : bos[bo].cpu;
    assert(bos[bo].dma);
    return bo;
}
static void mock_free(xclDeviceHandle d, unsigned bo) {
    (void)d;
    assert(bos[bo].live);
    if (bos[bo].flags) free(bos[bo].dma);
    bos[bo].live = 0; ++released;
}
static int mock_properties(xclDeviceHandle d, unsigned bo, struct xclBOProperties *p) {
    (void)d;
    p->paddr = (uint64_t)bo * 0x100000; p->size = bos[bo].bytes;
    p->flags = drop_flags ? 0 : bos[bo].flags;
    return 0;
}
static void *mock_map(xclDeviceHandle d, unsigned bo, bool write) {
    (void)d; assert(write); return bos[bo].cpu;
}
static int mock_sync(xclDeviceHandle d, unsigned bo, enum xclBOSyncDirection dir,
                     size_t bytes, size_t offset) {
    (void)d; assert(!offset && bytes <= bos[bo].bytes);
    if (bo != g.y->bo) {
        assert(bo == g.x->bo && dir == XCL_BO_SYNC_BO_TO_DEVICE);
        assert(!bos[bo].flags);
        return 0;
    }
    assert(bytes == output_bytes);
    if (dir == XCL_BO_SYNC_BO_TO_DEVICE) {
        assert(!completed && bos[bo].flags == XCL_BO_FLAGS_CACHEABLE);
        if (fail_pre) return -1;
        memcpy(bos[bo].dma, bos[bo].cpu, bytes);
        prepared = 1;
    } else {
        assert(completed);
        if (fail_post) return -1;
        if (bos[bo].flags) memcpy(bos[bo].cpu, bos[bo].dma, bytes);
    }
    return 0;
}
static uint32_t mock_read(void *ctx, uint32_t offset) {
    (void)ctx;
    if (offset == SOC_GEMV_REG_CTRL) return SOC_GEMV_IDLE | (completed ? SOC_GEMV_DONE : 0);
    if (offset == SOC_GEMV_REG_STATUS_VALID) return 1;
    return 0;
}
static void mock_write(void *ctx, uint32_t offset, uint32_t value) {
    (void)ctx;
    if (offset != SOC_GEMV_REG_CTRL || value != SOC_GEMV_START) return;
    assert(!completed && (!g.output_cacheable || prepared));
    assert(bos[g.y->bo].flags == (g.output_cacheable ? XCL_BO_FLAGS_CACHEABLE : 0));
    ++starts;
    float *out = bos[g.y->bo].dma;
    for (size_t i = 0; i < output_bytes/sizeof(float); ++i) out[i] = (float)(generation + i);
    completed = 1;
}
static void run_case(buffer *q, buffer *s, unsigned rows, unsigned columns, int fused) {
    soc_q8r_mat m = {.rows=rows, .nb=1, .group_rows=columns == 1 ? 16 : 0,
                     .quants=q->cpu, .scales=s->cpu};
    unsigned char input[8*34] = {0};
    output_bytes = (size_t)rows * columns * sizeof(float) / (fused ? 2 : 1);
    float *out = malloc(output_bytes);
    assert(out); memset(out, 0, output_bytes);
    prepared = completed = 0; ++generation;
    unsigned before = starts;
    int rc = run_backend(&m, q->device, s->device, input, out, columns | (fused ? SOC_SWIGLU_FLAG : 0));
    if (fail_pre || fail_post) {
        assert(rc == -1 && errno == EIO);
        assert(starts == before + (fail_post ? 1 : 0));
        for (size_t i = 0; i < output_bytes/4; ++i) assert(out[i] == 0);
    } else {
        assert(rc == 0 && starts == before + 1);
        for (size_t i = 0; i < output_bytes/4; ++i) assert(out[i] == (float)(generation+i));
    }
    free(out);
}
int main(void) {
    char path[] = "/tmp/soc-cached-output.XXXXXX";
    g.lock = mkstemp(path); assert(g.lock >= 0); unlink(path);
    g.alloc=mock_alloc; g.free=mock_free; g.map=mock_map; g.properties=mock_properties;
    g.sync=mock_sync; g.ready=1; g.timeout=1000000000;
    g.registers=registers; registers[SOC_GEMV_REG_CTRL/4]=SOC_GEMV_IDLE;
    g.hal=(soc_gemv_hal){{NULL,mock_read,mock_write,now_ns,barrier,barrier},0};
    for (int cached=0; cached<=1; ++cached) {
        g.output_cacheable=cached;
        void *cpu, *handle; uint64_t device;
        assert(!alloc_backend(65536*16, &cpu, &device, &handle));
        buffer *q=handle; assert(q->flags==0);
        assert(!alloc_backend(65536*2, &cpu, &device, &handle));
        buffer *s=handle; assert(s->flags==0);
        run_case(q,s,1024,1,0);
        unsigned first=g.y->bo;
        run_case(q,s,1024,1,0); assert(g.y->bo==first);
        run_case(q,s,9216,1,1); // Fused output size; growth.
        run_case(q,s,65536,1,0); // Vocabulary output; growth.
        unsigned largest=g.y->bo;
        run_case(q,s,1024,8,0); // Prefill reuses the same buffer.
        run_case(q,s,1024,1,0); assert(g.y->bo==largest);
        if (cached) {
            fail_pre=1; run_case(q,s,1024,1,0); fail_pre=0;
            fail_post=1; run_case(q,s,1024,1,0); fail_post=0;
            run_case(q,s,1024,1,0);
            fail_alloc=1;
            assert(ensure_work_buffers(g.x_capacity, g.y_capacity+4096)==-1);
            assert(g.y->bo==largest); fail_alloc=0;
        }
        while(g.buffers) release(g.buffers);
        g.x=g.y=NULL; g.x_capacity=g.y_capacity=0;
        assert(g.used==0 && allocated==released);
    }
    // Reject unreported cache flag without publishing a partial buffer.
    drop_flags=1; buffer *b=NULL;
    assert(allocate_buffer(4096, XCL_BO_FLAGS_CACHEABLE, &b)==-1 && errno==ENOTSUP);
    assert(!b && !g.buffers && !g.used && allocated==released);
    // This BO was never mapped by the adapter, so the mock must release its view.
    munmap(bos[allocated].cpu, bos[allocated].bytes);
    close(g.lock);
    puts("cached output PASS: flags, reuse/growth/shrink, fused/GEMV/GEMM, sync ordering, stale reads and failures");
}
