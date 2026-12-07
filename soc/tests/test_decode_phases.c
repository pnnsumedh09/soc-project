#include "../sw/hal2/soc_gemv_backend_fpga_xrt.c"
#include <assert.h>

static unsigned mock_reads, mock_writes;
static int mock_started, sync_failure;
static uint32_t mock_registers[SOC_GEMV_REG_BYTES / 4];
static void delay_ns(long ns) {
    struct timespec delay = {0, ns};
    while (nanosleep(&delay, &delay) && errno == EINTR) {}
}
static uint32_t mock_read(void *ctx, uint32_t offset) {
    (void)ctx;
    ++mock_reads;
    if (offset == SOC_GEMV_REG_CTRL) {
        if (mock_started) { delay_ns(3000000); return SOC_GEMV_DONE | SOC_GEMV_IDLE; }
        return SOC_GEMV_IDLE;
    }
    if (offset == SOC_GEMV_REG_STATUS_VALID) return 1;
    return 0;
}
static void mock_write(void *ctx, uint32_t offset, uint32_t value) {
    (void)ctx;
    ++mock_writes;
    if (offset == SOC_GEMV_REG_CTRL && value == SOC_GEMV_START) mock_started = 1;
}
static int mock_sync(xclDeviceHandle device, unsigned int bo,
                     enum xclBOSyncDirection dir, size_t size, size_t offset) {
    (void)device; (void)bo; (void)size; (void)offset;
    if (sync_failure) { errno = EIO; return -1; }
    delay_ns(dir == XCL_BO_SYNC_BO_TO_DEVICE ? 1000000 : 2000000);
    return 0;
}
static void run_case(unsigned columns, int fused, int fail_sync) {
    unsigned char quant[64] = {0}, scale[16] = {0}, input[128] = {0}, dma_x[128] = {0};
    float output[8] = {0}, dma_y[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    buffer qb = {.cpu=quant, .device=0x10000, .bytes=sizeof(quant)};
    buffer sb = {.cpu=scale, .device=0x20000, .bytes=sizeof(scale)};
    buffer xb = {.cpu=dma_x, .device=0x30000, .bytes=sizeof(dma_x)};
    buffer yb = {.cpu=dma_y, .device=0x40000, .bytes=sizeof(dma_y)};
    yb.flags = fused ? XCL_BO_FLAGS_CACHEABLE : 0;
    qb.next = &sb; sb.next = &xb; xb.next = &yb;
    g.buffers = &qb; g.x = &xb; g.y = &yb;
    g.x_capacity = xb.bytes; g.y_capacity = yb.bytes;
    g.ready = 1; g.sync = mock_sync; g.timeout = 1000000000;
    g.registers = mock_registers;
    g.registers[SOC_GEMV_REG_CTRL / 4] = SOC_GEMV_IDLE;
    g.hal = (soc_gemv_hal){{NULL, mock_read, mock_write, now_ns, barrier, barrier}, 0};
    mock_reads = mock_writes = mock_started = 0;
    sync_failure = fail_sync;
    soc_q8r_mat m = {.rows=2, .nb=1, .group_rows=columns == 1 ? 16 : 0,
                     .quants=(int8_t *)quant, .scales=(uint16_t *)scale};
    errno = EACCES;
    soc_decode_profile_begin("test,weight", 2, 1, columns, fused);
    assert(errno == EACCES);
    delay_ns(2000000);
    soc_decode_profile_mark(SOC_DP_QUANT_DONE);
    soc_decode_profile_mark(SOC_DP_DISPATCH);
    soc_decode_profile_mark(SOC_DP_CACHE_DONE);
    int rc = run_backend(&m, qb.device, sb.device, input, output,
                         columns | (fused ? SOC_SWIGLU_FLAG : 0));
    int saved = errno;
    soc_decode_profile_end();
    assert(errno == saved);
    if (fail_sync) {
        assert(rc == -1 && saved == EIO && !mock_writes && !mock_reads);
    } else {
        assert(rc == 0 && mock_reads == 5 && mock_writes == 13);
        assert(output[0] == 1 && (!fused ? output[1] == 2 : output[1] == 0));
    }
}
int main(void) {
    char path[] = "/tmp/soc-decode-lock.XXXXXX";
    g.lock = mkstemp(path);
    assert(g.lock >= 0);
    unlink(path);
    run_case(1, 0, 0);
    run_case(1, 1, 0);
    run_case(2, 0, 0);  // Prefill must not produce a record.
    run_case(1, 1, 1);
    soc_decode_profile_begin("incomplete", 2, 1, 1, 0);
    soc_decode_profile_end();
    close(g.lock);
    puts("decode phases: copies, sync, poll, failure, errno and HAL transaction counts PASS");
    return 0;
}
