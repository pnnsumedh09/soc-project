// Link against a GGML_SOC_GEMV=ON, GGML_SOC_GEMM_WEIGHT_BITS=4 CPU build.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "soc_gemv.h"
#include <math.h>
#include <stdlib.h>
#include <stdio.h>

static void test(ggml_backend_t cpu, int cols) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params){4*1024*1024, NULL, true});
    struct ggml_tensor *w[2], *mm[2];
    struct ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, cols);
    for (int t = 0; t < 2; t++) {
        w[t] = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 64, 17);
        mm[t] = ggml_mul_mat(ctx, w[t], x);
    }
    struct ggml_tensor *out = ggml_swiglu_split(ctx, mm[0], mm[1]);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    float tmp[17*64], fused[17*17];
    for (int t = 0; t < 2; t++) {
        for (int j = 0; j < 17*64; j++) tmp[j] = sinf(j*0.073f+t);
        ggml_quantize_chunk(GGML_TYPE_Q4_0, tmp, w[t]->data, 0, 17, 64, NULL);
    }
    for (int j = 0; j < 64*cols; j++) ((float *)x->data)[j] = cosf(j*0.036f)*0.13f;

    soc_gemv_stats before, after;
    soc_gemv_get_stats(&before);
    // Exercise warm cache and stale up-matrix detection.
    for (int trial = 0; trial < 3; trial++) {
        if (trial == 2) ((unsigned char *)w[1]->data)[3] ^= 1;
        GGML_ASSERT(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
    }
    soc_gemv_get_stats(&after);
    GGML_ASSERT(after.calls == before.calls+3 && after.fused_verified == before.fused_verified+3);
    GGML_ASSERT(after.stale_repacks > before.stale_repacks);
    ggml_backend_tensor_get(out, fused, 0, cols*17*sizeof(float));

    // Exposing gate requires the original two projections plus CPU GLU.
    ggml_set_output(mm[0]);
    GGML_ASSERT(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
    soc_gemv_get_stats(&before);
    GGML_ASSERT(before.calls == after.calls+2 && before.fused_verified == after.fused_verified);
    for (int j = 0; j < 17*cols; j++) {
        float ref = ((float *)out->data)[j];
        GGML_ASSERT(fabsf(ref-fused[j]) <= 1e-5f + 2e-5f*fabsf(ref));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(void) {
    setenv("SOC_GEMV", "1", 1);
    setenv("SOC_GEMV_BACKEND", "emul", 1);
    setenv("SOC_SWIGLU", "1", 1);
    setenv("SOC_GEMV_VERIFY", "1", 1);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 1);
    test(cpu, 1);
    test(cpu, 17);
    ggml_backend_free(cpu);
    puts("GGML fused SwiGLU PASS");
    return 0;
}
