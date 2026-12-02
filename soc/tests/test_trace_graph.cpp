#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "soc_gemv.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Run in a native Q4 build with the emulation backend and CPU repacking disabled.
int main() {
    ggml_backend_t backend = ggml_backend_cpu_init();
    assert(backend);
    ggml_backend_cpu_set_n_threads(backend, 2);
    ggml_context *ctx = ggml_init({2 * 1024 * 1024, nullptr, true});
    assert(ctx);
    ggml_tensor *w4 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 32, 2);
    ggml_tensor *w8 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 32, 2);
    ggml_set_name(w4, "test.q4.weight");
    ggml_set_name(w8, "output.weight");
    ggml_tensor *x1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 1);
    ggml_tensor *x3 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 3);
    ggml_tensor *x9 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 9);
    ggml_tensor *ys[] = {ggml_mul_mat(ctx, w4, x1), ggml_mul_mat(ctx, w4, x3), ggml_mul_mat(ctx, w4, x9), ggml_mul_mat(ctx, w8, x1)};
    ggml_cgraph *graph = ggml_new_graph(ctx);
    for (auto *y : ys) ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    float weights[64], activations[288];
    for (float &v : weights) v = 1.0f;
    for (float &v : activations) v = 2.0f;
    for (auto *w : {w4, w8}) {
        std::vector<unsigned char> quantized(ggml_nbytes(w));
        assert(ggml_quantize_chunk(w->type, weights, quantized.data(), 0, 2, 32, nullptr) == quantized.size());
        ggml_backend_tensor_set(w, quantized.data(), 0, quantized.size());
    }
    ggml_backend_tensor_set(x1, activations, 0, ggml_nbytes(x1));
    ggml_backend_tensor_set(x3, activations, 0, ggml_nbytes(x3));
    ggml_backend_tensor_set(x9, activations, 0, ggml_nbytes(x9));
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    for (auto *y : ys) {
        std::vector<float> result(ggml_nelements(y));
        ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
        for (float v : result) assert(std::fabs(v - 64.0f) < 0.1f);
    }
    soc_gemv_stats stats = {};
    soc_gemv_get_stats(&stats);
    bool disabled = std::getenv("SOC_GEMV") && std::atoi(std::getenv("SOC_GEMV")) == 0;
    assert(stats.calls == (disabled ? 0u : 3u));
    assert(stats.gemv_calls == (disabled ? 0u : 1u));
    assert(stats.gemm_calls == (disabled ? 0u : 2u));
    assert(stats.weight_bytes == (disabled ? 0u : 144u)); // 2 rows * 18 bytes * (1 + 1 + 2) tiles.
    soc_gemv_shutdown();
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    std::puts("trace graph PASS: N=1/3/9, Q8 CPU path, two workers, weight traffic across tiles");
}
