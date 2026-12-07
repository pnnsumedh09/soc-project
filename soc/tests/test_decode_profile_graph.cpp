#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "soc_gemv.h"
#include <cmath>
#include <cstdio>
#include <vector>

// Exercise the real ordinary/fused GGML hooks with the emulation backend.
int main(int argc, char **argv) {
    if (argc != 2) return 1;
    FILE *out = std::fopen(argv[1], "wb");
    if (!out) return 1;
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 1);
    for (bool fused : {false, true}) {
        for (int n : {1, 3}) {
            ggml_context *ctx = ggml_init({2*1024*1024, nullptr, true});
            ggml_tensor *w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 64, 4);
            ggml_tensor *u = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 64, 4);
            ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, n);
            ggml_set_name(w, fused ? "test.ffn_gate.weight" : "test.ffn_down.weight");
            ggml_set_name(u, "test.ffn_up.weight");
            ggml_tensor *y = ggml_mul_mat(ctx, w, x);
            if (fused) y = ggml_swiglu_split(ctx, y, ggml_mul_mat(ctx, u, x));
            ggml_cgraph *graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, y);
            ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
            if (!buffer) return 2;
            ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            std::vector<float> weights(256), activation(64*n);
            for (size_t i=0; i<weights.size(); ++i) weights[i] = std::sin(float(i)*0.3f)*0.2f;
            for (size_t i=0; i<activation.size(); ++i) activation[i] = std::cos(float(i)*0.1f);
            std::vector<unsigned char> packed(ggml_nbytes(w));
            if (ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), packed.data(), 0, 4, 64, nullptr) != packed.size()) return 3;
            ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
            ggml_backend_tensor_set(u, packed.data(), 0, packed.size());
            ggml_backend_tensor_set(x, activation.data(), 0, ggml_nbytes(x));
            if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return 4;
            std::vector<float> values(ggml_nelements(y));
            ggml_backend_tensor_get(y, values.data(), 0, ggml_nbytes(y));
            for (float v : values) if (!std::isfinite(v)) return 5;
            if (std::fwrite(values.data(), sizeof(float), values.size(), out) != values.size()) return 6;
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
        }
    }
    soc_gemv_stats stats = {};
    soc_gemv_get_stats(&stats);
    if (stats.calls != 4 || stats.fused_decode != 1 || stats.fused_prefill != 1 || stats.fallback_calls) return 7;
    std::fclose(out);
    ggml_backend_free(backend);
    return 0;
}
