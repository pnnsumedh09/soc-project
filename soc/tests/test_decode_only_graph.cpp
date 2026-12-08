#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "soc_gemv.h"
#include <cmath>
#include <cstdio>
#include <vector>

// Exercise the actual GGML dispatch, including fused graph matching.
int main() {
    auto backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 1);
    const bool decode_only = soc_gemv_decode_only();
    const bool columnwise = soc_gemv_columnwise();
    if (!soc_gemv_enabled()) return 1;
    for (bool fused : {false, true}) {
        for (int n : {1, 3, 8}) {
            auto ctx = ggml_init({2*1024*1024, nullptr, true});
            auto w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 64, 16);
            auto u = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 64, 16);
            auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, n);
            auto y = ggml_mul_mat(ctx, w, x);
            if (fused) y = ggml_swiglu_split(ctx, y, ggml_mul_mat(ctx, u, x));
            auto graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, y);
            auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
            if (!buffer) return 2;
            ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            std::vector<float> weights(64*16), activation(64*n);
            for (size_t i=0; i<weights.size(); ++i) weights[i] = std::sin(float(i)*0.3f)*0.2f;
            for (size_t i=0; i<activation.size(); ++i) activation[i] = std::cos(float(i)*0.1f);
            std::vector<unsigned char> packed(ggml_nbytes(w));
            if (ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), packed.data(), 0, 16, 64, nullptr) != packed.size()) return 3;
            ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
            ggml_backend_tensor_set(u, packed.data(), 0, packed.size());
            ggml_backend_tensor_set(x, activation.data(), 0, ggml_nbytes(x));
            soc_gemv_stats before{}, after{}, reference{};
            soc_gemv_get_stats(&before);
            ggml_backend_cpu_set_use_ref(backend, false);
            if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return 4;
            soc_gemv_get_stats(&after);
            const unsigned offloaded = columnwise && n>1 ? n : (!decode_only || n==1);
            if (after.calls-before.calls != offloaded ||
                after.gemv_calls-before.gemv_calls != (columnwise || n==1 ? offloaded : 0) ||
                after.gemm_calls-before.gemm_calls != (!columnwise && n>1 ? offloaded : 0) ||
                after.fused_decode-before.fused_decode != (offloaded && fused && n==1) ||
                after.fused_prefill-before.fused_prefill != (offloaded && fused && n>1) ||
                after.columnwise_calls-before.columnwise_calls != (columnwise && n>1) ||
                after.columnwise_columns-before.columnwise_columns != (columnwise && n>1 ? n : 0) ||
                after.columnwise_fused-before.columnwise_fused != (columnwise && fused && n>1) ||
                after.fallback_calls != before.fallback_calls) {
                std::fprintf(stderr, "Dispatch FAILED: decode_only=%d columnwise=%d fused=%d N=%d calls=%llu\n",
                    decode_only, columnwise, fused, n, (unsigned long long)(after.calls-before.calls));
                return 5;
            }
            std::vector<float> actual(ggml_nelements(y)), expected(actual.size());
            ggml_backend_tensor_get(y, actual.data(), 0, ggml_nbytes(y));
            ggml_backend_cpu_set_use_ref(backend, true);
            if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return 6;
            ggml_backend_tensor_get(y, expected.data(), 0, ggml_nbytes(y));
            soc_gemv_get_stats(&reference);
            if (reference.calls != after.calls) return 7;
            for (size_t i=0; i<actual.size(); ++i) {
                if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) ||
                    std::fabs(actual[i]-expected[i]) > 1e-4f*(1+std::fabs(expected[i]))) return 8;
            }
            std::printf("Dispatch PASS: decode_only=%d columnwise=%d fused=%d N=%d offloaded=%u CPU reference PASS\n",
                decode_only, columnwise, fused, n, offloaded);
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
        }
    }
    ggml_backend_free(backend);
}
