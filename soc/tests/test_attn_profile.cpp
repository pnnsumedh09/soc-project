#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void fill(ggml_tensor * tensor, int salt, bool round_half = false) {
    std::vector<float> values(ggml_nelements(tensor));
    for (size_t i = 0; i < values.size(); ++i) values[i] = std::sin(float(i + salt) * 0.13f) * 0.5f;
    if (round_half) for (float & value : values) value = ggml_fp16_to_fp32(ggml_fp32_to_fp16(value));
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
    } else {
        std::vector<ggml_fp16_t> half(values.size());
        ggml_fp32_to_fp16_row(values.data(), half.data(), half.size());
        ggml_backend_tensor_set(tensor, half.data(), 0, ggml_nbytes(tensor));
    }
}

int main(int argc, char ** argv) {
    if (argc != 4) return 2;
    FILE * out = std::fopen(argv[1], "wb");
    if (!out) return 2;
    int threads = std::atoi(argv[2]), tokens = std::atoi(argv[3]);
    const bool value_reference = std::getenv("SOC_TEST_VALUE_REFERENCE") && std::atoi(std::getenv("SOC_TEST_VALUE_REFERENCE")) == 1;
    const int dim = std::getenv("SOC_TEST_HEAD_DIM") ? std::atoi(std::getenv("SOC_TEST_HEAD_DIM")) : 64;
    if (dim <= 0) return 2;
    const int q_heads = std::getenv("SOC_TEST_Q_HEADS") ? std::atoi(std::getenv("SOC_TEST_Q_HEADS")) : 8;
    const int kv_heads = std::getenv("SOC_TEST_KV_HEADS") ? std::atoi(std::getenv("SOC_TEST_KV_HEADS")) : 4;
    if (q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0) return 2;
    const int extra = std::getenv("SOC_TEST_ATTN_EXTRA") ? std::atoi(std::getenv("SOC_TEST_ATTN_EXTRA")) : 0;
    const std::vector<int> lengths = extra == 2 ? std::vector<int>{1, 3, 4, 5, 4097} : std::vector<int>{31, 256, 513};
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, threads);
    for (int length : lengths) {
        for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
            for (int masking : {0, 1, 2}) {
                ggml_context * ctx = ggml_init({2*1024*1024, nullptr, true});
                ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, tokens, q_heads, 1);
                ggml_tensor * k = ggml_new_tensor_4d(ctx, type, dim, length, kv_heads, 1);
                ggml_tensor * v = ggml_new_tensor_4d(ctx, value_reference ? GGML_TYPE_F32 : type, dim, length, kv_heads, 1);
                ggml_tensor * mask = masking ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, length, tokens) : nullptr;
                ggml_tensor * rows = masking == 2 ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, length) : nullptr;
                ggml_tensor * y = rows
                    ? ggml_flash_attn_ext_rows(ctx, q, k, v, mask, rows, 0.125f, extra == 1 && mask ? 2.0f : 0.0f, extra == 1 ? 3.0f : 0.0f)
                    : ggml_flash_attn_ext(ctx, q, k, v, mask, 0.125f, extra == 1 && mask ? 2.0f : 0.0f, extra == 1 ? 3.0f : 0.0f);
                ggml_tensor * sinks = extra == 1 ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, q_heads) : nullptr;
                if (sinks) ggml_flash_attn_ext_add_sinks(y, sinks);
                ggml_set_name(y, "test.attention");
                ggml_cgraph * graph = ggml_new_graph(ctx);
                ggml_build_forward_expand(graph, y);
                ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
                fill(q, 1); fill(k, 7); fill(v, 11, value_reference && type == GGML_TYPE_F16);
                if (sinks) fill(sinks, 19);
                if (mask) {
                    std::vector<ggml_fp16_t> values(length*tokens);
                    for (int i = 0; i < length*tokens; ++i) values[i] = ggml_fp32_to_fp16(extra == 1 && masking == 1 ? -INFINITY : i % 5 == 0 ? -INFINITY : extra == 1 ? -0.125f*(i%3) : 0);
                    ggml_backend_tensor_set(mask, values.data(), 0, ggml_nbytes(mask));
                }
                if (rows) {
                    std::vector<int32_t> indices(length);
                    for (int i = 0; i < length; ++i) indices[i] = i % 7 == 0 ? -1 : length - i - 1;
                    ggml_backend_tensor_set(rows, indices.data(), 0, ggml_nbytes(rows));
                }
                if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return 3;
                std::vector<float> result(ggml_nelements(y));
                ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
                for (float x : result) if (!std::isfinite(x)) return 4;
                if (std::fwrite(result.data(), sizeof(float), result.size(), out) != result.size()) return 5;
                ggml_backend_buffer_free(buffer);
                ggml_free(ctx);
            }
        }
    }
    std::fclose(out);
    ggml_backend_free(backend);
}
