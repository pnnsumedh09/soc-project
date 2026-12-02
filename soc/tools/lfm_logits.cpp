// Emit four rows of FP32 logits for a deterministic prefill + decode regression.
// Usage: lfm-logits MODEL.gguf > logits.f32  (Linux).
#include "llama.h"
#include <cstdio>

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const size_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_token tokens[] = {1, 17, 45, 358, 29, 432, 91, 54, 22, 18, 26, 55};
    int pos = 0;
    for (int step = 0; step < 4; ++step) {
        int n = step == 0 ? 9 : 1;
        if (llama_decode(ctx, llama_batch_get_one(tokens + pos, n))) return 1;
        const float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits || std::fwrite(logits, sizeof(float), vocab, stdout) != vocab) return 1;
        pos += n;
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return std::fflush(stdout) != 0;
}
