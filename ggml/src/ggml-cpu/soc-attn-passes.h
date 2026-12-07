#pragma once
#include "soc-attn-profile.h"
#include <cstring>

static inline bool soc_attn_pass_requested() {
    static const bool enabled = [] {
        const char * s = std::getenv("SOC_ATTN_PASS_PROFILE");
        return s && std::strcmp(s, "1") == 0;
    }();
    return enabled;
}

struct soc_attn_pass_totals {
    enum phase { prepare, key_stage, kq, softmax_stage, value, normalize, count };
    bool enabled;
    uint64_t start = 0, ns[count] = {}, window = 0, reduction_start = 0, reduction = 0;
    int rows = 0, partial_chunks = 0;
    FILE * output = nullptr;
    explicit soc_attn_pass_totals(bool eligible) : enabled(eligible && soc_attn_pass_requested()) {
        if (enabled) {
            static FILE * file = [] {
                const char * path = std::getenv("SOC_ATTN_PASS_PATH");
                FILE * f = path && path[0] ? std::fopen(path, "a") : nullptr;
                if (!f) { std::fprintf(stderr, "soc-attn-passes: cannot open log; using stderr\n"); return stderr; }
                return f;
            }();
            output = file;
            start = soc_attn_profile_now();
        }
    }
    void begin_reduce() { if (enabled) reduction_start = soc_attn_profile_now(); }
    void end_reduce() { if (enabled) reduction = soc_attn_profile_now() - reduction_start; }
    void finish(const char * name, int64_t columns) {
        if (!enabled || !rows) return;
        const uint64_t call = soc_attn_profile_now() - start;
        std::fprintf(output,
            "[soc-attn-passes] event=ATTN_PASSES name=%s rows=%d columns=%" PRId64 " partial_chunks=%d"
            " call_ns=%" PRIu64 " outside_ns=%" PRIu64 " reduction_ns=%" PRIu64
            " window_ns=%" PRIu64 " prepare_ns=%" PRIu64 " key_stage_ns=%" PRIu64
            " kq_ns=%" PRIu64 " softmax_stage_ns=%" PRIu64 " value_ns=%" PRIu64 " normalize_ns=%" PRIu64 "\n",
            name[0] ? name : "unnamed", rows, columns, partial_chunks, call, call-window, reduction, window,
            ns[prepare], ns[key_stage], ns[kq], ns[softmax_stage], ns[value], ns[normalize]);
        std::fflush(output);
    }
};

// Whole-pass boundaries only, never individual keys; aggregate all head chunks before logging.
struct soc_attn_pass_sample {
    using phase = soc_attn_pass_totals::phase;
    bool enabled;
    soc_attn_pass_totals * totals;
    uint64_t start = 0, previous = 0;
    soc_attn_pass_sample(bool eligible, soc_attn_pass_totals * parent) :
        enabled(eligible && parent && parent->enabled), totals(parent) {
        if (enabled) previous = start = soc_attn_profile_now();
    }
    void mark(phase p) {
        if (enabled) {
            const uint64_t now = soc_attn_profile_now();
            totals->ns[p] += now - previous;
            previous = now;
        }
    }
    void finish(int rows, bool partials) {
        if (!enabled) return;
        totals->window += previous-start;
        totals->rows += rows;
        totals->partial_chunks += int(partials);
    }
};
