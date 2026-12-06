#pragma once

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <inttypes.h>
#include <mutex>

// Project diagnostic. Only the single-thread decode wrapper enables this.
static inline bool soc_attn_profile_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("SOC_ATTN_PROFILE");
        return value && value[0] && !(value[0] == '0' && value[1] == '\0');
    }();
    return enabled;
}

static inline uint64_t soc_attn_profile_now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct soc_attn_profile_config {
    unsigned stride = 32;
    uint64_t clock_pair_min_ns = UINT64_MAX;
    FILE * output = stderr;
    std::atomic<uint64_t> sequence {0};
    std::mutex lock;

    soc_attn_profile_config() {
        if (const char * value = std::getenv("SOC_ATTN_PROFILE_STRIDE")) {
            char * end = nullptr;
            unsigned long parsed = std::strtoul(value, &end, 10);
            if (end != value && *end == '\0' && parsed >= 1 && parsed <= 4096) {
                stride = (unsigned) parsed;
            } else {
                std::fprintf(stderr, "soc-attn: invalid sample stride; using 32\n");
            }
        }
        if (const char * path = std::getenv("SOC_ATTN_PROFILE_PATH")) {
            if (path[0]) {
                FILE * file = std::fopen(path, "a");
                if (file) output = file;
                else std::fprintf(stderr, "soc-attn: cannot open profile path; using stderr\n");
            }
        }
        for (int i = 0; i < 64; ++i) {
            uint64_t start = soc_attn_profile_now();
            uint64_t elapsed = soc_attn_profile_now() - start;
            if (elapsed < clock_pair_min_ns) clock_pair_min_ns = elapsed;
        }
    }
};

static inline soc_attn_profile_config & soc_attn_profile_get_config() {
    static soc_attn_profile_config config;
    return config;
}

template<bool enabled>
struct soc_attn_profile_sample {
    enum phase { kq, softmax, value };
    soc_attn_profile_config * config = nullptr;
    uint64_t id = 0, start = 0, previous = 0;
    uint64_t valid = 0, sampled = 0, masked = 0, invalid = 0;
    uint64_t ns[3] = {0, 0, 0};
    bool selected = false;

    soc_attn_profile_sample() {
        if (enabled) {
            config = &soc_attn_profile_get_config();
            id = config->sequence.fetch_add(1, std::memory_order_relaxed) + 1;
            start = soc_attn_profile_now();
        }
    }
    void skip(bool is_masked) {
        if (enabled) {
            if (is_masked) ++masked;
            else ++invalid;
        }
    }
    void begin_pair() {
        if (enabled) {
            // Rotate the sample position between calls; only count valid pairs.
            selected = (valid++ + id - 1) % config->stride == 0;
            if (selected) {
                ++sampled;
                previous = soc_attn_profile_now();
            }
        }
    }
    void mark(phase part) {
        if (enabled && selected) {
            uint64_t now = soc_attn_profile_now();
            ns[part] += now - previous;
            previous = now;
        }
    }
    void finish(const char * name, const char * k_type, const char * v_type,
                int64_t rows, int64_t dk, int64_t dv, int64_t kv_columns) {
        if (enabled) {
            uint64_t elapsed = soc_attn_profile_now() - start;
            std::lock_guard<std::mutex> guard(config->lock);
            std::fprintf(config->output,
                "[soc-attn] event=ATTENTION id=%" PRIu64 " name=%s threads=1 tokens=1"
                " k_type=%s v_type=%s rows=%" PRId64 " dk=%" PRId64 " dv=%" PRId64 " kv_columns=%" PRId64
                " stride=%u valid_pairs=%" PRIu64 " sampled_pairs=%" PRIu64
                " masked_pairs=%" PRIu64 " invalid_rows=%" PRIu64
                " wall_ns=%" PRIu64 " kq_ns=%" PRIu64 " softmax_ns=%" PRIu64 " value_ns=%" PRIu64
                " clock_pair_min_ns=%" PRIu64 "\n",
                id, name[0] ? name : "unnamed", k_type, v_type, rows, dk, dv, kv_columns,
                config->stride, valid, sampled, masked, invalid, elapsed, ns[kq], ns[softmax], ns[value],
                config->clock_pair_min_ns);
            std::fflush(config->output);
        }
    }
};
