#define _POSIX_C_SOURCE 200809L
#include "soc_layer_profile.h"

#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    uint64_t ns;
    int fpga;
    int fused_nodes;
} node_sample;

struct soc_layer_profile {
    struct ggml_cgraph * graph;
    node_sample * samples;
    uint64_t id;
    uint64_t start_ns;
    int64_t tokens;
};

static pthread_once_t profile_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t output_lock = PTHREAD_MUTEX_INITIALIZER;
static atomic_uint_fast64_t graph_id;
static FILE * output;
static int profile_on;
static int profile_nodes;
static _Thread_local int node_used_fpga;

static void init_profile(void) {
    const char * v = getenv("SOC_LLM_PROFILE");
    profile_on = v && strcmp(v, "0") != 0 && v[0] != '\0';
    v = getenv("SOC_LLM_PROFILE_NODES");
    profile_nodes = v && strcmp(v, "0") != 0 && v[0] != '\0';
    output = stdout;
    v = getenv("SOC_LLM_PROFILE_PATH");
    if (profile_on && v && v[0]) {
        FILE * file = fopen(v, "a");
        if (file) output = file;
        else fprintf(stdout, "[soc-profile] event=OPEN_ERROR path=%s\n", v);
    }
}

int soc_layer_profile_enabled(void) {
    pthread_once(&profile_once, init_profile);
    return profile_on;
}

uint64_t soc_layer_profile_now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}

void soc_layer_profile_node_begin(void) { node_used_fpga = 0; }
void soc_layer_profile_mark_fpga(void) { node_used_fpga = 1; }

soc_layer_profile * soc_layer_profile_begin(struct ggml_cgraph * graph) {
    if (!soc_layer_profile_enabled()) return NULL;
    soc_layer_profile * p = calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->samples = calloc((size_t)ggml_graph_n_nodes(graph), sizeof(*p->samples));
    if (!p->samples) { free(p); return NULL; }
    p->graph = graph;
    p->id = atomic_fetch_add(&graph_id, 1) + 1;
    p->start_ns = soc_layer_profile_now_ns();
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const struct ggml_tensor * t = ggml_graph_node(graph, i);
        if (strcmp(t->name, "model.embed_tokens") == 0) {
            p->tokens = t->ne[1];
            break;
        }
    }
    return p;
}

void soc_layer_profile_record(soc_layer_profile * p, int node_index,
                              int fused_nodes, uint64_t elapsed_ns) {
    if (!p) return;
    // Fused work completes at the last consumed node. Its callback marker may
    // be on that node (for example, the scale multiply after RMS normalization).
    int end_index = node_index + fused_nodes;
    p->samples[end_index].ns = elapsed_ns ? elapsed_ns : 1;
    p->samples[end_index].fpga = node_used_fpga;
    p->samples[end_index].fused_nodes = fused_nodes;
}

// GGML's graph callback names layer outputs as "name-layer_number".
// These are stage end markers, so all operations since the prior marker belong
// to this stage. This includes CPU work and FPGA submission/wait time.
static int stage_marker(const char * name, int * layer, char * stage, size_t cap) {
    const char * base = name;
    int has_suffix = 0;
    *layer = -1;
    const char * suffix = strrchr(name, '-');
    if (suffix && suffix[1]) {
        char * end = NULL;
        long n = strtol(suffix + 1, &end, 10);
        if (end && *end == '\0' && n >= 0 && n < 100000) *layer = (int)n;
    }
    if (strncmp(name, "model.layers.{}.", 16) == 0 && *layer >= 0) { base = name + 16; has_suffix = 1; }
    else if (strncmp(name, "ffn_", 4) == 0 && *layer >= 0) { base = name; has_suffix = 1; }
    else if (strncmp(name, "l_out-", 6) == 0 && *layer >= 0) base = "layer_out";
    else if (strcmp(name, "model.embed_tokens") == 0 ||
             strcmp(name, "result_norm") == 0 ||
             strcmp(name, "result_output") == 0) base = name;
    else return 0;
    size_t len = has_suffix ? (size_t)(suffix - base) : strlen(base);
    if (len >= cap) len = cap - 1;
    memcpy(stage, base, len);
    stage[len] = '\0';
    return 1;
}

static void print_stage(FILE * out, const soc_layer_profile * p, const char * phase,
                        int layer, const char * stage, uint64_t ns, uint64_t fpga_ns,
                        int ops, int fpga_ops) {
    if (!ops) return;
    fprintf(out, "[soc-profile] event=STAGE graph=%" PRIu64 " phase=%s tokens=%" PRId64
                 " layer=%d stage=%s wall_ms=%.3f fpga_host_ms=%.3f cpu_host_ms=%.3f"
                 " ops=%d fpga_ops=%d\n", p->id, phase, p->tokens, layer, stage,
            ns / 1e6, fpga_ns / 1e6, (ns - fpga_ns) / 1e6, ops, fpga_ops);
}

void soc_layer_profile_end(soc_layer_profile * p, int completed) {
    if (!p) return;
    uint64_t wall_ns = soc_layer_profile_now_ns() - p->start_ns;
    const char * phase = p->tokens == 1 ? "decode" : "prefill";
    uint64_t stage_ns = 0, stage_fpga_ns = 0, total_ns = 0, total_fpga_ns = 0;
    int stage_ops = 0, stage_fpga_ops = 0, total_ops = 0, total_fpga_ops = 0;
    pthread_mutex_lock(&output_lock);
    FILE * out = output;
    for (int i = 0; i < ggml_graph_n_nodes(p->graph); ++i) {
        const node_sample * s = &p->samples[i];
        if (!s->ns) continue;
        const struct ggml_tensor * t = ggml_graph_node(p->graph, i);
        stage_ns += s->ns;
        total_ns += s->ns;
        stage_ops++;
        total_ops++;
        if (s->fpga) {
            stage_fpga_ns += s->ns;
            total_fpga_ns += s->ns;
            stage_fpga_ops++;
            total_fpga_ops++;
        }
        if (profile_nodes) fprintf(out,
            "[soc-profile] event=NODE graph=%" PRIu64 " phase=%s index=%d name=%s op=%s"
            " wall_ms=%.3f site=%s fused_nodes=%d\n", p->id, phase, i,
            t->name[0] ? t->name : "unnamed", ggml_op_name(t->op), s->ns / 1e6,
            s->fpga ? "fpga" : "cpu", s->fused_nodes);
        int layer;
        char stage[GGML_MAX_NAME];
        if (stage_marker(t->name, &layer, stage, sizeof(stage))) {
            print_stage(out, p, phase, layer, stage, stage_ns, stage_fpga_ns,
                        stage_ops, stage_fpga_ops);
            stage_ns = stage_fpga_ns = 0;
            stage_ops = stage_fpga_ops = 0;
        }
    }
    print_stage(out, p, phase, -1, "remaining", stage_ns, stage_fpga_ns,
                stage_ops, stage_fpga_ops);
    fprintf(out, "[soc-profile] event=GRAPH graph=%" PRIu64 " phase=%s tokens=%" PRId64
                 " completed=%d wall_ms=%.3f measured_nodes_ms=%.3f fpga_host_ms=%.3f"
                 " cpu_host_ms=%.3f ops=%d fpga_ops=%d\n",
            p->id, phase, p->tokens, completed, wall_ns / 1e6, total_ns / 1e6,
            total_fpga_ns / 1e6, (total_ns - total_fpga_ns) / 1e6,
            total_ops, total_fpga_ops);
    fflush(out);
    pthread_mutex_unlock(&output_lock);
    free(p->samples);
    free(p);
}
