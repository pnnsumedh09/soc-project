#ifndef SOC_LAYER_PROFILE_H
#define SOC_LAYER_PROFILE_H

#include "ggml.h"
#include <stdint.h>

typedef struct soc_layer_profile soc_layer_profile;

int soc_layer_profile_enabled(void);
soc_layer_profile * soc_layer_profile_begin(struct ggml_cgraph * graph);
uint64_t soc_layer_profile_now_ns(void);
void soc_layer_profile_node_begin(void);
void soc_layer_profile_mark_fpga(void);
void soc_layer_profile_record(soc_layer_profile * profile, int node_index,
                              int fused_nodes, uint64_t elapsed_ns);
void soc_layer_profile_end(soc_layer_profile * profile, int completed);

#endif
