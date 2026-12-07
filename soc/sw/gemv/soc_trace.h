#ifndef SOC_TRACE_H
#define SOC_TRACE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int soc_trace_enabled(void);
void soc_trace_build(void);
uint64_t soc_trace_begin(void);
uint64_t soc_trace_id(void);
void soc_trace_end(void);
enum soc_decode_point {
    SOC_DP_BEGIN, SOC_DP_QUANT_DONE, SOC_DP_DISPATCH, SOC_DP_CACHE_DONE,
    SOC_DP_BACKEND, SOC_DP_BUFFERS, SOC_DP_X_COPY, SOC_DP_X_SYNC,
    SOC_DP_Y_READY, SOC_DP_HAL_BEGIN, SOC_DP_START, SOC_DP_DONE, SOC_DP_HAL_END,
    SOC_DP_Y_SYNC_BEGIN, SOC_DP_Y_SYNC, SOC_DP_Y_COPY, SOC_DP_BACKEND_END,
    SOC_DP_END, SOC_DP_POINTS
};
int soc_decode_profile_enabled(void);
void soc_decode_profile_begin(const char *name, uint32_t rows, uint32_t blocks,
                              uint32_t columns, int fused);
void soc_decode_profile_mark(enum soc_decode_point point);
void soc_decode_profile_poll(uint64_t start_ns, uint64_t elapsed_ns,
                             uint64_t polls, int timed_out);
void soc_decode_profile_backend_end(int rc);
void soc_decode_profile_end(void);
typedef struct {
    int enabled, wall_error, cpu_error, switches_error;
    uint64_t job, wall_ns, cpu_ns;
    int64_t voluntary, involuntary;
} soc_poll_profile;

void soc_poll_profile_begin(soc_poll_profile *sample);
void soc_poll_profile_end(const soc_poll_profile *sample, uint32_t rows,
                          uint32_t blocks, uint32_t wire_n,
                          uint64_t polls, uint64_t start_to_done_ns, int timed_out);
void soc_trace_bandwidth(uint32_t rows, uint32_t blocks, uint32_t columns,
                         int fused, uint64_t elapsed_ns);
void soc_trace_printf(const char *format, ...)
    __attribute__((format(printf, 1, 2)));
void soc_trace_log(const char *event, const char *format, ...)
    __attribute__((format(printf, 2, 3)));
int soc_trace_fail(const char *stage, int error, const char *format, ...)
    __attribute__((format(printf, 3, 4)));

#ifdef __cplusplus
}
#endif
#endif
