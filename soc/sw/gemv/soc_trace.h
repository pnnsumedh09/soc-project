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
