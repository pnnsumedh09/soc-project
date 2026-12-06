#define _POSIX_C_SOURCE 200809L
#include "soc_trace.h"
#include <assert.h>
#include <errno.h>
#include <stdlib.h>
#include <time.h>

int main(void) {
    soc_poll_profile sample;
    errno = EACCES;
    soc_poll_profile_begin(&sample);
    assert(errno == EACCES);
    const char *value = getenv("SOC_GEMV_PROFILE");
    assert(sample.enabled == (value && value[0] && value[0] != '0'));
    struct timespec delay = {0, 20000000};
    while (nanosleep(&delay, &delay) && errno == EINTR) {}
    errno = EACCES;
    soc_poll_profile_end(&sample, 9216, 32, 0xc0000001u, 2, 20000000, 0);
    assert(errno == EACCES);
    return 0;
}
