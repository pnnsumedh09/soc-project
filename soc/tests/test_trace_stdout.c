#include "soc_trace.h"

#include <assert.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>

// Capture stdout/stderr separately; the abort case must retain all diagnostics.
int main(int argc, char **argv) {
    errno = EACCES;
    soc_trace_log("TEST_TRACE", "stdout=1");
    assert(errno == EACCES);
    soc_trace_printf("soc_gemv: TEST_SUMMARY stdout=1\n");
    assert(errno == EACCES);
    assert(soc_trace_fail("TEST_ERROR", EINVAL, "stdout=1") == -1);
    assert(errno == EINVAL);
    soc_trace_bandwidth(2, 1, 1, 0, 1000);
    soc_trace_bandwidth(4, 1, 1, 1, 1000);
    assert(errno == EINVAL);
    if (argc > 1 && strcmp(argv[1], "abort") == 0) abort();
    return 0;
}
