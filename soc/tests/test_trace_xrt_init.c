#include "soc_gemv_backend.h"
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>

// Compile with SOC_GEMV_XRT_TEST; use temporary sysfs/lock paths and an absent XRT library.
int main(int argc, char **argv) {
    assert(argc == 2);
    int expected = atoi(argv[1]);
    if (expected == 0) {
        assert(soc_gemv_backend_fpga.init() == 0);
        soc_gemv_backend_fpga.shutdown();
        puts("trace XRT init PASS: control registers mapped");
    } else {
        assert(soc_gemv_backend_fpga.init() == -1);
        assert(errno == expected);
        puts("trace XRT init PASS: failure preserved errno");
    }
}
