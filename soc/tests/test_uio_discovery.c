#include "soc_gemv_uio.h"
#include "soc_gemv_hal.h"
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    assert(argc == 8);
    soc_gemv_uio selected = {{0}, {0}};
    int expected = atoi(argv[5]);
    int rc = soc_gemv_uio_resolve(argv[1], argv[2], argv[3], argv[4],
                                  0xa0000000ull, SOC_GEMV_REG_BYTES, &selected);
    if (expected) {
        assert(rc == -1 && errno == expected);
        assert(!selected.device[0] && !selected.map[0]);
    } else {
        assert(rc == 0);
        assert(strcmp(selected.device, argv[6]) == 0);
        assert(strcmp(selected.map, argv[7]) == 0);
    }
    puts("UIO resolver PASS");
}
