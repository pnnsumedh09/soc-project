#ifndef SOC_GEMV_UIO_H
#define SOC_GEMV_UIO_H

#include <stdint.h>

typedef struct {
    char device[512];
    char map[512];
} soc_gemv_uio;

/* Select a unique map0 at the expected address. Explicit overrides never fall
 * back to discovery; a single override derives the other path from uioN. */
int soc_gemv_uio_resolve(const char *class_dir, const char *device_dir,
                         const char *device_override, const char *map_override,
                         uint64_t expected_base, uint64_t minimum_size,
                         soc_gemv_uio *result);
#endif
