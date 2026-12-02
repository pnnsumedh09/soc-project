#define _POSIX_C_SOURCE 200809L
#include "soc_gemv_uio.h"
#include "soc_trace.h"
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint64_t base, size, offset; } map_info;

static int path(char *out, size_t capacity, const char *first, const char *second) {
    int n = snprintf(out, capacity, "%s%s%s", first, second ? "/" : "", second ? second : "");
    if (n < 0 || (size_t)n >= capacity)
        return soc_trace_fail("UIO_PATH_ERROR", ENAMETOOLONG, "path=%s", first);
    // Accept a trailing slash on a sysfs override.
    while (n > 1 && out[n - 1] == '/') out[--n] = '\0';
    return 0;
}

static const char *device_name(const char *s) {
    const char *name = strrchr(s, '/');
    name = name ? name + 1 : s;
    if (strncmp(name, "uio", 3) || !name[3]) return NULL;
    for (const char *p = name + 3; *p; ++p)
        if (*p < '0' || *p > '9') return NULL;
    return name;
}

static int map_device_name(const char *map, char *name, size_t capacity) {
    char parent[512];
    if (path(parent, sizeof(parent), map, NULL)) return -1;
    const char suffix[] = "/maps/map0";
    size_t n = strlen(parent), suffix_size = sizeof(suffix) - 1;
    if (n <= suffix_size || strcmp(parent + n - suffix_size, suffix)) return -1;
    parent[n - suffix_size] = '\0';
    const char *id = device_name(parent);
    return id ? path(name, capacity, id, NULL) : -1;
}

static int attribute(const char *map, const char *name, uint64_t *result) {
    char filename[1024], value[128];
    if (path(filename, sizeof(filename), map, name)) return -1;
    FILE *file = fopen(filename, "r");
    if (!file) return -1;
    errno = 0;
    int ok = fgets(value, sizeof(value), file) != NULL;
    int saved = errno;
    fclose(file);
    if (!ok) { errno = saved ? saved : EIO; return -1; }
    char *start = value, *end;
    while (isspace((unsigned char)*start)) ++start;
    if (*start == '-') { errno = EINVAL; return -1; }
    errno = 0;
    unsigned long long n = strtoull(start, &end, 0);
    if (errno) return -1;
    if (end == start) { errno = EINVAL; return -1; }
    while (isspace((unsigned char)*end)) ++end;
    if (*end) { errno = EINVAL; return -1; }
    *result = n;
    return 0;
}

static const char *read_map(const char *map, map_info *info) {
    if (attribute(map, "addr", &info->base)) return "addr";
    if (attribute(map, "size", &info->size)) return "size";
    if (attribute(map, "offset", &info->offset)) return "offset";
    return NULL;
}

static int matches(const map_info *info, uint64_t base, uint64_t size) {
    return info->base == base && info->size >= size && info->offset == 0;
}

int soc_gemv_uio_resolve(const char *class_dir, const char *device_dir,
                         const char *device_override, const char *map_override,
                         uint64_t expected_base, uint64_t minimum_size,
                         soc_gemv_uio *result) {
    soc_gemv_uio selected = {{0}, {0}};
    map_info info;
    int explicit_device = device_override && *device_override;
    int explicit_map = map_override && *map_override;
    if (explicit_device || explicit_map) {
        char id[512];
        if (explicit_device && path(selected.device, sizeof(selected.device), device_override, NULL)) return -1;
        if (explicit_map && path(selected.map, sizeof(selected.map), map_override, NULL)) return -1;
        if (!explicit_map) {
            const char *name = device_name(selected.device);
            if (!name) return soc_trace_fail("UIO_OVERRIDE_ERROR", EINVAL, "cannot_derive_sysfs device=%s set_SOC_GEMV_UIO_SYSFS=1", selected.device);
            if (path(id, sizeof(id), class_dir, name) ||
                path(selected.map, sizeof(selected.map), id, "maps/map0")) return -1;
        } else if (!explicit_device) {
            if (map_device_name(selected.map, id, sizeof(id)))
                return soc_trace_fail("UIO_OVERRIDE_ERROR", EINVAL, "cannot_derive_device sysfs=%s set_SOC_GEMV_UIO_DEVICE=1", selected.map);
            if (path(selected.device, sizeof(selected.device), device_dir, id)) return -1;
        } else {
            const char *name = device_name(selected.device);
            if (name && !map_device_name(selected.map, id, sizeof(id)) && strcmp(name, id))
                return soc_trace_fail("UIO_OVERRIDE_ERROR", EINVAL, "device_sysfs_mismatch uio=%s sysfs=%s", selected.device, selected.map);
        }
        const char *failed_attribute = read_map(selected.map, &info);
        if (failed_attribute)
            return soc_trace_fail("UIO_ATTRIBUTE_ERROR", errno, "mode=explicit path=%s/%s", selected.map, failed_attribute);
        if (!matches(&info, expected_base, minimum_size))
            return soc_trace_fail("UIO_MAPPING_ERROR", EINVAL, "sysfs=%s base=0x%llx size=0x%llx offset=0x%llx expected_base=0x%llx min_size=0x%llx",
                                   selected.map, (unsigned long long)info.base, (unsigned long long)info.size,
                                   (unsigned long long)info.offset, (unsigned long long)expected_base, (unsigned long long)minimum_size);
    } else {
        soc_trace_log("UIO_DISCOVERY_BEGIN", "class_dir=%s expected_base=0x%llx min_size=0x%llx map=map0 offset_required=0",
                      class_dir, (unsigned long long)expected_base, (unsigned long long)minimum_size);
        DIR *directory = opendir(class_dir);
        if (!directory) return soc_trace_fail("UIO_DISCOVERY_ERROR", errno, "class_dir=%s", class_dir);
        unsigned count = 0;
        int scan_error = 0;
        for (;;) {
            errno = 0;
            struct dirent *entry = readdir(directory);
            if (!entry) { scan_error = errno; break; }
            if (!device_name(entry->d_name)) continue;
            char parent[512];
            soc_gemv_uio candidate;
            if (path(parent, sizeof(parent), class_dir, entry->d_name) ||
                path(candidate.map, sizeof(candidate.map), parent, "maps/map0") ||
                path(candidate.device, sizeof(candidate.device), device_dir, entry->d_name)) {
                scan_error = errno; break;
            }
            const char *failed_attribute = read_map(candidate.map, &info);
            if (failed_attribute) {
                soc_trace_log("UIO_CANDIDATE_SKIP", "path=%s/%s reason=unreadable_or_invalid_attribute errno=%d", candidate.map, failed_attribute, errno);
                continue;
            }
            int match = matches(&info, expected_base, minimum_size);
            soc_trace_log("UIO_CANDIDATE", "uio=%s sysfs=%s base=0x%llx size=0x%llx offset=0x%llx match=%d",
                          candidate.device, candidate.map, (unsigned long long)info.base,
                          (unsigned long long)info.size, (unsigned long long)info.offset, match);
            if (match) { selected = candidate; ++count; }
        }
        closedir(directory);
        if (scan_error) return soc_trace_fail("UIO_DISCOVERY_ERROR", scan_error, "class_dir=%s", class_dir);
        if (!count) return soc_trace_fail("UIO_NOT_FOUND", ENODEV, "class_dir=%s expected_base=0x%llx map=map0 check_overlay_and_UIO_binding=1",
                                          class_dir, (unsigned long long)expected_base);
        if (count != 1) return soc_trace_fail("UIO_AMBIGUOUS", EEXIST, "matching_devices=%u set_explicit_UIO_overrides=1", count);
    }
    *result = selected;
    soc_trace_log("UIO_SELECTED", "mode=%s uio=%s sysfs=%s base=0x%llx", explicit_device || explicit_map ? "explicit" : "auto",
                  result->device, result->map, (unsigned long long)expected_base);
    return 0;
}
