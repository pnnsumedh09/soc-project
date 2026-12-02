// Only the initialization symbols are exercised by test_uio_discovery.py.
#include <xrt.h>

xclDeviceHandle xclOpen(unsigned int index, const char *unused, enum xclVerbosityLevel level) {
    (void)index; (void)unused; (void)level;
    return (xclDeviceHandle)1;
}
void xclClose(xclDeviceHandle handle) { (void)handle; }
xclBufferHandle xclAllocBO(xclDeviceHandle handle, size_t size, int unused, unsigned flags) {
    (void)handle; (void)size; (void)unused; (void)flags;
    return 0;
}
void xclFreeBO(xclDeviceHandle handle, xclBufferHandle bo) { (void)handle; (void)bo; }
void *xclMapBO(xclDeviceHandle handle, xclBufferHandle bo, bool write) {
    (void)handle; (void)bo; (void)write;
    return NULL;
}
int xclGetBOProperties(xclDeviceHandle handle, xclBufferHandle bo, struct xclBOProperties *props) {
    (void)handle; (void)bo; (void)props;
    return -1;
}
int xclSyncBO(xclDeviceHandle handle, xclBufferHandle bo, enum xclBOSyncDirection dir,
              size_t size, size_t offset) {
    (void)handle; (void)bo; (void)dir; (void)size; (void)offset;
    return -1;
}
