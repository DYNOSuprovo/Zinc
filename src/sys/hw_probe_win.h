/* hw_probe.c's mmap for the DDR bench, on Windows */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define PROT_READ 1
#define PROT_WRITE 2
#define MAP_PRIVATE 0
#define MAP_ANONYMOUS 0
#define MAP_FAILED ((void *)-1)
static inline void *zinc_win_map(size_t n) {
    void *p = VirtualAlloc(0, n, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    return p ? p : MAP_FAILED;
}
#define mmap(a, n, p, f, fd, o) zinc_win_map(n)
#define munmap(p, n) VirtualFree(p, 0, MEM_RELEASE)
#define madvise(p, n, a) ((void)(p), (void)(n), -1)
