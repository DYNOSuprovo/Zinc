/* hw_probe.c's OS parts on Windows (empty elsewhere) */
#ifdef _WIN32
#include "hw_probe.h"
#include <string.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

/* cpu_id counts logical CPUs across processor groups, in group order */
void zinc_pin_thread_cpu(int cpu_id) {
    WORD groups = GetActiveProcessorGroupCount();
    for (WORD g = 0; g < groups; g++) {
        int n = (int)GetActiveProcessorCount(g);
        if (cpu_id < n) {
            GROUP_AFFINITY ga = {0};
            ga.Group = g;
            ga.Mask = (KAFFINITY)1 << cpu_id;
            SetThreadGroupAffinity(GetCurrentThread(), &ga, 0);
            return;
        }
        cpu_id -= n;
    }
}

/* nice < 0 asks for HIGH_PRIORITY_CLASS, else ABOVE_NORMAL; reports -10 or 0 */
bool zinc_set_high_priority(int target_nice, int *out_actual_nice) {
    DWORD cls = target_nice < 0 ? HIGH_PRIORITY_CLASS : ABOVE_NORMAL_PRIORITY_CLASS;
    bool ok = SetPriorityClass(GetCurrentProcess(), cls) != 0;
    if (out_actual_nice) *out_actual_nice = ok && target_nice < 0 ? -10 : 0;
    return ok;
}

/* large pages need SeLockMemoryPrivilege; there is no THP collapse */
void zinc_probe_hugepages(ZincHugepageProbe *out) {
    memset(out, 0, sizeof(*out));
    out->hugepage_2m_available = GetLargePageMinimum() != 0;
}

uint64_t zinc_free_bytes(const char *path) {
    ULARGE_INTEGER avail;
    return GetDiskFreeSpaceExA(path, &avail, 0, 0) ? avail.QuadPart : 0;
}

/* writes 128 MiB, reads it back unbuffered (FILE_FLAG_NO_BUFFERING) */
void zinc_probe_storage(ZincStorageProbe *out, bool run_bench) {
    memset(out, 0, sizeof(*out));
    out->disk_free_bytes = zinc_free_bytes(".");
    if (!run_bench) return;
    const char *path = ".zinc_nvme_probe.tmp";
    const DWORD blk = 4u << 20;
    const size_t total = 128ULL << 20;
    void *buf = VirtualAlloc(0, blk, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!buf) return;
    memset(buf, 0xA5, blk);
    HANDLE w = CreateFileA(path, GENERIC_WRITE, 0, 0, CREATE_ALWAYS, FILE_ATTRIBUTE_TEMPORARY, 0);
    bool ok = w != INVALID_HANDLE_VALUE;
    for (size_t off = 0; ok && off < total; off += blk) {
        DWORD n = 0;
        ok = WriteFile(w, buf, blk, &n, 0) && n == blk;
    }
    if (w != INVALID_HANDLE_VALUE) {
        FlushFileBuffers(w);
        CloseHandle(w);
    }
    HANDLE r = ok ? CreateFileA(path, GENERIC_READ, 0, 0, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, 0)
                  : INVALID_HANDLE_VALUE;
    if (r != INVALID_HANDLE_VALUE) {
        double t0 = zinc_now_sec();
        size_t got = 0;
        DWORD n = 0;
        while (got < total && ReadFile(r, buf, blk, &n, 0) && n > 0) got += n;
        double dt = zinc_now_sec() - t0;
        CloseHandle(r);
        if (got == total && dt > 0.0) {
            out->nvme_read_gbs = ((double)got / dt) / 1e9;
            out->used_odirect = true;
        }
    }
    DeleteFileA(path);
    VirtualFree(buf, 0, MEM_RELEASE);
}
#endif
