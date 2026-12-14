/* dlopen/dlsym on POSIX; LoadLibrary/GetProcAddress on Windows, with the Linux .so names
   mapped to their Windows DLLs. */
#ifndef ZINC_DL_H
#define ZINC_DL_H
#ifdef _WIN32
#include <stdint.h>
#include <string.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define RTLD_LAZY 1
#define RTLD_NOW 2
#define RTLD_GLOBAL 0x100
static inline void *dlopen(const char *name, int flags) {
    (void)flags;
    static const char *map[][2] = {
        {"libcuda.so", "nvcuda.dll"},          {"libnvidia-ml.so", "nvml.dll"},
        {"libamdhip64.so", "amdhip64_6.dll"},  {"libze_loader.so", "ze_loader.dll"},
    };
    for (size_t i = 0; i < sizeof map / sizeof map[0]; i++)
        if (strncmp(name, map[i][0], strlen(map[i][0])) == 0) {
            if (name[strlen(map[i][0])] != 0) return 0; /* the .so.1 spelling: try once */
            name = map[i][1];
            break;
        }
    return (void *)LoadLibraryExA(name, 0, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
}
static inline void *dlsym(void *lib, const char *sym) {
    return (void *)(uintptr_t)GetProcAddress((HMODULE)lib, sym);
}
static inline int dlclose(void *lib) { return FreeLibrary((HMODULE)lib) ? 0 : 1; }
#else
#include <dlfcn.h>
#endif
#endif
