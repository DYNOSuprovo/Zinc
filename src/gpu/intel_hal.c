#include "sys/dl.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* Runtime-loaded Intel Level Zero (Arc / Battlemage / Xe) backend (zero SDK dependency). */

typedef uint32_t ze_result_t;
typedef void *ze_driver_handle_t;
typedef void *ze_device_handle_t;

typedef struct {
    uint32_t stype;
    void    *pNext;
    uint32_t type;
    uint32_t vendorId;
    uint32_t deviceId;
    uint32_t flags;
    uint32_t subdeviceId;
    uint32_t coreClockRate;
    uint64_t maxMemAllocSize;
    uint32_t maxHardwareContexts;
    uint32_t maxCommandQueuePriority;
    uint32_t numThreadsPerEU;
    uint32_t physicalEUSimdWidth;
    uint32_t numEUsPerSubslice;
    uint32_t numSubslicesPerSlice;
    uint32_t numSlices;
    uint64_t timerResolution;
    uint32_t timestampValidBits;
    uint32_t kernelTimestampValidBits;
    uint8_t  uuid[16];
    char     name[256];
} ze_device_properties_t;

typedef struct {
    char     name[128];
    uint64_t vram_total;
    uint32_t eu_count;
    uint32_t simd_width;
    uint32_t device_id;
} ZincIntelDev;

typedef ze_result_t (*pfn_zeInit)(uint32_t);
typedef ze_result_t (*pfn_zeDriverGet)(uint32_t *, ze_driver_handle_t *);
typedef ze_result_t (*pfn_zeDeviceGet)(ze_driver_handle_t, uint32_t *, ze_device_handle_t *);
typedef ze_result_t (*pfn_zeDeviceGetProperties)(ze_device_handle_t, ze_device_properties_t *);

static void *g_ze_lib = NULL;
static pfn_zeInit g_zeInit = NULL;
static pfn_zeDriverGet g_zeDriverGet = NULL;
static pfn_zeDeviceGet g_zeDeviceGet = NULL;
static pfn_zeDeviceGetProperties g_zeDeviceGetProperties = NULL;

static bool load_ze(void) {
    if (g_ze_lib) return true;
    g_ze_lib = dlopen("libze_loader.so.1", RTLD_LAZY);
    if (!g_ze_lib) g_ze_lib = dlopen("libze_loader.so", RTLD_LAZY);
    if (!g_ze_lib) return false;
    g_zeInit = (pfn_zeInit)dlsym(g_ze_lib, "zeInit");
    g_zeDriverGet = (pfn_zeDriverGet)dlsym(g_ze_lib, "zeDriverGet");
    g_zeDeviceGet = (pfn_zeDeviceGet)dlsym(g_ze_lib, "zeDeviceGet");
    g_zeDeviceGetProperties = (pfn_zeDeviceGetProperties)dlsym(g_ze_lib, "zeDeviceGetProperties");
    if (!g_zeInit || !g_zeDriverGet || !g_zeDeviceGet || !g_zeDeviceGetProperties || g_zeInit(1u) != 0) {
        dlclose(g_ze_lib);
        g_ze_lib = NULL;
        return false;
    }
    return true;
}

int zinc_intel_device_count(void) {
    if (!load_ze()) return 0;
    uint32_t nd = 0;
    if (g_zeDriverGet(&nd, NULL) != 0 || nd == 0) return 0;
    ze_driver_handle_t drv = NULL;
    uint32_t one = 1;
    if (g_zeDriverGet(&one, &drv) != 0 || !drv) return 0;
    uint32_t n = 0;
    if (g_zeDeviceGet(drv, &n, NULL) != 0) return 0;
    return (int)n;
}

bool zinc_intel_device_info(int ordinal, ZincIntelDev *out) {
    if (!load_ze() || !out || ordinal < 0) return false;
    memset(out, 0, sizeof(*out));
    ze_driver_handle_t drv = NULL;
    uint32_t one = 1;
    if (g_zeDriverGet(&one, &drv) != 0 || !drv) return false;
    uint32_t n = 0;
    if (g_zeDeviceGet(drv, &n, NULL) != 0 || (uint32_t)ordinal >= n) return false;
    ze_device_handle_t devs[16];
    if (n > 16) n = 16;
    if (g_zeDeviceGet(drv, &n, devs) != 0 || (uint32_t)ordinal >= n) return false; /* n capped */
    ze_device_properties_t props;
    memset(&props, 0, sizeof(props));
    props.stype = 0x3; /* ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES (0x1 is the driver's) */
    if (g_zeDeviceGetProperties(devs[ordinal], &props) != 0) return false;
    snprintf(out->name, sizeof(out->name), "%s", props.name);
    out->vram_total = props.maxMemAllocSize;
    out->eu_count   = props.numSlices * props.numSubslicesPerSlice * props.numEUsPerSubslice;
    out->simd_width = props.physicalEUSimdWidth;
    out->device_id  = props.deviceId;
    return true;
}
