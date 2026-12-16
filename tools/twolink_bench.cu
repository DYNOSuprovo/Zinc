// docs/36. Build: nvcc -O2 -arch=sm_86 -Xcompiler -mavx512f -o twolink tools/twolink_bench.cu
// Two-link bandwidth probe: CPU (CCD link) reads A while the GPU reads B over PCIe
// (zero-copy from page-locked host RAM, or cuMemcpy). Do the two add up?
#include <cuda_runtime.h>
#include <immintrin.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <atomic>

static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

__global__ void zc_read(const uint4 *p, size_t n, unsigned *out) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = __ldcs(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) out[0] = acc;
}

static char *A; static size_t ABYTES; static int NT = 8;
static std::atomic<int> stop{0};
static double cpu_bytes[64];

static void *cpu_worker(void *arg) {
    long id = (long)arg;
    size_t part = ABYTES / NT, off = part * id;
    __m512i acc = _mm512_setzero_si512();
    double b = 0;
    while (!stop.load(std::memory_order_relaxed)) {
        const __m512i *p = (const __m512i *)(A + off);
        for (size_t i = 0; i < part / 64; i += 4) {
            acc = _mm512_xor_si512(acc, _mm512_load_si512(p + i));
            acc = _mm512_xor_si512(acc, _mm512_load_si512(p + i + 1));
            acc = _mm512_xor_si512(acc, _mm512_load_si512(p + i + 2));
            acc = _mm512_xor_si512(acc, _mm512_load_si512(p + i + 3));
        }
        b += part;
    }
    volatile long long sink = _mm512_reduce_add_epi64(acc); (void)sink;
    cpu_bytes[id] = b;
    return 0;
}

// mode: 0 cpu only, 1 gpu zc only, 2 both zc, 3 gpu memcpy only, 4 both memcpy
static void run(int mode, char *B, size_t BB, void *dB, unsigned *dout, double secs) {
    pthread_t th[64];
    bool cpu = mode == 0 || mode == 2 || mode == 4, gpu = mode != 0;
    stop = 0;
    memset(cpu_bytes, 0, sizeof cpu_bytes);
    double t0 = now();
    if (cpu) for (long i = 0; i < NT; i++) pthread_create(&th[i], 0, cpu_worker, (void *)i);
    double gb = 0;
    if (gpu) {
        uint4 *dp; cudaHostGetDevicePointer((void **)&dp, B, 0);
        while (now() - t0 < secs) {
            if (mode == 1 || mode == 2) zc_read<<<46 * 8, 256>>>(dp, BB / 16, dout);
            else cudaMemcpyAsync(dB, B, BB, cudaMemcpyHostToDevice, 0);
            cudaDeviceSynchronize();
            gb += BB;
        }
    } else {
        while (now() - t0 < secs) { timespec s = {0, 10000000}; nanosleep(&s, 0); }
    }
    double t1 = now();
    stop = 1;
    if (cpu) for (int i = 0; i < NT; i++) pthread_join(th[i], 0);
    double t2 = now();
    double cb = 0; for (int i = 0; i < NT; i++) cb += cpu_bytes[i];
    const char *nm[] = {"cpu only", "gpu zero-copy only", "cpu + gpu zero-copy", "gpu memcpy only", "cpu + gpu memcpy"};
    printf("%-22s cpu %6.1f GB/s  gpu %5.1f GB/s  sum %6.1f\n", nm[mode], cb / (t2 - t0) / 1e9, gb / (t1 - t0) / 1e9,
           cb / (t2 - t0) / 1e9 + gb / (t1 - t0) / 1e9);
}

// Per-layer latency: GPU reads k experts (1.36 MB each, scattered) zero-copy; CPU reads 8-k.
static void layer(char *B, size_t BB, unsigned *dout) {
    const size_t E = 1360000;
    uint4 *dp; cudaHostGetDevicePointer((void **)&dp, B, 0);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int k = 1; k <= 4; k++) {
        float best = 1e9, sum = 0; int reps = 200;
        for (int r = 0; r < reps; r++) {
            size_t off = ((size_t)rand() % (BB / E - k)) * E & ~(size_t)4095;
            cudaEventRecord(e0);
            zc_read<<<46 * 8, 256>>>((const uint4 *)((char *)dp + off), k * E / 16, dout);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms; cudaEventElapsedTime(&ms, e0, e1);
            sum += ms; if (ms < best) best = ms;
        }
        printf("gpu zero-copy %d expert(s): mean %.1f us, best %.1f us (%.1f GB/s mean)\n", k, sum / reps * 1e3, best * 1e3,
               k * E / (sum / reps * 1e-3) / 1e9);
    }
}

int main(int argc, char **argv) {
    double secs = argc > 1 ? atof(argv[1]) : 2.0;
    ABYTES = (size_t)1536 << 20;
    size_t BB = (size_t)512 << 20;
    A = (char *)aligned_alloc(1 << 21, ABYTES);
    char *B = (char *)aligned_alloc(1 << 21, BB);
    memset(A, 1, ABYTES); memset(B, 2, BB);
    if (cudaHostRegister(B, BB, cudaHostRegisterMapped | cudaHostRegisterReadOnly) != cudaSuccess) {
        if (cudaHostRegister(B, BB, cudaHostRegisterMapped) != cudaSuccess) { printf("register failed\n"); return 1; }
    }
    void *dB; cudaMalloc(&dB, BB);
    unsigned *dout; cudaMalloc(&dout, 4);
    run(1, B, BB, dB, dout, 0.5);  // warm the link
    for (int rep = 0; rep < 2; rep++)
        for (int m = 0; m < 5; m++) run(m, B, BB, dB, dout, secs);
    layer(B, BB, dout);
    cudaHostUnregister(B);
    return 0;
}
