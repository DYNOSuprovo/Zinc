// Split-link decode bench (docs/36). Build: nvcc -O2 -arch=sm_86 -Isrc/quant -o split
// tools/split_bench.cu with src/cpu/gemv_{bp3,q4}_avx512.c, src/oracle/gemv_{bp3,q4}_oracle.c and
// src/quant/quant_{bp3,q4}.c compiled by clang -std=c23 -O2 -march=znver4 -ffp-contract=off -c.
// Run: ./split [layers]   (./split 1 gpu: the GPU kernel alone; NB blocks, SPIN_US busy time)
// Split-link decode prototype: per layer, the GPU runs k experts' gate_up straight from
// page-locked host RAM (PCIe), bit-identical to the CPU oracle; the CPU runs the other
// experts' gate_up and every down (CCD link). Times a layer against CPU-only.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <atomic>
#include <algorithm>
#include <vector>
extern "C" {
#include "quant_bp3.h"
#include "quant_q4.h"
void quarry_gemv_bp3_avx512(const QuarryBp3Matrix *, const int8_t *, const int32_t *, const float *, float *);
void quarry_gemv_bp3_oracle(const QuarryBp3Matrix *, const int8_t *, const int32_t *, const float *, float *);
}

enum { E = 256, H = 2048, I = 512, NG = H / 128, GUT = 2 * I / 8, DNT = H / 8, K = 8 };
static const size_t GUP = (size_t)GUT * NG * 384, GUS = (size_t)GUT * NG * 8;  // bytes, f16 count
static const size_t DND = (size_t)DNT * (I / 128) * 512, DNS = (size_t)DNT * (I / 128) * 8;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

// ---- GPU: gate_up of expert ids[y] from host memory; warp = row tile, oracle's float order
__device__ unsigned d_count;
__device__ __forceinline__ unsigned spread4(unsigned n) { return (n * 0x204081u) & 0x01010101u; }

struct Act { int8_t aq[H]; int32_t sum[2 * NG]; float sc[2 * NG]; };

// Persistent blocks: each takes the flag, the activations and the ids once (host reads
// queue behind bulk reads), then walks 2-row-tile items (12 KB, 3 x 16 B a thread), the
// next item's loads in flight while this one computes. Per-group terms in parallel, then
// each (row, half) summed over groups in order, as the oracle.
__global__ void __launch_bounds__(256) k_tl_gu(const unsigned char *planes, const unsigned short *scales, const unsigned *ids,
                                               const Act *act, volatile unsigned *go, unsigned want, float *out,
                                               unsigned *done, unsigned nexp) {
    __shared__ int8_t saq[H];
    __shared__ int ssum[2 * NG];
    __shared__ float ssc[2 * NG];
    __shared__ unsigned sid[K];
    __shared__ uint4 tile[2 * NG * 24];
    __shared__ unsigned short sws[2 * NG * 8];
    __shared__ float term[2][8][2][NG + 1];
    unsigned tid = threadIdx.x, items = nexp * (GUT / 2);
    if (tid == 0) while (*go != want) {}
    __syncthreads();
    if (tid < H / 16) ((uint4 *)saq)[tid] = __ldcv((const uint4 *)act->aq + tid);
    if (tid < 2 * NG) ssum[tid] = act->sum[tid], ssc[tid] = act->sc[tid];
    if (tid < K) sid[tid] = ids[tid];
    __syncthreads();
    uint4 v0, v1, v2, wv;
    auto fetch = [&](unsigned it) {
        unsigned e = sid[it / (GUT / 2)], rt0 = (it % (GUT / 2)) * 2;
        const uint4 *tp = (const uint4 *)(planes + (size_t)e * GUP + (size_t)rt0 * NG * 384);
        v0 = tp[tid], v1 = tp[tid + 256], v2 = tp[tid + 512];
        if (tid < 32) wv = ((const uint4 *)(scales + (size_t)e * GUS + (size_t)rt0 * NG * 8))[tid];
    };
    unsigned it = blockIdx.x;
    if (it < items) fetch(it);
    for (; it < items; it += gridDim.x) {
        tile[tid] = v0, tile[tid + 256] = v1, tile[tid + 512] = v2;
        if (tid < 32) ((uint4 *)sws)[tid] = wv;
        __syncthreads();
        if (it + gridDim.x < items) fetch(it + gridDim.x);
#pragma unroll
        for (int r = 0; r < 2; r++) {
            unsigned q = tid + 256 * r;  // (t, g, rr, h)
            unsigned h = q & 1, rr = (q >> 1) & 7, g = (q >> 4) & 15, t = q >> 8, half = rr >> 2, lr = rr & 3;
            const unsigned char *tb = (const unsigned char *)tile + (t * NG + g) * 384;
            int d0 = 0, d1 = 0, d2 = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                unsigned st = h * 8 + k;
                const unsigned char *sub = tb + st * 24 + half * 12;
                const int *a = (const int *)(saq + g * 128 + st * 8);
                unsigned p0 = sub[lr], p1 = sub[4 + lr], p2 = sub[8 + lr];
                d0 = __dp4a((int)spread4(p0 & 15), a[0], __dp4a((int)spread4(p0 >> 4), a[1], d0));
                d1 = __dp4a((int)spread4(p1 & 15), a[0], __dp4a((int)spread4(p1 >> 4), a[1], d1));
                d2 = __dp4a((int)spread4(p2 & 15), a[0], __dp4a((int)spread4(p2 >> 4), a[1], d2));
            }
            float ws = __half2float(__ushort_as_half(sws[(t * NG + g) * 8 + rr]));
            float tt = __fsub_rn(__int2float_rn(d0 + 2 * d1 + 4 * d2), __fmul_rn(3.5f, __int2float_rn(ssum[2 * g + h])));
            term[t][rr][h][g] = __fmul_rn(__fmul_rn(ssc[2 * g + h], ws), tt);
        }
        __syncthreads();
        if (tid < 32) {
            unsigned h = tid & 1, rr = (tid >> 1) & 7, t = tid >> 4;
            float acc = 0.f;
#pragma unroll
            for (int g = 0; g < NG; g++) acc = __fadd_rn(acc, term[t][rr][h][g]);
            float o = __shfl_down_sync(0xffffffffu, acc, 1);
            unsigned e_i = it / (GUT / 2), rt0 = (it % (GUT / 2)) * 2;
            if (h == 0) out[(size_t)e_i * 2 * I + (rt0 + t) * 8 + rr] = __fadd_rn(acc, o);
        }
    }
    if (tid < 32) __threadfence_system();
    __syncthreads();
    if (tid == 0 && atomicAdd(&d_count, 1u) == gridDim.x - 1) {  // the last block
        d_count = 0;
        __threadfence_system();
        *(volatile unsigned *)done = 1;
    }
}

__global__ void zc_read(const uint4 *p, size_t n, unsigned *out) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = __ldcs(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) out[0] = acc;
}
__global__ void k_spin(long long ns) {
    long long t0 = clock64();
    while (clock64() - t0 < ns * 3 / 2) {}  // ~1.5 GHz under load: a rough wait
}
static double SPIN = 300e-6;
static int NB = 192;

// ---- CPU pool
static unsigned char *G_pl, *G_dn; static uint16_t *G_gs, *G_ds;
static int NT = 8;
static std::atomic<unsigned> bar_n{0}, bar_gen{0};
static void barrier() {
    unsigned g = bar_gen.load();
    if (bar_n.fetch_add(1) + 1 == (unsigned)NT) { bar_n = 0; bar_gen.fetch_add(1); }
    else while (bar_gen.load() == g) __builtin_ia32_pause();
}
struct Job { unsigned ids[K]; int kg; Act *act; float *gu; float *gpu_gu; volatile unsigned *done; unsigned want_done; };
static Job job; static std::atomic<unsigned> job_gen{0}; static std::atomic<int> quit{0};
static double T_cgu, T_gdone;
static Act hact[K]; static float hy[K][H];

static void gu_rows(unsigned e, unsigned t0, unsigned t1, const Act *a, float *out) {
    QuarryBp3Matrix m = {(t1 - t0) * 8, H, NG, t1 - t0, G_pl + (size_t)e * GUP + (size_t)t0 * NG * 384,
                         G_gs + (size_t)e * GUS + (size_t)t0 * NG * 8, 0};
    quarry_gemv_bp3_avx512(&m, a->aq, a->sum, a->sc, out + t0 * 8);
}
static void dn_rows(unsigned e, unsigned t0, unsigned t1, const Act *a, float *out) {
    ZincQ4Matrix m = {(t1 - t0) * 8, I, I / 128, t1 - t0, G_dn + (size_t)e * DND + (size_t)t0 * (I / 128) * 512,
                      G_ds + (size_t)e * DNS + (size_t)t0 * (I / 128) * 8, 0};
    zinc_gemv_q4_avx512(&m, a->aq, a->sum, a->sc, out + t0 * 8);
}
static void act_of(int i, const float *g) {  // expert i: silu(gate) * up, quantized
    float hb[I];
    for (int r = 0; r < I; r++) hb[r] = g[r] / (1.f + expf(-g[r])) * g[I + r];
    zinc_quantize_act_g64(hb, I, hact[i].aq, hact[i].sum, hact[i].sc);
}
// The CPU's own experts first (gate_up, act, down), then the GPU's gate_ups' acts and downs.
static void layer_part(int t) {
    Job &j = job;
    unsigned a0 = GUT * t / NT, a1 = GUT * (t + 1) / NT, b0 = DNT * t / NT, b1 = DNT * (t + 1) / NT;
    for (int i = j.kg; i < K; i++) gu_rows(j.ids[i], a0, a1, j.act, j.gu + (size_t)i * 2 * I);
    barrier();
    for (int i = j.kg + t; i < K; i += NT) act_of(i, j.gu + (size_t)i * 2 * I);
    barrier();
    for (int i = j.kg; i < K; i++) dn_rows(j.ids[i], b0, b1, &hact[i], hy[i]);
    if (t == 0) T_cgu = now();
    if (!j.kg) return;
    while (!*j.done) __builtin_ia32_pause();
    if (t == 0) T_gdone = now();
    for (int i = t; i < j.kg; i += NT) act_of(i, j.gpu_gu + (size_t)i * 2 * I);
    barrier();
    for (int i = 0; i < j.kg; i++) dn_rows(j.ids[i], b0, b1, &hact[i], hy[i]);
}
static void *worker(void *arg) {
    int t = (int)(long)arg; unsigned seen = 0;
    while (!quit) {
        while (job_gen.load() == seen && !quit) __builtin_ia32_pause();
        if (quit) break;
        seen = job_gen.load();
        layer_part(t);
        barrier();
    }
    return 0;
}

int main(int argc, char **argv) {
    int layers = argc > 1 ? atoi(argv[1]) : 300;
    size_t pl_b = E * GUP, gs_b = E * GUS * 2, dn_b = E * DND, ds_b = E * DNS * 2;
    G_pl = (unsigned char *)aligned_alloc(1 << 21, pl_b); G_gs = (uint16_t *)aligned_alloc(1 << 21, gs_b);
    G_dn = (unsigned char *)aligned_alloc(1 << 21, dn_b); G_ds = (uint16_t *)aligned_alloc(1 << 21, ds_b);
    srand(7);
    for (size_t i = 0; i < pl_b / 4; i++) ((unsigned *)G_pl)[i] = (unsigned)rand() * 2654435761u;
    for (size_t i = 0; i < dn_b / 4; i++) ((unsigned *)G_dn)[i] = (unsigned)rand() * 2654435761u;
    for (size_t i = 0; i < gs_b / 2; i++) G_gs[i] = quarry_f32_to_f16(0.001f + (rand() % 1000) * 1e-5f);
    for (size_t i = 0; i < ds_b / 2; i++) G_ds[i] = quarry_f32_to_f16(0.001f + (rand() % 1000) * 1e-5f);
    cudaError_t re = cudaHostRegister(G_pl, pl_b, cudaHostRegisterMapped | (getenv("RO") ? cudaHostRegisterReadOnly : 0));
    if (re) printf("%s\n", cudaGetErrorString(re));
    if (re ||
        cudaHostRegister(G_gs, gs_b, cudaHostRegisterMapped | (getenv("RO") ? cudaHostRegisterReadOnly : 0))) { printf("register failed\n"); return 1; }
    Act *act; float *ggu; unsigned *flags;  // mapped host buffers
    cudaHostAlloc(&act, sizeof(Act), cudaHostAllocMapped);
    cudaHostAlloc(&ggu, sizeof(float) * K * 2 * I, cudaHostAllocMapped);
    cudaHostAlloc(&flags, 64, cudaHostAllocMapped);
    unsigned *dids; cudaHostAlloc(&dids, 4 * K, cudaHostAllocMapped);
    float *cgu = (float *)aligned_alloc(64, sizeof(float) * K * 2 * I);
    memset(flags, 0, 64);
    if (getenv("NB")) NB = atoi(getenv("NB"));
    if (getenv("SPIN_US")) SPIN = atof(getenv("SPIN_US")) * 1e-6;
    if (argc > 2) {  // the GPU kernel alone, flag already set
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        float xx[H]; for (int i = 0; i < H; i++) xx[i] = (rand() % 2001 - 1000) * 1e-3f;
        zinc_quantize_act_g64(xx, H, act->aq, act->sum, act->sc);
        flags[0] = 99;
        for (int kg = 1; kg <= 6; kg++) {
            std::vector<float> ms, mz;
            for (int r = 0; r < 100; r++) {
                size_t off = (size_t)(rand() % 200) * GUP;
                k_spin<<<48, 32>>>((long long)(SPIN * 1e9));
                cudaEventRecord(e0);
                zc_read<<<368, 256>>>((const uint4 *)(G_pl + off), kg * GUP / 16, flags + 10);
                cudaEventRecord(e1); cudaEventSynchronize(e1);
                float m; cudaEventElapsedTime(&m, e0, e1); mz.push_back(m * 1e3f);
            }
            std::sort(mz.begin(), mz.end());
            printf("plain zero-copy read of %d gate_ups: %.1f us (%.1f GB/s)\n", kg, mz[50], kg * GUP / (mz[50] * 1e-6) / 1e9);
            for (int r = 0; r < 100; r++) {
                unsigned ids[K]; for (int i = 0; i < K; i++) ids[i] = (rand() % 32) * 8 + i;
                memcpy(dids, ids, 4 * K);
                k_spin<<<48, 32>>>((long long)(SPIN * 1e9));
                cudaEventRecord(e0);
                k_tl_gu<<<std::min(NB, kg * GUT / 2), 256>>>(G_pl, G_gs, dids, act, flags, 99, ggu, flags + 1, kg);
                cudaEventRecord(e1); cudaEventSynchronize(e1);
                float m; cudaEventElapsedTime(&m, e0, e1); ms.push_back(m * 1e3f);
            }
            std::sort(ms.begin(), ms.end());
            printf("  gpu alone p90 %.1f us, max %.1f us\n", ms[90], ms[99]);
            printf("gpu alone k=%d: median %.1f us (%.1f GB/s)\n", kg, ms[50], kg * (GUP + GUS * 2) / (ms[50] * 1e-6) / 1e9);
        }
        return 0;
    }
    pthread_t th[16];
    for (long t = 1; t < NT; t++) pthread_create(&th[t], 0, worker, (void *)t);
    std::vector<double> times[6], tc[6], tg[6];
    float x[H];
    unsigned tag = 0;
    long mismatches = 0, checked = 0;
    const int ks[] = {0, 2, 3, 4, 5, 6};
    for (int L = 0; L < layers; L++)
        for (int m6 = 0; m6 < 6; m6++) {
            int mi = (m6 + L) % 6, kg = ks[mi];  // order rotates per layer
            unsigned ids[K];
            for (int i = 0; i < K; i++) {
            again:
                ids[i] = rand() % E;
                for (int j = 0; j < i; j++) if (ids[j] == ids[i]) goto again;
            }
            for (int i = 0; i < H; i++) x[i] = (rand() % 2001 - 1000) * 1e-3f;
            tag++;
            if (kg) {
                memcpy(dids, ids, 4 * K);
                flags[1] = 0;
            }
            k_spin<<<48, 32>>>((long long)(SPIN * 1e9));
            cudaStreamSynchronize(0);
            double t0 = now();
            if (kg) k_tl_gu<<<std::min(NB, kg * GUT / 2), 256>>>(G_pl, G_gs, dids, act, flags, tag, ggu, flags + 1, kg);
            zinc_quantize_act_g64(x, H, act->aq, act->sum, act->sc);
            __atomic_store_n(&flags[0], tag, __ATOMIC_RELEASE);
            job = Job{{0}, kg, act, cgu, ggu, flags + 1, 1u};
            memcpy(job.ids, ids, sizeof ids);
            job_gen.fetch_add(1);
            layer_part(0);
            barrier();
            double t1 = now();
            times[mi].push_back(t1 - t0); tc[mi].push_back(T_cgu - t0); tg[mi].push_back(T_gdone - t0);
            if (kg && L % 10 == 0) {  // GPU rows vs the oracle, bit for bit
                for (int i = 0; i < kg; i++) {
                    QuarryBp3Matrix m = {2 * I, H, NG, GUT, G_pl + (size_t)ids[i] * GUP, G_gs + (size_t)ids[i] * GUS, 0};
                    float ref[2 * I];
                    quarry_gemv_bp3_oracle(&m, act->aq, act->sum, act->sc, ref);
                    for (int r = 0; r < 2 * I; r++) mismatches += memcmp(&ref[r], &ggu[i * 2 * I + r], 4) != 0;
                    checked += 2 * I;
                }
            }
        }
    quit = 1; job_gen.fetch_add(1);
    for (int t = 1; t < NT; t++) pthread_join(th[t], 0);
    printf("bit check: %ld of %ld GPU gate_up rows differ from the oracle\n", mismatches, checked);
    double base = 0;
    std::vector<double> rawt[6];
    for (int mi = 0; mi < 6; mi++) rawt[mi] = times[mi];
    for (int mi = 0; mi < 6; mi++) {
        std::vector<double> dif;  // paired by layer index against k=0
        for (size_t l = 0; l < rawt[mi].size(); l++) dif.push_back(rawt[mi][l] - rawt[0][l]);
        std::sort(dif.begin(), dif.end());
        printf("   paired median difference vs k=0: %+.1f us\n", dif[dif.size() / 2] * 1e6);
        double mean = 0; size_t slow = 0;
        for (double v : times[mi]) mean += v, slow += v > 1e-3;
        printf("   mean %.1f us, %zu of %zu layers over 1 ms\n", mean / times[mi].size() * 1e6, slow, times[mi].size());
        std::sort(times[mi].begin(), times[mi].end());
        std::sort(tc[mi].begin(), tc[mi].end()); std::sort(tg[mi].begin(), tg[mi].end());
        printf("   cpu own experts done at %.1f us, gpu done seen at %.1f us\n", tc[mi][tc[mi].size()/2]*1e6, tg[mi][tg[mi].size()/2]*1e6);
        size_t n = times[mi].size();
        double med = times[mi][n / 2] * 1e6, p10 = times[mi][n / 10] * 1e6, p90 = times[mi][n * 9 / 10] * 1e6;
        if (mi == 0) base = med;
        printf("k=%d GPU gate_ups: layer median %.1f us (p10 %.1f, p90 %.1f)  %+.1f%%\n", ks[mi], med, p10, p90, (med / base - 1) * 100);
    }
    return 0;
}
