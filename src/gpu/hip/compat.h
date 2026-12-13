// matvec.cu under hipRTC (RDNA, wave32) with no ROCm headers; under nvrtc (the NVIDIA-platform
// test run) the same portable fallbacks. Included as "zinc_hip_compat.h" when ZINC_HIP is set.
#pragma once
#ifndef INFINITY
#ifdef __CUDACC_RTC__
#define INFINITY __int_as_float(0x7f800000)
#else
#define INFINITY __builtin_inff()
#endif
#endif
#ifdef __CUDACC_RTC__
#include <cuda_fp16.h>
#define zdp4a_port(a, b, c) zdp4a_generic(a, b, c)
#else // AMD: hipRTC brings __half and the HIP runtime without any ROCm headers on disk
#define __shfl_down_sync(m, ...) __shfl_down(__VA_ARGS__)
#define __shfl_up_sync(m, ...) __shfl_up(__VA_ARGS__)
#define __shfl_xor_sync(m, ...) __shfl_xor(__VA_ARGS__)
#define __shfl_sync(m, ...) __shfl(__VA_ARGS__)
#define __ballot_sync(m, p) ((unsigned)__ballot(p))
#define __syncwarp() do { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront"); __builtin_amdgcn_wave_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront"); } while (0)
#define zdp4a_port(a, b, c) zdp4a_generic(a, b, c)
#endif

// int8 x4 dot, exact in 32 bits (the same on every target; the AMD dot builtins are not used).
__device__ __forceinline__ int zdp4a_generic(int a, int b, int c) {
    for (int i = 0; i < 4; i++) c += (int)(signed char)(a >> 8 * i) * (int)(signed char)(b >> 8 * i);
    return c;
}
#define __dp4a zdp4a_port

// Per-byte a - b, wrapping (CUDA's __vsub4).
__device__ __forceinline__ unsigned zvsub4(unsigned a, unsigned b) {
    return ((a | 0x80808080u) - (b & 0x7f7f7f7fu)) ^ ((a ^ ~b) & 0x80808080u);
}
