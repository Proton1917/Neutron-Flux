#pragma once
#include "device.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <cuda_fp16.h>

namespace flux {

struct Matrix {
    const u32 *packed;
    const bf16 *scale;
    const bf16 *bias;
    float *dense;
    int rows, cols, bits, group;
    const uint4 *pw = nullptr;
    const uint2 *psb = nullptr;

    __device__ float get(size_t i) const {
        if (bits == 16)
            return float(reinterpret_cast<const bf16 *>(packed)[i]);
        int count = 32 / bits;
        u32 v = (packed[i / count] >> (i % count * bits)) & ((1u << bits) - 1u);
        return float(v) * float(scale[i / group]) + float(bias[i / group]);
    }
};

__device__ __forceinline__ u32 lop3_ea(u32 a, u32 b, u32 c) {
    u32 d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ u32 hadd2_u32(u32 a, u32 b) {
    u32 d;
    asm("add.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ u32 bfadd2_u32(u32 a, u32 b) {
    u32 d;
    asm("add.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ u32 decode4_f16(u32 w, int sh) {
    u32 v = sh ? (w >> sh) : w;
    return hadd2_u32(lop3_ea(v, 0x000f000fu, 0x64006400u), 0xe400e400u);
}

__device__ __forceinline__ u32 decode4_bf16(u32 w, int sh) {
    u32 v = sh ? (w >> sh) : w;
    return bfadd2_u32(lop3_ea(v, 0x000f000fu, 0x43004300u), 0xc300c300u);
}

__device__ __forceinline__ u32 decode8_f16(u32 w, int sh) {
    u32 v = sh ? (w >> sh) : w;
    return hadd2_u32(lop3_ea(v, 0x00ff00ffu, 0x64006400u), 0xe400e400u);
}

// Blackwell/Ada 单指令硬件 FP8 E4M3 -> FP16x2 转换（sm_89+，含 sm_120）。
__device__ __forceinline__ u32 decode_fp8_f16(u32 w, int sh) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t two = uint16_t((w >> sh) & 0xffffu);
    u32 out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(two));
    return out;
#else
    auto cvt1 = [](u32 b) -> __half {
        u32 sign = (b & 0x80u) << 8;
        u32 exp = (b >> 3) & 0xfu;
        u32 man = b & 0x7u;
        if (exp == 0) {
            float f = ldexpf(float(man), -9);
            return __float2half(sign ? -f : f);
        }
        if (exp == 15 && man == 7)
            return __float2half(0.f);
        uint16_t h = uint16_t(sign | ((exp + 8) << 10) | (man << 7));
        return *reinterpret_cast<__half *>(&h);
    };
    u32 v = w >> sh;
    __half2 pair = __halves2half2(cvt1(v & 0xffu), cvt1((v >> 8) & 0xffu));
    return *reinterpret_cast<const u32 *>(&pair);
#endif
}

// Blackwell/Ada 单指令硬件 FP32x2 -> FP8 E4M3x2 饱和转换（sm_89+，含 sm_120）。
__device__ __forceinline__ uint16_t float2_to_fp8x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
#else
    auto cvt1 = [](float x) -> uint8_t {
        uint8_t s = x < 0.f ? 0x80u : 0u;
        float ax = fminf(fabsf(x), 448.f);
        if (ax < ldexpf(1.f, -9))
            return s;
        if (ax < ldexpf(1.f, -6)) {
            int m = __float2int_rn(ax * 512.f);
            return uint8_t(s | (m & 7));
        }
        int e;
        float frac = frexpf(ax, &e); // [0.5, 1.0)
        int exp_b = e + 6;
        int m = __float2int_rn((frac * 2.f - 1.f) * 8.f);
        if (m == 8) {
            m = 0;
            exp_b += 1;
        }
        if (exp_b >= 15)
            return uint8_t(s | (15u << 3) | 6u);
        return uint8_t(s | ((exp_b & 15) << 3) | (m & 7));
    };
    return uint16_t(cvt1(a)) | (uint16_t(cvt1(b)) << 8);
#endif
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
    u32 two = decode_fp8_f16(u32(b), 0);
    return __half22float2(*reinterpret_cast<const __half2 *>(&two)).x;
}

// NVFP4 E2M1（OCP/Blackwell 标准）零查表纯寄存器整数解码至 FP16x2：消除 32 路常量缓存重放停顿，精确映射到 ±{0,0.5,1,1.5,2,3,4,6}。
__device__ __forceinline__ u32 e2m1_nib_to_f16(u32 nib) {
    u32 u = nib & 7u;
    u32 mag = u ? (0x3800u + ((u >= 2u ? u : 0u) << 9)) : 0u;
    return ((nib & 8u) << 12) | mag;
}

__device__ __forceinline__ u32 decode_e2m1_f16(u32 w, int sh) {
    u32 v = sh ? (w >> sh) : w;
    return e2m1_nib_to_f16(v & 15u) | (e2m1_nib_to_f16((v >> 16) & 15u) << 16);
}

// Blackwell/Ada 原生 W8A8 FP8 Tensor Core 指令（单指令 32 K，算力为 FP16 MMA 的 2x）。
__device__ __forceinline__ void mma_m16n8k32_e4m3(float d[4], const u32 a[4], const u32 b[2],
                                                  const float c[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]),
          "f"(c[2]), "f"(c[3]));
#else
    d[0] = c[0];
    d[1] = c[1];
    d[2] = c[2];
    d[3] = c[3];
#endif
}

__device__ __forceinline__ float read_scalar_f32(const void *ptr, size_t idx, int dtype) {
    if (dtype == 2)
        return float(reinterpret_cast<const bf16 *>(ptr)[idx]);
    if (dtype == 12)
        return __half2float(reinterpret_cast<const __half *>(ptr)[idx]);
    return reinterpret_cast<const float *>(ptr)[idx];
}

__global__ void cast_to_bf16(const void *src, bf16 *dst, size_t count, int dtype) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = bf16(read_scalar_f32(src, i, dtype));
}

__global__ void f32_to_bf16_vec(const float * __restrict__ src, bf16 * __restrict__ dst, size_t count) {
    size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < count) {
        float4 v = *reinterpret_cast<const float4 *>(src + i);
        __nv_bfloat162 lo = __float22bfloat162_rn(make_float2(v.x, v.y));
        __nv_bfloat162 hi = __float22bfloat162_rn(make_float2(v.z, v.w));
        *reinterpret_cast<uint2 *>(dst + i) =
            make_uint2(*reinterpret_cast<const u32 *>(&lo), *reinterpret_cast<const u32 *>(&hi));
    } else {
        for (size_t j = i; j < count; ++j)
            dst[j] = bf16(src[j]);
    }
}

__device__ __forceinline__ float clamp_f16(float x) {
    return fmaxf(fminf(x, 65504.f), -65504.f);
}

__global__ void f32_to_f16_vec(const float * __restrict__ src, __half * __restrict__ dst, size_t count) {
    size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < count) {
        float4 v = *reinterpret_cast<const float4 *>(src + i);
        __half2 lo = __float22half2_rn(make_float2(clamp_f16(v.x), clamp_f16(v.y)));
        __half2 hi = __float22half2_rn(make_float2(clamp_f16(v.z), clamp_f16(v.w)));
        *reinterpret_cast<uint2 *>(dst + i) =
            make_uint2(*reinterpret_cast<const u32 *>(&lo), *reinterpret_cast<const u32 *>(&hi));
    } else {
        for (size_t j = i; j < count; ++j)
            dst[j] = __float2half_rn(clamp_f16(src[j]));
    }
}

// 4/8-bit 仿射打包权重经 SMEM 重排直解至 L2 常驻 FP16 条带（128B 缓存行全合并写回），供 Blackwell cuBLAS 满速计算。
template <int Bits>
__global__ void unpack_pw_to_f16(Matrix w, __half * __restrict__ dst, int row_off, int strip_rows) {
    int tile_m = (row_off >> 4) + blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = blockIdx.y * 4 + warp;
    int k_groups = w.cols >> 6;
    if (g >= k_groups)
        return;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_lo_rel = blockIdx.x * 16 + gid;
    int r_hi_rel = r_lo_rel + 8;
    bool ok_lo = r_lo_rel < strip_rows && (row_off + r_lo_rel) < w.rows;
    bool ok_hi = r_hi_rel < strip_rows && (row_off + r_hi_rel) < w.rows;
    size_t ti = size_t(tile_m) * k_groups + g;
    uint2 sb = __ldg(w.psb + ti * 8 + gid);
    float2 lo_sb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb.x));
    float2 hi_sb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb.y));

    __align__(16) __shared__ __half s_tile[4][16][64];
    int t2 = tid4 * 2;
    auto write_pair = [](__half *row_ptr, int k_off, u32 q_f16x2, float sc, float bi) {
        float2 q = __half22float2(*reinterpret_cast<const __half2 *>(&q_f16x2));
        *reinterpret_cast<__half2 *>(row_ptr + k_off) =
            __float22half2_rn(make_float2(fmaf(q.x, sc, bi), fmaf(q.y, sc, bi)));
    };
    if constexpr (Bits == 4) {
        uint4 wq = __ldg(w.pw + ti * 32 + lane);
        auto emit = [&](__half *row_ptr, u32 p0, u32 p2, float sc, float bi) {
            write_pair(row_ptr, 0 + t2, decode4_f16(p0, 0), sc, bi);
            write_pair(row_ptr, 8 + t2, decode4_f16(p0, 4), sc, bi);
            write_pair(row_ptr, 16 + t2, decode4_f16(p0, 8), sc, bi);
            write_pair(row_ptr, 24 + t2, decode4_f16(p0, 12), sc, bi);
            write_pair(row_ptr, 32 + t2, decode4_f16(p2, 0), sc, bi);
            write_pair(row_ptr, 40 + t2, decode4_f16(p2, 4), sc, bi);
            write_pair(row_ptr, 48 + t2, decode4_f16(p2, 8), sc, bi);
            write_pair(row_ptr, 56 + t2, decode4_f16(p2, 12), sc, bi);
        };
        if (ok_lo)
            emit(s_tile[warp][gid], wq.x, wq.y, lo_sb.x, lo_sb.y);
        if (ok_hi)
            emit(s_tile[warp][gid + 8], wq.z, wq.w, hi_sb.x, hi_sb.y);
    } else {
        uint4 wlo = __ldg(w.pw + (ti * 32 + lane) * 2 + 0);
        uint4 whi = __ldg(w.pw + (ti * 32 + lane) * 2 + 1);
        auto emit = [&](__half *row_ptr, uint4 wv, float sc, float bi) {
            write_pair(row_ptr, 0 + t2, decode8_f16(wv.x, 0), sc, bi);
            write_pair(row_ptr, 8 + t2, decode8_f16(wv.x, 8), sc, bi);
            write_pair(row_ptr, 16 + t2, decode8_f16(wv.y, 0), sc, bi);
            write_pair(row_ptr, 24 + t2, decode8_f16(wv.y, 8), sc, bi);
            write_pair(row_ptr, 32 + t2, decode8_f16(wv.z, 0), sc, bi);
            write_pair(row_ptr, 40 + t2, decode8_f16(wv.z, 8), sc, bi);
            write_pair(row_ptr, 48 + t2, decode8_f16(wv.w, 0), sc, bi);
            write_pair(row_ptr, 56 + t2, decode8_f16(wv.w, 8), sc, bi);
        };
        if (ok_lo)
            emit(s_tile[warp][gid], wlo, lo_sb.x, lo_sb.y);
        if (ok_hi)
            emit(s_tile[warp][gid + 8], whi, hi_sb.x, hi_sb.y);
    }
    __syncwarp();
    int k_base = g << 6;
    int r4 = lane >> 3;
    int v8 = lane & 7;
#pragma unroll
    for (int rb = 0; rb < 16; rb += 4) {
        int rr = blockIdx.x * 16 + rb + r4;
        if (rr < strip_rows && (row_off + rr) < w.rows) {
            reinterpret_cast<uint4 *>(dst + size_t(rr) * w.cols + k_base)[v8] =
                reinterpret_cast<const uint4 *>(s_tile[warp][rb + r4])[v8];
        }
    }
}

// 乘以精确的 2 次幂 4.0f 抬高尾数残差（兼顾 |x|<=16376 的 SwiGLU 离群值不溢出 FP16 且避免低半段跌入非规格化区间）。
constexpr float F16PackScale = 4.f;
constexpr float F16InvPackScale = 1.f / 4.f;

__device__ __forceinline__ uint4 split_f16_pair(float2 v0, float2 v1) {
    float2 s0 = make_float2(v0.x * F16PackScale, v0.y * F16PackScale);
    float2 s1 = make_float2(v1.x * F16PackScale, v1.y * F16PackScale);
    __half2 h0 = __float22half2_rn(make_float2(clamp_f16(s0.x), clamp_f16(s0.y)));
    __half2 h1 = __float22half2_rn(make_float2(clamp_f16(s1.x), clamp_f16(s1.y)));
    float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    __half2 l0 = __float22half2_rn(make_float2(clamp_f16(s0.x - f0.x), clamp_f16(s0.y - f0.y)));
    __half2 l1 = __float22half2_rn(make_float2(clamp_f16(s1.x - f1.x), clamp_f16(s1.y - f1.y)));
    return make_uint4(*reinterpret_cast<const u32 *>(&h0), *reinterpret_cast<const u32 *>(&h1),
                      *reinterpret_cast<const u32 *>(&l0), *reinterpret_cast<const u32 *>(&l1));
}

__device__ __forceinline__ uint4 split_f16_pair_raw(float2 v0, float2 v1) {
    __half2 h0 = __float22half2_rn(make_float2(clamp_f16(v0.x), clamp_f16(v0.y)));
    __half2 h1 = __float22half2_rn(make_float2(clamp_f16(v1.x), clamp_f16(v1.y)));
    float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    __half2 l0 = __float22half2_rn(make_float2(clamp_f16(v0.x - f0.x), clamp_f16(v0.y - f0.y)));
    __half2 l1 = __float22half2_rn(make_float2(clamp_f16(v1.x - f1.x), clamp_f16(v1.y - f1.y)));
    return make_uint4(*reinterpret_cast<const u32 *>(&h0), *reinterpret_cast<const u32 *>(&h1),
                      *reinterpret_cast<const u32 *>(&l0), *reinterpret_cast<const u32 *>(&l1));
}

__device__ __forceinline__ void mma_m16n8k16_f16(float d[4], const u32 a[4], const u32 b[2],
                                                 const float c[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]),
          "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float d[4], const u32 a[4], const u32 b[2],
                                                  const float c[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]),
          "f"(c[2]), "f"(c[3]));
}

// FP8 E4M3 打包权重经 SMEM 重排直解至 L2 常驻 FP16 暂存条带（128B 缓存行全合并写回）。
__global__ void unpack_fp8_to_f16(Matrix w, __half * __restrict__ dst, int row_off, int strip_rows) {
    int tile_m = (row_off >> 4) + blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = blockIdx.y * 4 + warp;
    int k_groups = w.cols >> 6;
    if (g >= k_groups)
        return;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_lo_rel = blockIdx.x * 16 + gid;
    int r_hi_rel = r_lo_rel + 8;
    bool ok_lo = r_lo_rel < strip_rows && (row_off + r_lo_rel) < w.rows;
    bool ok_hi = r_hi_rel < strip_rows && (row_off + r_hi_rel) < w.rows;
    size_t ti = size_t(tile_m) * k_groups + g;
    uint2 sb = __ldg(w.psb + ti * 8 + gid);
    float2 sc = *reinterpret_cast<const float2 *>(&sb);
    uint4 wlo = __ldg(w.pw + (ti * 32 + lane) * 2 + 0);
    uint4 whi = __ldg(w.pw + (ti * 32 + lane) * 2 + 1);
    __align__(16) __shared__ __half s_tile[4][16][64];
    int t4 = tid4 * 4;
    auto write4 = [](__half *row_ptr, int k_off, u32 word, float s) {
        u32 h0 = decode_fp8_f16(word, 0);
        u32 h1 = decode_fp8_f16(word, 16);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h1));
        __half2 o0 = __float22half2_rn(make_float2(f0.x * s, f0.y * s));
        __half2 o1 = __float22half2_rn(make_float2(f1.x * s, f1.y * s));
        *reinterpret_cast<uint2 *>(row_ptr + k_off) =
            make_uint2(*reinterpret_cast<const u32 *>(&o0), *reinterpret_cast<const u32 *>(&o1));
    };
    if (ok_lo) {
        __half *row_ptr = s_tile[warp][gid] + t4;
        write4(row_ptr, 0, wlo.x, sc.x);
        write4(row_ptr, 16, wlo.y, sc.x);
        write4(row_ptr, 32, wlo.z, sc.x);
        write4(row_ptr, 48, wlo.w, sc.x);
    }
    if (ok_hi) {
        __half *row_ptr = s_tile[warp][gid + 8] + t4;
        write4(row_ptr, 0, whi.x, sc.y);
        write4(row_ptr, 16, whi.y, sc.y);
        write4(row_ptr, 32, whi.z, sc.y);
        write4(row_ptr, 48, whi.w, sc.y);
    }
    __syncwarp();
    int k_base = g << 6;
    int r4 = lane >> 3;
    int v8 = lane & 7;
#pragma unroll
    for (int rb = 0; rb < 16; rb += 4) {
        int rr = blockIdx.x * 16 + rb + r4;
        if (rr < strip_rows && (row_off + rr) < w.rows) {
            reinterpret_cast<uint4 *>(dst + size_t(rr) * w.cols + k_base)[v8] =
                reinterpret_cast<const uint4 *>(s_tile[warp][rb + r4])[v8];
        }
    }
}

// NVFP4 (E2M1 + block-16 UE4M3 scales) 打包权重直解至 L2 常驻 FP16 暂存条带，供 Blackwell cuBLAS 400+TFLOPS 满速计算。
__global__ void unpack_nvfp4_to_f16(Matrix w, __half * __restrict__ dst, int row_off, int strip_rows) {
    int tile_m = (row_off >> 4) + blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = blockIdx.y * 4 + warp;
    int k_groups = w.cols >> 6;
    if (g >= k_groups)
        return;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_lo_rel = blockIdx.x * 16 + gid;
    int r_hi_rel = r_lo_rel + 8;
    bool ok_lo = r_lo_rel < strip_rows && (row_off + r_lo_rel) < w.rows;
    bool ok_hi = r_hi_rel < strip_rows && (row_off + r_hi_rel) < w.rows;
    size_t ti = size_t(tile_m) * k_groups + g;
    uint4 wq = __ldg(w.pw + ti * 32 + lane);
    float2 sc0 = *reinterpret_cast<const float2 *>(w.psb + (ti * 8 + gid) * 4 + 0);
    float2 sc1 = *reinterpret_cast<const float2 *>(w.psb + (ti * 8 + gid) * 4 + 1);
    float2 sc2 = *reinterpret_cast<const float2 *>(w.psb + (ti * 8 + gid) * 4 + 2);
    float2 sc3 = *reinterpret_cast<const float2 *>(w.psb + (ti * 8 + gid) * 4 + 3);
    int k_base = g << 6;
    int t2 = tid4 * 2;
    auto write_pair = [](__half *row_ptr, int k_off, u32 q_f16x2, float sc) {
        float2 q = __half22float2(*reinterpret_cast<const __half2 *>(&q_f16x2));
        *reinterpret_cast<__half2 *>(row_ptr + k_off) =
            __float22half2_rn(make_float2(q.x * sc, q.y * sc));
    };
    auto emit = [&](__half *row_ptr, u32 p0, u32 p2, float s0, float s1, float s2, float s3) {
        write_pair(row_ptr, 0 + t2, decode_e2m1_f16(p0, 0), s0);
        write_pair(row_ptr, 8 + t2, decode_e2m1_f16(p0, 4), s0);
        write_pair(row_ptr, 16 + t2, decode_e2m1_f16(p0, 8), s1);
        write_pair(row_ptr, 24 + t2, decode_e2m1_f16(p0, 12), s1);
        write_pair(row_ptr, 32 + t2, decode_e2m1_f16(p2, 0), s2);
        write_pair(row_ptr, 40 + t2, decode_e2m1_f16(p2, 4), s2);
        write_pair(row_ptr, 48 + t2, decode_e2m1_f16(p2, 8), s3);
        write_pair(row_ptr, 56 + t2, decode_e2m1_f16(p2, 12), s3);
    };
    if (ok_lo)
        emit(dst + size_t(r_lo_rel) * w.cols + k_base, wq.x, wq.y, sc0.x, sc1.x, sc2.x, sc3.x);
    if (ok_hi)
        emit(dst + size_t(r_hi_rel) * w.cols + k_base, wq.z, wq.w, sc0.y, sc1.y, sc2.y, sc3.y);
}

// GGUF G32 (Q4_0/Q4_K bits=6, Q8_0 bits=7) 打包权重直解至 L2 常驻 FP16 暂存条带，供 Blackwell cuBLAS 满速计算。
template <bool Bits4>
__global__ void unpack_g32_to_f16(Matrix w, __half * __restrict__ dst, int row_off, int strip_rows) {
    int tile_m = (row_off >> 4) + blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = blockIdx.y * 4 + warp;
    int k_groups = w.cols >> 6;
    if (g >= k_groups)
        return;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_lo_rel = blockIdx.x * 16 + gid;
    int r_hi_rel = r_lo_rel + 8;
    bool ok_lo = r_lo_rel < strip_rows && (row_off + r_lo_rel) < w.rows;
    bool ok_hi = r_hi_rel < strip_rows && (row_off + r_hi_rel) < w.rows;
    size_t ti = size_t(tile_m) * k_groups + g;
    uint2 sb0 = __ldg(w.psb + (ti * 8 + gid) * 2 + 0);
    uint2 sb1 = __ldg(w.psb + (ti * 8 + gid) * 2 + 1);
    float2 lo0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb0.x));
    float2 hi0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb0.y));
    float2 lo1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb1.x));
    float2 hi1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb1.y));
    int k_base = g << 6;
    int t2 = tid4 * 2;
    auto write_pair = [](__half *row_ptr, int k_off, u32 q_f16x2, float sc, float bi) {
        float2 q = __half22float2(*reinterpret_cast<const __half2 *>(&q_f16x2));
        *reinterpret_cast<__half2 *>(row_ptr + k_off) =
            __float22half2_rn(make_float2(fmaf(q.x, sc, bi), fmaf(q.y, sc, bi)));
    };
    if constexpr (Bits4) {
        uint4 wq = __ldg(w.pw + ti * 32 + lane);
        auto emit = [&](__half *row_ptr, u32 p0, u32 p2, float2 s0, float2 s1) {
            write_pair(row_ptr, 0 + t2, decode4_f16(p0, 0), s0.x, s0.y);
            write_pair(row_ptr, 8 + t2, decode4_f16(p0, 4), s0.x, s0.y);
            write_pair(row_ptr, 16 + t2, decode4_f16(p0, 8), s0.x, s0.y);
            write_pair(row_ptr, 24 + t2, decode4_f16(p0, 12), s0.x, s0.y);
            write_pair(row_ptr, 32 + t2, decode4_f16(p2, 0), s1.x, s1.y);
            write_pair(row_ptr, 40 + t2, decode4_f16(p2, 4), s1.x, s1.y);
            write_pair(row_ptr, 48 + t2, decode4_f16(p2, 8), s1.x, s1.y);
            write_pair(row_ptr, 56 + t2, decode4_f16(p2, 12), s1.x, s1.y);
        };
        if (ok_lo)
            emit(dst + size_t(r_lo_rel) * w.cols + k_base, wq.x, wq.y, lo0, lo1);
        if (ok_hi)
            emit(dst + size_t(r_hi_rel) * w.cols + k_base, wq.z, wq.w, hi0, hi1);
    } else {
        uint4 wlo = __ldg(w.pw + (ti * 32 + lane) * 2 + 0);
        uint4 whi = __ldg(w.pw + (ti * 32 + lane) * 2 + 1);
        auto emit = [&](__half *row_ptr, uint4 wv, float2 s0, float2 s1) {
            write_pair(row_ptr, 0 + t2, decode8_f16(wv.x, 0), s0.x, s0.y);
            write_pair(row_ptr, 8 + t2, decode8_f16(wv.x, 8), s0.x, s0.y);
            write_pair(row_ptr, 16 + t2, decode8_f16(wv.y, 0), s0.x, s0.y);
            write_pair(row_ptr, 24 + t2, decode8_f16(wv.y, 8), s0.x, s0.y);
            write_pair(row_ptr, 32 + t2, decode8_f16(wv.z, 0), s1.x, s1.y);
            write_pair(row_ptr, 40 + t2, decode8_f16(wv.z, 8), s1.x, s1.y);
            write_pair(row_ptr, 48 + t2, decode8_f16(wv.w, 0), s1.x, s1.y);
            write_pair(row_ptr, 56 + t2, decode8_f16(wv.w, 8), s1.x, s1.y);
        };
        if (ok_lo)
            emit(dst + size_t(r_lo_rel) * w.cols + k_base, wlo, lo0, lo1);
        if (ok_hi)
            emit(dst + size_t(r_hi_rel) * w.cols + k_base, whi, hi0, hi1);
    }
}

// 加载时将 G64/G128 4-bit 仿射权重重排为 m16n8k16 交错半字块（每 lane 一次 uint4 128-bit 读入），保留原量化精度。
__global__ void pack_tile_4bit_k16(const u32 *src_w, const void *src_s, const void *src_b, uint4 *dst_w,
                                   uint2 *dst_sb, int total_rows, int cols, int group, int sb_dtype) {
    int k_groups = cols >> 6;
    int sb_cols = cols / group;
    int tile_m = blockIdx.x;
    int g = blockIdx.y;
    int sb_g = group == 128 ? (g >> 1) : g;
    int lane = threadIdx.x;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_lo = tile_m * 16 + gid;
    int r_hi = r_lo + 8;

    auto nib = [&](int r, int k_off) -> u32 {
        if (r >= total_rows)
            return 0u;
        size_t at = size_t(r) * cols + (g << 6) + k_off;
        return (src_w[at >> 3] >> ((at & 7) * 4)) & 15u;
    };
    auto pack_half = [&](int r, int s_base) -> u32 {
        int k0 = s_base * 16 + tid4 * 2;
        int k1 = (s_base + 1) * 16 + tid4 * 2;
        u32 w = 0;
        w |= (nib(r, k0) << 0) | (nib(r, k0 + 1) << 16);
        w |= (nib(r, k0 + 8) << 4) | (nib(r, k0 + 9) << 20);
        w |= (nib(r, k1) << 8) | (nib(r, k1 + 1) << 24);
        w |= (nib(r, k1 + 8) << 12) | (nib(r, k1 + 9) << 28);
        return w;
    };
    size_t ti = size_t(tile_m) * k_groups + g;
    dst_w[ti * 32 + lane] =
        make_uint4(pack_half(r_lo, 0), pack_half(r_lo, 2), pack_half(r_hi, 0), pack_half(r_hi, 2));
    if (tid4 == 0) {
        bf16 sl = r_lo < total_rows ? bf16(read_scalar_f32(src_s, size_t(r_lo) * sb_cols + sb_g, sb_dtype))
                                    : bf16(0.f);
        bf16 bl = r_lo < total_rows ? bf16(read_scalar_f32(src_b, size_t(r_lo) * sb_cols + sb_g, sb_dtype))
                                    : bf16(0.f);
        bf16 sh = r_hi < total_rows ? bf16(read_scalar_f32(src_s, size_t(r_hi) * sb_cols + sb_g, sb_dtype))
                                    : bf16(0.f);
        bf16 bh = r_hi < total_rows ? bf16(read_scalar_f32(src_b, size_t(r_hi) * sb_cols + sb_g, sb_dtype))
                                    : bf16(0.f);
        __nv_bfloat162 lp = __halves2bfloat162(sl, bl);
        __nv_bfloat162 hp = __halves2bfloat162(sh, bh);
        dst_sb[ti * 8 + gid] =
            make_uint2(*reinterpret_cast<const u32 *>(&lp), *reinterpret_cast<const u32 *>(&hp));
    }
}

// 加载时将 G64/G128 8-bit 权重重排为 m16n8k16 块（每 lane 两次 uint4 读入，0..255 在 FP16 中精确表示）。
__global__ void pack_tile_8bit_k16(const u32 *src_w, const void *src_s, const void *src_b, uint4 *dst_w,
                                   uint2 *dst_sb, int total_rows, int cols, int group, int sb_dtype) {
    int k_groups = cols >> 6;
    int sb_cols = cols / group;
    int tile_m = blockIdx.x;
    int g = blockIdx.y;
    int sb_g = group == 128 ? (g >> 1) : g;
    int lane = threadIdx.x;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_lo = tile_m * 16 + gid;
    int r_hi = r_lo + 8;

    auto byte_at = [&](int r, int k_off) -> u32 {
        if (r >= total_rows)
            return 0u;
        size_t at = size_t(r) * cols + (g << 6) + k_off;
        return (src_w[at >> 2] >> ((at & 3) * 8)) & 255u;
    };
    auto pack_s = [&](int r, int s) -> u32 {
        int k = s * 16 + tid4 * 2;
        return byte_at(r, k) | (byte_at(r, k + 1) << 16) | (byte_at(r, k + 8) << 8) |
               (byte_at(r, k + 9) << 24);
    };
    size_t ti = size_t(tile_m) * k_groups + g;
    dst_w[(ti * 32 + lane) * 2 + 0] =
        make_uint4(pack_s(r_lo, 0), pack_s(r_lo, 1), pack_s(r_lo, 2), pack_s(r_lo, 3));
    dst_w[(ti * 32 + lane) * 2 + 1] =
        make_uint4(pack_s(r_hi, 0), pack_s(r_hi, 1), pack_s(r_hi, 2), pack_s(r_hi, 3));
    if (tid4 == 0) {
        bf16 sl = r_lo < total_rows ? bf16(read_scalar_f32(src_s, size_t(r_lo) * sb_cols + sb_g, sb_dtype))
                                    : bf16(0.f);
        bf16 bl = r_lo < total_rows ? bf16(read_scalar_f32(src_b, size_t(r_lo) * sb_cols + sb_g, sb_dtype))
                                    : bf16(0.f);
        bf16 sh = r_hi < total_rows ? bf16(read_scalar_f32(src_s, size_t(r_hi) * sb_cols + sb_g, sb_dtype))
                                    : bf16(0.f);
        bf16 bh = r_hi < total_rows ? bf16(read_scalar_f32(src_b, size_t(r_hi) * sb_cols + sb_g, sb_dtype))
                                    : bf16(0.f);
        __nv_bfloat162 lp = __halves2bfloat162(sl, bl);
        __nv_bfloat162 hp = __halves2bfloat162(sh, bh);
        dst_sb[ti * 8 + gid] =
            make_uint2(*reinterpret_cast<const u32 *>(&lp), *reinterpret_cast<const u32 *>(&hp));
    }
}

// 加载时将 AWQ 4-bit (qweight[K, N/8], scales[K/G, N], qzeros[K/G, N/8]) 统一转换为 16x64 仿射布局。
__global__ void pack_awq_4bit_k16(const u32 *qweight, const void *scales, const u32 *qzeros, uint4 *dst_w,
                                  uint2 *dst_sb, int rows, int cols, int group, int sb_dtype) {
    static constexpr int AwqShift[8] = {0, 16, 4, 20, 8, 24, 12, 28};
    int k_groups = cols >> 6;
    int tile_m = blockIdx.x;
    int g = blockIdx.y;
    int sb_g = group == 128 ? (g >> 1) : g;
    int lane = threadIdx.x;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_lo = tile_m * 16 + gid;
    int r_hi = r_lo + 8;
    int n_words = rows >> 3;

    auto nib = [&](int r, int k_off) -> u32 {
        if (r >= rows)
            return 0u;
        int k = (g << 6) + k_off;
        u32 word = qweight[size_t(k) * n_words + (r >> 3)];
        return (word >> AwqShift[r & 7]) & 15u;
    };
    auto pack_half = [&](int r, int s_base) -> u32 {
        int k0 = s_base * 16 + tid4 * 2;
        int k1 = (s_base + 1) * 16 + tid4 * 2;
        u32 w = 0;
        w |= (nib(r, k0) << 0) | (nib(r, k0 + 1) << 16);
        w |= (nib(r, k0 + 8) << 4) | (nib(r, k0 + 9) << 20);
        w |= (nib(r, k1) << 8) | (nib(r, k1 + 1) << 24);
        w |= (nib(r, k1 + 8) << 12) | (nib(r, k1 + 9) << 28);
        return w;
    };
    size_t ti = size_t(tile_m) * k_groups + g;
    dst_w[ti * 32 + lane] =
        make_uint4(pack_half(r_lo, 0), pack_half(r_lo, 2), pack_half(r_hi, 0), pack_half(r_hi, 2));
    if (tid4 == 0) {
        auto make_sb = [&](int r) -> u32 {
            if (r >= rows) {
                __nv_bfloat162 z = __halves2bfloat162(bf16(0.f), bf16(0.f));
                return *reinterpret_cast<const u32 *>(&z);
            }
            float s = read_scalar_f32(scales, size_t(sb_g) * rows + r, sb_dtype);
            u32 zw = qzeros[size_t(sb_g) * n_words + (r >> 3)];
            float z = float((zw >> AwqShift[r & 7]) & 15u);
            __nv_bfloat162 pair = __halves2bfloat162(bf16(s), bf16(-s * z));
            return *reinterpret_cast<const u32 *>(&pair);
        };
        dst_sb[ti * 8 + gid] = make_uint2(make_sb(r_lo), make_sb(r_hi));
    }
}

// 加载时将 GPTQ / AutoRound 4-bit (qweight[K/8, N], scales[K/G, N], qzeros[K/G, N/8]) 统一转换为 16x64 仿射布局。
__global__ void pack_gptq_4bit_k16(const u32 *qweight, const void *scales, const u32 *qzeros,
                                   const int32_t *g_idx, uint4 *dst_w, uint2 *dst_sb, int rows, int cols,
                                   int group, int sb_dtype, bool add_one_zero) {
    int k_groups = cols >> 6;
    int tile_m = blockIdx.x;
    int g = blockIdx.y;
    int sb_g = g_idx ? g_idx[g << 6] : (group == 128 ? (g >> 1) : g);
    int lane = threadIdx.x;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_lo = tile_m * 16 + gid;
    int r_hi = r_lo + 8;
    int n_words = rows >> 3;

    auto nib = [&](int r, int k_off) -> u32 {
        if (r >= rows)
            return 0u;
        int k = (g << 6) + k_off;
        u32 word = qweight[size_t(k >> 3) * rows + r];
        return (word >> ((k & 7) * 4)) & 15u;
    };
    auto pack_half = [&](int r, int s_base) -> u32 {
        int k0 = s_base * 16 + tid4 * 2;
        int k1 = (s_base + 1) * 16 + tid4 * 2;
        u32 w = 0;
        w |= (nib(r, k0) << 0) | (nib(r, k0 + 1) << 16);
        w |= (nib(r, k0 + 8) << 4) | (nib(r, k0 + 9) << 20);
        w |= (nib(r, k1) << 8) | (nib(r, k1 + 1) << 24);
        w |= (nib(r, k1 + 8) << 12) | (nib(r, k1 + 9) << 28);
        return w;
    };
    size_t ti = size_t(tile_m) * k_groups + g;
    dst_w[ti * 32 + lane] =
        make_uint4(pack_half(r_lo, 0), pack_half(r_lo, 2), pack_half(r_hi, 0), pack_half(r_hi, 2));
    if (tid4 == 0) {
        auto make_sb = [&](int r) -> u32 {
            if (r >= rows) {
                __nv_bfloat162 z = __halves2bfloat162(bf16(0.f), bf16(0.f));
                return *reinterpret_cast<const u32 *>(&z);
            }
            float s = read_scalar_f32(scales, size_t(sb_g) * rows + r, sb_dtype);
            float z = 8.f;
            if (qzeros) {
                u32 zw = qzeros[size_t(sb_g) * n_words + (r >> 3)];
                z = float(((zw >> ((r & 7) * 4)) & 15u) + (add_one_zero ? 1u : 0u));
            }
            __nv_bfloat162 pair = __halves2bfloat162(bf16(s), bf16(-s * z));
            return *reinterpret_cast<const u32 *>(&pair);
        };
        dst_sb[ti * 8 + gid] = make_uint2(make_sb(r_lo), make_sb(r_hi));
    }
}

// 加载时将 FP8 E4M3 权重重排为 Blackwell 原生 m16n8k32 布局（同份权重同时服务 W8A8 800+TFLOPS 预填充与 W8A16 精确解码）。
__global__ void pack_fp8_k32(const uint8_t *src_w, const void *src_s, uint4 *dst_w, uint2 *dst_sb,
                             int total_rows, int cols, int block_n, int block_k, int s_rows, int s_cols,
                             int s_dtype) {
    int k_groups = cols >> 6;
    int tile_m = blockIdx.x;
    int g = blockIdx.y;
    int lane = threadIdx.x;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_lo = tile_m * 16 + gid;
    int r_hi = r_lo + 8;

    auto byte_at = [&](int r, int k_off) -> u32 {
        if (r >= total_rows)
            return 0u;
        return u32(src_w[size_t(r) * cols + (g << 6) + k_off]);
    };
    auto pack4 = [&](int r, int k_base) -> u32 {
        int k = k_base + tid4 * 4;
        return byte_at(r, k) | (byte_at(r, k + 1) << 8) | (byte_at(r, k + 2) << 16) |
               (byte_at(r, k + 3) << 24);
    };
    size_t ti = size_t(tile_m) * k_groups + g;
    dst_w[(ti * 32 + lane) * 2 + 0] =
        make_uint4(pack4(r_lo, 0), pack4(r_lo, 16), pack4(r_lo, 32), pack4(r_lo, 48));
    dst_w[(ti * 32 + lane) * 2 + 1] =
        make_uint4(pack4(r_hi, 0), pack4(r_hi, 16), pack4(r_hi, 32), pack4(r_hi, 48));
    if (tid4 == 0) {
        auto get_scale = [&](int r) -> float {
            if (r >= total_rows)
                return 0.f;
            if (!src_s)
                return 1.f;
            int sr = s_rows == 1 ? 0 : (block_n > 0 ? (r / block_n) : r);
            int sc = s_cols == 1 ? 0 : (block_k > 0 ? ((g << 6) / block_k) : g);
            sr = min(sr, s_rows - 1);
            sc = min(sc, s_cols - 1);
            return read_scalar_f32(src_s, size_t(sr) * s_cols + sc, s_dtype);
        };
        float2 pair = make_float2(get_scale(r_lo), get_scale(r_hi));
        dst_sb[ti * 8 + gid] = *reinterpret_cast<const uint2 *>(&pair);
    }
}

// 加载时将 NVIDIA ModelOpt NVFP4 (weight[N, K/2] E2M1 + weight_scale[N, K/16] E4M3 + global scale2) 重排为 16x64 块。
// dst_sb 按 (ti * 32 + gid * 4 + s) 存放 4 个 k=16 子块的 float2(scale_lo, scale_hi)（含全局 scale2）。
__global__ void pack_nvfp4_k16(const uint8_t *src_w, const uint8_t *src_s, const float *scale2_ptr,
                               uint4 *dst_w, uint2 *dst_sb, int total_rows, int cols) {
    int k_groups = cols >> 6;
    int s_cols = cols >> 4; // K / 16
    int tile_m = blockIdx.x;
    int g = blockIdx.y;
    int lane = threadIdx.x;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_lo = tile_m * 16 + gid;
    int r_hi = r_lo + 8;

    auto nib = [&](int r, int k_off) -> u32 {
        if (r >= total_rows)
            return 0u;
        size_t at = size_t(r) * cols + (g << 6) + k_off;
        uint8_t byte = src_w[at >> 1];
        return (at & 1) ? u32(byte >> 4) : u32(byte & 15u);
    };
    auto pack_half = [&](int r, int s_base) -> u32 {
        int k0 = s_base * 16 + tid4 * 2;
        int k1 = (s_base + 1) * 16 + tid4 * 2;
        u32 w = 0;
        w |= (nib(r, k0) << 0) | (nib(r, k0 + 1) << 16);
        w |= (nib(r, k0 + 8) << 4) | (nib(r, k0 + 9) << 20);
        w |= (nib(r, k1) << 8) | (nib(r, k1 + 1) << 24);
        w |= (nib(r, k1 + 8) << 12) | (nib(r, k1 + 9) << 28);
        return w;
    };
    size_t ti = size_t(tile_m) * k_groups + g;
    dst_w[ti * 32 + lane] =
        make_uint4(pack_half(r_lo, 0), pack_half(r_lo, 2), pack_half(r_hi, 0), pack_half(r_hi, 2));
    // tid4 = 0..3 恰好并行写出 4 个 block-16 子块的 scale。
    float g2 = scale2_ptr ? *scale2_ptr : 1.f;
    float sl = r_lo < total_rows ? (e4m3_to_f32(src_s[size_t(r_lo) * s_cols + g * 4 + tid4]) * g2) : 0.f;
    float sh = r_hi < total_rows ? (e4m3_to_f32(src_s[size_t(r_hi) * s_cols + g * 4 + tid4]) * g2) : 0.f;
    float2 pair = make_float2(sl, sh);
    dst_sb[(ti * 8 + gid) * 4 + tid4] = *reinterpret_cast<const uint2 *>(&pair);
}

__device__ __forceinline__ float gguf_f16_le(const uint8_t *p) {
    uint16_t raw = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
    return __half2float(*reinterpret_cast<const __half *>(&raw));
}

// GGUF Q4_0 (18B/32元素) 加载期重排为 16x64 4-bit G32 仿射块（每 64 列存放前后两段 32 元 scale/bias）。
__global__ void pack_gguf_q4_0_k16(const uint8_t *src, uint4 *dst_w, uint2 *dst_sb, int total_rows,
                                   int cols) {
    int k_groups = cols >> 6;
    int b_per_row = cols >> 5;
    int tile_m = blockIdx.x;
    int g = blockIdx.y;
    int lane = threadIdx.x;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_lo = tile_m * 16 + gid;
    int r_hi = r_lo + 8;

    auto nib = [&](int r, int k_off) -> u32 {
        if (r >= total_rows)
            return 0u;
        int sub = k_off >> 5;
        int j = k_off & 31;
        const uint8_t *blk = src + (size_t(r) * b_per_row + g * 2 + sub) * 18;
        uint8_t b = blk[2 + (j & 15)];
        return j < 16 ? u32(b & 15u) : u32(b >> 4);
    };
    auto pack_half = [&](int r, int s_base) -> u32 {
        int k0 = s_base * 16 + tid4 * 2;
        int k1 = (s_base + 1) * 16 + tid4 * 2;
        u32 w = 0;
        w |= (nib(r, k0) << 0) | (nib(r, k0 + 1) << 16);
        w |= (nib(r, k0 + 8) << 4) | (nib(r, k0 + 9) << 20);
        w |= (nib(r, k1) << 8) | (nib(r, k1 + 1) << 24);
        w |= (nib(r, k1 + 8) << 12) | (nib(r, k1 + 9) << 28);
        return w;
    };
    size_t ti = size_t(tile_m) * k_groups + g;
    dst_w[ti * 32 + lane] =
        make_uint4(pack_half(r_lo, 0), pack_half(r_lo, 2), pack_half(r_hi, 0), pack_half(r_hi, 2));
    if (tid4 < 2) {
        auto make_sb = [&](int r) -> u32 {
            if (r >= total_rows) {
                __nv_bfloat162 z = __halves2bfloat162(bf16(0.f), bf16(0.f));
                return *reinterpret_cast<const u32 *>(&z);
            }
            const uint8_t *blk = src + (size_t(r) * b_per_row + g * 2 + tid4) * 18;
            float d = gguf_f16_le(blk);
            __nv_bfloat162 pair = __halves2bfloat162(bf16(d), bf16(-8.f * d));
            return *reinterpret_cast<const u32 *>(&pair);
        };
        dst_sb[(ti * 8 + gid) * 2 + tid4] = make_uint2(make_sb(r_lo), make_sb(r_hi));
    }
}

// GGUF Q4_K (144B/256元素) 加载期精确重排为 16x64 4-bit G32 仿射块（保留 6-bit 子块 scale/min 原精度）。
__global__ void pack_gguf_q4_k_k16(const uint8_t *src, uint4 *dst_w, uint2 *dst_sb, int total_rows,
                                   int cols) {
    int k_groups = cols >> 6;
    int sb_per_row = cols >> 8;
    int tile_m = blockIdx.x;
    int g = blockIdx.y;
    int sb_idx = g >> 2;
    int chunk = g & 3; // 0..3 within 256-elem superblock (64 elems each)
    int lane = threadIdx.x;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_lo = tile_m * 16 + gid;
    int r_hi = r_lo + 8;

    auto nib = [&](int r, int k_off) -> u32 {
        if (r >= total_rows)
            return 0u;
        const uint8_t *blk = src + (size_t(r) * sb_per_row + sb_idx) * 144;
        const uint8_t *qs = blk + 16 + chunk * 32;
        return k_off < 32 ? u32(qs[k_off] & 15u) : u32(qs[k_off - 32] >> 4);
    };
    auto pack_half = [&](int r, int s_base) -> u32 {
        int k0 = s_base * 16 + tid4 * 2;
        int k1 = (s_base + 1) * 16 + tid4 * 2;
        u32 w = 0;
        w |= (nib(r, k0) << 0) | (nib(r, k0 + 1) << 16);
        w |= (nib(r, k0 + 8) << 4) | (nib(r, k0 + 9) << 20);
        w |= (nib(r, k1) << 8) | (nib(r, k1 + 1) << 24);
        w |= (nib(r, k1 + 8) << 12) | (nib(r, k1 + 9) << 28);
        return w;
    };
    size_t ti = size_t(tile_m) * k_groups + g;
    dst_w[ti * 32 + lane] =
        make_uint4(pack_half(r_lo, 0), pack_half(r_lo, 2), pack_half(r_hi, 0), pack_half(r_hi, 2));
    if (tid4 < 2) {
        int j = chunk * 2 + tid4; // 0..7 sub-block of 32 elems
        auto make_sb = [&](int r) -> u32 {
            if (r >= total_rows) {
                __nv_bfloat162 z = __halves2bfloat162(bf16(0.f), bf16(0.f));
                return *reinterpret_cast<const u32 *>(&z);
            }
            const uint8_t *blk = src + (size_t(r) * sb_per_row + sb_idx) * 144;
            float d = gguf_f16_le(blk);
            float dmin = gguf_f16_le(blk + 2);
            const uint8_t *sc = blk + 4;
            u32 s6, m6;
            if (j < 4) {
                s6 = sc[j] & 63u;
                m6 = sc[j + 4] & 63u;
            } else {
                s6 = (sc[j + 4] & 15u) | ((sc[j - 4] >> 6) << 4);
                m6 = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
            }
            __nv_bfloat162 pair = __halves2bfloat162(bf16(d * float(s6)), bf16(-dmin * float(m6)));
            return *reinterpret_cast<const u32 *>(&pair);
        };
        dst_sb[(ti * 8 + gid) * 2 + tid4] = make_uint2(make_sb(r_lo), make_sb(r_hi));
    }
}

// GGUF Q8_0 (34B/32元素) 加载期重排为 16x64 8-bit G32 仿射块（q+128 转无符号 0..255，零精度损失）。
__global__ void pack_gguf_q8_0_k16(const uint8_t *src, uint4 *dst_w, uint2 *dst_sb, int total_rows,
                                   int cols) {
    int k_groups = cols >> 6;
    int b_per_row = cols >> 5;
    int tile_m = blockIdx.x;
    int g = blockIdx.y;
    int lane = threadIdx.x;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_lo = tile_m * 16 + gid;
    int r_hi = r_lo + 8;

    auto byte_at = [&](int r, int k_off) -> u32 {
        if (r >= total_rows)
            return 0u;
        int sub = k_off >> 5;
        int j = k_off & 31;
        const uint8_t *blk = src + (size_t(r) * b_per_row + g * 2 + sub) * 34;
        int q = int(reinterpret_cast<const int8_t *>(blk + 2)[j]) + 128;
        return u32(q & 255);
    };
    auto pack_s = [&](int r, int s) -> u32 {
        int k = s * 16 + tid4 * 2;
        return byte_at(r, k) | (byte_at(r, k + 1) << 16) | (byte_at(r, k + 8) << 8) |
               (byte_at(r, k + 9) << 24);
    };
    size_t ti = size_t(tile_m) * k_groups + g;
    dst_w[(ti * 32 + lane) * 2 + 0] =
        make_uint4(pack_s(r_lo, 0), pack_s(r_lo, 1), pack_s(r_lo, 2), pack_s(r_lo, 3));
    dst_w[(ti * 32 + lane) * 2 + 1] =
        make_uint4(pack_s(r_hi, 0), pack_s(r_hi, 1), pack_s(r_hi, 2), pack_s(r_hi, 3));
    if (tid4 < 2) {
        auto make_sb = [&](int r) -> u32 {
            if (r >= total_rows) {
                __nv_bfloat162 z = __halves2bfloat162(bf16(0.f), bf16(0.f));
                return *reinterpret_cast<const u32 *>(&z);
            }
            const uint8_t *blk = src + (size_t(r) * b_per_row + g * 2 + tid4) * 34;
            float d = gguf_f16_le(blk);
            __nv_bfloat162 pair = __halves2bfloat162(bf16(d), bf16(-128.f * d));
            return *reinterpret_cast<const u32 *>(&pair);
        };
        dst_sb[(ti * 8 + gid) * 2 + tid4] = make_uint2(make_sb(r_lo), make_sb(r_hi));
    }
}

// GGUF Q6_K / 量化嵌入表 GPU 精确解包至 BF16（210B/256元 Q6_K 或 Q4_0/Q4_K/Q8_0 embed_tokens）。
__global__ void unpack_gguf_to_bf16(const uint8_t *src, bf16 *dst, size_t total_elems, int gguf_elem) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total_elems)
        return;
    float v = 0.f;
    if (gguf_elem == 102) {
        size_t b = i >> 5;
        int j = int(i & 31);
        const uint8_t *blk = src + b * 18;
        float d = gguf_f16_le(blk);
        uint8_t byte = blk[2 + (j & 15)];
        int q = int(j < 16 ? (byte & 15u) : (byte >> 4)) - 8;
        v = d * float(q);
    } else if (gguf_elem == 108) {
        size_t b = i >> 5;
        int j = int(i & 31);
        const uint8_t *blk = src + b * 34;
        float d = gguf_f16_le(blk);
        v = d * float(reinterpret_cast<const int8_t *>(blk + 2)[j]);
    } else if (gguf_elem == 112) {
        size_t sb = i >> 8;
        int pos = int(i & 255);
        int chunk = pos >> 6;
        int off = pos & 63;
        int j = chunk * 2 + (off >= 32 ? 1 : 0);
        const uint8_t *blk = src + sb * 144;
        float d = gguf_f16_le(blk);
        float dmin = gguf_f16_le(blk + 2);
        const uint8_t *sc = blk + 4;
        u32 s6 = j < 4 ? (sc[j] & 63u) : ((sc[j + 4] & 15u) | ((sc[j - 4] >> 6) << 4));
        u32 m6 = j < 4 ? (sc[j + 4] & 63u) : ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
        uint8_t byte = blk[16 + chunk * 32 + (off & 31)];
        int q = int(off < 32 ? (byte & 15u) : (byte >> 4));
        v = d * float(s6) * float(q) - dmin * float(m6);
    } else if (gguf_elem == 114) {
        size_t sb = i >> 8;
        int pos = int(i & 255);
        int half = pos >> 7;
        int local = pos & 127;
        int qtr = local >> 5; // 0..3
        int l = local & 31;
        const uint8_t *blk = src + sb * 210;
        const uint8_t *ql = blk + half * 64;
        const uint8_t *qh = blk + 128 + half * 32;
        const int8_t *sc = reinterpret_cast<const int8_t *>(blk + 192 + half * 8);
        float d = gguf_f16_le(blk + 208);
        int is = l >> 4;
        u32 lo4 = (qtr == 0) ? (ql[l] & 15u)
                             : ((qtr == 1) ? (ql[l + 32] & 15u)
                                           : ((qtr == 2) ? (ql[l] >> 4) : (ql[l + 32] >> 4)));
        u32 hi2 = (qh[l] >> (qtr * 2)) & 3u;
        int q = int(lo4 | (hi2 << 4)) - 32;
        v = d * float(sc[is + qtr * 2]) * float(q);
    }
    dst[i] = bf16(v);
}

__global__ void unpack(Matrix w) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size_t(w.rows) * w.cols)
        w.dense[i] = w.get(i);
}

struct Tensor {
    std::unique_ptr<Buffer> data;
    size_t element;
    std::vector<size_t> shape;
};

struct Weights {
    std::unordered_map<string, Tensor> tensors;
    std::vector<std::unique_ptr<Buffer>> expanded;
    std::vector<string> release_queue;

    Matrix expand_dense(Matrix m) {
        size_t elements = size_t(m.rows) * m.cols;
        expanded.push_back(std::make_unique<Buffer>(elements * sizeof(float)));
        m.dense = expanded.back()->as<float>();
        unpack<<<(elements + 255) / 256, 256>>>(m);
        check(cudaGetLastError());
        return m;
    }

    Matrix pack_mma(Matrix m, int experts, int sb_dtype = 2) {
        int total_rows = experts * m.rows;
        int tiles = (total_rows + 15) / 16;
        int k_groups = m.cols / 64;
        size_t w_units = size_t(tiles) * k_groups * (m.bits == 4 ? 32 : 64);
        expanded.push_back(std::make_unique<Buffer>(w_units * sizeof(uint4)));
        uint4 *dst_w = expanded.back()->as<uint4>();
        expanded.push_back(std::make_unique<Buffer>(size_t(tiles) * k_groups * 8 * sizeof(uint2)));
        uint2 *dst_sb = expanded.back()->as<uint2>();
        if (m.bits == 4) {
            pack_tile_4bit_k16<<<dim3(tiles, k_groups), 32>>>(m.packed, m.scale, m.bias, dst_w, dst_sb,
                                                              total_rows, m.cols, m.group, sb_dtype);
        } else {
            pack_tile_8bit_k16<<<dim3(tiles, k_groups), 32>>>(m.packed, m.scale, m.bias, dst_w, dst_sb,
                                                              total_rows, m.cols, m.group, sb_dtype);
        }
        check(cudaGetLastError());
        m.pw = dst_w;
        m.psb = dst_sb;
        return m;
    }

    void release_packed() {
        for (const auto &stem : release_queue) {
            tensors.erase(stem + ".weight");
            tensors.erase(stem + ".scales");
            tensors.erase(stem + ".biases");
            tensors.erase(stem + ".qweight");
            tensors.erase(stem + ".qzeros");
            tensors.erase(stem + ".g_idx");
            tensors.erase(stem + ".weight_scale_inv");
            tensors.erase(stem + ".weight_scale");
            tensors.erase(stem + ".weight_scale_2");
        }
        release_queue.clear();
    }

    bool has(const string &name) const { return tensors.find(name) != tensors.end(); }

    const bf16 *param_bf16(const string &name, size_t count) {
        auto &t = find(name);
        size_t total = 1;
        for (size_t d : t.shape)
            total *= d;
        require(total == count, "参数长度有误 " + name);
        if (t.element == 2)
            return t.data->as<bf16>();
        require(t.element == 12 || t.element == 14, "参数仅支持 BF16/F16/F32 " + name);
        expanded.push_back(std::make_unique<Buffer>(count * sizeof(bf16)));
        bf16 *dst = expanded.back()->as<bf16>();
        cast_to_bf16<<<(count + 255) / 256, 256>>>(t.data->ptr, dst, count, int(t.element));
        check(cudaGetLastError());
        return dst;
    }

    // 通用量化加载器（用于 Standard Transformer / MoE）：自动识别 BF16/F16、FP8、MLX 4/8-bit、AWQ 与 GPTQ/AutoRound。
    Matrix std_matrix(const string &stem, int rows, int cols, int quant_kind, int group_hint, bool sym,
                      bool auto_round, int block_n, int block_k, bool keep_raw = false) {
        int tiles = (rows + 15) / 16;
        int k_groups = cols / 64;
        if (has(stem + ".qweight")) {
            require(cols % 64 == 0 && rows % 8 == 0, "AWQ/GPTQ 维度须对齐 " + stem);
            auto &qw = find(stem + ".qweight");
            auto &sc = find(stem + ".scales");
            const u32 *qz = has(stem + ".qzeros") ? find(stem + ".qzeros").data->as<u32>() : nullptr;
            const int32_t *g_idx = has(stem + ".g_idx") ? find(stem + ".g_idx").data->as<int32_t>() : nullptr;
            int group = group_hint > 0 ? group_hint : (sc.shape.size() >= 2 && sc.shape[0] > 0 ? cols / int(sc.shape[0]) : 128);
            require(group == 64 || group == 128, "仅支持 G64/G128 的 AWQ/GPTQ " + stem);
            expanded.push_back(std::make_unique<Buffer>(size_t(tiles) * k_groups * 32 * sizeof(uint4)));
            uint4 *dst_w = expanded.back()->as<uint4>();
            expanded.push_back(std::make_unique<Buffer>(size_t(tiles) * k_groups * 8 * sizeof(uint2)));
            uint2 *dst_sb = expanded.back()->as<uint2>();
            if (quant_kind == 2) {
                require(qz != nullptr, "AWQ 缺少 qzeros " + stem);
                pack_awq_4bit_k16<<<dim3(tiles, k_groups), 32>>>(
                    qw.data->as<u32>(), sc.data->ptr, qz, dst_w, dst_sb, rows, cols, group, int(sc.element));
            } else {
                pack_gptq_4bit_k16<<<dim3(tiles, k_groups), 32>>>(
                    qw.data->as<u32>(), sc.data->ptr, sym ? nullptr : qz, g_idx, dst_w, dst_sb, rows, cols,
                    group, int(sc.element), true);
            }
            check(cudaGetLastError());
            if (!keep_raw)
                release_queue.push_back(stem);
            return Matrix{nullptr, nullptr, nullptr, nullptr, rows, cols, 4, group, dst_w, dst_sb};
        }
        auto &w = find(stem + ".weight");
        if (w.element >= 100) {
            if (keep_raw || w.element == 114 || (cols % 64 != 0)) {
                size_t total = size_t(rows) * cols;
                expanded.push_back(std::make_unique<Buffer>(total * sizeof(bf16)));
                bf16 *dst = expanded.back()->as<bf16>();
                unpack_gguf_to_bf16<<<(total + 255) / 256, 256>>>(w.data->as<uint8_t>(), dst, total,
                                                                  int(w.element));
                check(cudaGetLastError());
                release_queue.push_back(stem);
                return Matrix{reinterpret_cast<const u32 *>(dst), nullptr, nullptr, nullptr, rows, cols, 16,
                              0};
            }
            bool is_8bit = (w.element == 108);
            expanded.push_back(
                std::make_unique<Buffer>(size_t(tiles) * k_groups * (is_8bit ? 64 : 32) * sizeof(uint4)));
            uint4 *dst_w = expanded.back()->as<uint4>();
            expanded.push_back(std::make_unique<Buffer>(size_t(tiles) * k_groups * 16 * sizeof(uint2)));
            uint2 *dst_sb = expanded.back()->as<uint2>();
            if (w.element == 102) {
                pack_gguf_q4_0_k16<<<dim3(tiles, k_groups), 32>>>(w.data->as<uint8_t>(), dst_w, dst_sb, rows,
                                                                  cols);
            } else if (w.element == 112) {
                require(cols % 256 == 0, "GGUF Q4_K 列数须为 256 倍数 " + stem);
                pack_gguf_q4_k_k16<<<dim3(tiles, k_groups), 32>>>(w.data->as<uint8_t>(), dst_w, dst_sb, rows,
                                                                  cols);
            } else {
                pack_gguf_q8_0_k16<<<dim3(tiles, k_groups), 32>>>(w.data->as<uint8_t>(), dst_w, dst_sb, rows,
                                                                  cols);
            }
            check(cudaGetLastError());
            release_queue.push_back(stem);
            return Matrix{nullptr, nullptr, nullptr, nullptr, rows, cols, is_8bit ? 7 : 6, 32, dst_w, dst_sb};
        }
        if (w.element == 19 && has(stem + ".weight_scale")) {
            require(cols % 64 == 0, "NVFP4 矩阵列数须为 64 的倍数 " + stem);
            auto &sc = find(stem + ".weight_scale");
            const float *s2 =
                has(stem + ".weight_scale_2") ? find(stem + ".weight_scale_2").data->as<float>() : nullptr;
            expanded.push_back(std::make_unique<Buffer>(size_t(tiles) * k_groups * 32 * sizeof(uint4)));
            uint4 *dst_w = expanded.back()->as<uint4>();
            expanded.push_back(std::make_unique<Buffer>(size_t(tiles) * k_groups * 32 * sizeof(uint2)));
            uint2 *dst_sb = expanded.back()->as<uint2>();
            pack_nvfp4_k16<<<dim3(tiles, k_groups), 32>>>(
                w.data->as<uint8_t>(), sc.data->as<uint8_t>(), s2, dst_w, dst_sb, rows, cols);
            check(cudaGetLastError());
            if (!keep_raw)
                release_queue.push_back(stem);
            return Matrix{nullptr, nullptr, nullptr, nullptr, rows, cols, 5, 16, dst_w, dst_sb};
        }
        if (w.element == 18) {
            require(cols % 64 == 0, "FP8 矩阵列数须为 64 的倍数 " + stem);
            const Tensor *sc = has(stem + ".weight_scale_inv")
                                   ? &find(stem + ".weight_scale_inv")
                                   : (has(stem + ".weight_scale") ? &find(stem + ".weight_scale") : nullptr);
            int sr = 1, scol = 1, s_dtype = 14;
            const void *s_ptr = nullptr;
            if (sc) {
                s_ptr = sc->data->ptr;
                s_dtype = int(sc->element);
                if (sc->shape.size() >= 2) {
                    sr = int(sc->shape[0]);
                    scol = int(sc->shape[1]);
                } else if (sc->shape.size() == 1) {
                    sr = int(sc->shape[0]);
                    scol = 1;
                }
            }
            expanded.push_back(std::make_unique<Buffer>(size_t(tiles) * k_groups * 64 * sizeof(uint4)));
            uint4 *dst_w = expanded.back()->as<uint4>();
            expanded.push_back(std::make_unique<Buffer>(size_t(tiles) * k_groups * 8 * sizeof(uint2)));
            uint2 *dst_sb = expanded.back()->as<uint2>();
            pack_fp8_k32<<<dim3(tiles, k_groups), 32>>>(
                w.data->as<uint8_t>(), s_ptr, dst_w, dst_sb, rows, cols, block_n, block_k, sr, scol, s_dtype);
            check(cudaGetLastError());
            if (!keep_raw)
                release_queue.push_back(stem);
            return Matrix{nullptr, nullptr, nullptr, nullptr, rows, cols, 9, 64, dst_w, dst_sb};
        }
        if (w.element == 4 || w.element == 15) {
            auto &s = find(stem + ".scales");
            auto &b = find(stem + ".biases");
            int bits = int(w.shape.back() * 32 / cols);
            int group = cols / int(s.shape.back());
            require((bits == 4 || bits == 8) && (group == 64 || group == 128),
                    "MLX 仿射量化参数有误 " + stem);
            Matrix m{w.data->as<u32>(), nullptr, nullptr, nullptr, rows, cols, bits, group};
            if (keep_raw) {
                m.scale = param_bf16(stem + ".scales", size_t(rows) * (cols / group));
                m.bias = param_bf16(stem + ".biases", size_t(rows) * (cols / group));
                if (cols % 64 == 0)
                    m = pack_mma(m, 1, 2);
                return m;
            }
            m.scale = reinterpret_cast<const bf16 *>(s.data->ptr);
            m.bias = reinterpret_cast<const bf16 *>(b.data->ptr);
            if (cols % 64 == 0) {
                m = pack_mma(m, 1, int(s.element));
                release_queue.push_back(stem);
            }
            return m;
        }
        require(w.element == 2 || w.element == 12 || w.element == 14, "不支持的稠密权重类型 " + stem);
        if (w.element == 2) {
            return Matrix{w.data->as<u32>(), nullptr, nullptr, nullptr, rows, cols, 16, 0};
        }
        size_t total = size_t(rows) * cols;
        expanded.push_back(std::make_unique<Buffer>(total * sizeof(bf16)));
        bf16 *dst = expanded.back()->as<bf16>();
        cast_to_bf16<<<(total + 255) / 256, 256>>>(w.data->ptr, dst, total, int(w.element));
        check(cudaGetLastError());
        if (!keep_raw)
            release_queue.push_back(stem);
        return Matrix{reinterpret_cast<const u32 *>(dst), nullptr, nullptr, nullptr, rows, cols, 16, 0};
    }

    // 统一加载标准 MoE 专家组：兼容 MLX switch_mlp 堆叠权重与 HF experts.{0..E-1}.{proj} 逐专家权重。
    Matrix std_experts(const string &mlp_prefix, const string &proj, int experts, int rows, int cols,
                       int quant_kind, int group_hint, bool sym, bool auto_round, int block_n, int block_k) {
        require(rows % 16 == 0 && cols % 64 == 0, "Standard MoE 专家维度须对齐 16x64");
        string stacked = mlp_prefix + ".switch_mlp." + proj;
        if (has(stacked + ".weight")) {
            auto &w = find(stacked + ".weight");
            if (w.element >= 100) {
                int total_rows = experts * rows;
                int tiles = (total_rows + 15) / 16;
                int k_groups = cols / 64;
                if (w.element == 114) {
                    size_t total = size_t(total_rows) * cols;
                    expanded.push_back(std::make_unique<Buffer>(total * sizeof(bf16)));
                    bf16 *dst = expanded.back()->as<bf16>();
                    unpack_gguf_to_bf16<<<(total + 255) / 256, 256>>>(w.data->as<uint8_t>(), dst, total, 114);
                    check(cudaGetLastError());
                    release_queue.push_back(stacked);
                    return Matrix{reinterpret_cast<const u32 *>(dst), nullptr, nullptr, nullptr, rows, cols,
                                  16, 0};
                }
                bool is_8bit = (w.element == 108);
                expanded.push_back(
                    std::make_unique<Buffer>(size_t(tiles) * k_groups * (is_8bit ? 64 : 32) * sizeof(uint4)));
                uint4 *dst_w = expanded.back()->as<uint4>();
                expanded.push_back(std::make_unique<Buffer>(size_t(tiles) * k_groups * 16 * sizeof(uint2)));
                uint2 *dst_sb = expanded.back()->as<uint2>();
                if (w.element == 102)
                    pack_gguf_q4_0_k16<<<dim3(tiles, k_groups), 32>>>(w.data->as<uint8_t>(), dst_w, dst_sb,
                                                                      total_rows, cols);
                else if (w.element == 112)
                    pack_gguf_q4_k_k16<<<dim3(tiles, k_groups), 32>>>(w.data->as<uint8_t>(), dst_w, dst_sb,
                                                                      total_rows, cols);
                else
                    pack_gguf_q8_0_k16<<<dim3(tiles, k_groups), 32>>>(w.data->as<uint8_t>(), dst_w, dst_sb,
                                                                      total_rows, cols);
                check(cudaGetLastError());
                release_queue.push_back(stacked);
                return Matrix{nullptr, nullptr, nullptr, nullptr, rows, cols, is_8bit ? 7 : 6, 32, dst_w,
                              dst_sb};
            }
            if (w.element == 4 || w.element == 15) {
                auto &s = find(stacked + ".scales");
                auto &b = find(stacked + ".biases");
                int bits = int(w.shape.back() * 32 / cols);
                int group = cols / int(s.shape.back());
                Matrix m{w.data->as<u32>(), reinterpret_cast<const bf16 *>(s.data->ptr),
                         reinterpret_cast<const bf16 *>(b.data->ptr), nullptr, rows, cols, bits, group};
                m = pack_mma(m, experts, int(s.element));
                release_queue.push_back(stacked);
                return m;
            }
        }
        // HF 逐专家张量：按首专家格式分配统一连续缓冲，逐专家就地重排并释放原始切片。
        string first = mlp_prefix + ".experts.0." + proj;
        int tiles_e = (rows + 15) / 16;
        int k_groups = cols / 64;
        if (has(first + ".qweight")) {
            int group = group_hint > 0 ? group_hint : 128;
            size_t w_per = size_t(tiles_e) * k_groups * 32;
            size_t sb_per = size_t(tiles_e) * k_groups * 8;
            expanded.push_back(std::make_unique<Buffer>(size_t(experts) * w_per * sizeof(uint4)));
            uint4 *dst_w = expanded.back()->as<uint4>();
            expanded.push_back(std::make_unique<Buffer>(size_t(experts) * sb_per * sizeof(uint2)));
            uint2 *dst_sb = expanded.back()->as<uint2>();
            for (int e = 0; e < experts; ++e) {
                string stem = mlp_prefix + ".experts." + std::to_string(e) + "." + proj;
                auto &qw = find(stem + ".qweight");
                auto &sc = find(stem + ".scales");
                const u32 *qz = has(stem + ".qzeros") ? find(stem + ".qzeros").data->as<u32>() : nullptr;
                const int32_t *g_idx = has(stem + ".g_idx") ? find(stem + ".g_idx").data->as<int32_t>() : nullptr;
                if (quant_kind == 2) {
                    pack_awq_4bit_k16<<<dim3(tiles_e, k_groups), 32>>>(
                        qw.data->as<u32>(), sc.data->ptr, qz, dst_w + size_t(e) * w_per,
                        dst_sb + size_t(e) * sb_per, rows, cols, group, int(sc.element));
                } else {
                    pack_gptq_4bit_k16<<<dim3(tiles_e, k_groups), 32>>>(
                        qw.data->as<u32>(), sc.data->ptr, sym ? nullptr : qz, g_idx, dst_w + size_t(e) * w_per,
                        dst_sb + size_t(e) * sb_per, rows, cols, group, int(sc.element), true);
                }
                release_queue.push_back(stem);
            }
            check(cudaGetLastError());
            return Matrix{nullptr, nullptr, nullptr, nullptr, rows, cols, 4, group, dst_w, dst_sb};
        }
        auto &w0 = find(first + ".weight");
        if (w0.element == 19 && has(first + ".weight_scale")) {
            size_t w_per = size_t(tiles_e) * k_groups * 32;
            size_t sb_per = size_t(tiles_e) * k_groups * 32;
            expanded.push_back(std::make_unique<Buffer>(size_t(experts) * w_per * sizeof(uint4)));
            uint4 *dst_w = expanded.back()->as<uint4>();
            expanded.push_back(std::make_unique<Buffer>(size_t(experts) * sb_per * sizeof(uint2)));
            uint2 *dst_sb = expanded.back()->as<uint2>();
            for (int e = 0; e < experts; ++e) {
                string stem = mlp_prefix + ".experts." + std::to_string(e) + "." + proj;
                auto &we = find(stem + ".weight");
                auto &sc = find(stem + ".weight_scale");
                const float *s2 =
                    has(stem + ".weight_scale_2") ? find(stem + ".weight_scale_2").data->as<float>() : nullptr;
                pack_nvfp4_k16<<<dim3(tiles_e, k_groups), 32>>>(
                    we.data->as<uint8_t>(), sc.data->as<uint8_t>(), s2, dst_w + size_t(e) * w_per,
                    dst_sb + size_t(e) * sb_per, rows, cols);
                release_queue.push_back(stem);
            }
            check(cudaGetLastError());
            return Matrix{nullptr, nullptr, nullptr, nullptr, rows, cols, 5, 16, dst_w, dst_sb};
        }
        if (w0.element == 18) {
            size_t w_per = size_t(tiles_e) * k_groups * 64;
            size_t sb_per = size_t(tiles_e) * k_groups * 8;
            expanded.push_back(std::make_unique<Buffer>(size_t(experts) * w_per * sizeof(uint4)));
            uint4 *dst_w = expanded.back()->as<uint4>();
            expanded.push_back(std::make_unique<Buffer>(size_t(experts) * sb_per * sizeof(uint2)));
            uint2 *dst_sb = expanded.back()->as<uint2>();
            for (int e = 0; e < experts; ++e) {
                string stem = mlp_prefix + ".experts." + std::to_string(e) + "." + proj;
                auto &we = find(stem + ".weight");
                const Tensor *sc = has(stem + ".weight_scale_inv")
                                       ? &find(stem + ".weight_scale_inv")
                                       : (has(stem + ".weight_scale") ? &find(stem + ".weight_scale") : nullptr);
                int sr = 1, scol = 1, s_dtype = 14;
                const void *s_ptr = nullptr;
                if (sc) {
                    s_ptr = sc->data->ptr;
                    s_dtype = int(sc->element);
                    if (sc->shape.size() >= 2) {
                        sr = int(sc->shape[0]);
                        scol = int(sc->shape[1]);
                    } else if (sc->shape.size() == 1) {
                        sr = int(sc->shape[0]);
                    }
                }
                pack_fp8_k32<<<dim3(tiles_e, k_groups), 32>>>(
                    we.data->as<uint8_t>(), s_ptr, dst_w + size_t(e) * w_per, dst_sb + size_t(e) * sb_per,
                    rows, cols, block_n, block_k, sr, scol, s_dtype);
                release_queue.push_back(stem);
            }
            check(cudaGetLastError());
            return Matrix{nullptr, nullptr, nullptr, nullptr, rows, cols, 9, 64, dst_w, dst_sb};
        }
        if (w0.element == 4 || w0.element == 15) {
            auto &s0 = find(first + ".scales");
            int bits = int(w0.shape.back() * 32 / cols);
            int group = cols / int(s0.shape.back());
            size_t w_per = size_t(tiles_e) * k_groups * (bits == 4 ? 32 : 64);
            size_t sb_per = size_t(tiles_e) * k_groups * 8;
            expanded.push_back(std::make_unique<Buffer>(size_t(experts) * w_per * sizeof(uint4)));
            uint4 *dst_w = expanded.back()->as<uint4>();
            expanded.push_back(std::make_unique<Buffer>(size_t(experts) * sb_per * sizeof(uint2)));
            uint2 *dst_sb = expanded.back()->as<uint2>();
            for (int e = 0; e < experts; ++e) {
                string stem = mlp_prefix + ".experts." + std::to_string(e) + "." + proj;
                auto &we = find(stem + ".weight");
                auto &se = find(stem + ".scales");
                auto &be = find(stem + ".biases");
                if (bits == 4) {
                    pack_tile_4bit_k16<<<dim3(tiles_e, k_groups), 32>>>(
                        we.data->as<u32>(), se.data->ptr, be.data->ptr, dst_w + size_t(e) * w_per,
                        dst_sb + size_t(e) * sb_per, rows, cols, group, int(se.element));
                } else {
                    pack_tile_8bit_k16<<<dim3(tiles_e, k_groups), 32>>>(
                        we.data->as<u32>(), se.data->ptr, be.data->ptr, dst_w + size_t(e) * w_per,
                        dst_sb + size_t(e) * sb_per, rows, cols, group, int(se.element));
                }
                release_queue.push_back(stem);
            }
            check(cudaGetLastError());
            return Matrix{nullptr, nullptr, nullptr, nullptr, rows, cols, bits, group, dst_w, dst_sb};
        }
        // BF16 / F16 专家组堆叠到连续 BF16 缓冲区。
        size_t per_e = size_t(rows) * cols;
        expanded.push_back(std::make_unique<Buffer>(size_t(experts) * per_e * sizeof(bf16)));
        bf16 *dst = expanded.back()->as<bf16>();
        for (int e = 0; e < experts; ++e) {
            string stem = mlp_prefix + ".experts." + std::to_string(e) + "." + proj;
            auto &we = find(stem + ".weight");
            if (we.element == 2) {
                check(cudaMemcpyAsync(dst + size_t(e) * per_e, we.data->ptr, per_e * sizeof(bf16),
                                      cudaMemcpyDeviceToDevice));
            } else {
                cast_to_bf16<<<(per_e + 255) / 256, 256>>>(we.data->ptr, dst + size_t(e) * per_e, per_e,
                                                           int(we.element));
            }
            release_queue.push_back(stem);
        }
        check(cudaGetLastError());
        return Matrix{reinterpret_cast<const u32 *>(dst), nullptr, nullptr, nullptr, rows, cols, 16, 0};
    }

    void add(const char *key, const uint8_t *data, size_t bytes, size_t element, const size_t *dims,
             size_t rank) {
        Tensor tensor{std::make_unique<Buffer>(bytes), element, {dims, dims + rank}};
        check(cudaMemcpy(tensor.data->ptr, data, bytes, cudaMemcpyHostToDevice));
        tensors.emplace(key, std::move(tensor));
    }

    const Tensor &find(const string &name) const {
        auto t = tensors.find(name);
        require(t != tensors.end(), "缺少 CUDA 权重 " + name);
        return t->second;
    }

    const bf16 *param(const string &name, const std::vector<size_t> &shape) const {
        auto &t = find(name);
        require(t.element == 2 && t.shape == shape, "BF16 权重形状有误 " + name);
        return t.data->as<bf16>();
    }

    Matrix matrix(const string &stem, int rows, int cols, int experts = 1, bool expand = true,
                  bool pack = true, bool keep_raw = false) {
        auto &w = find(stem + ".weight");
        auto shape = [=](int width) {
            std::vector<size_t> result{size_t(rows), size_t(width)};
            if (experts > 1)
                result.insert(result.begin(), size_t(experts));
            return result;
        };
        Matrix m{w.data->as<u32>(), nullptr, nullptr, nullptr, rows, cols, 16, 0};
        if (w.element == 2) {
            param(stem + ".weight", shape(cols));
        } else {
            auto &s = find(stem + ".scales");
            require(!w.shape.empty() && !s.shape.empty() && s.shape.back() > 0,
                    "量化矩阵维度有误 " + stem);
            m.bits = int(w.shape.back() * 32 / cols);
            m.group = cols / int(s.shape.back());
            require((m.bits == 4 || m.bits == 8) && (m.group == 64 || m.group == 128) &&
                        w.shape == shape(cols * m.bits / 32),
                    "CUDA affine 权重布局有误 " + stem);
            m.scale = param(stem + ".scales", shape(cols / m.group));
            m.bias = param(stem + ".biases", shape(cols / m.group));
        }
        if (pack && ((m.bits == 4 && m.group == 64) || (m.bits == 8 && (m.group == 64 || m.group == 128))) &&
            (m.cols % 64 == 0)) {
            m = pack_mma(m, experts);
            if (!keep_raw)
                release_queue.push_back(stem);
        }
        if (expand && experts == 1 && !m.pw)
            m = expand_dense(m);
        return m;
    }
};

template <int Bits, bool Split = false>
__device__ __forceinline__ float dot(Matrix w, int row, const float *x) {
    constexpr int Values = 32 / Bits;
    const int lane = threadIdx.x & 31;
    float result = 0;
    int offset = row * w.cols;
    int step = Split ? blockDim.x : 32;
    for (int k = (Split ? threadIdx.x : lane) * Values; k < w.cols; k += step * Values) {
        int at = offset + k;
        if constexpr (Bits == 16) {
            auto a = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(w.packed)[at / 2]);
            result = fmaf(a.x, x[k], result);
            result = fmaf(a.y, x[k + 1], result);
        } else {
            u32 word = w.packed[at / Values];
            int group = at >> (w.group == 64 ? 6 : 7);
            float scale = float(w.scale[group]);
            float bias = float(w.bias[group]);
#pragma unroll
            for (int i = 0; i < Values; i += 4) {
                float4 input = *reinterpret_cast<const float4 *>(x + k + i);
                float values[4] = {input.x, input.y, input.z, input.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float a = float((word >> ((i + j) * Bits)) & ((1u << Bits) - 1u));
                    result = fmaf(fmaf(a, scale, bias), values[j], result);
                }
            }
        }
    }
    if constexpr (Split)
        return reduce(result);
    else
        return warp_sum(result);
}

template <int Bits> __global__ void gemv(Matrix w, const float *x, float *out) {
    int row = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (row >= w.rows)
        return;
    float value = dot<Bits>(w, row, x + blockIdx.x * w.cols);
    if (!(threadIdx.x & 31))
        out[blockIdx.x * w.rows + row] = value;
}

template <int Bits> __global__ void narrow(Matrix w, const float *x, float *out) {
    float value = dot<Bits, true>(w, blockIdx.y, x + blockIdx.x * w.cols);
    if (!threadIdx.x)
        out[blockIdx.x * w.rows + blockIdx.y] = value;
}

template <int Bits>
__global__ void mixer_input(Matrix low, Matrix gain, const float *x, float *out, float *gates) {
    int row = blockIdx.y;
    const float *input = x + blockIdx.x * Width;
    if (row < 256) {
        float value = dot<Bits, true>(low, row, input);
        if (!threadIdx.x)
            out[blockIdx.x * 256 + row] = silu(value * 0.25f);
    } else {
        float value = dot<Bits, true>(gain, row - 256, input);
        if (!threadIdx.x)
            gates[blockIdx.x * 4 + row - 256] = value;
    }
}

struct Projection {
    Matrix w;
    float *out;
    int blocks() const { return w.rows <= 256 ? w.rows : w.rows / 8; }
};

template <int Bits>
__global__ void project_four(const float *x, Projection p0, Projection p1, Projection p2, Projection p3,
                             int end0, int end1, int end2) {
    int at = blockIdx.y;
    Projection op = at < end0 ? p0 : (at < end1 ? p1 : (at < end2 ? p2 : p3));
    int block = at - (at < end0 ? 0 : (at < end1 ? end0 : (at < end2 ? end1 : end2)));
    auto *input = x + blockIdx.x * Hidden;
    auto *out = op.out + blockIdx.x * op.w.rows;
    if (op.w.rows <= 256) {
        float y = dot<Bits, true>(op.w, block, input);
        if (threadIdx.x == 0)
            out[block] = y;
    } else {
        int r = block * 8 + threadIdx.x / 32;
        float y = dot<Bits>(op.w, r, input);
        if (!(threadIdx.x & 31))
            out[r] = y;
    }
}

// 预打包 FP32 激活为双段 FP16 (22-bit 精度) 与每 16 维分段激活和 float4 gsum[g*8 + tok]。
__global__ void prepare_x_k16(const float * __restrict__ x, uint4 * __restrict__ xp,
                              float4 * __restrict__ gsum, int cols, int n) {
    int g = blockIdx.x;
    int s = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    float ls = 0.f;
    if (gid < n) {
        int k = (g << 6) + s * 16 + tid4 * 2;
        const float *xr = x + gid * cols;
        float2 v0 = *reinterpret_cast<const float2 *>(xr + k);
        float2 v1 = *reinterpret_cast<const float2 *>(xr + k + 8);
        ls = (v0.x + v0.y) + (v1.x + v1.y);
        xp[(g * 4 + s) * 32 + lane] = split_f16_pair(v0, v1);
    }
    ls += __shfl_xor_sync(0xffffffff, ls, 1);
    ls += __shfl_xor_sync(0xffffffff, ls, 2);
    if (gid < n && tid4 == 0)
        reinterpret_cast<float *>(gsum + g * 8 + gid)[s] = ls;
}

template <bool Stream>
__device__ __forceinline__ uint4 load_u4(const uint4 *p) {
    if constexpr (Stream)
        return __ldcs(p);
    else
        return __ldg(p);
}

template <bool Stream>
__device__ __forceinline__ uint2 load_u2(const uint2 *p) {
    if constexpr (Stream)
        return __ldcs(p);
    else
        return __ldg(p);
}

template <int Bits, bool StreamW = false>
__device__ __forceinline__ void k16_group_accum(const uint4 * __restrict__ w_tile,
                                                const uint2 * __restrict__ sb_tile,
                                                const uint4 * __restrict__ xp,
                                                const float4 * __restrict__ gsum, int g, int lane, int gid,
                                                int c0, int c1, int n, float d[4]) {
    uint2 sb = load_u2<StreamW>(sb_tile + g * 8 + gid);
    const uint4 *xg = xp + g * 128 + lane;
    bool active = gid < n;
    float dg[4] = {0.f, 0.f, 0.f, 0.f};
    if constexpr (Bits == 4) {
        uint4 wq = load_u4<StreamW>(w_tile + g * 32 + lane);
        auto step = [&](u32 wl, u32 wh, int s0, int s1, int off) {
            uint4 xb = active ? __ldg(xg + off) : make_uint4(0, 0, 0, 0);
            u32 a[4] = {decode4_f16(wl, s0), decode4_f16(wh, s0), decode4_f16(wl, s1),
                        decode4_f16(wh, s1)};
            u32 bhi[2] = {xb.x, xb.y}, blo[2] = {xb.z, xb.w};
            mma_m16n8k16_f16(dg, a, bhi, dg);
            mma_m16n8k16_f16(dg, a, blo, dg);
        };
        step(wq.x, wq.z, 0, 4, 0);
        step(wq.x, wq.z, 8, 12, 32);
        step(wq.y, wq.w, 0, 4, 64);
        step(wq.y, wq.w, 8, 12, 96);
    } else if constexpr (Bits == 9) {
        uint4 wlo = load_u4<StreamW>(w_tile + (g * 32 + lane) * 2 + 0);
        uint4 whi = load_u4<StreamW>(w_tile + (g * 32 + lane) * 2 + 1);
        auto step = [&](u32 wl, u32 wh, int off) {
            uint4 xb = active ? __ldg(xg + off) : make_uint4(0, 0, 0, 0);
            u32 a[4] = {decode_fp8_f16(wl, 0), decode_fp8_f16(wh, 0), decode_fp8_f16(wl, 16),
                        decode_fp8_f16(wh, 16)};
            u32 bhi[2] = {xb.x, xb.y}, blo[2] = {xb.z, xb.w};
            mma_m16n8k16_f16(dg, a, bhi, dg);
            mma_m16n8k16_f16(dg, a, blo, dg);
        };
        step(wlo.x, whi.x, 0);
        step(wlo.y, whi.y, 32);
        step(wlo.z, whi.z, 64);
        step(wlo.w, whi.w, 96);
        float2 sc = *reinterpret_cast<const float2 *>(&sb);
        float ls_x = sc.x * F16InvPackScale;
        float hs_x = sc.y * F16InvPackScale;
        d[0] = fmaf(ls_x, dg[0], d[0]);
        d[1] = fmaf(ls_x, dg[1], d[1]);
        d[2] = fmaf(hs_x, dg[2], d[2]);
        d[3] = fmaf(hs_x, dg[3], d[3]);
        return;
    } else {
        uint4 wlo = load_u4<StreamW>(w_tile + (g * 32 + lane) * 2 + 0);
        uint4 whi = load_u4<StreamW>(w_tile + (g * 32 + lane) * 2 + 1);
        auto step = [&](u32 wl, u32 wh, int off) {
            uint4 xb = active ? __ldg(xg + off) : make_uint4(0, 0, 0, 0);
            u32 a[4] = {decode8_f16(wl, 0), decode8_f16(wh, 0), decode8_f16(wl, 8), decode8_f16(wh, 8)};
            u32 bhi[2] = {xb.x, xb.y}, blo[2] = {xb.z, xb.w};
            mma_m16n8k16_f16(dg, a, bhi, dg);
            mma_m16n8k16_f16(dg, a, blo, dg);
        };
        step(wlo.x, whi.x, 0);
        step(wlo.y, whi.y, 32);
        step(wlo.z, whi.z, 64);
        step(wlo.w, whi.w, 96);
    }
    float2 lo_sb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb.x));
    float2 hi_sb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb.y));
    float sx0 = 0.f, sx1 = 0.f;
    if (c0 < n) {
        float4 s0 = __ldg(gsum + g * 8 + c0);
        sx0 = (s0.x + s0.y) + (s0.z + s0.w);
    }
    if (c1 < n) {
        float4 s1 = __ldg(gsum + g * 8 + c1);
        sx1 = (s1.x + s1.y) + (s1.z + s1.w);
    }
    float ls_x = lo_sb.x * F16InvPackScale;
    float hs_x = hi_sb.x * F16InvPackScale;
    d[0] = fmaf(ls_x, dg[0], fmaf(lo_sb.y, sx0, d[0]));
    d[1] = fmaf(ls_x, dg[1], fmaf(lo_sb.y, sx1, d[1]));
    d[2] = fmaf(hs_x, dg[2], fmaf(hi_sb.y, sx0, d[2]));
    d[3] = fmaf(hs_x, dg[3], fmaf(hi_sb.y, sx1, d[3]));
}

template <int Warps, int Bits, bool StreamW = false>
__device__ __forceinline__ void mma_k16_exec_mapped(const uint4 * __restrict__ pw,
                                                    const uint2 * __restrict__ psb,
                                                    const uint4 * __restrict__ xp,
                                                    const float4 * __restrict__ gsum,
                                                    float * __restrict__ out, int w_tile_m, int out_tile_m,
                                                    int rows, int cols, int n, int out_stride = 0) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int k_groups = cols >> 6;
    const uint4 *w_tile = pw + size_t(w_tile_m) * k_groups * (Bits == 4 ? 32 : 64);
    const uint2 *sb_tile = psb + size_t(w_tile_m) * k_groups * 8;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    for (int g = warp; g < k_groups; g += Warps) {
        k16_group_accum<Bits, StreamW>(w_tile, sb_tile, xp, gsum, g, lane, gid, c0, c1, n, d);
    }
    if constexpr (Warps > 1) {
        __shared__ float smem[Warps][32][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            smem[warp][lane][i] = d[i];
        __syncthreads();
        if (warp != 0)
            return;
#pragma unroll
        for (int w = 1; w < Warps; ++w)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                d[i] += smem[w][lane][i];
    }
    int stride = out_stride ? out_stride : rows;
    int r_lo = out_tile_m * 16 + gid, r_hi = r_lo + 8;
    if (r_lo < rows) {
        if (c0 < n)
            out[size_t(c0) * stride + r_lo] = d[0];
        if (c1 < n)
            out[size_t(c1) * stride + r_lo] = d[1];
    }
    if (r_hi < rows) {
        if (c0 < n)
            out[size_t(c0) * stride + r_hi] = d[2];
        if (c1 < n)
            out[size_t(c1) * stride + r_hi] = d[3];
    }
}

template <int Warps, int Bits, bool StreamW = false>
__device__ __forceinline__ void mma_k16_exec(const uint4 * __restrict__ pw,
                                             const uint2 * __restrict__ psb,
                                             const uint4 * __restrict__ xp,
                                             const float4 * __restrict__ gsum, float * __restrict__ out,
                                             int tile_m, int rows, int cols, int n, int out_stride = 0) {
    mma_k16_exec_mapped<Warps, Bits, StreamW>(pw, psb, xp, gsum, out, tile_m, tile_m, rows, cols, n,
                                              out_stride);
}

template <int Warps, int Bits, bool StreamW = false>
__global__ void gemv_k16(Matrix w, const uint4 * __restrict__ xp, const float4 * __restrict__ gsum,
                         float * __restrict__ out, int n, int row_limit) {
    pdl_wait();
    mma_k16_exec<Warps, Bits, StreamW>(w.pw, w.psb, xp, gsum, out, blockIdx.x, row_limit, w.cols, n);
    pdl_signal();
}

template <int Warps, int Bits, bool StreamW = false>
__global__ void gemv_k16_strided(Matrix w, const uint4 * __restrict__ xp, const float4 * __restrict__ gsum,
                                 float * __restrict__ out, int n, int row_limit, int out_stride) {
    pdl_wait();
    mma_k16_exec<Warps, Bits, StreamW>(w.pw, w.psb, xp, gsum, out, blockIdx.x, row_limit, w.cols, n,
                                       out_stride);
    pdl_signal();
}

// 非连续 8K 稀疏词表页投影：按 p->draft_pages[] 映射物理页，省去空白语种区间的 lm_head 读入。
template <int Warps, int Bits, bool StreamW = false>
__global__ void gemv_k16_pages(const Params * __restrict__ p, Matrix w, const uint4 * __restrict__ xp,
                               const float4 * __restrict__ gsum, float * __restrict__ out, int n,
                               int row_limit, int out_stride) {
    int out_tile = blockIdx.x;
    int pg = int(p->draft_pages[out_tile >> 9]);
    int w_tile = (pg << 9) + (out_tile & 511);
    pdl_wait();
    mma_k16_exec_mapped<Warps, Bits, StreamW>(w.pw, w.psb, xp, gsum, out, w_tile, out_tile, row_limit,
                                              w.cols, n, out_stride);
    pdl_signal();
}

template <int Warps, int Bits, bool StreamW = false>
__global__ void project_four_k16(const uint4 * __restrict__ xp, const float4 * __restrict__ gsum,
                                 Projection p0, Projection p1, Projection p2, Projection p3, int end0,
                                 int end1, int end2, int n) {
    int at = blockIdx.x;
    Projection op = at < end0 ? p0 : (at < end1 ? p1 : (at < end2 ? p2 : p3));
    int tile_m = at - (at < end0 ? 0 : (at < end1 ? end0 : (at < end2 ? end1 : end2)));
    pdl_wait();
    mma_k16_exec<Warps, Bits, StreamW>(op.w.pw, op.w.psb, xp, gsum, op.out, tile_m, op.w.rows, op.w.cols, n);
    pdl_signal();
}

// 跨块 Split-K m16n8k16（Splits=8, Warps=4 跑满 4096 warps / 188 SM，由下游 rms_pack_short<8> 归约）。
template <int Splits, int Warps, int Bits, bool StreamW = false>
__global__ void gemv_k16_splitk(Matrix w, const uint4 * __restrict__ xp, const float4 * __restrict__ gsum,
                                float * __restrict__ partial, int n) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int split = blockIdx.y;
    int k_groups = w.cols >> 6;
    int g_per = k_groups / Splits;
    int g0 = split * g_per;
    int g1 = g0 + g_per;
    const uint4 *w_tile = w.pw + size_t(tile_m) * k_groups * (Bits == 8 ? 64 : 32);
    const uint2 *sb_tile = w.psb + size_t(tile_m) * k_groups * 8;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    pdl_wait();
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    for (int g = g0 + warp; g < g1; g += Warps) {
        k16_group_accum<Bits, StreamW>(w_tile, sb_tile, xp, gsum, g, lane, gid, c0, c1, n, d);
    }
    if constexpr (Warps > 1) {
        __shared__ float smem[Warps][32][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            smem[warp][lane][i] = d[i];
        __syncthreads();
        if (warp != 0)
            return;
#pragma unroll
        for (int w = 1; w < Warps; ++w)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                d[i] += smem[w][lane][i];
    }
    int r_lo = tile_m * 16 + gid, r_hi = r_lo + 8;
    float *dst = partial + size_t(split) * n * w.rows;
    if (r_lo < w.rows) {
        if (c0 < n)
            dst[c0 * w.rows + r_lo] = d[0];
        if (c1 < n)
            dst[c1 * w.rows + r_lo] = d[1];
    }
    if (r_hi < w.rows) {
        if (c0 < n)
            dst[c0 * w.rows + r_hi] = d[2];
        if (c1 < n)
            dst[c1 * w.rows + r_hi] = d[3];
    }
    pdl_signal();
}

// 批量双段 FP16 激活打包（支持任意 n <= 4096，按 8-token 块排布，nb=0 与短批次 xp 布局完全一致）。
__global__ void prepare_x_k16_batch(const float * __restrict__ x, uint4 * __restrict__ xp,
                                    float4 * __restrict__ gsum, int cols, int n) {
    int g = blockIdx.x;
    int nb = blockIdx.y;
    int k_groups = cols >> 6;
    int s = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tok = nb * 8 + gid;
    float ls = 0.f;
    size_t blk = size_t(nb) * k_groups + g;
    if (tok < n) {
        int k = (g << 6) + s * 16 + tid4 * 2;
        const float *xr = x + size_t(tok) * cols;
        float2 v0 = *reinterpret_cast<const float2 *>(xr + k);
        float2 v1 = *reinterpret_cast<const float2 *>(xr + k + 8);
        ls = (v0.x + v0.y) + (v1.x + v1.y);
        xp[(blk * 4 + s) * 32 + lane] = split_f16_pair(v0, v1);
    } else {
        xp[(blk * 4 + s) * 32 + lane] = make_uint4(0, 0, 0, 0);
    }
    ls += __shfl_xor_sync(0xffffffff, ls, 1);
    ls += __shfl_xor_sync(0xffffffff, ls, 2);
    if (tid4 == 0)
        reinterpret_cast<float *>(gsum + blk * 8 + gid)[s] = ls;
}

// 4/8-bit 打包权重 Tensor Core 批量 GEMM（每块一次读权复用 MT*8 个 token，兼顾高并发解码与长上下文预填充）。
template <int Warps, int Bits, int MT, bool StreamW = false>
__global__ void gemm_k16_batch(Matrix w, const uint4 * __restrict__ xp, const float4 * __restrict__ gsum,
                               float * __restrict__ out, int n) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int nb0 = blockIdx.y * MT;
    int mt_cnt = min(MT, (n - nb0 * 8 + 7) / 8);
    if (mt_cnt <= 0)
        return;
    int k_groups = w.cols >> 6;
    const uint4 *w_tile = w.pw + size_t(tile_m) * k_groups * (Bits == 4 ? 32 : 64);
    const uint2 *sb_tile = w.psb + size_t(tile_m) * k_groups * 8;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    float d[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.f;

    for (int g = warp; g < k_groups; g += Warps) {
        uint2 sb = load_u2<StreamW>(sb_tile + g * 8 + gid);
        float dg[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            dg[mt][0] = dg[mt][1] = dg[mt][2] = dg[mt][3] = 0.f;
        if constexpr (Bits == 4) {
            uint4 wq = load_u4<StreamW>(w_tile + g * 32 + lane);
            auto step = [&](u32 wl, u32 wh, int s0, int s1, int off) {
                u32 a[4] = {decode4_f16(wl, s0), decode4_f16(wh, s0), decode4_f16(wl, s1),
                            decode4_f16(wh, s1)};
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (mt < mt_cnt) {
                        size_t blk = size_t(nb0 + mt) * k_groups + g;
                        uint4 xb = __ldg(xp + blk * 128 + off + lane);
                        u32 bhi[2] = {xb.x, xb.y}, blo[2] = {xb.z, xb.w};
                        mma_m16n8k16_f16(dg[mt], a, bhi, dg[mt]);
                        mma_m16n8k16_f16(dg[mt], a, blo, dg[mt]);
                    }
                }
            };
            step(wq.x, wq.z, 0, 4, 0);
            step(wq.x, wq.z, 8, 12, 32);
            step(wq.y, wq.w, 0, 4, 64);
            step(wq.y, wq.w, 8, 12, 96);
        } else if constexpr (Bits == 9) {
            uint4 wlo = load_u4<StreamW>(w_tile + (g * 32 + lane) * 2 + 0);
            uint4 whi = load_u4<StreamW>(w_tile + (g * 32 + lane) * 2 + 1);
            auto step = [&](u32 wl, u32 wh, int off) {
                u32 a[4] = {decode_fp8_f16(wl, 0), decode_fp8_f16(wh, 0), decode_fp8_f16(wl, 16),
                            decode_fp8_f16(wh, 16)};
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (mt < mt_cnt) {
                        size_t blk = size_t(nb0 + mt) * k_groups + g;
                        uint4 xb = __ldg(xp + blk * 128 + off + lane);
                        u32 bhi[2] = {xb.x, xb.y}, blo[2] = {xb.z, xb.w};
                        mma_m16n8k16_f16(dg[mt], a, bhi, dg[mt]);
                        mma_m16n8k16_f16(dg[mt], a, blo, dg[mt]);
                    }
                }
            };
            step(wlo.x, whi.x, 0);
            step(wlo.y, whi.y, 32);
            step(wlo.z, whi.z, 64);
            step(wlo.w, whi.w, 96);
            float2 sc = *reinterpret_cast<const float2 *>(&sb);
            float ls_x = sc.x * F16InvPackScale;
            float hs_x = sc.y * F16InvPackScale;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (mt < mt_cnt) {
                    d[mt][0] = fmaf(ls_x, dg[mt][0], d[mt][0]);
                    d[mt][1] = fmaf(ls_x, dg[mt][1], d[mt][1]);
                    d[mt][2] = fmaf(hs_x, dg[mt][2], d[mt][2]);
                    d[mt][3] = fmaf(hs_x, dg[mt][3], d[mt][3]);
                }
            }
            continue;
        } else {
            uint4 wlo = load_u4<StreamW>(w_tile + (g * 32 + lane) * 2 + 0);
            uint4 whi = load_u4<StreamW>(w_tile + (g * 32 + lane) * 2 + 1);
            auto step = [&](u32 wl, u32 wh, int off) {
                u32 a[4] = {decode8_f16(wl, 0), decode8_f16(wh, 0), decode8_f16(wl, 8),
                            decode8_f16(wh, 8)};
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (mt < mt_cnt) {
                        size_t blk = size_t(nb0 + mt) * k_groups + g;
                        uint4 xb = __ldg(xp + blk * 128 + off + lane);
                        u32 bhi[2] = {xb.x, xb.y}, blo[2] = {xb.z, xb.w};
                        mma_m16n8k16_f16(dg[mt], a, bhi, dg[mt]);
                        mma_m16n8k16_f16(dg[mt], a, blo, dg[mt]);
                    }
                }
            };
            step(wlo.x, whi.x, 0);
            step(wlo.y, whi.y, 32);
            step(wlo.z, whi.z, 64);
            step(wlo.w, whi.w, 96);
        }
        float2 lo_sb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb.x));
        float2 hi_sb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb.y));
        float ls_x = lo_sb.x * F16InvPackScale;
        float hs_x = hi_sb.x * F16InvPackScale;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if (mt < mt_cnt) {
                size_t blk = size_t(nb0 + mt) * k_groups + g;
                float4 s0 = __ldg(gsum + blk * 8 + c0);
                float4 s1 = __ldg(gsum + blk * 8 + c1);
                float sx0 = (s0.x + s0.y) + (s0.z + s0.w);
                float sx1 = (s1.x + s1.y) + (s1.z + s1.w);
                d[mt][0] = fmaf(ls_x, dg[mt][0], fmaf(lo_sb.y, sx0, d[mt][0]));
                d[mt][1] = fmaf(ls_x, dg[mt][1], fmaf(lo_sb.y, sx1, d[mt][1]));
                d[mt][2] = fmaf(hs_x, dg[mt][2], fmaf(hi_sb.y, sx0, d[mt][2]));
                d[mt][3] = fmaf(hs_x, dg[mt][3], fmaf(hi_sb.y, sx1, d[mt][3]));
            }
        }
    }
    if constexpr (Warps > 1) {
        __shared__ float smem[Warps][32][MT * 4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                smem[warp][lane][mt * 4 + i] = d[mt][i];
        __syncthreads();
        if (warp != 0)
            return;
#pragma unroll
        for (int ww = 1; ww < Warps; ++ww)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    d[mt][i] += smem[ww][lane][mt * 4 + i];
    }
    int r_lo = tile_m * 16 + gid, r_hi = r_lo + 8;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt < mt_cnt) {
            int tok0 = (nb0 + mt) * 8 + c0;
            int tok1 = (nb0 + mt) * 8 + c1;
            if (r_lo < w.rows) {
                if (tok0 < n)
                    out[size_t(tok0) * w.rows + r_lo] = d[mt][0];
                if (tok1 < n)
                    out[size_t(tok1) * w.rows + r_lo] = d[mt][1];
            }
            if (r_hi < w.rows) {
                if (tok0 < n)
                    out[size_t(tok0) * w.rows + r_hi] = d[mt][2];
                if (tok1 < n)
                    out[size_t(tok1) * w.rows + r_hi] = d[mt][3];
            }
        }
    }
}

// 单步专化 128-bit 向量化原生 BF16 GEMV（零数组溢出 + 2x 循环展开，打满 Blackwell GDDR7 持续带宽）。
__global__ void gemv_bf16_n1(const bf16 * __restrict__ w, const float * __restrict__ x,
                             float * __restrict__ out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= rows)
        return;
    const uint4 *w_row = reinterpret_cast<const uint4 *>(w + size_t(row) * cols);
    int vecs = cols >> 3;
    float acc = 0.f;
    for (int v = lane; v < vecs; v += 32) {
        uint4 wv = __ldcs(w_row + v);
        float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.x));
        float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.y));
        float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.z));
        float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.w));
        const float *xt = x + (v << 3);
        float4 x0 = __ldg(reinterpret_cast<const float4 *>(xt));
        float4 x1 = __ldg(reinterpret_cast<const float4 *>(xt + 4));
        acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc))));
        acc = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc))));
    }
    float sum = warp_sum(acc);
    if (lane == 0)
        out[row] = sum;
}

// 128-bit 向量化原生 BF16 GEMV（零 FP32 权重展开，带宽打满 Blackwell GDDR7，支持 1..DraftWidth 批解码）。
__global__ void gemv_bf16_vec(const bf16 * __restrict__ w, const float * __restrict__ x,
                              float * __restrict__ out, int rows, int cols, int n) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= rows)
        return;
    const uint4 *w_row = reinterpret_cast<const uint4 *>(w + size_t(row) * cols);
    int vecs = cols >> 3;
    float acc[DraftWidth];
#pragma unroll
    for (int t = 0; t < DraftWidth; ++t)
        acc[t] = 0.f;
    for (int v = lane; v < vecs; v += 32) {
        uint4 wv = __ldcs(w_row + v);
        float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.x));
        float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.y));
        float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.z));
        float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.w));
        int k = v << 3;
        for (int t = 0; t < n; ++t) {
            const float *xt = x + size_t(t) * cols + k;
            float4 x0 = __ldg(reinterpret_cast<const float4 *>(xt));
            float4 x1 = __ldg(reinterpret_cast<const float4 *>(xt + 4));
            acc[t] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[t]))));
            acc[t] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[t]))));
        }
    }
    for (int t = 0; t < n; ++t) {
        float sum = warp_sum(acc[t]);
        if (lane == 0)
            out[size_t(t) * rows + row] = sum;
    }
}

// Blackwell 原生 W8A8 FP8 激活逐 64 元动态量化打包（匹配 mma.m16n8k32.e4m3，每块仅 32 uint4 = 512B）。
__global__ void prepare_x_fp8_k32_batch(const float * __restrict__ x, uint4 * __restrict__ xp,
                                        float * __restrict__ x_scales, int cols, int n) {
    int g = blockIdx.x;
    int nb = blockIdx.y;
    int k_groups = cols >> 6;
    int lane = threadIdx.x;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tok = nb * 8 + gid;
    size_t blk = size_t(nb) * k_groups + g;
    float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 v1 = v0, v2 = v0, v3 = v0;
    float am = 0.f;
    if (tok < n) {
        const float *xr = x + size_t(tok) * cols + (g << 6) + tid4 * 4;
        v0 = *reinterpret_cast<const float4 *>(xr);
        v1 = *reinterpret_cast<const float4 *>(xr + 16);
        v2 = *reinterpret_cast<const float4 *>(xr + 32);
        v3 = *reinterpret_cast<const float4 *>(xr + 48);
        auto fm4 = [](float4 v) {
            return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        };
        am = fmaxf(fmaxf(fm4(v0), fm4(v1)), fmaxf(fm4(v2), fm4(v3)));
    }
    am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 2));
    float sc = am > 0.f ? (am * (1.f / 448.f)) : 1.f;
    float inv = am > 0.f ? (448.f / am) : 0.f;
    auto pack_f4 = [&](float4 v) -> u32 {
        uint16_t lo = float2_to_fp8x2(v.x * inv, v.y * inv);
        uint16_t hi = float2_to_fp8x2(v.z * inv, v.w * inv);
        return u32(lo) | (u32(hi) << 16);
    };
    xp[blk * 32 + lane] = make_uint4(pack_f4(v0), pack_f4(v1), pack_f4(v2), pack_f4(v3));
    if (tid4 == 0)
        x_scales[blk * 8 + gid] = sc;
}

// Blackwell 原生 W8A8 FP8 Tensor Core GEMM（mma.sync.aligned.m16n8k32.e4m3，算力 2x FP16 MMA）。
template <int Warps, int MT, bool StreamW = false>
__global__ void gemm_fp8_w8a8_k32(Matrix w, const uint4 * __restrict__ xp,
                                  const float * __restrict__ x_scales, float * __restrict__ out, int n) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int nb0 = blockIdx.y * MT;
    int mt_cnt = min(MT, (n - nb0 * 8 + 7) / 8);
    if (mt_cnt <= 0)
        return;
    int k_groups = w.cols >> 6;
    const uint4 *w_tile = w.pw + size_t(tile_m) * k_groups * 64;
    const uint2 *sb_tile = w.psb + size_t(tile_m) * k_groups * 8;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    float d[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.f;

    for (int g = warp; g < k_groups; g += Warps) {
        uint4 wlo = load_u4<StreamW>(w_tile + (g * 32 + lane) * 2 + 0);
        uint4 whi = load_u4<StreamW>(w_tile + (g * 32 + lane) * 2 + 1);
        uint2 sb = load_u2<StreamW>(sb_tile + g * 8 + gid);
        float2 wsc = *reinterpret_cast<const float2 *>(&sb);
        u32 a0[4] = {wlo.x, whi.x, wlo.y, whi.y};
        u32 a1[4] = {wlo.z, whi.z, wlo.w, whi.w};
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if (mt < mt_cnt) {
                size_t blk = size_t(nb0 + mt) * k_groups + g;
                uint4 xb = __ldg(xp + blk * 32 + lane);
                u32 b0[2] = {xb.x, xb.y}, b1[2] = {xb.z, xb.w};
                float dg[4] = {0.f, 0.f, 0.f, 0.f};
                mma_m16n8k32_e4m3(dg, a0, b0, dg);
                mma_m16n8k32_e4m3(dg, a1, b1, dg);
                float xsc0 = __ldg(x_scales + blk * 8 + c0);
                float xsc1 = __ldg(x_scales + blk * 8 + c1);
                d[mt][0] = fmaf(wsc.x * xsc0, dg[0], d[mt][0]);
                d[mt][1] = fmaf(wsc.x * xsc1, dg[1], d[mt][1]);
                d[mt][2] = fmaf(wsc.y * xsc0, dg[2], d[mt][2]);
                d[mt][3] = fmaf(wsc.y * xsc1, dg[3], d[mt][3]);
            }
        }
    }
    if constexpr (Warps > 1) {
        __shared__ float smem[Warps][32][MT * 4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                smem[warp][lane][mt * 4 + i] = d[mt][i];
        __syncthreads();
        if (warp != 0)
            return;
#pragma unroll
        for (int ww = 1; ww < Warps; ++ww)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    d[mt][i] += smem[ww][lane][mt * 4 + i];
    }
    int r_lo = tile_m * 16 + gid, r_hi = r_lo + 8;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt < mt_cnt) {
            int tok0 = (nb0 + mt) * 8 + c0;
            int tok1 = (nb0 + mt) * 8 + c1;
            if (r_lo < w.rows) {
                if (tok0 < n)
                    out[size_t(tok0) * w.rows + r_lo] = d[mt][0];
                if (tok1 < n)
                    out[size_t(tok1) * w.rows + r_lo] = d[mt][1];
            }
            if (r_hi < w.rows) {
                if (tok0 < n)
                    out[size_t(tok0) * w.rows + r_hi] = d[mt][2];
                if (tok1 < n)
                    out[size_t(tok1) * w.rows + r_hi] = d[mt][3];
            }
        }
    }
}

// 单步专化 W8A16 FP8 GEMV（Warps=8，零数组寄存器溢出，__ldcs 冷权流式直读吃满 1.79 TB/s GDDR7）。
template <int Warps>
__global__ void gemv_fp8_n1(Matrix w, const float * __restrict__ x, float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int k_groups = w.cols >> 6;
    const uint4 *w_tile = w.pw + size_t(tile_m) * k_groups * 64;
    const uint2 *sb_tile = w.psb + size_t(tile_m) * k_groups * 8;
    float acc_lo = 0.f, acc_hi = 0.f;

    auto dot_u32 = [](u32 word, float4 xv) -> float {
        u32 h0 = decode_fp8_f16(word, 0);
        u32 h1 = decode_fp8_f16(word, 16);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h1));
        return fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, f1.y * xv.w)));
    };
    for (int g = warp; g < k_groups; g += Warps) {
        uint4 wlo = __ldcs(w_tile + (g * 32 + lane) * 2 + 0);
        uint4 whi = __ldcs(w_tile + (g * 32 + lane) * 2 + 1);
        uint2 sb = __ldcs(sb_tile + g * 8 + gid);
        float2 sc = *reinterpret_cast<const float2 *>(&sb);
        const float *xt = x + (g << 6) + tid4 * 4;
        float4 x0 = __ldg(reinterpret_cast<const float4 *>(xt));
        float4 x1 = __ldg(reinterpret_cast<const float4 *>(xt + 16));
        float4 x2 = __ldg(reinterpret_cast<const float4 *>(xt + 32));
        float4 x3 = __ldg(reinterpret_cast<const float4 *>(xt + 48));
        float sl = (dot_u32(wlo.x, x0) + dot_u32(wlo.y, x1)) +
                   (dot_u32(wlo.z, x2) + dot_u32(wlo.w, x3));
        float sh = (dot_u32(whi.x, x0) + dot_u32(whi.y, x1)) +
                   (dot_u32(whi.z, x2) + dot_u32(whi.w, x3));
        acc_lo = fmaf(sc.x, sl, acc_lo);
        acc_hi = fmaf(sc.y, sh, acc_hi);
    }
    acc_lo += __shfl_xor_sync(0xffffffff, acc_lo, 1);
    acc_lo += __shfl_xor_sync(0xffffffff, acc_lo, 2);
    acc_hi += __shfl_xor_sync(0xffffffff, acc_hi, 1);
    acc_hi += __shfl_xor_sync(0xffffffff, acc_hi, 2);
    __shared__ float smem[Warps][16];
    if (tid4 == 0) {
        smem[warp][gid] = acc_lo;
        smem[warp][gid + 8] = acc_hi;
    }
    __syncthreads();
    if (warp == 0 && lane < 16) {
        int r = tile_m * 16 + lane;
        if (r < w.rows) {
            float sum = 0.f;
#pragma unroll
            for (int ww = 0; ww < Warps; ++ww)
                sum += smem[ww][lane];
            out[r] = sum;
        }
    }
}

// 单步专化 NVFP4 (E2M1 + UE4M3 block-16) 带宽饱和 GEMV（Warps=8，纯寄存器解码 + 零激活打包）。
template <int Warps>
__global__ void gemv_nvfp4_n1(Matrix w, const float * __restrict__ x, float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int k_groups = w.cols >> 6;
    const uint4 *w_tile = w.pw + size_t(tile_m) * k_groups * 32;
    const uint2 *sb_tile = w.psb + size_t(tile_m) * k_groups * 32;
    float acc_lo = 0.f, acc_hi = 0.f;
    int t2 = tid4 * 2;

    auto dot2 = [](u32 q_f16x2, float2 xv) -> float {
        float2 q = __half22float2(*reinterpret_cast<const __half2 *>(&q_f16x2));
        return fmaf(q.x, xv.x, q.y * xv.y);
    };
    for (int g = warp; g < k_groups; g += Warps) {
        uint4 wq = __ldcs(w_tile + g * 32 + lane);
        const float *xg = x + (g << 6) + t2;
        auto sub = [&](u32 wl, u32 wh, int s0, int s1, int k_off, int sb_idx) {
            float2 x0 = __ldg(reinterpret_cast<const float2 *>(xg + k_off));
            float2 x1 = __ldg(reinterpret_cast<const float2 *>(xg + k_off + 8));
            float sl = dot2(decode_e2m1_f16(wl, s0), x0) + dot2(decode_e2m1_f16(wl, s1), x1);
            float sh = dot2(decode_e2m1_f16(wh, s0), x0) + dot2(decode_e2m1_f16(wh, s1), x1);
            uint2 sb = __ldcs(sb_tile + (g * 8 + gid) * 4 + sb_idx);
            float2 sc = *reinterpret_cast<const float2 *>(&sb);
            acc_lo = fmaf(sc.x, sl, acc_lo);
            acc_hi = fmaf(sc.y, sh, acc_hi);
        };
        sub(wq.x, wq.z, 0, 4, 0, 0);
        sub(wq.x, wq.z, 8, 12, 16, 1);
        sub(wq.y, wq.w, 0, 4, 32, 2);
        sub(wq.y, wq.w, 8, 12, 48, 3);
    }
    acc_lo += __shfl_xor_sync(0xffffffff, acc_lo, 1);
    acc_lo += __shfl_xor_sync(0xffffffff, acc_lo, 2);
    acc_hi += __shfl_xor_sync(0xffffffff, acc_hi, 1);
    acc_hi += __shfl_xor_sync(0xffffffff, acc_hi, 2);
    __shared__ float smem[Warps][16];
    if (tid4 == 0) {
        smem[warp][gid] = acc_lo;
        smem[warp][gid + 8] = acc_hi;
    }
    __syncthreads();
    if (warp == 0 && lane < 16) {
        int r = tile_m * 16 + lane;
        if (r < w.rows) {
            float sum = 0.f;
#pragma unroll
            for (int ww = 0; ww < Warps; ++ww)
                sum += smem[ww][lane];
            out[r] = sum;
        }
    }
}

// 单步专化 GGUF G32 (Q4_0/Q4_K bits=6, Q8_0 bits=7) 带宽饱和 GEMV（Warps=8，零激活打包，__ldcs 吃满 GDDR7）。
template <int Warps, bool Bits4>
__global__ void gemv_g32_n1(Matrix w, const float * __restrict__ x, float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int k_groups = w.cols >> 6;
    const uint4 *w_tile = w.pw + size_t(tile_m) * k_groups * (Bits4 ? 32 : 64);
    const uint2 *sb_tile = w.psb + size_t(tile_m) * k_groups * 16;
    float acc_lo = 0.f, acc_hi = 0.f;
    int t2 = tid4 * 2;

    auto dot2 = [](u32 q_f16x2, float2 xv) -> float {
        float2 q = __half22float2(*reinterpret_cast<const __half2 *>(&q_f16x2));
        return fmaf(q.x, xv.x, q.y * xv.y);
    };
    for (int g = warp; g < k_groups; g += Warps) {
        const float *xg = x + (g << 6) + t2;
        float2 x0 = __ldg(reinterpret_cast<const float2 *>(xg + 0));
        float2 x1 = __ldg(reinterpret_cast<const float2 *>(xg + 8));
        float2 x2 = __ldg(reinterpret_cast<const float2 *>(xg + 16));
        float2 x3 = __ldg(reinterpret_cast<const float2 *>(xg + 24));
        float2 x4 = __ldg(reinterpret_cast<const float2 *>(xg + 32));
        float2 x5 = __ldg(reinterpret_cast<const float2 *>(xg + 40));
        float2 x6 = __ldg(reinterpret_cast<const float2 *>(xg + 48));
        float2 x7 = __ldg(reinterpret_cast<const float2 *>(xg + 56));
        float sx0 = ((x0.x + x0.y) + (x1.x + x1.y)) + ((x2.x + x2.y) + (x3.x + x3.y));
        float sx1 = ((x4.x + x4.y) + (x5.x + x5.y)) + ((x6.x + x6.y) + (x7.x + x7.y));
        float ql0, qh0, ql1, qh1;
        if constexpr (Bits4) {
            uint4 wq = __ldcs(w_tile + g * 32 + lane);
            ql0 = (dot2(decode4_f16(wq.x, 0), x0) + dot2(decode4_f16(wq.x, 4), x1)) +
                  (dot2(decode4_f16(wq.x, 8), x2) + dot2(decode4_f16(wq.x, 12), x3));
            qh0 = (dot2(decode4_f16(wq.z, 0), x0) + dot2(decode4_f16(wq.z, 4), x1)) +
                  (dot2(decode4_f16(wq.z, 8), x2) + dot2(decode4_f16(wq.z, 12), x3));
            ql1 = (dot2(decode4_f16(wq.y, 0), x4) + dot2(decode4_f16(wq.y, 4), x5)) +
                  (dot2(decode4_f16(wq.y, 8), x6) + dot2(decode4_f16(wq.y, 12), x7));
            qh1 = (dot2(decode4_f16(wq.w, 0), x4) + dot2(decode4_f16(wq.w, 4), x5)) +
                  (dot2(decode4_f16(wq.w, 8), x6) + dot2(decode4_f16(wq.w, 12), x7));
        } else {
            uint4 wlo = __ldcs(w_tile + (g * 32 + lane) * 2 + 0);
            uint4 whi = __ldcs(w_tile + (g * 32 + lane) * 2 + 1);
            ql0 = (dot2(decode8_f16(wlo.x, 0), x0) + dot2(decode8_f16(wlo.x, 8), x1)) +
                  (dot2(decode8_f16(wlo.y, 0), x2) + dot2(decode8_f16(wlo.y, 8), x3));
            qh0 = (dot2(decode8_f16(whi.x, 0), x0) + dot2(decode8_f16(whi.x, 8), x1)) +
                  (dot2(decode8_f16(whi.y, 0), x2) + dot2(decode8_f16(whi.y, 8), x3));
            ql1 = (dot2(decode8_f16(wlo.z, 0), x4) + dot2(decode8_f16(wlo.z, 8), x5)) +
                  (dot2(decode8_f16(wlo.w, 0), x6) + dot2(decode8_f16(wlo.w, 8), x7));
            qh1 = (dot2(decode8_f16(whi.z, 0), x4) + dot2(decode8_f16(whi.z, 8), x5)) +
                  (dot2(decode8_f16(whi.w, 0), x6) + dot2(decode8_f16(whi.w, 8), x7));
        }
        uint2 sb0 = __ldcs(sb_tile + (g * 8 + gid) * 2 + 0);
        uint2 sb1 = __ldcs(sb_tile + (g * 8 + gid) * 2 + 1);
        float2 lo0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb0.x));
        float2 hi0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb0.y));
        float2 lo1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb1.x));
        float2 hi1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb1.y));
        acc_lo = fmaf(lo0.x, ql0, fmaf(lo0.y, sx0, fmaf(lo1.x, ql1, fmaf(lo1.y, sx1, acc_lo))));
        acc_hi = fmaf(hi0.x, qh0, fmaf(hi0.y, sx0, fmaf(hi1.x, qh1, fmaf(hi1.y, sx1, acc_hi))));
    }
    acc_lo += __shfl_xor_sync(0xffffffff, acc_lo, 1);
    acc_lo += __shfl_xor_sync(0xffffffff, acc_lo, 2);
    acc_hi += __shfl_xor_sync(0xffffffff, acc_hi, 1);
    acc_hi += __shfl_xor_sync(0xffffffff, acc_hi, 2);
    __shared__ float smem[Warps][16];
    if (tid4 == 0) {
        smem[warp][gid] = acc_lo;
        smem[warp][gid + 8] = acc_hi;
    }
    __syncthreads();
    if (warp == 0 && lane < 16) {
        int r = tile_m * 16 + lane;
        if (r < w.rows) {
            float sum = 0.f;
#pragma unroll
            for (int ww = 0; ww < Warps; ++ww)
                sum += smem[ww][lane];
            out[r] = sum;
        }
    }
}

// 精确 W8A16 FP8 解码 GEMV（直读 m16n8k32 权重 + 单指令 cvt.rn.f16x2.e4m3x2，零激活量化误差，吃满 GDDR7 带宽）。
template <int Warps, bool StreamW = false>
__global__ void gemv_fp8_w8a16_k32(Matrix w, const float * __restrict__ x, float * __restrict__ out,
                                   int n) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int k_groups = w.cols >> 6;
    const uint4 *w_tile = w.pw + size_t(tile_m) * k_groups * 64;
    const uint2 *sb_tile = w.psb + size_t(tile_m) * k_groups * 8;
    float acc_lo[DraftWidth] = {}, acc_hi[DraftWidth] = {};

    auto dot_u32 = [](u32 word, float4 xv) -> float {
        u32 h0 = decode_fp8_f16(word, 0);
        u32 h1 = decode_fp8_f16(word, 16);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h1));
        return fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, f1.y * xv.w)));
    };
    for (int g = warp; g < k_groups; g += Warps) {
        uint4 wlo = load_u4<StreamW>(w_tile + (g * 32 + lane) * 2 + 0);
        uint4 whi = load_u4<StreamW>(w_tile + (g * 32 + lane) * 2 + 1);
        uint2 sb = load_u2<StreamW>(sb_tile + g * 8 + gid);
        float2 sc = *reinterpret_cast<const float2 *>(&sb);
        int k0 = (g << 6) + tid4 * 4;
        for (int t = 0; t < n; ++t) {
            const float *xt = x + size_t(t) * w.cols + k0;
            float4 x0 = __ldg(reinterpret_cast<const float4 *>(xt));
            float4 x1 = __ldg(reinterpret_cast<const float4 *>(xt + 16));
            float4 x2 = __ldg(reinterpret_cast<const float4 *>(xt + 32));
            float4 x3 = __ldg(reinterpret_cast<const float4 *>(xt + 48));
            float sl = (dot_u32(wlo.x, x0) + dot_u32(wlo.y, x1)) +
                       (dot_u32(wlo.z, x2) + dot_u32(wlo.w, x3));
            float sh = (dot_u32(whi.x, x0) + dot_u32(whi.y, x1)) +
                       (dot_u32(whi.z, x2) + dot_u32(whi.w, x3));
            acc_lo[t] = fmaf(sc.x, sl, acc_lo[t]);
            acc_hi[t] = fmaf(sc.y, sh, acc_hi[t]);
        }
    }
    for (int t = 0; t < n; ++t) {
        acc_lo[t] += __shfl_xor_sync(0xffffffff, acc_lo[t], 1);
        acc_lo[t] += __shfl_xor_sync(0xffffffff, acc_lo[t], 2);
        acc_hi[t] += __shfl_xor_sync(0xffffffff, acc_hi[t], 1);
        acc_hi[t] += __shfl_xor_sync(0xffffffff, acc_hi[t], 2);
    }
    __shared__ float smem[Warps][16][DraftWidth];
    if (tid4 == 0) {
        for (int t = 0; t < n; ++t) {
            smem[warp][gid][t] = acc_lo[t];
            smem[warp][gid + 8][t] = acc_hi[t];
        }
    }
    __syncthreads();
    if (warp == 0 && lane < 16) {
        int r = tile_m * 16 + lane;
        if (r < w.rows) {
            for (int t = 0; t < n; ++t) {
                float sum = 0.f;
#pragma unroll
                for (int ww = 0; ww < Warps; ++ww)
                    sum += smem[ww][lane][t];
                out[size_t(t) * w.rows + r] = sum;
            }
        }
    }
}

// NVFP4 (E2M1 + UE4M3 block-16 scales) 解码与批量 Tensor Core 矩阵乘（0.5 B/权，零偏置项）。
template <int Warps, bool StreamW = false>
__global__ void gemv_nvfp4_k16(Matrix w, const uint4 * __restrict__ xp, float * __restrict__ out, int n) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int k_groups = w.cols >> 6;
    const uint4 *w_tile = w.pw + size_t(tile_m) * k_groups * 32;
    const uint2 *sb_tile = w.psb + size_t(tile_m) * k_groups * 32;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    bool active = gid < n;
    float d[4] = {0.f, 0.f, 0.f, 0.f};

    for (int g = warp; g < k_groups; g += Warps) {
        uint4 wq = load_u4<StreamW>(w_tile + g * 32 + lane);
        const uint4 *xg = xp + g * 128 + lane;
        auto sub = [&](u32 wl, u32 wh, int s0, int s1, int off, int sb_idx) {
            uint4 xb = active ? __ldg(xg + off) : make_uint4(0, 0, 0, 0);
            u32 a[4] = {decode_e2m1_f16(wl, s0), decode_e2m1_f16(wh, s0), decode_e2m1_f16(wl, s1),
                        decode_e2m1_f16(wh, s1)};
            u32 bhi[2] = {xb.x, xb.y}, blo[2] = {xb.z, xb.w};
            float dg[4] = {0.f, 0.f, 0.f, 0.f};
            mma_m16n8k16_f16(dg, a, bhi, dg);
            mma_m16n8k16_f16(dg, a, blo, dg);
            uint2 sb = load_u2<StreamW>(sb_tile + (g * 8 + gid) * 4 + sb_idx);
            float2 sc = *reinterpret_cast<const float2 *>(&sb);
            float ls = sc.x * F16InvPackScale, hs = sc.y * F16InvPackScale;
            d[0] = fmaf(ls, dg[0], d[0]);
            d[1] = fmaf(ls, dg[1], d[1]);
            d[2] = fmaf(hs, dg[2], d[2]);
            d[3] = fmaf(hs, dg[3], d[3]);
        };
        sub(wq.x, wq.z, 0, 4, 0, 0);
        sub(wq.x, wq.z, 8, 12, 32, 1);
        sub(wq.y, wq.w, 0, 4, 64, 2);
        sub(wq.y, wq.w, 8, 12, 96, 3);
    }
    if constexpr (Warps > 1) {
        __shared__ float smem[Warps][32][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            smem[warp][lane][i] = d[i];
        __syncthreads();
        if (warp != 0)
            return;
#pragma unroll
        for (int ww = 1; ww < Warps; ++ww)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                d[i] += smem[ww][lane][i];
    }
    int r_lo = tile_m * 16 + gid, r_hi = r_lo + 8;
    if (r_lo < w.rows) {
        if (c0 < n)
            out[size_t(c0) * w.rows + r_lo] = d[0];
        if (c1 < n)
            out[size_t(c1) * w.rows + r_lo] = d[1];
    }
    if (r_hi < w.rows) {
        if (c0 < n)
            out[size_t(c0) * w.rows + r_hi] = d[2];
        if (c1 < n)
            out[size_t(c1) * w.rows + r_hi] = d[3];
    }
}

template <int Warps, int MT, bool StreamW = false>
__global__ void gemm_nvfp4_batch(Matrix w, const uint4 * __restrict__ xp, float * __restrict__ out, int n) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int nb0 = blockIdx.y * MT;
    int mt_cnt = min(MT, (n - nb0 * 8 + 7) / 8);
    if (mt_cnt <= 0)
        return;
    int k_groups = w.cols >> 6;
    const uint4 *w_tile = w.pw + size_t(tile_m) * k_groups * 32;
    const uint2 *sb_tile = w.psb + size_t(tile_m) * k_groups * 32;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    float d[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.f;

    for (int g = warp; g < k_groups; g += Warps) {
        uint4 wq = load_u4<StreamW>(w_tile + g * 32 + lane);
        auto sub = [&](u32 wl, u32 wh, int s0, int s1, int off, int sb_idx) {
            u32 a[4] = {decode_e2m1_f16(wl, s0), decode_e2m1_f16(wh, s0), decode_e2m1_f16(wl, s1),
                        decode_e2m1_f16(wh, s1)};
            uint2 sb = load_u2<StreamW>(sb_tile + (g * 8 + gid) * 4 + sb_idx);
            float2 sc = *reinterpret_cast<const float2 *>(&sb);
            float ls = sc.x * F16InvPackScale, hs = sc.y * F16InvPackScale;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (mt < mt_cnt) {
                    size_t blk = size_t(nb0 + mt) * k_groups + g;
                    uint4 xb = __ldg(xp + blk * 128 + off + lane);
                    u32 bhi[2] = {xb.x, xb.y}, blo[2] = {xb.z, xb.w};
                    float dg[4] = {0.f, 0.f, 0.f, 0.f};
                    mma_m16n8k16_f16(dg, a, bhi, dg);
                    mma_m16n8k16_f16(dg, a, blo, dg);
                    d[mt][0] = fmaf(ls, dg[0], d[mt][0]);
                    d[mt][1] = fmaf(ls, dg[1], d[mt][1]);
                    d[mt][2] = fmaf(hs, dg[2], d[mt][2]);
                    d[mt][3] = fmaf(hs, dg[3], d[mt][3]);
                }
            }
        };
        sub(wq.x, wq.z, 0, 4, 0, 0);
        sub(wq.x, wq.z, 8, 12, 32, 1);
        sub(wq.y, wq.w, 0, 4, 64, 2);
        sub(wq.y, wq.w, 8, 12, 96, 3);
    }
    if constexpr (Warps > 1) {
        __shared__ float smem[Warps][32][MT * 4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                smem[warp][lane][mt * 4 + i] = d[mt][i];
        __syncthreads();
        if (warp != 0)
            return;
#pragma unroll
        for (int ww = 1; ww < Warps; ++ww)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    d[mt][i] += smem[ww][lane][mt * 4 + i];
    }
    int r_lo = tile_m * 16 + gid, r_hi = r_lo + 8;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt < mt_cnt) {
            int tok0 = (nb0 + mt) * 8 + c0;
            int tok1 = (nb0 + mt) * 8 + c1;
            if (r_lo < w.rows) {
                if (tok0 < n)
                    out[size_t(tok0) * w.rows + r_lo] = d[mt][0];
                if (tok1 < n)
                    out[size_t(tok1) * w.rows + r_lo] = d[mt][1];
            }
            if (r_hi < w.rows) {
                if (tok0 < n)
                    out[size_t(tok0) * w.rows + r_hi] = d[mt][2];
                if (tok1 < n)
                    out[size_t(tok1) * w.rows + r_hi] = d[mt][3];
            }
        }
    }
}

// GGUF G32 4-bit (Q4_0/Q4_K, bits=6) 与 8-bit (Q8_0, bits=7) Tensor Core GEMV / 批量 GEMM：
// 直接利用 gsum 中已预计算的前/后 32 元分段和 (s.x+s.y) 与 (s.z+s.w)，零额外激活预处理开销。
template <int Warps, bool Bits4, bool StreamW = false>
__global__ void gemv_g32_k16(Matrix w, const uint4 * __restrict__ xp, const float4 * __restrict__ gsum,
                             float * __restrict__ out, int n) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int k_groups = w.cols >> 6;
    const uint4 *w_tile = w.pw + size_t(tile_m) * k_groups * (Bits4 ? 32 : 64);
    const uint2 *sb_tile = w.psb + size_t(tile_m) * k_groups * 16;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    bool active = gid < n;
    float d[4] = {0.f, 0.f, 0.f, 0.f};

    for (int g = warp; g < k_groups; g += Warps) {
        uint2 sb0 = load_u2<StreamW>(sb_tile + (g * 8 + gid) * 2 + 0);
        uint2 sb1 = load_u2<StreamW>(sb_tile + (g * 8 + gid) * 2 + 1);
        const uint4 *xg = xp + g * 128 + lane;
        float dg0[4] = {0.f, 0.f, 0.f, 0.f}, dg1[4] = {0.f, 0.f, 0.f, 0.f};
        if constexpr (Bits4) {
            uint4 wq = load_u4<StreamW>(w_tile + g * 32 + lane);
            auto half_step = [&](u32 wl, u32 wh, int off0, float dst[4]) {
                uint4 xb0 = active ? __ldg(xg + off0) : make_uint4(0, 0, 0, 0);
                uint4 xb1 = active ? __ldg(xg + off0 + 32) : make_uint4(0, 0, 0, 0);
                u32 a0[4] = {decode4_f16(wl, 0), decode4_f16(wh, 0), decode4_f16(wl, 4), decode4_f16(wh, 4)};
                u32 a1[4] = {decode4_f16(wl, 8), decode4_f16(wh, 8), decode4_f16(wl, 12), decode4_f16(wh, 12)};
                u32 b0h[2] = {xb0.x, xb0.y}, b0l[2] = {xb0.z, xb0.w};
                u32 b1h[2] = {xb1.x, xb1.y}, b1l[2] = {xb1.z, xb1.w};
                mma_m16n8k16_f16(dst, a0, b0h, dst);
                mma_m16n8k16_f16(dst, a0, b0l, dst);
                mma_m16n8k16_f16(dst, a1, b1h, dst);
                mma_m16n8k16_f16(dst, a1, b1l, dst);
            };
            half_step(wq.x, wq.z, 0, dg0);
            half_step(wq.y, wq.w, 64, dg1);
        } else {
            uint4 wlo = load_u4<StreamW>(w_tile + (g * 32 + lane) * 2 + 0);
            uint4 whi = load_u4<StreamW>(w_tile + (g * 32 + lane) * 2 + 1);
            auto step8 = [&](u32 wl, u32 wh, int off, float dst[4]) {
                uint4 xb = active ? __ldg(xg + off) : make_uint4(0, 0, 0, 0);
                u32 a[4] = {decode8_f16(wl, 0), decode8_f16(wh, 0), decode8_f16(wl, 8), decode8_f16(wh, 8)};
                u32 bhi[2] = {xb.x, xb.y}, blo[2] = {xb.z, xb.w};
                mma_m16n8k16_f16(dst, a, bhi, dst);
                mma_m16n8k16_f16(dst, a, blo, dst);
            };
            step8(wlo.x, whi.x, 0, dg0);
            step8(wlo.y, whi.y, 32, dg0);
            step8(wlo.z, whi.z, 64, dg1);
            step8(wlo.w, whi.w, 96, dg1);
        }
        float4 s0 = c0 < n ? __ldg(gsum + g * 8 + c0) : make_float4(0, 0, 0, 0);
        float4 s1 = c1 < n ? __ldg(gsum + g * 8 + c1) : make_float4(0, 0, 0, 0);
        auto accum_sub = [&](uint2 sb, const float dg[4], float x0, float x1) {
            float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb.x));
            float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb.y));
            d[0] = fmaf(lo.x * F16InvPackScale, dg[0], fmaf(lo.y, x0, d[0]));
            d[1] = fmaf(lo.x * F16InvPackScale, dg[1], fmaf(lo.y, x1, d[1]));
            d[2] = fmaf(hi.x * F16InvPackScale, dg[2], fmaf(hi.y, x0, d[2]));
            d[3] = fmaf(hi.x * F16InvPackScale, dg[3], fmaf(hi.y, x1, d[3]));
        };
        accum_sub(sb0, dg0, s0.x + s0.y, s1.x + s1.y);
        accum_sub(sb1, dg1, s0.z + s0.w, s1.z + s1.w);
    }
    if constexpr (Warps > 1) {
        __shared__ float smem[Warps][32][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            smem[warp][lane][i] = d[i];
        __syncthreads();
        if (warp != 0)
            return;
#pragma unroll
        for (int ww = 1; ww < Warps; ++ww)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                d[i] += smem[ww][lane][i];
    }
    int r_lo = tile_m * 16 + gid, r_hi = r_lo + 8;
    if (r_lo < w.rows) {
        if (c0 < n)
            out[size_t(c0) * w.rows + r_lo] = d[0];
        if (c1 < n)
            out[size_t(c1) * w.rows + r_lo] = d[1];
    }
    if (r_hi < w.rows) {
        if (c0 < n)
            out[size_t(c0) * w.rows + r_hi] = d[2];
        if (c1 < n)
            out[size_t(c1) * w.rows + r_hi] = d[3];
    }
}

template <int Warps, bool Bits4, int MT, bool StreamW = false>
__global__ void gemm_g32_batch(Matrix w, const uint4 * __restrict__ xp, const float4 * __restrict__ gsum,
                               float * __restrict__ out, int n) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int nb0 = blockIdx.y * MT;
    int mt_cnt = min(MT, (n - nb0 * 8 + 7) / 8);
    if (mt_cnt <= 0)
        return;
    int k_groups = w.cols >> 6;
    const uint4 *w_tile = w.pw + size_t(tile_m) * k_groups * (Bits4 ? 32 : 64);
    const uint2 *sb_tile = w.psb + size_t(tile_m) * k_groups * 16;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    float d[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.f;

    for (int g = warp; g < k_groups; g += Warps) {
        uint2 sb0 = load_u2<StreamW>(sb_tile + (g * 8 + gid) * 2 + 0);
        uint2 sb1 = load_u2<StreamW>(sb_tile + (g * 8 + gid) * 2 + 1);
        float dg0[MT][4], dg1[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            dg0[mt][0] = dg0[mt][1] = dg0[mt][2] = dg0[mt][3] = dg1[mt][0] = dg1[mt][1] = dg1[mt][2] =
                dg1[mt][3] = 0.f;
        if constexpr (Bits4) {
            uint4 wq = load_u4<StreamW>(w_tile + g * 32 + lane);
            auto step4 = [&](u32 wl, u32 wh, int s0, int s1, int off, float dst[MT][4]) {
                u32 a[4] = {decode4_f16(wl, s0), decode4_f16(wh, s0), decode4_f16(wl, s1), decode4_f16(wh, s1)};
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (mt < mt_cnt) {
                        size_t blk = size_t(nb0 + mt) * k_groups + g;
                        uint4 xb = __ldg(xp + blk * 128 + off + lane);
                        u32 bhi[2] = {xb.x, xb.y}, blo[2] = {xb.z, xb.w};
                        mma_m16n8k16_f16(dst[mt], a, bhi, dst[mt]);
                        mma_m16n8k16_f16(dst[mt], a, blo, dst[mt]);
                    }
                }
            };
            step4(wq.x, wq.z, 0, 4, 0, dg0);
            step4(wq.x, wq.z, 8, 12, 32, dg0);
            step4(wq.y, wq.w, 0, 4, 64, dg1);
            step4(wq.y, wq.w, 8, 12, 96, dg1);
        } else {
            uint4 wlo = load_u4<StreamW>(w_tile + (g * 32 + lane) * 2 + 0);
            uint4 whi = load_u4<StreamW>(w_tile + (g * 32 + lane) * 2 + 1);
            auto step8 = [&](u32 wl, u32 wh, int off, float dst[MT][4]) {
                u32 a[4] = {decode8_f16(wl, 0), decode8_f16(wh, 0), decode8_f16(wl, 8), decode8_f16(wh, 8)};
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (mt < mt_cnt) {
                        size_t blk = size_t(nb0 + mt) * k_groups + g;
                        uint4 xb = __ldg(xp + blk * 128 + off + lane);
                        u32 bhi[2] = {xb.x, xb.y}, blo[2] = {xb.z, xb.w};
                        mma_m16n8k16_f16(dst[mt], a, bhi, dst[mt]);
                        mma_m16n8k16_f16(dst[mt], a, blo, dst[mt]);
                    }
                }
            };
            step8(wlo.x, whi.x, 0, dg0);
            step8(wlo.y, whi.y, 32, dg0);
            step8(wlo.z, whi.z, 64, dg1);
            step8(wlo.w, whi.w, 96, dg1);
        }
        float2 lo0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb0.x));
        float2 hi0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb0.y));
        float2 lo1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb1.x));
        float2 hi1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb1.y));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if (mt < mt_cnt) {
                size_t blk = size_t(nb0 + mt) * k_groups + g;
                float4 s0 = __ldg(gsum + blk * 8 + c0);
                float4 s1 = __ldg(gsum + blk * 8 + c1);
                float x0a = s0.x + s0.y, x1a = s1.x + s1.y;
                float x0b = s0.z + s0.w, x1b = s1.z + s1.w;
                d[mt][0] = fmaf(lo0.x * F16InvPackScale, dg0[mt][0],
                                fmaf(lo0.y, x0a, fmaf(lo1.x * F16InvPackScale, dg1[mt][0],
                                                      fmaf(lo1.y, x0b, d[mt][0]))));
                d[mt][1] = fmaf(lo0.x * F16InvPackScale, dg0[mt][1],
                                fmaf(lo0.y, x1a, fmaf(lo1.x * F16InvPackScale, dg1[mt][1],
                                                      fmaf(lo1.y, x1b, d[mt][1]))));
                d[mt][2] = fmaf(hi0.x * F16InvPackScale, dg0[mt][2],
                                fmaf(hi0.y, x0a, fmaf(hi1.x * F16InvPackScale, dg1[mt][2],
                                                      fmaf(hi1.y, x0b, d[mt][2]))));
                d[mt][3] = fmaf(hi0.x * F16InvPackScale, dg0[mt][3],
                                fmaf(hi0.y, x1a, fmaf(hi1.x * F16InvPackScale, dg1[mt][3],
                                                      fmaf(hi1.y, x1b, d[mt][3]))));
            }
        }
    }
    if constexpr (Warps > 1) {
        __shared__ float smem[Warps][32][MT * 4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                smem[warp][lane][mt * 4 + i] = d[mt][i];
        __syncthreads();
        if (warp != 0)
            return;
#pragma unroll
        for (int ww = 1; ww < Warps; ++ww)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    d[mt][i] += smem[ww][lane][mt * 4 + i];
    }
    int r_lo = tile_m * 16 + gid, r_hi = r_lo + 8;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt < mt_cnt) {
            int tok0 = (nb0 + mt) * 8 + c0;
            int tok1 = (nb0 + mt) * 8 + c1;
            if (r_lo < w.rows) {
                if (tok0 < n)
                    out[size_t(tok0) * w.rows + r_lo] = d[mt][0];
                if (tok1 < n)
                    out[size_t(tok1) * w.rows + r_lo] = d[mt][1];
            }
            if (r_hi < w.rows) {
                if (tok0 < n)
                    out[size_t(tok0) * w.rows + r_hi] = d[mt][2];
                if (tok1 < n)
                    out[size_t(tok1) * w.rows + r_hi] = d[mt][3];
            }
        }
    }
}

// Blackwell 64-行共享内存复用 22-bit 双段 FP16 Tensor Core GEMM（4 warp 并行算 64 行共享 1 份 8KB SMEM 激活，零精度损失 + 4x L2 复用 + 零跨 warp 归约）。
template <int Bits, int MT, bool StreamW = false>
__global__ void gemm_k16_smem(Matrix w, const uint4 * __restrict__ xp, const float4 * __restrict__ gsum,
                              float * __restrict__ out, int n) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int nb0 = blockIdx.y * MT;
    int mt_cnt = min(MT, (n - nb0 * 8 + 7) / 8);
    if (mt_cnt <= 0)
        return;
    int tile_m = blockIdx.x * 4 + warp;
    bool valid_m = (tile_m * 16) < w.rows;
    int k_groups = w.cols >> 6;
    const uint4 *w_tile = valid_m ? (w.pw + size_t(tile_m) * k_groups * (Bits == 4 ? 32 : 64)) : nullptr;
    const uint2 *sb_tile = valid_m ? (w.psb + size_t(tile_m) * k_groups * 8) : nullptr;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;

    __shared__ uint4 sx[MT][4][32];
    __shared__ float sg[MT][8];

    float d[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.f;

    for (int g = 0; g < k_groups; ++g) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if (mt < mt_cnt) {
                size_t blk = size_t(nb0 + mt) * k_groups + g;
                sx[mt][warp][lane] = __ldg(xp + (blk * 4 + warp) * 32 + lane);
                if (warp == 0 && lane < 8) {
                    float4 sv = __ldg(gsum + blk * 8 + lane);
                    sg[mt][lane] = (sv.x + sv.y) + (sv.z + sv.w);
                }
            }
        }
        __syncthreads();
        if (valid_m) {
            uint2 sb = load_u2<StreamW>(sb_tile + g * 8 + gid);
            float2 lo_sb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb.x));
            float2 hi_sb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb.y));
            float dg[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                dg[mt][0] = dg[mt][1] = dg[mt][2] = dg[mt][3] = 0.f;
            if constexpr (Bits == 4) {
                uint4 wq = load_u4<StreamW>(w_tile + g * 32 + lane);
                auto step = [&](u32 wl, u32 wh, int s0, int s1, int sub) {
                    u32 a[4] = {decode4_f16(wl, s0), decode4_f16(wh, s0), decode4_f16(wl, s1),
                                decode4_f16(wh, s1)};
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        if (mt < mt_cnt) {
                            uint4 xb = sx[mt][sub][lane];
                            u32 bhi[2] = {xb.x, xb.y}, blo[2] = {xb.z, xb.w};
                            mma_m16n8k16_f16(dg[mt], a, bhi, dg[mt]);
                            mma_m16n8k16_f16(dg[mt], a, blo, dg[mt]);
                        }
                    }
                };
                step(wq.x, wq.z, 0, 4, 0);
                step(wq.x, wq.z, 8, 12, 1);
                step(wq.y, wq.w, 0, 4, 2);
                step(wq.y, wq.w, 8, 12, 3);
            } else {
                uint4 wlo = load_u4<StreamW>(w_tile + (g * 32 + lane) * 2 + 0);
                uint4 whi = load_u4<StreamW>(w_tile + (g * 32 + lane) * 2 + 1);
                auto step = [&](u32 wl, u32 wh, int sub) {
                    u32 a[4] = {decode8_f16(wl, 0), decode8_f16(wh, 0), decode8_f16(wl, 8),
                                decode8_f16(wh, 8)};
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        if (mt < mt_cnt) {
                            uint4 xb = sx[mt][sub][lane];
                            u32 bhi[2] = {xb.x, xb.y}, blo[2] = {xb.z, xb.w};
                            mma_m16n8k16_f16(dg[mt], a, bhi, dg[mt]);
                            mma_m16n8k16_f16(dg[mt], a, blo, dg[mt]);
                        }
                    }
                };
                step(wlo.x, whi.x, 0);
                step(wlo.y, whi.y, 1);
                step(wlo.z, whi.z, 2);
                step(wlo.w, whi.w, 3);
            }
            float ls_x = lo_sb.x * F16InvPackScale, hs_x = hi_sb.x * F16InvPackScale;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (mt < mt_cnt) {
                    float sx0 = sg[mt][c0], sx1 = sg[mt][c1];
                    d[mt][0] = fmaf(ls_x, dg[mt][0], fmaf(lo_sb.y, sx0, d[mt][0]));
                    d[mt][1] = fmaf(ls_x, dg[mt][1], fmaf(lo_sb.y, sx1, d[mt][1]));
                    d[mt][2] = fmaf(hs_x, dg[mt][2], fmaf(hi_sb.y, sx0, d[mt][2]));
                    d[mt][3] = fmaf(hs_x, dg[mt][3], fmaf(hi_sb.y, sx1, d[mt][3]));
                }
            }
        }
        __syncthreads();
    }
    if (!valid_m)
        return;
    int r_lo = tile_m * 16 + gid, r_hi = r_lo + 8;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt < mt_cnt) {
            int tok0 = (nb0 + mt) * 8 + c0;
            int tok1 = (nb0 + mt) * 8 + c1;
            if (r_lo < w.rows) {
                if (tok0 < n)
                    out[size_t(tok0) * w.rows + r_lo] = d[mt][0];
                if (tok1 < n)
                    out[size_t(tok1) * w.rows + r_lo] = d[mt][1];
            }
            if (r_hi < w.rows) {
                if (tok0 < n)
                    out[size_t(tok0) * w.rows + r_hi] = d[mt][2];
                if (tok1 < n)
                    out[size_t(tok1) * w.rows + r_hi] = d[mt][3];
            }
        }
    }
}

// 窄行数矩阵 Split-K 22-bit 双段 FP16 GEMM（彻底消除 gains/down/router/a/b/shared_gate 在 B=16..64 时的 188 SM 饥饿）。
template <int Splits, int Warps, int Bits>
__global__ void gemm_k16_splitk(Matrix w, const uint4 * __restrict__ xp, const float4 * __restrict__ gsum,
                                float * __restrict__ out, int n) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int nb = blockIdx.y;
    int sp = blockIdx.z;
    int k_groups = w.cols >> 6;
    int g_per = k_groups / Splits;
    int g0 = sp * g_per;
    int g1 = g0 + g_per;
    const uint4 *w_tile = w.pw + size_t(tile_m) * k_groups * (Bits == 4 ? 32 : 64);
    const uint2 *sb_tile = w.psb + size_t(tile_m) * k_groups * 8;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    float d[4] = {0.f, 0.f, 0.f, 0.f};

    for (int g = g0 + warp; g < g1; g += Warps) {
        size_t blk = size_t(nb) * k_groups + g;
        uint2 sb = __ldg(sb_tile + g * 8 + gid);
        float2 lo_sb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb.x));
        float2 hi_sb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb.y));
        float dg[4] = {0.f, 0.f, 0.f, 0.f};
        if constexpr (Bits == 4) {
            uint4 wq = __ldg(w_tile + g * 32 + lane);
            auto step = [&](u32 wl, u32 wh, int s0, int s1, int sub) {
                uint4 xb = __ldg(xp + (blk * 4 + sub) * 32 + lane);
                u32 a[4] = {decode4_f16(wl, s0), decode4_f16(wh, s0), decode4_f16(wl, s1),
                            decode4_f16(wh, s1)};
                u32 bhi[2] = {xb.x, xb.y}, blo[2] = {xb.z, xb.w};
                mma_m16n8k16_f16(dg, a, bhi, dg);
                mma_m16n8k16_f16(dg, a, blo, dg);
            };
            step(wq.x, wq.z, 0, 4, 0);
            step(wq.x, wq.z, 8, 12, 1);
            step(wq.y, wq.w, 0, 4, 2);
            step(wq.y, wq.w, 8, 12, 3);
        } else {
            uint4 wlo = __ldg(w_tile + (g * 32 + lane) * 2 + 0);
            uint4 whi = __ldg(w_tile + (g * 32 + lane) * 2 + 1);
            auto step = [&](u32 wl, u32 wh, int sub) {
                uint4 xb = __ldg(xp + (blk * 4 + sub) * 32 + lane);
                u32 a[4] = {decode8_f16(wl, 0), decode8_f16(wh, 0), decode8_f16(wl, 8), decode8_f16(wh, 8)};
                u32 bhi[2] = {xb.x, xb.y}, blo[2] = {xb.z, xb.w};
                mma_m16n8k16_f16(dg, a, bhi, dg);
                mma_m16n8k16_f16(dg, a, blo, dg);
            };
            step(wlo.x, whi.x, 0);
            step(wlo.y, whi.y, 1);
            step(wlo.z, whi.z, 2);
            step(wlo.w, whi.w, 3);
        }
        float4 s0 = __ldg(gsum + blk * 8 + c0);
        float4 s1 = __ldg(gsum + blk * 8 + c1);
        float sx0 = (s0.x + s0.y) + (s0.z + s0.w);
        float sx1 = (s1.x + s1.y) + (s1.z + s1.w);
        float ls_x = lo_sb.x * F16InvPackScale, hs_x = hi_sb.x * F16InvPackScale;
        d[0] = fmaf(ls_x, dg[0], fmaf(lo_sb.y, sx0, d[0]));
        d[1] = fmaf(ls_x, dg[1], fmaf(lo_sb.y, sx1, d[1]));
        d[2] = fmaf(hs_x, dg[2], fmaf(hi_sb.y, sx0, d[2]));
        d[3] = fmaf(hs_x, dg[3], fmaf(hi_sb.y, sx1, d[3]));
    }
    if constexpr (Warps > 1) {
        __shared__ float smem[Warps][32][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            smem[warp][lane][i] = d[i];
        __syncthreads();
        if (warp != 0)
            return;
#pragma unroll
        for (int ww = 1; ww < Warps; ++ww)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                d[i] += smem[ww][lane][i];
    }
    int r_lo = tile_m * 16 + gid, r_hi = r_lo + 8;
    int tok0 = nb * 8 + c0, tok1 = nb * 8 + c1;
    if (r_lo < w.rows) {
        if (tok0 < n)
            atomicAdd(&out[size_t(tok0) * w.rows + r_lo], d[0]);
        if (tok1 < n)
            atomicAdd(&out[size_t(tok1) * w.rows + r_lo], d[1]);
    }
    if (r_hi < w.rows) {
        if (tok0 < n)
            atomicAdd(&out[size_t(tok0) * w.rows + r_hi], d[2]);
        if (tok1 < n)
            atomicAdd(&out[size_t(tok1) * w.rows + r_hi], d[3]);
    }
}

inline bool linear_uses_cublas(const Device &gpu, const Matrix &w, int count) {
    if (!w.pw || size_t(count) * size_t(w.cols) > Device::ScratchX16Elems)
        return false;
    if (w.bits == 9)
        return count >= 4;
    if (w.bits == 5 || w.bits == 6 || w.bits == 7)
        return count >= 32;
    return count >= gpu.cublas_min_count && (w.bits == 4 || w.bits == 8) &&
           (w.rows <= 16384 || count >= 192);
}

inline void linear(Device &gpu, Matrix w, const float *x, float *out, int count, uint4 *xp = nullptr,
                   float4 *gsum = nullptr, bool x_ready = false, bool stream_w = false) {
    if (linear_uses_cublas(gpu, w, count)) {
        __half *x16 = gpu.scratch_x16.as<__half>();
        __half *w16 = gpu.scratch_w16.as<__half>();
        if (!x_ready) {
            size_t total = size_t(count) * size_t(w.cols);
            f32_to_f16_vec<<<(total + 1023) / 1024, 256, 0, gpu.stream>>>(x, x16, total);
        }
        int k_groups = w.cols >> 6;
        int max_strip = int((Device::ScratchW16Elems / size_t(w.cols)) & ~size_t(15));
        const float alpha = 1.f, beta = 0.f;
        for (int r0 = 0; r0 < w.rows; r0 += max_strip) {
            int strip = std::min(max_strip, w.rows - r0);
            dim3 ugrid((strip + 15) / 16, (k_groups + 3) / 4);
            if (w.bits == 9)
                unpack_fp8_to_f16<<<ugrid, 128, 0, gpu.stream>>>(w, w16, r0, strip);
            else if (w.bits == 5)
                unpack_nvfp4_to_f16<<<ugrid, 128, 0, gpu.stream>>>(w, w16, r0, strip);
            else if (w.bits == 6)
                unpack_g32_to_f16<true><<<ugrid, 128, 0, gpu.stream>>>(w, w16, r0, strip);
            else if (w.bits == 7)
                unpack_g32_to_f16<false><<<ugrid, 128, 0, gpu.stream>>>(w, w16, r0, strip);
            else if (w.bits == 4)
                unpack_pw_to_f16<4><<<ugrid, 128, 0, gpu.stream>>>(w, w16, r0, strip);
            else
                unpack_pw_to_f16<8><<<ugrid, 128, 0, gpu.stream>>>(w, w16, r0, strip);
            check(cublasGemmEx(gpu.blas_tc.value, CUBLAS_OP_T, CUBLAS_OP_N, strip, count, w.cols, &alpha,
                               w16, CUDA_R_16F, w.cols, x16, CUDA_R_16F, w.cols, &beta, out + r0,
                               CUDA_R_32F, w.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        return;
    }
    if (count > DraftWidth && w.pw && xp && gsum) {
        int nb = (count + 7) / 8;
        int tiles = (w.rows + 15) / 16;
        if (w.bits == 9) {
            float *xsc = reinterpret_cast<float *>(gsum);
            if (!x_ready)
                prepare_x_fp8_k32_batch<<<dim3(w.cols / 64, nb), 32, 0, gpu.stream>>>(x, xp, xsc, w.cols,
                                                                                      count);
            if (tiles * ((nb + 3) / 4) >= 188) {
                dim3 grid(tiles, (nb + 3) / 4);
                if (stream_w)
                    gemm_fp8_w8a8_k32<4, 4, true><<<grid, 128, 0, gpu.stream>>>(w, xp, xsc, out, count);
                else
                    gemm_fp8_w8a8_k32<4, 4, false><<<grid, 128, 0, gpu.stream>>>(w, xp, xsc, out, count);
            } else if (tiles * ((nb + 1) / 2) >= 128) {
                dim3 grid(tiles, (nb + 1) / 2);
                gemm_fp8_w8a8_k32<4, 2, false><<<grid, 128, 0, gpu.stream>>>(w, xp, xsc, out, count);
            } else {
                gemm_fp8_w8a8_k32<4, 1, false><<<dim3(tiles, nb), 128, 0, gpu.stream>>>(w, xp, xsc, out,
                                                                                        count);
            }
            return;
        }
        if (!x_ready)
            prepare_x_k16_batch<<<dim3(w.cols / 64, nb), 128, 0, gpu.stream>>>(x, xp, gsum, w.cols, count);
        if (w.bits == 5 || w.bits == 6 || w.bits == 7) {
            if (w.bits == 5) {
                if (tiles * ((nb + 3) / 4) >= 188) {
                    gemm_nvfp4_batch<4, 4, false><<<dim3(tiles, (nb + 3) / 4), 128, 0, gpu.stream>>>(
                        w, xp, out, count);
                } else if (tiles * ((nb + 1) / 2) >= 128) {
                    gemm_nvfp4_batch<4, 2, false><<<dim3(tiles, (nb + 1) / 2), 128, 0, gpu.stream>>>(
                        w, xp, out, count);
                } else {
                    gemm_nvfp4_batch<4, 1, false><<<dim3(tiles, nb), 128, 0, gpu.stream>>>(w, xp, out, count);
                }
                return;
            }
            bool b4 = (w.bits == 6);
            if (tiles * ((nb + 3) / 4) >= 188) {
                if (b4)
                    gemm_g32_batch<4, true, 4, false><<<dim3(tiles, (nb + 3) / 4), 128, 0, gpu.stream>>>(
                        w, xp, gsum, out, count);
                else
                    gemm_g32_batch<4, false, 4, false><<<dim3(tiles, (nb + 3) / 4), 128, 0, gpu.stream>>>(
                        w, xp, gsum, out, count);
            } else if (tiles * ((nb + 1) / 2) >= 128) {
                if (b4)
                    gemm_g32_batch<4, true, 2, false><<<dim3(tiles, (nb + 1) / 2), 128, 0, gpu.stream>>>(
                        w, xp, gsum, out, count);
                else
                    gemm_g32_batch<4, false, 2, false><<<dim3(tiles, (nb + 1) / 2), 128, 0, gpu.stream>>>(
                        w, xp, gsum, out, count);
            } else {
                if (b4)
                    gemm_g32_batch<4, true, 1, false><<<dim3(tiles, nb), 128, 0, gpu.stream>>>(
                        w, xp, gsum, out, count);
                else
                    gemm_g32_batch<4, false, 1, false><<<dim3(tiles, nb), 128, 0, gpu.stream>>>(
                        w, xp, gsum, out, count);
            }
            return;
        }
        // 4/8-bit 仿射矩阵回退路径（低并发或超大词表 lm_head）：窄行数 Split-K + 精确 22-bit gemm_k16_batch。
        int k_groups = w.cols >> 6;
        if (tiles <= 32 && tiles * nb <= 128 && k_groups >= 32) {
            check(cudaMemsetAsync(out, 0, size_t(count) * w.rows * sizeof(float), gpu.stream));
            if (k_groups >= 128 && tiles * nb <= 32) {
                dim3 grid(tiles, nb, 16);
                if (w.bits == 4)
                    gemm_k16_splitk<16, 4, 4><<<grid, 128, 0, gpu.stream>>>(w, xp, gsum, out, count);
                else
                    gemm_k16_splitk<16, 4, 8><<<grid, 128, 0, gpu.stream>>>(w, xp, gsum, out, count);
            } else {
                dim3 grid(tiles, nb, 8);
                if (w.bits == 4)
                    gemm_k16_splitk<8, 4, 4><<<grid, 128, 0, gpu.stream>>>(w, xp, gsum, out, count);
                else
                    gemm_k16_splitk<8, 4, 8><<<grid, 128, 0, gpu.stream>>>(w, xp, gsum, out, count);
            }
            return;
        }
        if (tiles * ((nb + 3) / 4) >= 188) {
            dim3 grid(tiles, (nb + 3) / 4);
            if (w.bits == 4) {
                if (stream_w)
                    gemm_k16_batch<4, 4, 4, true><<<grid, 128, 0, gpu.stream>>>(w, xp, gsum, out, count);
                else
                    gemm_k16_batch<4, 4, 4, false><<<grid, 128, 0, gpu.stream>>>(w, xp, gsum, out, count);
            } else {
                gemm_k16_batch<4, 8, 4, false><<<grid, 128, 0, gpu.stream>>>(w, xp, gsum, out, count);
            }
        } else if (tiles * ((nb + 1) / 2) >= 128) {
            dim3 grid(tiles, (nb + 1) / 2);
            if (w.bits == 4) {
                if (stream_w)
                    gemm_k16_batch<4, 4, 2, true><<<grid, 128, 0, gpu.stream>>>(w, xp, gsum, out, count);
                else
                    gemm_k16_batch<4, 4, 2, false><<<grid, 128, 0, gpu.stream>>>(w, xp, gsum, out, count);
            } else {
                gemm_k16_batch<4, 8, 2, false><<<grid, 128, 0, gpu.stream>>>(w, xp, gsum, out, count);
            }
        } else {
            dim3 grid(tiles, nb);
            if (w.bits == 4) {
                if (stream_w)
                    gemm_k16_batch<4, 4, 1, true><<<grid, 128, 0, gpu.stream>>>(w, xp, gsum, out, count);
                else
                    gemm_k16_batch<4, 4, 1, false><<<grid, 128, 0, gpu.stream>>>(w, xp, gsum, out, count);
            } else {
                gemm_k16_batch<4, 8, 1, false><<<grid, 128, 0, gpu.stream>>>(w, xp, gsum, out, count);
            }
        }
    } else if (count >= 4 && w.bits == 16 && !w.dense && xp) {
        size_t total = size_t(count) * w.cols;
        bf16 *x_bf16 = reinterpret_cast<bf16 *>(xp);
        f32_to_bf16_vec<<<(total + 1023) / 1024, 256, 0, gpu.stream>>>(x, x_bf16, total);
        const float alpha = 1.f, beta = 0.f;
        check(cublasGemmEx(gpu.blas_tc.value, CUBLAS_OP_T, CUBLAS_OP_N, w.rows, count, w.cols, &alpha,
                           w.packed, CUDA_R_16BF, w.cols, x_bf16, CUDA_R_16BF, w.cols, &beta, out,
                           CUDA_R_32F, w.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (count > DraftWidth && w.dense) {
        const float alpha = 1, beta = 0;
        check(cublasSgemm(gpu.blas.value, CUBLAS_OP_T, CUBLAS_OP_N, w.rows, count, w.cols, &alpha,
                          w.dense, w.cols, x, w.cols, &beta, out, w.rows));
    } else if (count <= DraftWidth && w.pw && xp && gsum) {
        int tiles = (w.rows + 15) / 16;
        if (w.bits == 9) {
            if (count == 1) {
                gemv_fp8_n1<8><<<tiles, 256, 0, gpu.stream>>>(w, x, out);
            } else if (stream_w) {
                gemv_fp8_w8a16_k32<4, true><<<tiles, 128, 0, gpu.stream>>>(w, x, out, count);
            } else {
                gemv_fp8_w8a16_k32<4, false><<<tiles, 128, 0, gpu.stream>>>(w, x, out, count);
            }
            return;
        }
        if (count == 1 && w.bits == 5) {
            gemv_nvfp4_n1<8><<<tiles, 256, 0, gpu.stream>>>(w, x, out);
            return;
        }
        if (count == 1 && (w.bits == 6 || w.bits == 7)) {
            if (w.bits == 6)
                gemv_g32_n1<8, true><<<tiles, 256, 0, gpu.stream>>>(w, x, out);
            else
                gemv_g32_n1<8, false><<<tiles, 256, 0, gpu.stream>>>(w, x, out);
            return;
        }
        if (!x_ready)
            prepare_x_k16<<<w.cols / 64, 128, 0, gpu.stream>>>(x, xp, gsum, w.cols, count);
        if (w.bits == 5) {
            if (w.rows <= 2048 && w.cols >= 2048)
                gemv_nvfp4_k16<8, false><<<tiles, 256, 0, gpu.stream>>>(w, xp, out, count);
            else if (stream_w)
                gemv_nvfp4_k16<4, true><<<tiles, 128, 0, gpu.stream>>>(w, xp, out, count);
            else
                gemv_nvfp4_k16<4, false><<<tiles, 128, 0, gpu.stream>>>(w, xp, out, count);
            return;
        }
        if (w.bits == 6 || w.bits == 7) {
            bool b4 = (w.bits == 6);
            if (w.rows <= 2048 && w.cols >= 2048) {
                if (b4)
                    gemv_g32_k16<8, true, false><<<tiles, 256, 0, gpu.stream>>>(w, xp, gsum, out, count);
                else
                    gemv_g32_k16<8, false, false><<<tiles, 256, 0, gpu.stream>>>(w, xp, gsum, out, count);
            } else {
                if (b4)
                    gemv_g32_k16<4, true, false><<<tiles, 128, 0, gpu.stream>>>(w, xp, gsum, out, count);
                else
                    gemv_g32_k16<4, false, false><<<tiles, 128, 0, gpu.stream>>>(w, xp, gsum, out, count);
            }
            return;
        }
        if (w.cols <= 256) {
            if (w.bits == 4)
                launch_pdl(tiles, 64, gpu.stream, gemv_k16<2, 4, false>, w, (const uint4 *)xp,
                           (const float4 *)gsum, out, count, w.rows);
            else
                launch_pdl(tiles, 64, gpu.stream, gemv_k16<2, 8, false>, w, (const uint4 *)xp,
                           (const float4 *)gsum, out, count, w.rows);
        } else if (w.rows <= 2048 && w.cols >= 2048) {
            if (w.bits == 4)
                launch_pdl(tiles, 256, gpu.stream, gemv_k16<8, 4, false>, w, (const uint4 *)xp,
                           (const float4 *)gsum, out, count, w.rows);
            else
                launch_pdl(tiles, 256, gpu.stream, gemv_k16<8, 8, false>, w, (const uint4 *)xp,
                           (const float4 *)gsum, out, count, w.rows);
        } else {
            if (w.bits == 4) {
                if (stream_w)
                    launch_pdl(tiles, 128, gpu.stream, gemv_k16<4, 4, true>, w, (const uint4 *)xp,
                               (const float4 *)gsum, out, count, w.rows);
                else
                    launch_pdl(tiles, 128, gpu.stream, gemv_k16<4, 4, false>, w, (const uint4 *)xp,
                               (const float4 *)gsum, out, count, w.rows);
            } else {
                launch_pdl(tiles, 128, gpu.stream, gemv_k16<4, 8, false>, w, (const uint4 *)xp,
                           (const float4 *)gsum, out, count, w.rows);
            }
        }
    } else if (count <= DraftWidth && w.bits == 16 && (w.cols & 7) == 0) {
        if (count == 1) {
            gemv_bf16_n1<<<(w.rows + 3) / 4, 128, 0, gpu.stream>>>(reinterpret_cast<const bf16 *>(w.packed), x,
                                                                   out, w.rows, w.cols);
        } else {
            gemv_bf16_vec<<<(w.rows + 3) / 4, 128, 0, gpu.stream>>>(reinterpret_cast<const bf16 *>(w.packed),
                                                                    x, out, w.rows, w.cols, count);
        }
    } else {
        if (w.rows <= 256 && w.cols >= Hidden) {
            dim3 grid(count, w.rows);
            if (w.bits == 4)
                narrow<4><<<grid, 256, 0, gpu.stream>>>(w, x, out);
            else if (w.bits == 8)
                narrow<8><<<grid, 256, 0, gpu.stream>>>(w, x, out);
            else
                narrow<16><<<grid, 256, 0, gpu.stream>>>(w, x, out);
            return;
        }
        dim3 grid(count, (w.rows + 7) / 8);
        if (w.bits == 4)
            gemv<4><<<grid, 256, 0, gpu.stream>>>(w, x, out);
        else if (w.bits == 8)
            gemv<8><<<grid, 256, 0, gpu.stream>>>(w, x, out);
        else
            gemv<16><<<grid, 256, 0, gpu.stream>>>(w, x, out);
    }
}

inline void linear_out_split8(Device &gpu, Matrix w, const float *x, float *partial, uint4 *xp,
                              float4 *gsum, int count, bool x_ready = false) {
    if (!x_ready)
        prepare_x_k16<<<w.cols / 64, 128, 0, gpu.stream>>>(x, xp, gsum, w.cols, count);
    int tiles = (w.rows + 15) / 16;
    if (w.bits == 4)
        launch_pdl(dim3(tiles, 8), 128, gpu.stream, gemv_k16_splitk<8, 4, 4, true>, w,
                   (const uint4 *)xp, (const float4 *)gsum, partial, count);
    else
        launch_pdl(dim3(tiles, 8), 128, gpu.stream, gemv_k16_splitk<8, 4, 8, false>, w,
                   (const uint4 *)xp, (const float4 *)gsum, partial, count);
}

inline void projections(Device &gpu, const float *x, int n, uint4 *xp, float4 *gsum, bool x_ready,
                        Projection a, Projection b, Projection c, Projection d) {
    int bits = a.w.bits;
    if (n <= DraftWidth && xp && gsum && a.w.pw && b.w.pw && c.w.pw && d.w.pw && bits == b.w.bits &&
        bits == c.w.bits && bits == d.w.bits) {
        if (!x_ready)
            prepare_x_k16<<<Hidden / 64, 128, 0, gpu.stream>>>(x, xp, gsum, Hidden, n);
        int i = a.w.rows / 16, j = i + b.w.rows / 16, k = j + c.w.rows / 16;
        int total = k + d.w.rows / 16;
        if (bits == 4)
            launch_pdl(total, 128, gpu.stream, project_four_k16<4, 4, true>, (const uint4 *)xp,
                       (const float4 *)gsum, a, b, c, d, i, j, k, n);
        else
            launch_pdl(total, 128, gpu.stream, project_four_k16<4, 8, false>, (const uint4 *)xp,
                       (const float4 *)gsum, a, b, c, d, i, j, k, n);
        return;
    }
    if (n <= DraftWidth && !a.w.pw && !b.w.pw && !c.w.pw && !d.w.pw && bits != 16 &&
        bits == b.w.bits && bits == c.w.bits && bits == d.w.bits) {
        int i = a.blocks(), j = i + b.blocks(), k = j + c.blocks();
        dim3 grid(n, k + d.blocks());
        if (bits == 4)
            project_four<4><<<grid, 256, 0, gpu.stream>>>(x, a, b, c, d, i, j, k);
        else
            project_four<8><<<grid, 256, 0, gpu.stream>>>(x, a, b, c, d, i, j, k);
    } else {
        bool ready_xp = x_ready;
        bool ready_f16 = false;
        for (auto &p : {a, b, c, d}) {
            bool use_cb = linear_uses_cublas(gpu, p.w, n);
            bool ready = use_cb ? ready_f16 : ready_xp;
            linear(gpu, p.w, x, p.out, n, xp, gsum, ready);
            if (use_cb)
                ready_f16 = true;
            else if (p.w.pw && xp && gsum)
                ready_xp = true;
        }
    }
}

__global__ void embedding(Matrix weight, const u32 *ids, float *out, float *streams) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int row = blockIdx.y;
    float v = float(bf16(weight.get(size_t(ids[row]) * Hidden + col)));
    out[row * Hidden + col] = v;
    if (streams) {
#pragma unroll
        for (int b = 0; b < 4; b++)
            streams[row * Width + b * Hidden + col] = v;
    }
}

__global__ void rms(const float *x, const bf16 *weight, float *out, int width, int groups) {
    int row = blockIdx.x;
    float sum = 0;
    if (width == Hidden) {
        float values[Hidden / 256];
#pragma unroll
        for (int j = 0; j < Hidden / 256; ++j) {
            values[j] = x[row * Hidden + j * 256 + threadIdx.x];
            sum = fmaf(values[j], values[j], sum);
        }
        float r = rsqrtf(reduce(sum) / Hidden + 1e-6f);
#pragma unroll
        for (int j = 0; j < Hidden / 256; ++j) {
            int i = j * 256 + threadIdx.x;
            out[row * Hidden + i] = values[j] * r * (1.f + float(weight[(row % groups) * Hidden + i]));
        }
        return;
    }
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float v = x[row * width + i];
        sum = fmaf(v, v, sum);
    }
    float r = rsqrtf(reduce(sum) / width + 1e-6f);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        out[row * width + i] = x[row * width + i] * r * (1.f + float(weight[row % groups * width + i]));
    }
}

// 512 线程（16 warp、零外层循环）融合 Split-K 残差归约 + 残差注入 + 分支 RMSNorm + 双段 FP16 预打包。
template <int Splits>
__global__ void rms_pack_short(const float * __restrict__ in_streams, float * __restrict__ out_streams,
                               const float * __restrict__ partial, const float * __restrict__ gate,
                               const bf16 * __restrict__ weight, float * __restrict__ norm,
                               uint4 * __restrict__ xp, float4 * __restrict__ gsum, int n) {
    int br = blockIdx.x;
    int tok = br >> 2;
    int b = br & 3;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int u_par = lane >> 4;
    int s = (lane >> 2) & 3;
    int tid4 = lane & 3;
    int g_local = warp * 2 + u_par;
    int k0 = g_local * 64 + s * 16 + tid4 * 2;
    int k1 = k0 + 8;
    pdl_wait();
    float2 s0 = *reinterpret_cast<const float2 *>(in_streams + br * Hidden + k0);
    float2 s1 = *reinterpret_cast<const float2 *>(in_streams + br * Hidden + k1);
    if constexpr (Splits > 0) {
        float g_inj = 2.f * sigmoid(gate[br] * 0.25f);
        float2 acc0 = make_float2(0.f, 0.f), acc1 = make_float2(0.f, 0.f);
#pragma unroll
        for (int sp = 0; sp < Splits; ++sp) {
            const float *src = partial + (sp * n + tok) * Hidden;
            float2 p0 = *reinterpret_cast<const float2 *>(src + k0);
            float2 p1 = *reinterpret_cast<const float2 *>(src + k1);
            acc0.x += p0.x;
            acc0.y += p0.y;
            acc1.x += p1.x;
            acc1.y += p1.y;
        }
        s0.x = fmaf(g_inj, acc0.x, s0.x);
        s0.y = fmaf(g_inj, acc0.y, s0.y);
        s1.x = fmaf(g_inj, acc1.x, s1.x);
        s1.y = fmaf(g_inj, acc1.y, s1.y);
        *reinterpret_cast<float2 *>(out_streams + br * Hidden + k0) = s0;
        *reinterpret_cast<float2 *>(out_streams + br * Hidden + k1) = s1;
    }
    float sq = (s0.x * s0.x + s0.y * s0.y) + (s1.x * s1.x + s1.y * s1.y);
    float r = rsqrtf(reduce(sq) / Hidden + 1e-6f);
    const bf16 *gamma = weight + b * Hidden;
    float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(gamma + k0));
    float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(gamma + k1));
    float2 n0 = make_float2(s0.x * r * (1.f + w0.x), s0.y * r * (1.f + w0.y));
    float2 n1 = make_float2(s1.x * r * (1.f + w1.x), s1.y * r * (1.f + w1.y));
    *reinterpret_cast<float2 *>(norm + br * Hidden + k0) = n0;
    *reinterpret_cast<float2 *>(norm + br * Hidden + k1) = n1;
    int g = b * 32 + g_local;
    xp[(g * 4 + s) * 32 + tok * 4 + tid4] = split_f16_pair(n0, n1);
    float ls = (n0.x + n0.y) + (n1.x + n1.y);
    ls += __shfl_xor_sync(0xffffffff, ls, 1);
    ls += __shfl_xor_sync(0xffffffff, ls, 2);
    if (tid4 == 0)
        reinterpret_cast<float *>(gsum + g * 8 + tok)[s] = ls;
    pdl_signal();
}

// 512 线程融合 mtp_add + before.rms_pack_short<0>（支持 1..DraftWidth 行，省去核启动与 draft 重读）。
__global__ void mtp_add_rms_pack_short(float * __restrict__ draft, const float * __restrict__ base,
                                       const bf16 * __restrict__ weight, float * __restrict__ norm,
                                       uint4 * __restrict__ xp, float4 * __restrict__ gsum) {
    int br = blockIdx.x;
    int tok = br >> 2;
    int b = br & 3;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int u_par = lane >> 4;
    int s = (lane >> 2) & 3;
    int tid4 = lane & 3;
    int g_local = warp * 2 + u_par;
    int k0 = g_local * 64 + s * 16 + tid4 * 2;
    int k1 = k0 + 8;
    pdl_wait();
    float2 s0 = *reinterpret_cast<const float2 *>(draft + br * Hidden + k0);
    float2 s1 = *reinterpret_cast<const float2 *>(draft + br * Hidden + k1);
    float2 b0 = *reinterpret_cast<const float2 *>(base + tok * Hidden + k0);
    float2 b1 = *reinterpret_cast<const float2 *>(base + tok * Hidden + k1);
    s0.x += b0.x;
    s0.y += b0.y;
    s1.x += b1.x;
    s1.y += b1.y;
    *reinterpret_cast<float2 *>(draft + br * Hidden + k0) = s0;
    *reinterpret_cast<float2 *>(draft + br * Hidden + k1) = s1;

    float sq = (s0.x * s0.x + s0.y * s0.y) + (s1.x * s1.x + s1.y * s1.y);
    float r = rsqrtf(reduce(sq) / Hidden + 1e-6f);
    const bf16 *gamma = weight + b * Hidden;
    float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(gamma + k0));
    float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(gamma + k1));
    float2 n0 = make_float2(s0.x * r * (1.f + w0.x), s0.y * r * (1.f + w0.y));
    float2 n1 = make_float2(s1.x * r * (1.f + w1.x), s1.y * r * (1.f + w1.y));
    *reinterpret_cast<float2 *>(norm + br * Hidden + k0) = n0;
    *reinterpret_cast<float2 *>(norm + br * Hidden + k1) = n1;
    int g = b * 32 + g_local;
    xp[(g * 4 + s) * 32 + tok * 4 + tid4] = split_f16_pair(n0, n1);
    float ls = (n0.x + n0.y) + (n1.x + n1.y);
    ls += __shfl_xor_sync(0xffffffff, ls, 1);
    ls += __shfl_xor_sync(0xffffffff, ls, 2);
    if (tid4 == 0)
        reinterpret_cast<float *>(gsum + g * 8 + tok)[s] = ls;
    pdl_signal();
}

// 跨块 Split-K 计算 hc_down (256x8192) 与可选 gains (4x8192)：Splits=16, Warps=8 每 warp 恰好 1 组无循环。
template <int Splits, int Warps, int Bits, bool StreamW = false>
__global__ void mixer_down_splitk(Matrix down, Matrix gains, const uint4 * __restrict__ xp,
                                  const float4 * __restrict__ gsum, float * __restrict__ partial, int n,
                                  bool has_gain) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile = blockIdx.x;
    int split = blockIdx.y;
    constexpr int k_groups = Width >> 6; // 128
    constexpr int g_per = k_groups / Splits;
    int g0 = split * g_per;
    int g1 = g0 + g_per;
    bool is_gain = tile == 16;
    const Matrix &m = is_gain ? gains : down;
    int tile_m = is_gain ? 0 : tile;
    const uint4 *w_tile = m.pw + size_t(tile_m) * k_groups * (Bits == 8 ? 64 : 32);
    const uint2 *sb_tile = m.psb + size_t(tile_m) * k_groups * 8;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    pdl_wait();
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    for (int g = g0 + warp; g < g1; g += Warps) {
        k16_group_accum<Bits, StreamW>(w_tile, sb_tile, xp, gsum, g, lane, gid, c0, c1, n, d);
    }
    if constexpr (Warps > 1) {
        __shared__ float smem[Warps][32][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            smem[warp][lane][i] = d[i];
        __syncthreads();
        if (warp != 0)
            return;
#pragma unroll
        for (int w = 1; w < Warps; ++w)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                d[i] += smem[w][lane][i];
    }
    int out_rows = has_gain ? 260 : 256;
    float *dst = partial + size_t(split) * n * out_rows;
    if (is_gain) {
        if (gid < 4) {
            if (c0 < n)
                dst[c0 * out_rows + 256 + gid] = d[0];
            if (c1 < n)
                dst[c1 * out_rows + 256 + gid] = d[1];
        }
    } else {
        int r_lo = tile * 16 + gid, r_hi = r_lo + 8;
        if (c0 < n) {
            dst[c0 * out_rows + r_lo] = d[0];
            dst[c0 * out_rows + r_hi] = d[2];
        }
        if (c1 < n) {
            dst[c1 * out_rows + r_lo] = d[1];
            dst[c1 * out_rows + r_hi] = d[3];
        }
    }
    pdl_signal();
}

// 512 线程（16 warp、零外层循环）融合上一层 merge_experts 与本层 before RMSNorm + 双段 FP16 打包。
__global__ void merge_experts_rms_pack_short(float * __restrict__ streams, const float * __restrict__ out,
                                             const float * __restrict__ routed,
                                             const float * __restrict__ probs,
                                             const float * __restrict__ shared_gate,
                                             const float * __restrict__ gains,
                                             const bf16 * __restrict__ weight, float * __restrict__ norm,
                                             uint4 * __restrict__ xp, float4 * __restrict__ gsum) {
    int br = blockIdx.x;
    int tok = br >> 2;
    int b = br & 3;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int u_par = lane >> 4;
    int s = (lane >> 2) & 3;
    int tid4 = lane & 3;
    int g_local = warp * 2 + u_par;
    int k0 = g_local * 64 + s * 16 + tid4 * 2;
    int k1 = k0 + 8;
    pdl_wait();
    float g_inj = 2.f * sigmoid(__ldg(gains + br) * 0.25f);
    float sg = sigmoid(__ldg(shared_gate + tok));
    float2 y0 = make_float2(0.f, 0.f), y1 = make_float2(0.f, 0.f);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float wk = __ldg(probs + tok * 8 + k);
        const float *rp = routed + (tok * 8 + k) * Hidden;
        float2 r0 = __ldg(reinterpret_cast<const float2 *>(rp + k0));
        float2 r1 = __ldg(reinterpret_cast<const float2 *>(rp + k1));
        y0.x = fmaf(r0.x, wk, y0.x);
        y0.y = fmaf(r0.y, wk, y0.y);
        y1.x = fmaf(r1.x, wk, y1.x);
        y1.y = fmaf(r1.y, wk, y1.y);
    }
    float2 o0 = __ldg(reinterpret_cast<const float2 *>(out + tok * Hidden + k0));
    float2 o1 = __ldg(reinterpret_cast<const float2 *>(out + tok * Hidden + k1));
    float2 m0 = make_float2(fmaf(o0.x, sg, y0.x), fmaf(o0.y, sg, y0.y));
    float2 m1 = make_float2(fmaf(o1.x, sg, y1.x), fmaf(o1.y, sg, y1.y));
    float2 s0 = *reinterpret_cast<const float2 *>(streams + br * Hidden + k0);
    float2 s1 = *reinterpret_cast<const float2 *>(streams + br * Hidden + k1);
    s0.x = fmaf(g_inj, m0.x, s0.x);
    s0.y = fmaf(g_inj, m0.y, s0.y);
    s1.x = fmaf(g_inj, m1.x, s1.x);
    s1.y = fmaf(g_inj, m1.y, s1.y);
    *reinterpret_cast<float2 *>(streams + br * Hidden + k0) = s0;
    *reinterpret_cast<float2 *>(streams + br * Hidden + k1) = s1;

    float sq = (s0.x * s0.x + s0.y * s0.y) + (s1.x * s1.x + s1.y * s1.y);
    float r = rsqrtf(reduce(sq) / Hidden + 1e-6f);
    const bf16 *gamma = weight + b * Hidden;
    float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(gamma + k0));
    float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(gamma + k1));
    float2 n0 = make_float2(s0.x * r * (1.f + w0.x), s0.y * r * (1.f + w0.y));
    float2 n1 = make_float2(s1.x * r * (1.f + w1.x), s1.y * r * (1.f + w1.y));
    *reinterpret_cast<float2 *>(norm + br * Hidden + k0) = n0;
    *reinterpret_cast<float2 *>(norm + br * Hidden + k1) = n1;
    int g = b * 32 + g_local;
    xp[(g * 4 + s) * 32 + tok * 4 + tid4] = split_f16_pair(n0, n1);
    float ls = (n0.x + n0.y) + (n1.x + n1.y);
    ls += __shfl_xor_sync(0xffffffff, ls, 1);
    ls += __shfl_xor_sync(0xffffffff, ls, 2);
    if (tid4 == 0)
        reinterpret_cast<float *>(gsum + g * 8 + tok)[s] = ls;
    pdl_signal();
}

// 融合 MTP 2048 维 RMSNorm 与双段 FP16 打包（用于 fc_embedding）。
__global__ void rms_hidden_pack(const float * __restrict__ x, const bf16 * __restrict__ weight,
                                uint4 * __restrict__ xp, float4 * __restrict__ gsum) {
    int tok = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int u_par = lane >> 4;
    int s = (lane >> 2) & 3;
    int tid4 = lane & 3;
    float2 v0[2], v1[2];
    float sq = 0.f;
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        int g = warp * 4 + iter * 2 + u_par;
        int k0 = g * 64 + s * 16 + tid4 * 2;
        int k1 = k0 + 8;
        v0[iter] = *reinterpret_cast<const float2 *>(x + tok * Hidden + k0);
        v1[iter] = *reinterpret_cast<const float2 *>(x + tok * Hidden + k1);
        sq += (v0[iter].x * v0[iter].x + v0[iter].y * v0[iter].y) +
              (v1[iter].x * v1[iter].x + v1[iter].y * v1[iter].y);
    }
    float r = rsqrtf(reduce(sq) / Hidden + 1e-6f);
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        int g = warp * 4 + iter * 2 + u_par;
        int k0 = g * 64 + s * 16 + tid4 * 2;
        int k1 = k0 + 8;
        float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(weight + k0));
        float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(weight + k1));
        float2 n0 = make_float2(v0[iter].x * r * (1.f + w0.x), v0[iter].y * r * (1.f + w0.y));
        float2 n1 = make_float2(v1[iter].x * r * (1.f + w1.x), v1[iter].y * r * (1.f + w1.y));
        xp[(g * 4 + s) * 32 + tok * 4 + tid4] = split_f16_pair(n0, n1);
        float ls = (n0.x + n0.y) + (n1.x + n1.y);
        ls += __shfl_xor_sync(0xffffffff, ls, 1);
        ls += __shfl_xor_sync(0xffffffff, ls, 2);
        if (tid4 == 0)
            reinterpret_cast<float *>(gsum + g * 8 + tok)[s] = ls;
    }
}

// 并行按 (g=0..3, tok=0..n-1) 归约 mixer_down_splitk 16 分片、施加 silu(0.25*v)、写出 gains 并打包 256 维激活。
template <int Splits>
__global__ void reduce_hc_down_pack(const float * __restrict__ partial, float * __restrict__ gain,
                                    uint4 * __restrict__ xp, float4 * __restrict__ gsum, int n,
                                    bool has_gain) {
    int g = blockIdx.x;
    int tok = blockIdx.y;
    int t = threadIdx.x;
    int out_rows = has_gain ? 260 : 256;
    pdl_wait();
    if (t < 16) {
        int s = t >> 2;
        int tid4 = t & 3;
        int k0 = (g << 6) + s * 16 + tid4 * 2;
        int k1 = k0 + 8;
        float2 v0 = make_float2(0.f, 0.f), v1 = make_float2(0.f, 0.f);
#pragma unroll
        for (int sp = 0; sp < Splits; ++sp) {
            const float *src = partial + (sp * n + tok) * out_rows;
            float2 p0 = *reinterpret_cast<const float2 *>(src + k0);
            float2 p1 = *reinterpret_cast<const float2 *>(src + k1);
            v0.x += p0.x;
            v0.y += p0.y;
            v1.x += p1.x;
            v1.y += p1.y;
        }
        v0.x = silu(v0.x * 0.25f);
        v0.y = silu(v0.y * 0.25f);
        v1.x = silu(v1.x * 0.25f);
        v1.y = silu(v1.y * 0.25f);
        xp[(g * 4 + s) * 32 + tok * 4 + tid4] = split_f16_pair(v0, v1);
        float ls = (v0.x + v0.y) + (v1.x + v1.y);
        ls += __shfl_xor_sync(0x0000ffffu, ls, 1);
        ls += __shfl_xor_sync(0x0000ffffu, ls, 2);
        if (tid4 == 0)
            reinterpret_cast<float *>(gsum + g * 8 + tok)[s] = ls;
    }
    if (has_gain && g == 0 && t < 4) {
        float acc = 0.f;
#pragma unroll
        for (int sp = 0; sp < Splits; ++sp)
            acc += partial[(sp * n + tok) * out_rows + 256 + t];
        gain[tok * 4 + t] = acc;
    }
    pdl_signal();
}

// 16-warp 融合 hc_up (8192x256) + 四分支 combine + 直接打包 2048 维 xp/gsum 供下游使用。
template <int Bits, bool StreamW = false, bool WriteMixed = false>
__global__ void hc_up_combine_pack_k16(Matrix up, const uint4 * __restrict__ xp_in,
                                       const float4 * __restrict__ gsum_in,
                                       const float * __restrict__ norm, float * __restrict__ mixed,
                                       uint4 * __restrict__ xp_out, float4 * __restrict__ gsum_out, int n) {
    int warp = threadIdx.x >> 5;
    int b = warp >> 2;
    int g = warp & 3;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int full_tile = b * 128 + tile_m;
    const uint4 *w_tile = up.pw + size_t(full_tile) * 4 * (Bits == 8 ? 64 : 32);
    const uint2 *sb_tile = up.psb + size_t(full_tile) * 4 * 8;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    pdl_wait();
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    k16_group_accum<Bits, StreamW>(w_tile, sb_tile, xp_in, gsum_in, g, lane, gid, c0, c1, n, d);

    __shared__ float smem[4][4][32][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        smem[b][g][lane][i] = d[i];
    __syncthreads();
    int r_lo = tile_m * 16 + gid, r_hi = r_lo + 8;
    if (g == 0) {
#pragma unroll
        for (int w = 1; w < 4; ++w)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                d[i] += smem[b][w][lane][i];
        float prod[4] = {0.f, 0.f, 0.f, 0.f};
        if (c0 < n) {
            prod[0] = norm[c0 * Width + b * Hidden + r_lo] * sigmoid(d[0]);
            prod[2] = norm[c0 * Width + b * Hidden + r_hi] * sigmoid(d[2]);
        }
        if (c1 < n) {
            prod[1] = norm[c1 * Width + b * Hidden + r_lo] * sigmoid(d[1]);
            prod[3] = norm[c1 * Width + b * Hidden + r_hi] * sigmoid(d[3]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
            smem[b][0][lane][i] = prod[i];
    }
    __syncthreads();
    if (warp != 0)
        return;

    float y0 = 0.25f * ((smem[0][0][lane][0] + smem[1][0][lane][0]) +
                        (smem[2][0][lane][0] + smem[3][0][lane][0]));
    float y1 = 0.25f * ((smem[0][0][lane][1] + smem[1][0][lane][1]) +
                        (smem[2][0][lane][1] + smem[3][0][lane][1]));
    float y2 = 0.25f * ((smem[0][0][lane][2] + smem[1][0][lane][2]) +
                        (smem[2][0][lane][2] + smem[3][0][lane][2]));
    float y3 = 0.25f * ((smem[0][0][lane][3] + smem[1][0][lane][3]) +
                        (smem[2][0][lane][3] + smem[3][0][lane][3]));
    __shared__ float smem_y[DraftWidth][16];
    if (c0 < n) {
        if constexpr (WriteMixed) {
            mixed[c0 * Hidden + r_lo] = y0;
            mixed[c0 * Hidden + r_hi] = y2;
        }
        smem_y[c0][gid] = y0;
        smem_y[c0][gid + 8] = y2;
    }
    if (c1 < n) {
        if constexpr (WriteMixed) {
            mixed[c1 * Hidden + r_lo] = y1;
            mixed[c1 * Hidden + r_hi] = y3;
        }
        smem_y[c1][gid] = y1;
        smem_y[c1][gid + 8] = y3;
    }
    __syncwarp();
    float ls = 0.f;
    if (gid < n) {
        float2 v0 = make_float2(smem_y[gid][tid4 * 2], smem_y[gid][tid4 * 2 + 1]);
        float2 v1 = make_float2(smem_y[gid][8 + tid4 * 2], smem_y[gid][8 + tid4 * 2 + 1]);
        ls = (v0.x + v0.y) + (v1.x + v1.y);
        xp_out[tile_m * 32 + lane] = split_f16_pair(v0, v1);
    }
    ls += __shfl_xor_sync(0xffffffff, ls, 1);
    ls += __shfl_xor_sync(0xffffffff, ls, 2);
    if (gid < n && tid4 == 0)
        reinterpret_cast<float *>(gsum_out + (tile_m >> 2) * 8 + gid)[tile_m & 3] = ls;
    pdl_signal();
}

__global__ void activate_low(float *low) {
    int i = blockIdx.x * 256 + threadIdx.x;
    low[i] = silu(low[i] * 0.25f);
}

__global__ void combine(const float *x, const float *weights, float *mixed) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int start = blockIdx.y * Width + i;
    float y = 0;
#pragma unroll
    for (int b = 0; b < 4; b++)
        y = fmaf(x[start + b * Hidden], sigmoid(weights[start + b * Hidden]), y);
    mixed[blockIdx.y * Hidden + i] = 0.25f * y;
}

__global__ void inject(float * __restrict__ streams, const float * __restrict__ x,
                       const float * __restrict__ gate) {
    int i4 = blockIdx.x * 128 + threadIdx.x;
    int b = blockIdx.y;
    float scale = 2.f * sigmoid(gate[b] * 0.25f);
    float4 *dst = reinterpret_cast<float4 *>(streams + size_t(b) * Hidden) + i4;
    float4 cur = *dst;
    float4 add = reinterpret_cast<const float4 *>(x + size_t(b >> 2) * Hidden)[i4];
    cur.x = fmaf(scale, add.x, cur.x);
    cur.y = fmaf(scale, add.y, cur.y);
    cur.z = fmaf(scale, add.z, cur.z);
    cur.w = fmaf(scale, add.w, cur.w);
    *dst = cur;
}

struct Mixer {
    const bf16 *weight;
    Matrix down, up, gains;
    Mixer(Weights &w, const string &stem, bool inject = true)
        : weight(w.param(stem + ".hc_norm.weight", {Width})),
          down(w.matrix(stem + ".input_mix_weight_down", 256, Width)),
          up(w.matrix(stem + ".input_mix_weight_up", Width, 256)),
          gains(inject ? w.matrix(stem + ".block_inject_weight", 4, Width) : Matrix{}) {}

    bool fast_ready(bool has_gain) const {
        return down.pw && up.pw && (!has_gain || (gains.pw && gains.bits == down.bits));
    }

    void mix_packed_k16(Device &gpu, int n, const float *norm, float *mixed, float *gain, float *split_part,
                        uint4 *xp, float4 *gsum, uint4 *xp_alt, float4 *gsum_alt,
                        bool write_mixed = false) const {
        bool has_gain = gain != nullptr;
        int tiles = has_gain ? 17 : 16;
        if (down.bits == 4) {
            launch_pdl(dim3(tiles, 16), 256, gpu.stream, mixer_down_splitk<16, 8, 4, true>, down, gains,
                       (const uint4 *)xp, (const float4 *)gsum, split_part, n, has_gain);
        } else {
            launch_pdl(dim3(tiles, 16), 256, gpu.stream, mixer_down_splitk<16, 8, 8, false>, down, gains,
                       (const uint4 *)xp, (const float4 *)gsum, split_part, n, has_gain);
        }
        launch_pdl(dim3(4, n), 32, gpu.stream, reduce_hc_down_pack<16>, (const float *)split_part, gain,
                   xp_alt, gsum_alt, n, has_gain);
        if (up.bits == 4) {
            if (write_mixed) {
                launch_pdl(Hidden / 16, 512, gpu.stream, hc_up_combine_pack_k16<4, true, true>, up,
                           (const uint4 *)xp_alt, (const float4 *)gsum_alt, norm, mixed, xp, gsum, n);
            } else {
                launch_pdl(Hidden / 16, 512, gpu.stream, hc_up_combine_pack_k16<4, true, false>, up,
                           (const uint4 *)xp_alt, (const float4 *)gsum_alt, norm, mixed, xp, gsum, n);
            }
        } else {
            if (write_mixed) {
                launch_pdl(Hidden / 16, 512, gpu.stream, hc_up_combine_pack_k16<8, false, true>, up,
                           (const uint4 *)xp_alt, (const float4 *)gsum_alt, norm, mixed, xp, gsum, n);
            } else {
                launch_pdl(Hidden / 16, 512, gpu.stream, hc_up_combine_pack_k16<8, false, false>, up,
                           (const uint4 *)xp_alt, (const float4 *)gsum_alt, norm, mixed, xp, gsum, n);
            }
        }
    }

    bool mix(Device &gpu, const float *input, int n, float *norm, float *low, float *gates, float *mixed,
             float *gain, float *split_part, uint4 *xp, float4 *gsum, uint4 *xp_alt, float4 *gsum_alt,
             bool write_mixed = false) const {
        if (n <= DraftWidth && fast_ready(gain != nullptr)) {
            launch_pdl(n * 4, 512, gpu.stream, rms_pack_short<0>, input, (float *)nullptr,
                       (const float *)nullptr, (const float *)nullptr, weight, norm, xp, gsum, n);
            mix_packed_k16(gpu, n, norm, mixed, gain, split_part, xp, gsum, xp_alt, gsum_alt, write_mixed);
            return true;
        }
        rms<<<n * 4, 256, 0, gpu.stream>>>(input, weight, norm, Hidden, 4);
        if (n <= DraftWidth && !down.pw && (!gain || !gains.pw) && (!gain || down.bits == gains.bits) &&
            down.bits != 16) {
            dim3 grid(n, gain ? 260 : 256);
            if (down.bits == 4)
                mixer_input<4><<<grid, 256, 0, gpu.stream>>>(down, gains, norm, low, gain);
            else
                mixer_input<8><<<grid, 256, 0, gpu.stream>>>(down, gains, norm, low, gain);
        } else {
            linear(gpu, down, norm, low, n, xp, gsum);
            if (gain) {
                bool same = (linear_uses_cublas(gpu, down, n) == linear_uses_cublas(gpu, gains, n)) &&
                            (down.pw != nullptr);
                linear(gpu, gains, norm, gain, n, xp, gsum, same);
            }
            activate_low<<<n, 256, 0, gpu.stream>>>(low);
        }
        linear(gpu, up, low, gates, n, xp, gsum);
        combine<<<dim3(Hidden / 256, n), 256, 0, gpu.stream>>>(norm, gates, mixed);
        return false;
    }

    bool mtp_add_and_mix(Device &gpu, float *draft, const float *base, float *norm, float *mixed,
                         float *gain, float *split_part, uint4 *xp, float4 *gsum, uint4 *xp_alt,
                         float4 *gsum_alt, int n = 1) const {
        launch_pdl(n * 4, 512, gpu.stream, mtp_add_rms_pack_short, draft, base, weight, norm, xp, gsum);
        mix_packed_k16(gpu, n, norm, mixed, gain, split_part, xp, gsum, xp_alt, gsum_alt, false);
        return true;
    }

    bool merge_experts_and_mix(Device &gpu, float *streams, const float *out, const float *routed,
                               const float *probs, const float *shared_gate, int n, float *norm,
                               float *mixed, float *gain, float *split_part, uint4 *xp, float4 *gsum,
                               uint4 *xp_alt, float4 *gsum_alt, bool has_gain = true,
                               bool write_mixed = false) const {
        launch_pdl(n * 4, 512, gpu.stream, merge_experts_rms_pack_short, streams, out, routed, probs,
                   shared_gate, (const float *)gain, weight, norm, xp, gsum);
        mix_packed_k16(gpu, n, norm, mixed, has_gain ? gain : nullptr, split_part, xp, gsum, xp_alt,
                       gsum_alt, write_mixed);
        return true;
    }

    bool inject_and_mix(Device &gpu, float *streams, const float *block, int n, float *norm, float *low,
                        float *gates, float *mixed, float *gain, float *split_part, uint4 *xp,
                        float4 *gsum, uint4 *xp_alt, float4 *gsum_alt, bool split8_block,
                        bool write_mixed = false) const {
        if (n <= DraftWidth && fast_ready(true)) {
            if (split8_block) {
                launch_pdl(n * 4, 512, gpu.stream, rms_pack_short<8>, (const float *)streams, streams,
                           (const float *)split_part, (const float *)gain, weight, norm, xp, gsum, n);
            } else {
                launch_pdl(n * 4, 512, gpu.stream, rms_pack_short<1>, (const float *)streams, streams,
                           block, (const float *)gain, weight, norm, xp, gsum, n);
            }
            mix_packed_k16(gpu, n, norm, mixed, gain, split_part, xp, gsum, xp_alt, gsum_alt, write_mixed);
            return true;
        }
        inject<<<dim3((Hidden / 4) / 128, n * 4), 128, 0, gpu.stream>>>(streams, block, gain);
        return mix(gpu, streams, n, norm, low, gates, mixed, gain, split_part, xp, gsum, xp_alt, gsum_alt,
                   write_mixed);
    }
};

struct Winner {
    float score;
    u32 token;
};

constexpr int TopTile = 512;
constexpr int MaxTop = 64;

// 图内 Warp 级 Top-K 第一段：每 warp 处理 512 列（16 寄存器/线程，float4 向量化读取，零共享内存，严格小 ID 平分优先）。
__global__ void topk_tiles_params(const Params * __restrict__ p, const float * __restrict__ logits,
                                  Winner * __restrict__ tile_out, int cols, int tiles) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tile = blockIdx.x * 4 + warp;
    if (tile >= tiles)
        return;
    int row = blockIdx.y;
    int k = p->topk_k;
    u32 mask0 = p->mask0;
    u32 mask1 = p->mask1;
    const float *src = logits + size_t(row) * cols;
    int base = tile * TopTile;

    pdl_wait();
    float vals[16];
    float best_val = -INFINITY;
    int best_slot = -1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c0 = base + i * 128 + lane * 4;
        float4 v = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        if (c0 + 3 < cols) {
            v = __ldg(reinterpret_cast<const float4 *>(src + c0));
        } else {
            if (c0 < cols)
                v.x = __ldg(src + c0);
            if (c0 + 1 < cols)
                v.y = __ldg(src + c0 + 1);
            if (c0 + 2 < cols)
                v.z = __ldg(src + c0 + 2);
        }
        float tmp[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int j = i * 4 + s;
            u32 id = u32(c0 + s);
            float x = (c0 + s < cols && id != mask0 && id != mask1 && isfinite(tmp[s])) ? tmp[s] : -INFINITY;
            vals[j] = x;
            if (x > best_val) {
                best_val = x;
                best_slot = j;
            }
        }
    }
    u32 best_id =
        best_slot >= 0 ? u32(base + (best_slot >> 2) * 128 + lane * 4 + (best_slot & 3)) : UINT32_MAX;
    Winner *dst = tile_out + (size_t(row) * tiles + tile) * k;
    for (int r = 0; r < k; ++r) {
        float gmax = warp_max(best_val);
        u32 gid = (best_val == gmax && gmax > -INFINITY) ? best_id : UINT32_MAX;
        gid = __reduce_min_sync(0xffffffff, gid);
        if (lane == 0)
            dst[r] = {gmax > -INFINITY ? gmax : -INFINITY, gid};
        if (best_id == gid && gid != UINT32_MAX) {
            vals[best_slot] = -INFINITY;
            best_val = -INFINITY;
            best_slot = -1;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (vals[j] > best_val) {
                    best_val = vals[j];
                    best_slot = j;
                }
            }
            best_id = best_slot >= 0 ? u32(base + (best_slot >> 2) * 128 + lane * 4 + (best_slot & 3))
                                     : UINT32_MAX;
        }
    }
    pdl_signal();
}

// 图内 Top-K 第二段：512 线程归并最多 512 个已排序分片（仅在胜出分片推进游标，每行仅读 ~500 项）。
__global__ void topk_merge_params(const Params * __restrict__ p, const Winner * __restrict__ tile_out,
                                  Winner * __restrict__ out, int tiles) {
    int row = blockIdx.x;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int k = p->topk_k;
    pdl_wait();
    int ptr = 0;
    const Winner *src = tile_out + (size_t(row) * tiles + t) * k;
    Winner cur = (t < tiles) ? src[0] : Winner{-INFINITY, UINT32_MAX};
    __shared__ float s_val[16];
    __shared__ u32 s_id[16];
    __shared__ float s_gmax;
    __shared__ u32 s_gid;
    for (int r = 0; r < k; ++r) {
        float wmax = warp_max(cur.score);
        u32 wid = (cur.score == wmax && wmax > -INFINITY) ? cur.token : UINT32_MAX;
        wid = __reduce_min_sync(0xffffffff, wid);
        if (lane == 0) {
            s_val[warp] = wmax;
            s_id[warp] = wid;
        }
        __syncthreads();
        if (warp == 0) {
            float v = lane < 16 ? s_val[lane] : -INFINITY;
            u32 id = lane < 16 ? s_id[lane] : UINT32_MAX;
            float gmax = warp_max(v);
            u32 gid = (v == gmax && gmax > -INFINITY) ? id : UINT32_MAX;
            gid = __reduce_min_sync(0xffffffff, gid);
            if (lane == 0) {
                s_gmax = gmax > -INFINITY ? gmax : -INFINITY;
                s_gid = gid;
                out[row * k + r] = {s_gmax, s_gid};
            }
        }
        __syncthreads();
        if (t < tiles && cur.token == s_gid && s_gid != UINT32_MAX) {
            ++ptr;
            cur = (ptr < k) ? src[ptr] : Winner{-INFINITY, UINT32_MAX};
        }
    }
    pdl_signal();
}

__device__ Winner best(Winner candidate) {
    __shared__ u32 ids[8];
    float value = reduce<true>(candidate.score);
    u32 id = candidate.score == value ? candidate.token : UINT32_MAX;
    id = __reduce_min_sync(0xffffffff, id);
    if (!(threadIdx.x & 31))
        ids[threadIdx.x / 32] = id;
    __syncthreads();
    int lane = threadIdx.x & 31;
    id = __reduce_min_sync(0xffffffff, lane < 8 ? ids[lane] : UINT32_MAX);
    return {value, id};
}

constexpr int VocabBlocks = Vocab / 256;
__global__ void local_best(const float *logits, Winner *winners, u32 a, u32 b) {
    u32 id = blockIdx.x * 256 + threadIdx.x;
    float x = logits[blockIdx.y * Vocab + id];
    auto winner = best({id == a || id == b || !isfinite(x) ? -INFINITY : x, id});
    if (threadIdx.x == 0)
        winners[blockIdx.y * VocabBlocks + blockIdx.x] = winner;
}

__global__ void local_best_params(const Params *p, const float *logits, Winner *winners) {
    u32 id = blockIdx.x * 256 + threadIdx.x;
    pdl_wait();
    float x = logits[blockIdx.y * Vocab + id];
    auto winner = best({id == p->mask0 || id == p->mask1 || !isfinite(x) ? -INFINITY : x, id});
    if (threadIdx.x == 0)
        winners[blockIdx.y * VocabBlocks + blockIdx.x] = winner;
    pdl_signal();
}

__global__ void global_best(const Winner *winners, u32 *ids, int blocks) {
    pdl_wait();
    Winner value{-INFINITY, UINT32_MAX};
    for (int i = threadIdx.x; i < blocks; i += blockDim.x) {
        auto w = winners[blockIdx.x * blocks + i];
        if (w.score > value.score || (w.score == value.score && w.token < value.token))
            value = w;
    }
    auto winner = best(value);
    if (threadIdx.x == 0)
        ids[blockIdx.x] = isfinite(winner.score) ? winner.token : UINT32_MAX;
}

// MTP 单遍扫描提取最大值与局部 exp 和，省去一次全词表 logits 读与两次核启动。
__global__ void local_best_mass(const float * __restrict__ logits, Winner * __restrict__ winners,
                                float * __restrict__ block_mass) {
    u32 id = blockIdx.x * 256 + threadIdx.x;
    pdl_wait();
    float x = logits[id];
    float valid = isfinite(x) ? x : -INFINITY;
    auto w = best({valid, id});
    float m = reduce(isfinite(valid) && isfinite(w.score) ? expf(valid - w.score) : 0.f);
    if (threadIdx.x == 0) {
        winners[blockIdx.x] = w;
        block_mass[blockIdx.x] = m;
    }
    pdl_signal();
}

__global__ void global_best_mass(const Winner * __restrict__ winners, const float * __restrict__ block_mass,
                                 u32 * __restrict__ ids, float * __restrict__ out_prob, int blocks) {
    pdl_wait();
    Winner value{-INFINITY, UINT32_MAX};
    for (int i = threadIdx.x; i < blocks; i += blockDim.x) {
        auto w = winners[i];
        if (w.score > value.score || (w.score == value.score && w.token < value.token))
            value = w;
    }
    auto winner = best(value);
    float total = 0.f;
    if (isfinite(winner.score)) {
        for (int i = threadIdx.x; i < blocks; i += blockDim.x) {
            auto w = winners[i];
            if (isfinite(w.score))
                total += block_mass[i] * expf(w.score - winner.score);
        }
    }
    total = reduce(total);
    if (threadIdx.x == 0) {
        ids[0] = isfinite(winner.score) ? winner.token : UINT32_MAX;
        out_prob[0] = (isfinite(winner.score) && total > 0.f) ? (1.f / total) : 0.f;
    }
}

// 批量异构会话 Top-K / Greedy 提取（支持同一批内混排 Greedy、不同 k/mask 的 TopK 与稠密 logits 请求）。
__global__ void topk_tiles_batch(const BatchSlot * __restrict__ slots, int row_offset,
                                 const float * __restrict__ logits, Winner * __restrict__ tile_out,
                                 int cols, int tiles) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tile = blockIdx.x * 4 + warp;
    if (tile >= tiles)
        return;
    int row = blockIdx.y;
    BatchSlot bs = slots[row_offset + row];
    int k = bs.topk_k;
    if (k <= 0)
        return;
    u32 mask0 = bs.mask0;
    u32 mask1 = bs.mask1;
    const float *src = logits + size_t(row) * cols;
    int base = tile * TopTile;

    float vals[16];
    float best_val = -INFINITY;
    int best_slot = -1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c0 = base + i * 128 + lane * 4;
        float4 v = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        if (c0 + 3 < cols) {
            v = __ldg(reinterpret_cast<const float4 *>(src + c0));
        } else {
            if (c0 < cols)
                v.x = __ldg(src + c0);
            if (c0 + 1 < cols)
                v.y = __ldg(src + c0 + 1);
            if (c0 + 2 < cols)
                v.z = __ldg(src + c0 + 2);
        }
        float tmp[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int j = i * 4 + s;
            u32 id = u32(c0 + s);
            float x = (c0 + s < cols && id != mask0 && id != mask1 && isfinite(tmp[s])) ? tmp[s] : -INFINITY;
            vals[j] = x;
            if (x > best_val) {
                best_val = x;
                best_slot = j;
            }
        }
    }
    u32 best_id =
        best_slot >= 0 ? u32(base + (best_slot >> 2) * 128 + lane * 4 + (best_slot & 3)) : UINT32_MAX;
    Winner *dst = tile_out + (size_t(row) * tiles + tile) * MaxTop;
    for (int r = 0; r < k; ++r) {
        float gmax = warp_max(best_val);
        u32 gid = (best_val == gmax && gmax > -INFINITY) ? best_id : UINT32_MAX;
        gid = __reduce_min_sync(0xffffffff, gid);
        if (lane == 0)
            dst[r] = {gmax > -INFINITY ? gmax : -INFINITY, gid};
        if (best_id == gid && gid != UINT32_MAX) {
            vals[best_slot] = -INFINITY;
            best_val = -INFINITY;
            best_slot = -1;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (vals[j] > best_val) {
                    best_val = vals[j];
                    best_slot = j;
                }
            }
            best_id = best_slot >= 0 ? u32(base + (best_slot >> 2) * 128 + lane * 4 + (best_slot & 3))
                                     : UINT32_MAX;
        }
    }
}

__global__ void topk_merge_batch(const BatchSlot * __restrict__ slots, int row_offset,
                                 const Winner * __restrict__ tile_out, Winner * __restrict__ out,
                                 int tiles) {
    int row = blockIdx.x;
    BatchSlot bs = slots[row_offset + row];
    int k = bs.topk_k;
    if (k <= 0)
        return;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int ptr = 0;
    const Winner *src = tile_out + (size_t(row) * tiles + t) * MaxTop;
    Winner cur = (t < tiles) ? src[0] : Winner{-INFINITY, UINT32_MAX};
    __shared__ float s_val[16];
    __shared__ u32 s_id[16];
    __shared__ float s_gmax;
    __shared__ u32 s_gid;
    for (int r = 0; r < k; ++r) {
        float wmax = warp_max(cur.score);
        u32 wid = (cur.score == wmax && wmax > -INFINITY) ? cur.token : UINT32_MAX;
        wid = __reduce_min_sync(0xffffffff, wid);
        if (lane == 0) {
            s_val[warp] = wmax;
            s_id[warp] = wid;
        }
        __syncthreads();
        if (warp == 0) {
            float v = lane < 16 ? s_val[lane] : -INFINITY;
            u32 id = lane < 16 ? s_id[lane] : UINT32_MAX;
            float gmax = warp_max(v);
            u32 gid = (v == gmax && gmax > -INFINITY) ? id : UINT32_MAX;
            gid = __reduce_min_sync(0xffffffff, gid);
            if (lane == 0) {
                s_gmax = gmax > -INFINITY ? gmax : -INFINITY;
                s_gid = gid;
                out[(row_offset + row) * MaxTop + r] = {s_gmax, s_gid};
            }
        }
        __syncthreads();
        if (t < tiles && cur.token == s_gid && s_gid != UINT32_MAX) {
            ++ptr;
            cur = (ptr < k) ? src[ptr] : Winner{-INFINITY, UINT32_MAX};
        }
    }
}

__global__ void local_best_batch(const BatchSlot * __restrict__ slots, int row_offset,
                                 const float * __restrict__ logits, Winner * __restrict__ winners) {
    int row = blockIdx.y;
    BatchSlot bs = slots[row_offset + row];
    if (bs.topk_k != -1)
        return;
    u32 id = blockIdx.x * 256 + threadIdx.x;
    float x = logits[size_t(row) * Vocab + id];
    auto winner = best({id == bs.mask0 || id == bs.mask1 || !isfinite(x) ? -INFINITY : x, id});
    if (threadIdx.x == 0)
        winners[size_t(row) * VocabBlocks + blockIdx.x] = winner;
}

__global__ void global_best_batch(const BatchSlot * __restrict__ slots, int row_offset,
                                  const Winner * __restrict__ winners, u32 * __restrict__ ids) {
    int row = blockIdx.x;
    if (slots[row_offset + row].topk_k != -1)
        return;
    Winner value{-INFINITY, UINT32_MAX};
    for (int i = threadIdx.x; i < VocabBlocks; i += blockDim.x) {
        auto w = winners[size_t(row) * VocabBlocks + i];
        if (w.score > value.score || (w.score == value.score && w.token < value.token))
            value = w;
    }
    auto winner = best(value);
    if (threadIdx.x == 0)
        ids[row_offset + row] = isfinite(winner.score) ? winner.token : UINT32_MAX;
}
}
