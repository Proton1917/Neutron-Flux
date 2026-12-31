#pragma once
#include "device.cuh"
#include "lt_padding.h"
#include "nvfp4_tuning.h"
#include <cstring>
#include <cub/block/block_radix_sort.cuh>
#include <cuda_fp16.h>
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
#include <cuda_fp4.h>
#endif

namespace flux {

struct Matrix {
    const u32 *packed;
    const bf16 *scale;
    const bf16 *bias;
    float *dense;
    int rows, cols, bits, group;
    const uint4 *pw = nullptr;
    const uint2 *psb = nullptr;
    float global_scale = 1.f;
    const float *expert_scale2 = nullptr;
    float fp8_w_scale = 0.f;
    bool fp8_per_tensor = false;
    const uint8_t *lt_w = nullptr;
    const uint8_t *lt_sw = nullptr;
    const uint8_t *raw_s = nullptr;
    const float *fp8_blk_s = nullptr;
    int fp8_s_cols = 0;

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

__device__ __forceinline__ float4 decode_e4m3x4_f32(u32 packed4) {
    u32 h0 = decode_fp8_f16(packed4, 0);
    u32 h1 = decode_fp8_f16(packed4, 16);
    float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h0));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h1));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

// OCP MXFP4 UE8M0（单字节 2^(e-127)）纯寄存器单指令移位解码。
__device__ __forceinline__ float ue8m0_to_f32(u32 b) {
    u32 e = b & 0xffu;
    if (e == 255u)
        return 0.f;
    if (e == 0u)
        return 5.877471754111438e-39f; // 2^-127
    return __uint_as_float(e << 23);
}

// NVFP4 / MXFP4 E2M1 解码至 FP16x2：Blackwell sm_120a 走 1 周期硬件 cvt.rn.f16x2.e2m1x2，旧架构回落零查表整数解码。
// sh ∈ {0, 4, 8, 12} 对应打包字内的第 0..3 个相邻双 nibble 字节（byte_shift = sh * 2）。
__device__ __forceinline__ u32 e2m1_nib_to_f16(u32 nib) {
    u32 u = nib & 7u;
    u32 mag = u ? (0x3800u + ((u >= 2u ? u : 0u) << 9)) : 0u;
    return ((nib & 8u) << 12) | mag;
}

__device__ __forceinline__ u32 decode_e2m1_f16(u32 w, int sh) {
    u32 b = (w >> (sh << 1)) & 0xffu;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    __half2 h2 = __nv_cvt_fp4x2_to_halfraw2(__nv_fp4x2_storage_t(b), __NV_E2M1);
    return *reinterpret_cast<const u32 *>(&h2);
#else
    return e2m1_nib_to_f16(b & 15u) | (e2m1_nib_to_f16(b >> 4) << 16);
#endif
}

// Blackwell cuBLASLt 128x4 块缩放因子重排下标（F8_128x4，已在 sm_120 实测 max_abs_err=0.0）。
__device__ __forceinline__ size_t swizzle_sf_128x4(int r, int c, int padded_c) {
    int macro_r = r >> 7;
    int rem_r = r & 127;
    int sub_r = rem_r >> 5;
    int lane_r = rem_r & 31;
    int macro_c = c >> 2;
    int sub_c = c & 3;
    return (((size_t(macro_r) * (padded_c >> 2) + macro_c) * 32 + lane_r) * 16) + sub_r * 4 + sub_c;
}

// 将 OCP MXFP4 UE8M0 指数精确左移 +8 位（*256）映射至无损 E4M3FN 字节（覆盖 2^-17..2^0 全范围，零精度损失）。
__device__ __forceinline__ uint8_t ue8m0_shift8_to_e4m3(u32 e) {
    e &= 0xffu;
    if (e == 255u)
        return 0u;
    int exp = int(e) - 119; // (e - 127) + 8
    if (exp >= -6) {
        if (exp > 8)
            return 0x78u; // 256.0
        return uint8_t((exp + 7) << 3);
    }
    if (exp == -7)
        return 0x04u;
    if (exp == -8)
        return 0x02u;
    if (exp == -9)
        return 0x01u;
    return 0u;
}

// 单步 FP16x2 硬件 FMA 点积（安全 0.25x 缩放覆盖 |x|<=43,600，配合 1 周期 cvt.e2m1x2 跑满 GDDR7 带宽）。
__device__ __forceinline__ float fp4_dot4_h2(u32 w, int s0, int s1, __half2 hx0, __half2 hx1) {
    u32 q0_u = decode_e2m1_f16(w, s0);
    u32 q1_u = decode_e2m1_f16(w, s1);
    __half2 q0 = *reinterpret_cast<const __half2 *>(&q0_u);
    __half2 q1 = *reinterpret_cast<const __half2 *>(&q1_u);
    __half2 acc = __hfma2(q1, hx1, __hmul2(q0, hx0));
    float2 f = __half22float2(acc);
    return f.x + f.y;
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

__device__ __forceinline__ void std_ldmatrix_x4(u32 r[4], const void *smem_ptr) {
    u32 addr = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void std_ldmatrix_x2(u32 r[2], const void *smem_ptr) {
    u32 addr = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(addr));
}

__device__ __forceinline__ void std_ldmatrix_x4_trans(u32 r[4], const void *smem_ptr) {
    u32 addr = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void std_cp_async_16(void *smem_ptr, const void *gmem_ptr) {
    u32 addr = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void std_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N> __device__ __forceinline__ void std_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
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

__global__ void cast_to_f32(const void *src, float *dst, size_t count, int dtype) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = read_scalar_f32(src, i, dtype);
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

__global__ void f32_to_h2_scaled4(const float * __restrict__ src, __half2 * __restrict__ dst,
                                  size_t count4) {
    pdl_wait();
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count4) {
        float4 v = __ldg(reinterpret_cast<const float4 *>(src) + i);
        __half2 lo = __float22half2_rn(make_float2(clamp_f16(v.x * 0.25f), clamp_f16(v.y * 0.25f)));
        __half2 hi = __float22half2_rn(make_float2(clamp_f16(v.z * 0.25f), clamp_f16(v.w * 0.25f)));
        reinterpret_cast<uint2 *>(dst)[i] =
            make_uint2(*reinterpret_cast<const u32 *>(&lo), *reinterpret_cast<const u32 *>(&hi));
    }
    pdl_signal();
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

// NVFP4 (bits=5, 4.5 bpp) / MXFP4 (bits=10, 4.25 bpp) 打包权重 SMEM 128B 全合并直解至 L2 常驻 FP16 暂存条带。
template <bool IsMx>
__global__ void unpack_fp4_to_f16(Matrix w, __half * __restrict__ dst, int row_off, int strip_rows) {
    int tile_m = (row_off >> 4) + blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = blockIdx.y * 4 + warp;
    int k_groups = w.cols >> 6;
    if (g >= k_groups)
        return;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    size_t ti = size_t(tile_m) * k_groups + g;
    uint4 wq = __ldg(w.pw + ti * 32 + lane);
    float sl0, sl1, sl2, sl3, sh0, sh1, sh2, sh3;
    if constexpr (IsMx) {
        u32 sb = __ldg(reinterpret_cast<const u32 *>(w.psb) + ti * 8 + gid);
        sl0 = sl1 = ue8m0_to_f32(sb);
        sl2 = sl3 = ue8m0_to_f32(sb >> 8);
        sh0 = sh1 = ue8m0_to_f32(sb >> 16);
        sh2 = sh3 = ue8m0_to_f32(sb >> 24);
    } else {
        uint2 sb = __ldg(w.psb + ti * 8 + gid);
        float4 fl = decode_e4m3x4_f32(sb.x);
        float4 fh = decode_e4m3x4_f32(sb.y);
        float g2 = w.global_scale;
        sl0 = fl.x * g2;
        sl1 = fl.y * g2;
        sl2 = fl.z * g2;
        sl3 = fl.w * g2;
        sh0 = fh.x * g2;
        sh1 = fh.y * g2;
        sh2 = fh.z * g2;
        sh3 = fh.w * g2;
    }
    __align__(16) __shared__ __half s_tile[4][16][64];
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
    emit(s_tile[warp][gid], wq.x, wq.y, sl0, sl1, sl2, sl3);
    emit(s_tile[warp][gid + 8], wq.z, wq.w, sh0, sh1, sh2, sh3);
    __syncwarp();
    int k_base = g << 6;
    int r4 = lane >> 3;
    int v8 = lane & 7;
    int row_base = blockIdx.x * 16;
#pragma unroll
    for (int rb = 0; rb < 16; rb += 4) {
        int rr = row_base + rb + r4;
        if (rr < strip_rows && (row_off + rr) < w.rows) {
            reinterpret_cast<uint4 *>(dst + size_t(rr) * w.cols + k_base)[v8] =
                reinterpret_cast<const uint4 *>(s_tile[warp][rb + r4])[v8];
        }
    }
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
            int eff_bn = block_n > 0 ? block_n : (s_rows > 1 ? (total_rows + s_rows - 1) / s_rows : total_rows);
            int eff_bk = block_k > 0 ? block_k : (s_cols > 1 ? (cols + s_cols - 1) / s_cols : cols);
            int sr = s_rows == 1 ? 0 : (r / eff_bn);
            int sc = s_cols == 1 ? 0 : ((g << 6) / eff_bk);
            sr = min(sr, s_rows - 1);
            sc = min(sc, s_cols - 1);
            return read_scalar_f32(src_s, size_t(sr) * s_cols + sc, s_dtype);
        };
        float2 pair = make_float2(get_scale(r_lo), get_scale(r_hi));
        dst_sb[ti * 8 + gid] = *reinterpret_cast<const uint2 *>(&pair);
    }
}

// 紧凑 4.5-bit NVFP4 (weight[N, K/2] E2M1 + weight_scale[N, K/16] E4M3)：dst_sb 每 (ti, gid) 仅存 1 个 uint2（8B，较原 32B 省 4x 显存与带宽）。
__global__ void pack_nvfp4_k16(const uint8_t *src_w, const uint8_t *src_s, uint4 *dst_w, uint2 *dst_sb,
                               int total_rows, int cols) {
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
        auto pair_b = [&](int k) -> u32 {
            return nib(r, k) | (nib(r, k + 1) << 4);
        };
        return pair_b(k0) | (pair_b(k0 + 8) << 8) | (pair_b(k1) << 16) | (pair_b(k1 + 8) << 24);
    };
    size_t ti = size_t(tile_m) * k_groups + g;
    dst_w[ti * 32 + lane] =
        make_uint4(pack_half(r_lo, 0), pack_half(r_lo, 2), pack_half(r_hi, 0), pack_half(r_hi, 2));
    if (tid4 == 0) {
        auto pack4_s = [&](int r) -> u32 {
            if (r >= total_rows)
                return 0u;
            const uint8_t *p = src_s + size_t(r) * s_cols + g * 4;
            return u32(p[0]) | (u32(p[1]) << 8) | (u32(p[2]) << 16) | (u32(p[3]) << 24);
        };
        dst_sb[ti * 8 + gid] = make_uint2(pack4_s(r_lo), pack4_s(r_hi));
    }
}

// 紧凑 4.25-bit OCP MXFP4 (weight_packed[N, K/2] E2M1 + weight_scale[N, K/32] UE8M0)：dst_sb 每 (ti, gid) 仅存 1 个 u32（4B）。
__global__ void pack_mxfp4_k16(const uint8_t *src_w, const uint8_t *src_s, uint4 *dst_w, u32 *dst_sb,
                               int total_rows, int cols) {
    int k_groups = cols >> 6;
    int s_cols = cols >> 5; // K / 32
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
        auto pair_b = [&](int k) -> u32 {
            return nib(r, k) | (nib(r, k + 1) << 4);
        };
        return pair_b(k0) | (pair_b(k0 + 8) << 8) | (pair_b(k1) << 16) | (pair_b(k1 + 8) << 24);
    };
    size_t ti = size_t(tile_m) * k_groups + g;
    dst_w[ti * 32 + lane] =
        make_uint4(pack_half(r_lo, 0), pack_half(r_lo, 2), pack_half(r_hi, 0), pack_half(r_hi, 2));
    if (tid4 == 0) {
        u32 l0 = r_lo < total_rows ? u32(src_s[size_t(r_lo) * s_cols + g * 2 + 0]) : 255u;
        u32 l1 = r_lo < total_rows ? u32(src_s[size_t(r_lo) * s_cols + g * 2 + 1]) : 255u;
        u32 h0 = r_hi < total_rows ? u32(src_s[size_t(r_hi) * s_cols + g * 2 + 0]) : 255u;
        u32 h1 = r_hi < total_rows ? u32(src_s[size_t(r_hi) * s_cols + g * 2 + 1]) : 255u;
        dst_sb[ti * 8 + gid] = l0 | (l1 << 8) | (h0 << 16) | (h1 << 24);
    }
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

// 加载期将 MXFP4 / NVFP4 块缩放一次性预重排至 Blackwell cublasLt 128x4 格式（零权重拷贝，消除运行时解包开销）。
__global__ void swizzle_mxfp4_scales(const uint8_t * __restrict__ src_s, uint8_t * __restrict__ dst_sw,
                                     int rows, int cols) {
    int r = blockIdx.x;
    int g = blockIdx.y * blockDim.x + threadIdx.x;
    int k_groups = cols >> 6;
    if (r >= rows || g >= k_groups)
        return;
    int s_cols = cols >> 5;
    int pad_sc = cols >> 4;
    const uint8_t *p = src_s + size_t(r) * s_cols + g * 2;
    u32 l0 = ue8m0_shift8_to_e4m3(p[0]);
    u32 l1 = ue8m0_shift8_to_e4m3(p[1]);
    *reinterpret_cast<u32 *>(dst_sw + swizzle_sf_128x4(r, g * 4, pad_sc)) =
        l0 | (l0 << 8) | (l1 << 16) | (l1 << 24);
}

__global__ void swizzle_nvfp4_scales(const uint8_t * __restrict__ src_s, uint8_t * __restrict__ dst_sw,
                                     int rows, int cols) {
    int r = blockIdx.x;
    int g = blockIdx.y * blockDim.x + threadIdx.x;
    int k_groups = cols >> 6;
    if (r >= rows || g >= k_groups)
        return;
    int pad_sc = cols >> 4;
    u32 v = *reinterpret_cast<const u32 *>(src_s + size_t(r) * pad_sc + g * 4);
    *reinterpret_cast<u32 *>(dst_sw + swizzle_sf_128x4(r, g * 4, pad_sc)) = v;
}

// 行主序原生 FP4 / Per-Tensor FP8 解包至 L2 常驻 FP16（仅用于 lm_head 与无损 W4A16 回退路径）。
template <bool IsMx>
__global__ void unpack_fp4_rm_to_f16(Matrix w, __half * __restrict__ dst, int row_off, int strip_rows) {
    int r = blockIdx.x;
    int v = blockIdx.y * blockDim.x + threadIdx.x; // each thread unpacks 16 weights (8 bytes)
    int vecs = w.cols >> 4;
    if (r >= strip_rows || (row_off + r) >= w.rows || v >= vecs)
        return;
    int gr = row_off + r;
    uint2 raw = __ldg(reinterpret_cast<const uint2 *>(w.lt_w + size_t(gr) * (w.cols >> 1)) + v);
    float sc;
    if constexpr (IsMx) {
        sc = ue8m0_to_f32(__ldg(w.raw_s + size_t(gr) * (w.cols >> 5) + (v >> 1)));
    } else {
        uint8_t sb = __ldg(w.lt_sw + swizzle_sf_128x4(gr, v, w.cols >> 4));
        sc = e4m3_to_f32(sb) * w.global_scale;
    }
    __half2 *out = reinterpret_cast<__half2 *>(dst + size_t(r) * w.cols) + v * 8;
    auto emit4 = [&](u32 word, int o) {
        u32 q0 = decode_e2m1_f16(word, 0), q1 = decode_e2m1_f16(word, 4);
        u32 q2 = decode_e2m1_f16(word, 8), q3 = decode_e2m1_f16(word, 12);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&q0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&q1));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&q2));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&q3));
        out[o + 0] = __float22half2_rn(make_float2(f0.x * sc, f0.y * sc));
        out[o + 1] = __float22half2_rn(make_float2(f1.x * sc, f1.y * sc));
        out[o + 2] = __float22half2_rn(make_float2(f2.x * sc, f2.y * sc));
        out[o + 3] = __float22half2_rn(make_float2(f3.x * sc, f3.y * sc));
    };
    emit4(raw.x, 0);
    emit4(raw.y, 4);
}

__global__ void unpack_fp8_rm_to_f16(Matrix w, __half * __restrict__ dst, int row_off, int strip_rows) {
    int r = blockIdx.x;
    int v = blockIdx.y * blockDim.x + threadIdx.x; // 8 FP8 bytes -> 8 FP16
    int vecs = w.cols >> 3;
    if (r >= strip_rows || (row_off + r) >= w.rows || v >= vecs)
        return;
    int gr = row_off + r;
    uint2 raw = __ldg(reinterpret_cast<const uint2 *>(w.lt_w + size_t(gr) * w.cols) + v);
    float sc = w.fp8_blk_s ? __ldg(w.fp8_blk_s + size_t(gr >> 7) * w.fp8_s_cols + (v >> 4)) : w.fp8_w_scale;
    __half2 *out = reinterpret_cast<__half2 *>(dst + size_t(r) * w.cols) + v * 4;
    u32 h0 = decode_fp8_f16(raw.x, 0), h1 = decode_fp8_f16(raw.x, 16);
    u32 h2 = decode_fp8_f16(raw.y, 0), h3 = decode_fp8_f16(raw.y, 16);
    float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h0));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h1));
    float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&h2));
    float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&h3));
    out[0] = __float22half2_rn(make_float2(f0.x * sc, f0.y * sc));
    out[1] = __float22half2_rn(make_float2(f1.x * sc, f1.y * sc));
    out[2] = __float22half2_rn(make_float2(f2.x * sc, f2.y * sc));
    out[3] = __float22half2_rn(make_float2(f3.x * sc, f3.y * sc));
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
    std::vector<string> release_tensors;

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
            tensors.erase(stem + ".weight_packed");
            tensors.erase(stem + ".scales");
            tensors.erase(stem + ".biases");
            tensors.erase(stem + ".qweight");
            tensors.erase(stem + ".qzeros");
            tensors.erase(stem + ".g_idx");
            tensors.erase(stem + ".weight_scale_inv");
            tensors.erase(stem + ".weight_scale");
            tensors.erase(stem + ".weight_scale_2");
            tensors.erase(stem + ".input_scale");
        }
        release_queue.clear();
        for (const auto &key : release_tensors)
            tensors.erase(key);
        release_tensors.clear();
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
        if (has(stem + ".weight_packed") && has(stem + ".weight_scale")) {
            require(cols % 64 == 0, "MXFP4 矩阵列数须为 64 的倍数 " + stem);
            auto &wp = find(stem + ".weight_packed");
            auto &sc = find(stem + ".weight_scale");
            if ((rows & 127) == 0 && (cols & 127) == 0) {
                expanded.push_back(std::make_unique<Buffer>(size_t(rows) * (cols >> 4)));
                uint8_t *dst_sw = expanded.back()->as<uint8_t>();
                swizzle_mxfp4_scales<<<dim3(rows, ((cols >> 6) + 127) / 128), 128>>>(
                    sc.data->as<uint8_t>(), dst_sw, rows, cols);
                check(cudaGetLastError());
                return Matrix{nullptr, nullptr, nullptr, nullptr, rows, cols, 10, 32, nullptr, nullptr,
                              1.f, nullptr, 0.f, false, wp.data->as<uint8_t>(), dst_sw,
                              sc.data->as<uint8_t>()};
            }
            expanded.push_back(std::make_unique<Buffer>(size_t(tiles) * k_groups * 32 * sizeof(uint4)));
            uint4 *dst_w = expanded.back()->as<uint4>();
            expanded.push_back(std::make_unique<Buffer>(size_t(tiles) * k_groups * 8 * sizeof(u32)));
            u32 *dst_sb = expanded.back()->as<u32>();
            pack_mxfp4_k16<<<dim3(tiles, k_groups), 32>>>(wp.data->as<uint8_t>(), sc.data->as<uint8_t>(),
                                                          dst_w, dst_sb, rows, cols);
            check(cudaGetLastError());
            if (!keep_raw)
                release_queue.push_back(stem);
            return Matrix{nullptr, nullptr, nullptr, nullptr, rows, cols, 10, 32, dst_w,
                          reinterpret_cast<const uint2 *>(dst_sb), 1.f, nullptr};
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
            float g2 = 1.f;
            if (has(stem + ".weight_scale_2")) {
                auto &s2 = find(stem + ".weight_scale_2");
                if (s2.element == 14) {
                    check(cudaMemcpy(&g2, s2.data->ptr, sizeof(float), cudaMemcpyDeviceToHost));
                } else if (s2.element == 2) {
                    bf16 h;
                    check(cudaMemcpy(&h, s2.data->ptr, sizeof(bf16), cudaMemcpyDeviceToHost));
                    g2 = __bfloat162float(h);
                }
            }
            if ((rows & 127) == 0 && (cols & 127) == 0) {
                expanded.push_back(std::make_unique<Buffer>(size_t(rows) * (cols >> 4)));
                uint8_t *dst_sw = expanded.back()->as<uint8_t>();
                swizzle_nvfp4_scales<<<dim3(rows, ((cols >> 6) + 127) / 128), 128>>>(
                    sc.data->as<uint8_t>(), dst_sw, rows, cols);
                check(cudaGetLastError());
                if (!keep_raw) {
                    release_tensors.push_back(stem + ".weight_scale");
                    release_tensors.push_back(stem + ".weight_scale_2");
                }
                return Matrix{nullptr, nullptr, nullptr, nullptr, rows, cols, 5, 16, nullptr, nullptr, g2,
                              nullptr, 0.f, false, w.data->as<uint8_t>(), dst_sw, nullptr};
            }
            expanded.push_back(std::make_unique<Buffer>(size_t(tiles) * k_groups * 32 * sizeof(uint4)));
            uint4 *dst_w = expanded.back()->as<uint4>();
            expanded.push_back(std::make_unique<Buffer>(size_t(tiles) * k_groups * 8 * sizeof(uint2)));
            uint2 *dst_sb = expanded.back()->as<uint2>();
            pack_nvfp4_k16<<<dim3(tiles, k_groups), 32>>>(
                w.data->as<uint8_t>(), sc.data->as<uint8_t>(), dst_w, dst_sb, rows, cols);
            check(cudaGetLastError());
            if (!keep_raw)
                release_queue.push_back(stem);
            return Matrix{nullptr, nullptr, nullptr, nullptr, rows, cols, 5, 16, dst_w, dst_sb, g2, nullptr};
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
            bool per_tensor = (sr == 1 && scol == 1);
            float w_sc = 1.f;
            if (per_tensor && sc) {
                if (s_dtype == 14) {
                    check(cudaMemcpy(&w_sc, s_ptr, sizeof(float), cudaMemcpyDeviceToHost));
                } else if (s_dtype == 2) {
                    bf16 h;
                    check(cudaMemcpy(&h, s_ptr, sizeof(bf16), cudaMemcpyDeviceToHost));
                    w_sc = __bfloat162float(h);
                } else if (s_dtype == 12) {
                    __half h;
                    check(cudaMemcpy(&h, s_ptr, sizeof(__half), cudaMemcpyDeviceToHost));
                    w_sc = __half2float(h);
                }
            }
            if (per_tensor && (rows & 15) == 0 && (cols & 63) == 0) {
                if (!keep_raw) {
                    release_tensors.push_back(stem + ".weight_scale_inv");
                    release_tensors.push_back(stem + ".weight_scale");
                }
                return Matrix{nullptr, nullptr, nullptr, nullptr, rows, cols, 9, 64, nullptr, nullptr, 1.f,
                              nullptr, w_sc, true, w.data->as<uint8_t>(), nullptr, nullptr};
            }
            if (!per_tensor && sc && (rows & 127) == 0 && (cols & 127) == 0 && sr == (rows >> 7) &&
                scol == (cols >> 7) && (block_n == 0 || block_n == 128) && (block_k == 0 || block_k == 128)) {
                const float *blk_s = nullptr;
                if (s_dtype == 14) {
                    blk_s = sc->data->as<float>();
                } else {
                    size_t sc_cnt = size_t(sr) * size_t(scol);
                    expanded.push_back(std::make_unique<Buffer>(sc_cnt * sizeof(float)));
                    float *dst_s = expanded.back()->as<float>();
                    cast_to_f32<<<(sc_cnt + 255) / 256, 256>>>(s_ptr, dst_s, sc_cnt, s_dtype);
                    check(cudaGetLastError());
                    if (!keep_raw) {
                        release_tensors.push_back(stem + ".weight_scale_inv");
                        release_tensors.push_back(stem + ".weight_scale");
                    }
                    blk_s = dst_s;
                }
                return Matrix{nullptr, nullptr, nullptr, nullptr, rows, cols, 9, 128, nullptr, nullptr, 1.f,
                              nullptr, 1.f, false, w.data->as<uint8_t>(), nullptr, nullptr, blk_s, scol};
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
            return Matrix{nullptr, nullptr, nullptr, nullptr, rows, cols, 9, 64, dst_w, dst_sb, 1.f, nullptr,
                          w_sc, per_tensor};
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
            size_t sb_per = size_t(tiles_e) * k_groups * 8;
            expanded.push_back(std::make_unique<Buffer>(size_t(experts) * w_per * sizeof(uint4)));
            uint4 *dst_w = expanded.back()->as<uint4>();
            expanded.push_back(std::make_unique<Buffer>(size_t(experts) * sb_per * sizeof(uint2)));
            uint2 *dst_sb = expanded.back()->as<uint2>();
            std::vector<float> h_s2(experts, 1.f);
            for (int e = 0; e < experts; ++e) {
                string stem = mlp_prefix + ".experts." + std::to_string(e) + "." + proj;
                auto &we = find(stem + ".weight");
                auto &sc = find(stem + ".weight_scale");
                if (has(stem + ".weight_scale_2")) {
                    check(cudaMemcpy(&h_s2[e], find(stem + ".weight_scale_2").data->ptr, sizeof(float),
                                     cudaMemcpyDeviceToHost));
                }
                pack_nvfp4_k16<<<dim3(tiles_e, k_groups), 32>>>(
                    we.data->as<uint8_t>(), sc.data->as<uint8_t>(), dst_w + size_t(e) * w_per,
                    dst_sb + size_t(e) * sb_per, rows, cols);
                release_queue.push_back(stem);
            }
            expanded.push_back(std::make_unique<Buffer>(size_t(experts) * sizeof(float)));
            float *d_s2 = expanded.back()->as<float>();
            check(cudaMemcpy(d_s2, h_s2.data(), size_t(experts) * sizeof(float), cudaMemcpyHostToDevice));
            check(cudaGetLastError());
            return Matrix{nullptr, nullptr, nullptr, nullptr, rows, cols, 5, 16, dst_w, dst_sb, 1.f, d_s2};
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

// 单步专化 2-Row/Warp 128-bit 向量化原生 BF16 GEMV（2x 激活 L1 复用 + 双路权重 ILP + PDL，跑满 Blackwell GDDR7）。
__global__ void gemv_bf16_n1(const bf16 * __restrict__ w, const float * __restrict__ x,
                             float * __restrict__ out, int rows, int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = blockIdx.x * 4 + warp * 2;
    int row1 = row0 + 1;
    bool v0 = row0 < rows;
    bool v1 = row1 < rows;
    if (!v0)
        return;
    const uint4 *w_row0 = reinterpret_cast<const uint4 *>(w + size_t(row0) * cols);
    const uint4 *w_row1 = v1 ? reinterpret_cast<const uint4 *>(w + size_t(row1) * cols) : nullptr;
    int vecs = cols >> 3;
    pdl_wait();
    float acc0 = 0.f, acc1 = 0.f;
    for (int v = lane; v < vecs; v += 32) {
        uint4 wv0 = __ldcs(w_row0 + v);
        uint4 wv1 = v1 ? __ldcs(w_row1 + v) : make_uint4(0, 0, 0, 0);
        const float *xt = x + (v << 3);
        float4 x0 = __ldg(reinterpret_cast<const float4 *>(xt));
        float4 x1 = __ldg(reinterpret_cast<const float4 *>(xt + 4));
        float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv0.x));
        float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv0.y));
        float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv0.z));
        float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv0.w));
        acc0 = fmaf(a0.x, x0.x, fmaf(a0.y, x0.y, fmaf(a1.x, x0.z, fmaf(a1.y, x0.w, acc0))));
        acc0 = fmaf(a2.x, x1.x, fmaf(a2.y, x1.y, fmaf(a3.x, x1.z, fmaf(a3.y, x1.w, acc0))));
        if (v1) {
            float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv1.x));
            float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv1.y));
            float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv1.z));
            float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv1.w));
            acc1 = fmaf(b0.x, x0.x, fmaf(b0.y, x0.y, fmaf(b1.x, x0.z, fmaf(b1.y, x0.w, acc1))));
            acc1 = fmaf(b2.x, x1.x, fmaf(b2.y, x1.y, fmaf(b3.x, x1.z, fmaf(b3.y, x1.w, acc1))));
        }
    }
    float s0 = warp_sum(acc0);
    float s1 = v1 ? warp_sum(acc1) : 0.f;
    if (lane == 0) {
        out[row0] = s0;
        if (v1)
            out[row1] = s1;
    }
    pdl_signal();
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

// 单步专化紧凑 NVFP4 (bits=5, 4.5 bpp) / MXFP4 (bits=10, 4.25 bpp) 带宽饱和 GEMV（1周期 cvt.e2m1x2 + FP16x2 __hfma2）。
template <int Warps, bool IsMx>
__global__ void gemv_fp4_n1(Matrix w, const float * __restrict__ x, float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int k_groups = w.cols >> 6;
    const uint4 *w_tile = w.pw + size_t(tile_m) * k_groups * 32;
    const uint2 *sb_nv = w.psb + size_t(tile_m) * k_groups * 8;
    const u32 *sb_mx = reinterpret_cast<const u32 *>(w.psb) + size_t(tile_m) * k_groups * 8;
    float acc_lo = 0.f, acc_hi = 0.f;
    int t2 = tid4 * 2;

    for (int g = warp; g < k_groups; g += Warps) {
        uint4 wq = __ldcs(w_tile + g * 32 + lane);
        const float *xg = x + (g << 6) + t2;
        float sl[4], sh[4];
        auto dot_sub = [&](u32 wl, u32 wh, int s0, int s1, int k_off, int idx) {
            float2 x0 = __ldg(reinterpret_cast<const float2 *>(xg + k_off));
            float2 x1 = __ldg(reinterpret_cast<const float2 *>(xg + k_off + 8));
            __half2 hx0 = __float22half2_rn(make_float2(x0.x * 0.25f, x0.y * 0.25f));
            __half2 hx1 = __float22half2_rn(make_float2(x1.x * 0.25f, x1.y * 0.25f));
            sl[idx] = fp4_dot4_h2(wl, s0, s1, hx0, hx1);
            sh[idx] = fp4_dot4_h2(wh, s0, s1, hx0, hx1);
        };
        dot_sub(wq.x, wq.z, 0, 4, 0, 0);
        dot_sub(wq.x, wq.z, 8, 12, 16, 1);
        dot_sub(wq.y, wq.w, 0, 4, 32, 2);
        dot_sub(wq.y, wq.w, 8, 12, 48, 3);
        if constexpr (IsMx) {
            u32 sb = __ldcs(sb_mx + g * 8 + gid);
            acc_lo = fmaf(ue8m0_to_f32(sb), sl[0] + sl[1], acc_lo);
            acc_lo = fmaf(ue8m0_to_f32(sb >> 8), sl[2] + sl[3], acc_lo);
            acc_hi = fmaf(ue8m0_to_f32(sb >> 16), sh[0] + sh[1], acc_hi);
            acc_hi = fmaf(ue8m0_to_f32(sb >> 24), sh[2] + sh[3], acc_hi);
        } else {
            uint2 sb = __ldcs(sb_nv + g * 8 + gid);
            float4 fl = decode_e4m3x4_f32(sb.x);
            float4 fh = decode_e4m3x4_f32(sb.y);
            acc_lo = fmaf(fl.x, sl[0], fmaf(fl.y, sl[1], fmaf(fl.z, sl[2], fmaf(fl.w, sl[3], acc_lo))));
            acc_hi = fmaf(fh.x, sh[0], fmaf(fh.y, sh[1], fmaf(fh.z, sh[2], fmaf(fh.w, sh[3], acc_hi))));
        }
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
            out[r] = sum * (IsMx ? 4.f : (4.f * w.global_scale));
        }
    }
}

// 融合单步 MLP gate + up + SwiGLU 核（BF16 / FP8 / NVFP4 / MXFP4）：一次读取输入激活、零中间写回、双路 MLP 隐藏访存延迟。
__global__ void gemv_gate_up_swiglu_bf16_n1(const bf16 * __restrict__ wg, const bf16 * __restrict__ wu,
                                            const float * __restrict__ x, float * __restrict__ out, int rows,
                                            int cols) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= rows)
        return;
    const uint4 *gw = reinterpret_cast<const uint4 *>(wg + size_t(row) * cols);
    const uint4 *uw = reinterpret_cast<const uint4 *>(wu + size_t(row) * cols);
    const float4 *xv = reinterpret_cast<const float4 *>(x);
    int vecs = cols >> 3;
    float ag = 0.f, au = 0.f;
    for (int v = lane; v < vecs; v += 32) {
        uint4 gv = __ldcs(gw + v);
        uint4 uv = __ldcs(uw + v);
        float4 x0 = __ldg(xv + v * 2);
        float4 x1 = __ldg(xv + v * 2 + 1);
        float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gv.x));
        float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gv.y));
        float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gv.z));
        float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gv.w));
        float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&uv.x));
        float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&uv.y));
        float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&uv.z));
        float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&uv.w));
        ag = fmaf(g0.x, x0.x, fmaf(g0.y, x0.y, fmaf(g1.x, x0.z, fmaf(g1.y, x0.w, ag))));
        ag = fmaf(g2.x, x1.x, fmaf(g2.y, x1.y, fmaf(g3.x, x1.z, fmaf(g3.y, x1.w, ag))));
        au = fmaf(u0.x, x0.x, fmaf(u0.y, x0.y, fmaf(u1.x, x0.z, fmaf(u1.y, x0.w, au))));
        au = fmaf(u2.x, x1.x, fmaf(u2.y, x1.y, fmaf(u3.x, x1.z, fmaf(u3.y, x1.w, au))));
    }
    float sg = warp_sum(ag);
    float su = warp_sum(au);
    if (lane == 0)
        out[row] = silu(sg) * su;
}

template <int Warps>
__global__ void gemv_gate_up_swiglu_fp8_n1(Matrix gate, Matrix up, const float * __restrict__ x,
                                           float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int k_groups = gate.cols >> 6;
    const uint4 *gw_tile = gate.pw + size_t(tile_m) * k_groups * 64;
    const uint2 *gsb_tile = gate.psb + size_t(tile_m) * k_groups * 8;
    const uint4 *uw_tile = up.pw + size_t(tile_m) * k_groups * 64;
    const uint2 *usb_tile = up.psb + size_t(tile_m) * k_groups * 8;
    float gl = 0.f, gh = 0.f, ul = 0.f, uh = 0.f;

    auto dot_u32 = [](u32 word, float4 xv) -> float {
        u32 h0 = decode_fp8_f16(word, 0);
        u32 h1 = decode_fp8_f16(word, 16);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h1));
        return fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, f1.y * xv.w)));
    };
    for (int g = warp; g < k_groups; g += Warps) {
        const float *xt = x + (g << 6) + tid4 * 4;
        float4 x0 = __ldg(reinterpret_cast<const float4 *>(xt));
        float4 x1 = __ldg(reinterpret_cast<const float4 *>(xt + 16));
        float4 x2 = __ldg(reinterpret_cast<const float4 *>(xt + 32));
        float4 x3 = __ldg(reinterpret_cast<const float4 *>(xt + 48));
        uint4 gwlo = __ldcs(gw_tile + (g * 32 + lane) * 2 + 0);
        uint4 gwhi = __ldcs(gw_tile + (g * 32 + lane) * 2 + 1);
        uint2 gsb = __ldcs(gsb_tile + g * 8 + gid);
        float2 gsc = *reinterpret_cast<const float2 *>(&gsb);
        gl = fmaf(gsc.x,
                  (dot_u32(gwlo.x, x0) + dot_u32(gwlo.y, x1)) + (dot_u32(gwlo.z, x2) + dot_u32(gwlo.w, x3)),
                  gl);
        gh = fmaf(gsc.y,
                  (dot_u32(gwhi.x, x0) + dot_u32(gwhi.y, x1)) + (dot_u32(gwhi.z, x2) + dot_u32(gwhi.w, x3)),
                  gh);
        uint4 uwlo = __ldcs(uw_tile + (g * 32 + lane) * 2 + 0);
        uint4 uwhi = __ldcs(uw_tile + (g * 32 + lane) * 2 + 1);
        uint2 usb = __ldcs(usb_tile + g * 8 + gid);
        float2 usc = *reinterpret_cast<const float2 *>(&usb);
        ul = fmaf(usc.x,
                  (dot_u32(uwlo.x, x0) + dot_u32(uwlo.y, x1)) + (dot_u32(uwlo.z, x2) + dot_u32(uwlo.w, x3)),
                  ul);
        uh = fmaf(usc.y,
                  (dot_u32(uwhi.x, x0) + dot_u32(uwhi.y, x1)) + (dot_u32(uwhi.z, x2) + dot_u32(uwhi.w, x3)),
                  uh);
    }
    gl += __shfl_xor_sync(0xffffffff, gl, 1);
    gl += __shfl_xor_sync(0xffffffff, gl, 2);
    gh += __shfl_xor_sync(0xffffffff, gh, 1);
    gh += __shfl_xor_sync(0xffffffff, gh, 2);
    ul += __shfl_xor_sync(0xffffffff, ul, 1);
    ul += __shfl_xor_sync(0xffffffff, ul, 2);
    uh += __shfl_xor_sync(0xffffffff, uh, 1);
    uh += __shfl_xor_sync(0xffffffff, uh, 2);
    __shared__ float smem_g[Warps][16], smem_u[Warps][16];
    if (tid4 == 0) {
        smem_g[warp][gid] = gl;
        smem_g[warp][gid + 8] = gh;
        smem_u[warp][gid] = ul;
        smem_u[warp][gid + 8] = uh;
    }
    __syncthreads();
    if (warp == 0 && lane < 16) {
        int r = tile_m * 16 + lane;
        if (r < gate.rows) {
            float sg = 0.f, su = 0.f;
#pragma unroll
            for (int ww = 0; ww < Warps; ++ww) {
                sg += smem_g[ww][lane];
                su += smem_u[ww][lane];
            }
            out[r] = silu(sg) * su;
        }
    }
}

template <int Warps, bool IsMx>
__global__ void gemv_gate_up_swiglu_fp4_n1(Matrix gate, Matrix up, const float * __restrict__ x,
                                           float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int k_groups = gate.cols >> 6;
    const uint4 *gw_tile = gate.pw + size_t(tile_m) * k_groups * 32;
    const uint4 *uw_tile = up.pw + size_t(tile_m) * k_groups * 32;
    const uint2 *gsb_nv = gate.psb + size_t(tile_m) * k_groups * 8;
    const uint2 *usb_nv = up.psb + size_t(tile_m) * k_groups * 8;
    const u32 *gsb_mx = reinterpret_cast<const u32 *>(gate.psb) + size_t(tile_m) * k_groups * 8;
    const u32 *usb_mx = reinterpret_cast<const u32 *>(up.psb) + size_t(tile_m) * k_groups * 8;
    float gl = 0.f, gh = 0.f, ul = 0.f, uh = 0.f;
    int t2 = tid4 * 2;

    for (int g = warp; g < k_groups; g += Warps) {
        const float *xg = x + (g << 6) + t2;
        __half2 hx0[4], hx1[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float2 a0 = __ldg(reinterpret_cast<const float2 *>(xg + s * 16));
            float2 a1 = __ldg(reinterpret_cast<const float2 *>(xg + s * 16 + 8));
            hx0[s] = __float22half2_rn(make_float2(a0.x * 0.25f, a0.y * 0.25f));
            hx1[s] = __float22half2_rn(make_float2(a1.x * 0.25f, a1.y * 0.25f));
        }
        uint4 gwq = __ldcs(gw_tile + g * 32 + lane);
        uint4 uwq = __ldcs(uw_tile + g * 32 + lane);
        float gsl[4], gsh[4], usl[4], ush[4];
        auto eval_pair = [&](u32 gwl, u32 gwh, u32 uwl, u32 uwh, int s0, int s1, int idx) {
            gsl[idx] = fp4_dot4_h2(gwl, s0, s1, hx0[idx], hx1[idx]);
            gsh[idx] = fp4_dot4_h2(gwh, s0, s1, hx0[idx], hx1[idx]);
            usl[idx] = fp4_dot4_h2(uwl, s0, s1, hx0[idx], hx1[idx]);
            ush[idx] = fp4_dot4_h2(uwh, s0, s1, hx0[idx], hx1[idx]);
        };
        eval_pair(gwq.x, gwq.z, uwq.x, uwq.z, 0, 4, 0);
        eval_pair(gwq.x, gwq.z, uwq.x, uwq.z, 8, 12, 1);
        eval_pair(gwq.y, gwq.w, uwq.y, uwq.w, 0, 4, 2);
        eval_pair(gwq.y, gwq.w, uwq.y, uwq.w, 8, 12, 3);
        if constexpr (IsMx) {
            u32 gsb = __ldcs(gsb_mx + g * 8 + gid);
            u32 usb = __ldcs(usb_mx + g * 8 + gid);
            gl = fmaf(ue8m0_to_f32(gsb), gsl[0] + gsl[1], gl);
            gl = fmaf(ue8m0_to_f32(gsb >> 8), gsl[2] + gsl[3], gl);
            gh = fmaf(ue8m0_to_f32(gsb >> 16), gsh[0] + gsh[1], gh);
            gh = fmaf(ue8m0_to_f32(gsb >> 24), gsh[2] + gsh[3], gh);
            ul = fmaf(ue8m0_to_f32(usb), usl[0] + usl[1], ul);
            ul = fmaf(ue8m0_to_f32(usb >> 8), usl[2] + usl[3], ul);
            uh = fmaf(ue8m0_to_f32(usb >> 16), ush[0] + ush[1], uh);
            uh = fmaf(ue8m0_to_f32(usb >> 24), ush[2] + ush[3], uh);
        } else {
            uint2 gsb = __ldcs(gsb_nv + g * 8 + gid);
            uint2 usb = __ldcs(usb_nv + g * 8 + gid);
            float4 gfl = decode_e4m3x4_f32(gsb.x), gfh = decode_e4m3x4_f32(gsb.y);
            float4 ufl = decode_e4m3x4_f32(usb.x), ufh = decode_e4m3x4_f32(usb.y);
            gl = fmaf(gfl.x, gsl[0], fmaf(gfl.y, gsl[1], fmaf(gfl.z, gsl[2], fmaf(gfl.w, gsl[3], gl))));
            gh = fmaf(gfh.x, gsh[0], fmaf(gfh.y, gsh[1], fmaf(gfh.z, gsh[2], fmaf(gfh.w, gsh[3], gh))));
            ul = fmaf(ufl.x, usl[0], fmaf(ufl.y, usl[1], fmaf(ufl.z, usl[2], fmaf(ufl.w, usl[3], ul))));
            uh = fmaf(ufh.x, ush[0], fmaf(ufh.y, ush[1], fmaf(ufh.z, ush[2], fmaf(ufh.w, ush[3], uh))));
        }
    }
    gl += __shfl_xor_sync(0xffffffff, gl, 1);
    gl += __shfl_xor_sync(0xffffffff, gl, 2);
    gh += __shfl_xor_sync(0xffffffff, gh, 1);
    gh += __shfl_xor_sync(0xffffffff, gh, 2);
    ul += __shfl_xor_sync(0xffffffff, ul, 1);
    ul += __shfl_xor_sync(0xffffffff, ul, 2);
    uh += __shfl_xor_sync(0xffffffff, uh, 1);
    uh += __shfl_xor_sync(0xffffffff, uh, 2);
    __shared__ float smem_g[Warps][16], smem_u[Warps][16];
    if (tid4 == 0) {
        smem_g[warp][gid] = gl;
        smem_g[warp][gid + 8] = gh;
        smem_u[warp][gid] = ul;
        smem_u[warp][gid + 8] = uh;
    }
    __syncthreads();
    if (warp == 0 && lane < 16) {
        int r = tile_m * 16 + lane;
        if (r < gate.rows) {
            float sg = 0.f, su = 0.f;
#pragma unroll
            for (int ww = 0; ww < Warps; ++ww) {
                sg += smem_g[ww][lane];
                su += smem_u[ww][lane];
            }
            sg *= IsMx ? 4.f : (4.f * gate.global_scale);
            su *= IsMx ? 4.f : (4.f * up.global_scale);
            out[r] = silu(sg) * su;
        }
    }
}

// 通用稀疏 8K 热词页 lm_head 单步投影（供任意格式 MTP 草拟加速 6x-8x，覆盖 BF16 / FP8 / NVFP4 / MXFP4）。
__global__ void gemv_head_pages_bf16_n1(const bf16 * __restrict__ w, const float * __restrict__ x,
                                        const uint8_t * __restrict__ pages, int cols, int total_rows,
                                        float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int out_row = blockIdx.x * 4 + warp;
    int pg = out_row >> 13;
    int src_row = int(pages[pg]) * 8192 + (out_row & 8191);
    if (src_row >= total_rows) {
        if (lane == 0)
            out[out_row] = -INFINITY;
        return;
    }
    const uint4 *wr = reinterpret_cast<const uint4 *>(w + size_t(src_row) * cols);
    const float4 *xv = reinterpret_cast<const float4 *>(x);
    int vecs = cols >> 3;
    float acc = 0.f;
    for (int v = lane; v < vecs; v += 32) {
        uint4 wv = __ldcs(wr + v);
        float4 x0 = __ldg(xv + v * 2);
        float4 x1 = __ldg(xv + v * 2 + 1);
        float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.x));
        float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.y));
        float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.z));
        float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.w));
        acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc))));
        acc = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc))));
    }
    float s = warp_sum(acc);
    if (lane == 0)
        out[out_row] = s;
}

template <int Warps, bool IsMx>
__global__ void gemv_head_pages_fp4_n1(Matrix w, const float * __restrict__ x,
                                       const uint8_t * __restrict__ pages, float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int out_tile = blockIdx.x;
    int pg = out_tile >> 9; // 512 tiles of 16 rows per 8192-token page
    int tile_m = int(pages[pg]) * 512 + (out_tile & 511);
    int k_groups = w.cols >> 6;
    const uint4 *w_tile = w.pw + size_t(tile_m) * k_groups * 32;
    const uint2 *sb_nv = w.psb + size_t(tile_m) * k_groups * 8;
    const u32 *sb_mx = reinterpret_cast<const u32 *>(w.psb) + size_t(tile_m) * k_groups * 8;
    float acc_lo = 0.f, acc_hi = 0.f;
    int t2 = tid4 * 2;
    auto dot2 = [](u32 q_f16x2, float2 xv) -> float {
        float2 q = __half22float2(*reinterpret_cast<const __half2 *>(&q_f16x2));
        return fmaf(q.x, xv.x, q.y * xv.y);
    };
    for (int g = warp; g < k_groups; g += Warps) {
        uint4 wq = __ldcs(w_tile + g * 32 + lane);
        const float *xg = x + (g << 6) + t2;
        float sl[4], sh[4];
        auto dot_sub = [&](u32 wl, u32 wh, int s0, int s1, int k_off, int idx) {
            float2 x0 = __ldg(reinterpret_cast<const float2 *>(xg + k_off));
            float2 x1 = __ldg(reinterpret_cast<const float2 *>(xg + k_off + 8));
            sl[idx] = dot2(decode_e2m1_f16(wl, s0), x0) + dot2(decode_e2m1_f16(wl, s1), x1);
            sh[idx] = dot2(decode_e2m1_f16(wh, s0), x0) + dot2(decode_e2m1_f16(wh, s1), x1);
        };
        dot_sub(wq.x, wq.z, 0, 4, 0, 0);
        dot_sub(wq.x, wq.z, 8, 12, 16, 1);
        dot_sub(wq.y, wq.w, 0, 4, 32, 2);
        dot_sub(wq.y, wq.w, 8, 12, 48, 3);
        if constexpr (IsMx) {
            u32 sb = __ldcs(sb_mx + g * 8 + gid);
            acc_lo = fmaf(ue8m0_to_f32(sb), sl[0] + sl[1], acc_lo);
            acc_lo = fmaf(ue8m0_to_f32(sb >> 8), sl[2] + sl[3], acc_lo);
            acc_hi = fmaf(ue8m0_to_f32(sb >> 16), sh[0] + sh[1], acc_hi);
            acc_hi = fmaf(ue8m0_to_f32(sb >> 24), sh[2] + sh[3], acc_hi);
        } else {
            uint2 sb = __ldcs(sb_nv + g * 8 + gid);
            float4 fl = decode_e4m3x4_f32(sb.x);
            float4 fh = decode_e4m3x4_f32(sb.y);
            acc_lo = fmaf(fl.x, sl[0], fmaf(fl.y, sl[1], fmaf(fl.z, sl[2], fmaf(fl.w, sl[3], acc_lo))));
            acc_hi = fmaf(fh.x, sh[0], fmaf(fh.y, sh[1], fmaf(fh.z, sh[2], fmaf(fh.w, sh[3], acc_hi))));
        }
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
        int src_r = tile_m * 16 + lane;
        int dst_r = out_tile * 16 + lane;
        float sum = 0.f;
#pragma unroll
        for (int ww = 0; ww < Warps; ++ww)
            sum += smem[ww][lane];
        out[dst_r] = src_r < w.rows ? (IsMx ? sum : (sum * w.global_scale)) : -INFINITY;
    }
}

// 通用尾词单步点积（支持 BF16 / FP8 / NVFP4 / MXFP4，每 warp 算 1 个尾词）。
__global__ void gemv_head_tail_n1(Matrix w, const float * __restrict__ x, const u32 * __restrict__ ids,
                                  int tail_cnt, float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * 4 + warp;
    if (idx >= tail_cnt)
        return;
    u32 id = ids[idx];
    if (id >= u32(w.rows)) {
        if (lane == 0)
            out[idx] = -INFINITY;
        return;
    }
    float acc = 0.f;
    if (w.bits == 16) {
        const uint4 *wr = reinterpret_cast<const uint4 *>(reinterpret_cast<const bf16 *>(w.packed) +
                                                          size_t(id) * w.cols);
        const float4 *xv = reinterpret_cast<const float4 *>(x);
        int vecs = w.cols >> 3;
        for (int v = lane; v < vecs; v += 32) {
            uint4 wv = __ldcs(wr + v);
            float4 x0 = __ldg(xv + v * 2), x1 = __ldg(xv + v * 2 + 1);
            float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.x));
            float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.y));
            float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.z));
            float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.w));
            acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc))));
            acc = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc))));
        }
        float s = warp_sum(acc);
        if (lane == 0)
            out[idx] = s;
        return;
    }
    if (w.lt_w && (w.bits == 5 || w.bits == 10)) {
        const uint4 *w_row = reinterpret_cast<const uint4 *>(w.lt_w + size_t(id) * (w.cols >> 1));
        int vecs = w.cols >> 5; // 32 FP4 weights per uint4
        auto dot8 = [](u32 word, const float *xp) -> float {
            u32 q0 = decode_e2m1_f16(word, 0), q1 = decode_e2m1_f16(word, 4);
            u32 q2 = decode_e2m1_f16(word, 8), q3 = decode_e2m1_f16(word, 12);
            float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&q0));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&q1));
            float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&q2));
            float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&q3));
            float4 x0 = __ldg(reinterpret_cast<const float4 *>(xp));
            float4 x1 = __ldg(reinterpret_cast<const float4 *>(xp + 4));
            return fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x0.z, fmaf(f1.y, x0.w,
                   fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, fmaf(f3.x, x1.z, f3.y * x1.w)))))));
        };
        for (int v = lane; v < vecs; v += 32) {
            uint4 wq = __ldcs(w_row + v);
            const float *xp = x + (v << 5);
            float d0 = dot8(wq.x, xp) + dot8(wq.y, xp + 8);
            float d1 = dot8(wq.z, xp + 16) + dot8(wq.w, xp + 24);
            if (w.bits == 10) {
                float sc = ue8m0_to_f32(__ldcs(w.raw_s + size_t(id) * (w.cols >> 5) + v));
                acc = fmaf(sc, d0 + d1, acc);
            } else {
                uint16_t sb2 = __ldcs(reinterpret_cast<const uint16_t *>(
                    w.lt_sw + swizzle_sf_128x4(int(id), v * 2, w.cols >> 4)));
                u32 hs = decode_fp8_f16(u32(sb2), 0);
                float2 sf = __half22float2(*reinterpret_cast<const __half2 *>(&hs));
                acc = fmaf(sf.x, d0, fmaf(sf.y, d1, acc));
            }
        }
        float s = warp_sum(acc);
        if (lane == 0)
            out[idx] = w.bits == 10 ? s : (s * w.global_scale);
        return;
    }
    if (w.pw && (w.bits == 5 || w.bits == 10)) {
        int tile_m = int(id) >> 4;
        int local_r = int(id) & 15;
        int gid = local_r & 7;
        bool is_hi = local_r >= 8;
        int k_groups = w.cols >> 6;
        int g_step = lane >> 2;
        int tid4 = lane & 3;
        int t2 = tid4 * 2;
        int wlane = gid * 4 + tid4;
        const uint4 *w_tile = w.pw + size_t(tile_m) * k_groups * 32;
        const uint2 *sb_nv = w.psb + size_t(tile_m) * k_groups * 8;
        const u32 *sb_mx = reinterpret_cast<const u32 *>(w.psb) + size_t(tile_m) * k_groups * 8;
        auto dot2 = [](u32 q_f16x2, float2 xv) -> float {
            float2 q = __half22float2(*reinterpret_cast<const __half2 *>(&q_f16x2));
            return fmaf(q.x, xv.x, q.y * xv.y);
        };
        for (int g = g_step; g < k_groups; g += 8) {
            uint4 wq = __ldcs(w_tile + g * 32 + wlane);
            u32 p0 = is_hi ? wq.z : wq.x;
            u32 p2 = is_hi ? wq.w : wq.y;
            const float *xg = x + (g << 6) + t2;
            float s0 = dot2(decode_e2m1_f16(p0, 0), __ldg(reinterpret_cast<const float2 *>(xg + 0))) +
                       dot2(decode_e2m1_f16(p0, 4), __ldg(reinterpret_cast<const float2 *>(xg + 8)));
            float s1 = dot2(decode_e2m1_f16(p0, 8), __ldg(reinterpret_cast<const float2 *>(xg + 16))) +
                       dot2(decode_e2m1_f16(p0, 12), __ldg(reinterpret_cast<const float2 *>(xg + 24)));
            float s2 = dot2(decode_e2m1_f16(p2, 0), __ldg(reinterpret_cast<const float2 *>(xg + 32))) +
                       dot2(decode_e2m1_f16(p2, 4), __ldg(reinterpret_cast<const float2 *>(xg + 40)));
            float s3 = dot2(decode_e2m1_f16(p2, 8), __ldg(reinterpret_cast<const float2 *>(xg + 48))) +
                       dot2(decode_e2m1_f16(p2, 12), __ldg(reinterpret_cast<const float2 *>(xg + 56)));
            if (w.bits == 10) {
                u32 sb = __ldcs(sb_mx + g * 8 + gid) >> (is_hi ? 16 : 0);
                acc = fmaf(ue8m0_to_f32(sb), s0 + s1, fmaf(ue8m0_to_f32(sb >> 8), s2 + s3, acc));
            } else {
                uint2 sb = __ldcs(sb_nv + g * 8 + gid);
                float4 f = decode_e4m3x4_f32(is_hi ? sb.y : sb.x);
                acc = fmaf(f.x, s0, fmaf(f.y, s1, fmaf(f.z, s2, fmaf(f.w, s3, acc))));
            }
        }
        float s = warp_sum(acc);
        if (lane == 0)
            out[idx] = w.bits == 10 ? s : (s * w.global_scale);
        return;
    }
    if (lane == 0)
        out[idx] = -INFINITY;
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

// NVFP4 (bits=5, 4.5 bpp) / MXFP4 (bits=10, 4.25 bpp) 解码与批量 Tensor Core 矩阵乘（零偏置项，紧凑 scale）。
template <int Warps, bool IsMx, bool StreamW = false>
__global__ void gemv_fp4_k16(Matrix w, const uint4 * __restrict__ xp, float * __restrict__ out, int n) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int k_groups = w.cols >> 6;
    const uint4 *w_tile = w.pw + size_t(tile_m) * k_groups * 32;
    const uint2 *sb_nv = w.psb + size_t(tile_m) * k_groups * 8;
    const u32 *sb_mx = reinterpret_cast<const u32 *>(w.psb) + size_t(tile_m) * k_groups * 8;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    bool active = gid < n;
    float d[4] = {0.f, 0.f, 0.f, 0.f};

    for (int g = warp; g < k_groups; g += Warps) {
        uint4 wq = load_u4<StreamW>(w_tile + g * 32 + lane);
        const uint4 *xg = xp + g * 128 + lane;
        float sl[4], sh[4];
        if constexpr (IsMx) {
            u32 sb = StreamW ? __ldcs(sb_mx + g * 8 + gid) : __ldg(sb_mx + g * 8 + gid);
            sl[0] = sl[1] = ue8m0_to_f32(sb) * F16InvPackScale;
            sl[2] = sl[3] = ue8m0_to_f32(sb >> 8) * F16InvPackScale;
            sh[0] = sh[1] = ue8m0_to_f32(sb >> 16) * F16InvPackScale;
            sh[2] = sh[3] = ue8m0_to_f32(sb >> 24) * F16InvPackScale;
        } else {
            uint2 sb = load_u2<StreamW>(sb_nv + g * 8 + gid);
            float4 fl = decode_e4m3x4_f32(sb.x);
            float4 fh = decode_e4m3x4_f32(sb.y);
            sl[0] = fl.x * F16InvPackScale;
            sl[1] = fl.y * F16InvPackScale;
            sl[2] = fl.z * F16InvPackScale;
            sl[3] = fl.w * F16InvPackScale;
            sh[0] = fh.x * F16InvPackScale;
            sh[1] = fh.y * F16InvPackScale;
            sh[2] = fh.z * F16InvPackScale;
            sh[3] = fh.w * F16InvPackScale;
        }
        auto sub = [&](u32 wl, u32 wh, int s0, int s1, int off, int sb_idx) {
            uint4 xb = active ? __ldg(xg + off) : make_uint4(0, 0, 0, 0);
            u32 a[4] = {decode_e2m1_f16(wl, s0), decode_e2m1_f16(wh, s0), decode_e2m1_f16(wl, s1),
                        decode_e2m1_f16(wh, s1)};
            u32 bhi[2] = {xb.x, xb.y};
            float dg[4] = {0.f, 0.f, 0.f, 0.f};
            mma_m16n8k16_f16(dg, a, bhi, dg);
            float ls = sl[sb_idx], hs = sh[sb_idx];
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
    float g2 = IsMx ? 1.f : w.global_scale;
    int r_lo = tile_m * 16 + gid, r_hi = r_lo + 8;
    if (r_lo < w.rows) {
        if (c0 < n)
            out[size_t(c0) * w.rows + r_lo] = d[0] * g2;
        if (c1 < n)
            out[size_t(c1) * w.rows + r_lo] = d[1] * g2;
    }
    if (r_hi < w.rows) {
        if (c0 < n)
            out[size_t(c0) * w.rows + r_hi] = d[2] * g2;
        if (c1 < n)
            out[size_t(c1) * w.rows + r_hi] = d[3] * g2;
    }
}

template <int Warps, int MT, bool IsMx, bool StreamW = false>
__global__ void gemm_fp4_batch(Matrix w, const uint4 * __restrict__ xp, float * __restrict__ out, int n) {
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
    const uint2 *sb_nv = w.psb + size_t(tile_m) * k_groups * 8;
    const u32 *sb_mx = reinterpret_cast<const u32 *>(w.psb) + size_t(tile_m) * k_groups * 8;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    float d[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.f;

    for (int g = warp; g < k_groups; g += Warps) {
        uint4 wq = load_u4<StreamW>(w_tile + g * 32 + lane);
        float sl[4], sh[4];
        if constexpr (IsMx) {
            u32 sb = StreamW ? __ldcs(sb_mx + g * 8 + gid) : __ldg(sb_mx + g * 8 + gid);
            sl[0] = sl[1] = ue8m0_to_f32(sb) * F16InvPackScale;
            sl[2] = sl[3] = ue8m0_to_f32(sb >> 8) * F16InvPackScale;
            sh[0] = sh[1] = ue8m0_to_f32(sb >> 16) * F16InvPackScale;
            sh[2] = sh[3] = ue8m0_to_f32(sb >> 24) * F16InvPackScale;
        } else {
            uint2 sb = load_u2<StreamW>(sb_nv + g * 8 + gid);
            float4 fl = decode_e4m3x4_f32(sb.x);
            float4 fh = decode_e4m3x4_f32(sb.y);
            sl[0] = fl.x * F16InvPackScale;
            sl[1] = fl.y * F16InvPackScale;
            sl[2] = fl.z * F16InvPackScale;
            sl[3] = fl.w * F16InvPackScale;
            sh[0] = fh.x * F16InvPackScale;
            sh[1] = fh.y * F16InvPackScale;
            sh[2] = fh.z * F16InvPackScale;
            sh[3] = fh.w * F16InvPackScale;
        }
        auto sub = [&](u32 wl, u32 wh, int s0, int s1, int off, int sb_idx) {
            u32 a[4] = {decode_e2m1_f16(wl, s0), decode_e2m1_f16(wh, s0), decode_e2m1_f16(wl, s1),
                        decode_e2m1_f16(wh, s1)};
            float ls = sl[sb_idx], hs = sh[sb_idx];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (mt < mt_cnt) {
                    size_t blk = size_t(nb0 + mt) * k_groups + g;
                    uint4 xb = __ldg(xp + blk * 128 + off + lane);
                    u32 bhi[2] = {xb.x, xb.y};
                    float dg[4] = {0.f, 0.f, 0.f, 0.f};
                    mma_m16n8k16_f16(dg, a, bhi, dg);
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
    float g2 = IsMx ? 1.f : w.global_scale;
    int r_lo = tile_m * 16 + gid, r_hi = r_lo + 8;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt < mt_cnt) {
            int tok0 = (nb0 + mt) * 8 + c0;
            int tok1 = (nb0 + mt) * 8 + c1;
            if (r_lo < w.rows) {
                if (tok0 < n)
                    out[size_t(tok0) * w.rows + r_lo] = d[mt][0] * g2;
                if (tok1 < n)
                    out[size_t(tok1) * w.rows + r_lo] = d[mt][1] * g2;
            }
            if (r_hi < w.rows) {
                if (tok0 < n)
                    out[size_t(tok0) * w.rows + r_hi] = d[mt][2] * g2;
                if (tok1 < n)
                    out[size_t(tok1) * w.rows + r_hi] = d[mt][3] * g2;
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

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
// 将 16x64 打包 FP4 权重解排至 L2 常驻行主序 E2M1 + 128x4 块缩放 UE4M3（供 Blackwell 1,290 TFLOPS 原生 cublasLtMatmul）。
template <bool IsMx>
__global__ void unpack_fp4_to_lt(Matrix w, uint8_t * __restrict__ dst_w4, uint8_t * __restrict__ dst_sw4,
                                 int row_off, int strip_rows) {
    int tile_m = (row_off >> 4) + blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = blockIdx.y * 4 + warp;
    int k_groups = w.cols >> 6;
    if (g >= k_groups)
        return;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    size_t ti = size_t(tile_m) * k_groups + g;
    uint4 wq = __ldg(w.pw + ti * 32 + lane);

    __align__(16) __shared__ uint8_t s_w4[4][16][32];
    auto store_half = [&](uint8_t *dst, u32 p0, u32 p2) {
        dst[0 + tid4] = uint8_t(p0 & 0xffu);
        dst[4 + tid4] = uint8_t((p0 >> 8) & 0xffu);
        dst[8 + tid4] = uint8_t((p0 >> 16) & 0xffu);
        dst[12 + tid4] = uint8_t((p0 >> 24) & 0xffu);
        dst[16 + tid4] = uint8_t(p2 & 0xffu);
        dst[20 + tid4] = uint8_t((p2 >> 8) & 0xffu);
        dst[24 + tid4] = uint8_t((p2 >> 16) & 0xffu);
        dst[28 + tid4] = uint8_t((p2 >> 24) & 0xffu);
    };
    store_half(s_w4[warp][gid], wq.x, wq.y);
    store_half(s_w4[warp][gid + 8], wq.z, wq.w);
    __syncwarp();

    int row_base = blockIdx.x * 16;
    int k_byte = g << 5; // g * 32 bytes
    int r8 = lane >> 1;  // 0..15 (16 rows)
    int h2 = lane & 1;   // 0..1 (two uint4 = 32 bytes per row)
    int rr = row_base + r8;
    if (rr < strip_rows && (row_off + rr) < w.rows) {
        reinterpret_cast<uint4 *>(dst_w4 + size_t(rr) * (w.cols >> 1) + k_byte)[h2] =
            reinterpret_cast<const uint4 *>(s_w4[warp][r8])[h2];
    }

    if (tid4 == 0) {
        int pad_sc = w.cols >> 4; // cols % 128 == 0 -> cols/16 % 8 == 0 -> multiple of 4!
        u32 slo, shi;
        if constexpr (IsMx) {
            u32 sb = __ldg(reinterpret_cast<const u32 *>(w.psb) + ti * 8 + gid);
            u32 l0 = ue8m0_shift8_to_e4m3(sb);
            u32 l1 = ue8m0_shift8_to_e4m3(sb >> 8);
            u32 h0 = ue8m0_shift8_to_e4m3(sb >> 16);
            u32 h1 = ue8m0_shift8_to_e4m3(sb >> 24);
            slo = l0 | (l0 << 8) | (l1 << 16) | (l1 << 24);
            shi = h0 | (h0 << 8) | (h1 << 16) | (h1 << 24);
        } else {
            uint2 sb = __ldg(w.psb + ti * 8 + gid);
            slo = sb.x;
            shi = sb.y;
        }
        int r_lo = row_base + gid;
        int r_hi = r_lo + 8;
        if (r_lo < strip_rows) {
            *reinterpret_cast<u32 *>(dst_sw4 + swizzle_sf_128x4(r_lo, g * 4, pad_sc)) = slo;
        }
        if (r_hi < strip_rows) {
            *reinterpret_cast<u32 *>(dst_sw4 + swizzle_sf_128x4(r_hi, g * 4, pad_sc)) = shi;
        }
    }
}

// 单遍归约全张量 absmax（利用正 IEEE-754 float 位序单调性 + atomicMax，零主机同步，100% CUDA Graph 捕获兼容）。
__global__ void lt_zero_amax(u32 *amax_bits) { *amax_bits = 0u; }

__global__ void lt_reduce_amax(const float * __restrict__ x, size_t count4, u32 *amax_bits) {
    float local = 0.f;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count4;
         i += size_t(gridDim.x) * blockDim.x) {
        float4 v = __ldg(reinterpret_cast<const float4 *>(x) + i);
        float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        local = fmaxf(local, m);
    }
    float blk = reduce<true>(local);
    if (threadIdx.x == 0 && blk > 0.f)
        atomicMax(amax_bits, __float_as_uint(blk));
}

__global__ void lt_set_alpha(u32 *amax_bits, float *lt_scales, float inv_range, float w_scale) {
    float amax = __uint_as_float(*amax_bits);
    *amax_bits = 0u;
    float act_g2 = fmaxf(amax * inv_range, 1e-6f);
    lt_scales[1] = act_g2;
    lt_scales[2] = w_scale * act_g2;
    lt_scales[3] = 0.f;
}

__global__ void lt_update_alpha_only(float *lt_scales, float w_scale) {
    lt_scales[2] = w_scale * lt_scales[1];
    lt_scales[3] = 0.f;
}

// 动态按张量自适应全局缩放将激活 FP32[count, cols] 量化为 NVFP4（128-bit float4 向量读 + uint16 合并写，2x 吞吐）。
__global__ void quantize_x_to_nvfp4(const float * __restrict__ x, uint8_t * __restrict__ dst_x4,
                                    uint8_t * __restrict__ dst_sx4, const float * __restrict__ lt_scales,
                                    int count, int cols) {
    int g128 = blockIdx.x * 4 + (threadIdx.x >> 5); // 128-elem group (8 x 16-elem scale blocks)
    int s_cols = cols >> 7;
    if (g128 >= s_cols)
        return;
    int row = blockIdx.y;
    int lane = threadIdx.x & 31;
    int pad_sc = cols >> 4;
    if (row >= count) {
        if (lane == 0)
            *reinterpret_cast<u32 *>(dst_sx4 + swizzle_sf_128x4(row, g128 * 8 + 0, pad_sc)) = 0u;
        if (lane == 16)
            *reinterpret_cast<u32 *>(dst_sx4 + swizzle_sf_128x4(row, g128 * 8 + 4, pad_sc)) = 0u;
        return;
    }
    float act_g2 = lt_scales[1];
    float4 v = __ldg(reinterpret_cast<const float4 *>(x + size_t(row) * cols + (g128 << 7)) + lane);
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 2));
    float sc_req = fminf(am / (6.f * act_g2), 448.f);
    uint8_t sb = uint8_t(float2_to_fp8x2(sc_req, 0.f) & 0xffu);
    float real_s = e4m3_to_f32(sb) * act_g2;
    float inv_s = real_s > 0.f ? (1.f / real_s) : 0.f;
    uint8_t q0 = uint8_t(__nv_cvt_float2_to_fp4x2(
        make_float2(fminf(fmaxf(v.x * inv_s, -6.f), 6.f), fminf(fmaxf(v.y * inv_s, -6.f), 6.f)), __NV_E2M1,
        cudaRoundNearest));
    uint8_t q1 = uint8_t(__nv_cvt_float2_to_fp4x2(
        make_float2(fminf(fmaxf(v.z * inv_s, -6.f), 6.f), fminf(fmaxf(v.w * inv_s, -6.f), 6.f)), __NV_E2M1,
        cudaRoundNearest));
    reinterpret_cast<uint16_t *>(dst_x4 + size_t(row) * (cols >> 1) + (g128 << 6))[lane] =
        uint16_t(q0) | (uint16_t(q1) << 8);
    u32 s0 = __shfl_sync(0xffffffff, u32(sb), 0);
    u32 s1 = __shfl_sync(0xffffffff, u32(sb), 4);
    u32 s2 = __shfl_sync(0xffffffff, u32(sb), 8);
    u32 s3 = __shfl_sync(0xffffffff, u32(sb), 12);
    u32 s4 = __shfl_sync(0xffffffff, u32(sb), 16);
    u32 s5 = __shfl_sync(0xffffffff, u32(sb), 20);
    u32 s6 = __shfl_sync(0xffffffff, u32(sb), 24);
    u32 s7 = __shfl_sync(0xffffffff, u32(sb), 28);
    if (lane == 0) {
        *reinterpret_cast<u32 *>(dst_sx4 + swizzle_sf_128x4(row, g128 * 8 + 0, pad_sc)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    if (lane == 16) {
        *reinterpret_cast<u32 *>(dst_sx4 + swizzle_sf_128x4(row, g128 * 8 + 4, pad_sc)) =
            s4 | (s5 << 8) | (s6 << 16) | (s7 << 24);
    }
}

// BF16 中间激活直接量化至 NVFP4（配合融合 SwiGLU->BF16 省去一半 HBM 读写，16K 预填充省 73 GB 流量）。
__global__ void quantize_x_bf16_to_nvfp4(const bf16 * __restrict__ x, uint8_t * __restrict__ dst_x4,
                                         uint8_t * __restrict__ dst_sx4, const float * __restrict__ lt_scales,
                                         int count, int cols) {
    int g128 = blockIdx.x * 4 + (threadIdx.x >> 5);
    int s_cols = cols >> 7;
    if (g128 >= s_cols)
        return;
    int row = blockIdx.y;
    int lane = threadIdx.x & 31;
    int pad_sc = cols >> 4;
    if (row >= count) {
        if (lane == 0)
            *reinterpret_cast<u32 *>(dst_sx4 + swizzle_sf_128x4(row, g128 * 8 + 0, pad_sc)) = 0u;
        if (lane == 16)
            *reinterpret_cast<u32 *>(dst_sx4 + swizzle_sf_128x4(row, g128 * 8 + 4, pad_sc)) = 0u;
        return;
    }
    float act_g2 = lt_scales[1];
    uint2 raw = __ldg(reinterpret_cast<const uint2 *>(x + size_t(row) * cols + (g128 << 7)) + lane);
    float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
    float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
    float am = fmaxf(fmaxf(fabsf(lo.x), fabsf(lo.y)), fmaxf(fabsf(hi.x), fabsf(hi.y)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 2));
    float sc_req = fminf(am / (6.f * act_g2), 448.f);
    uint8_t sb = uint8_t(float2_to_fp8x2(sc_req, 0.f) & 0xffu);
    float real_s = e4m3_to_f32(sb) * act_g2;
    float inv_s = real_s > 0.f ? (1.f / real_s) : 0.f;
    uint8_t q0 = uint8_t(__nv_cvt_float2_to_fp4x2(
        make_float2(fminf(fmaxf(lo.x * inv_s, -6.f), 6.f), fminf(fmaxf(lo.y * inv_s, -6.f), 6.f)), __NV_E2M1,
        cudaRoundNearest));
    uint8_t q1 = uint8_t(__nv_cvt_float2_to_fp4x2(
        make_float2(fminf(fmaxf(hi.x * inv_s, -6.f), 6.f), fminf(fmaxf(hi.y * inv_s, -6.f), 6.f)), __NV_E2M1,
        cudaRoundNearest));
    reinterpret_cast<uint16_t *>(dst_x4 + size_t(row) * (cols >> 1) + (g128 << 6))[lane] =
        uint16_t(q0) | (uint16_t(q1) << 8);
    u32 s0 = __shfl_sync(0xffffffff, u32(sb), 0);
    u32 s1 = __shfl_sync(0xffffffff, u32(sb), 4);
    u32 s2 = __shfl_sync(0xffffffff, u32(sb), 8);
    u32 s3 = __shfl_sync(0xffffffff, u32(sb), 12);
    u32 s4 = __shfl_sync(0xffffffff, u32(sb), 16);
    u32 s5 = __shfl_sync(0xffffffff, u32(sb), 20);
    u32 s6 = __shfl_sync(0xffffffff, u32(sb), 24);
    u32 s7 = __shfl_sync(0xffffffff, u32(sb), 28);
    if (lane == 0) {
        *reinterpret_cast<u32 *>(dst_sx4 + swizzle_sf_128x4(row, g128 * 8 + 0, pad_sc)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    if (lane == 16) {
        *reinterpret_cast<u32 *>(dst_sx4 + swizzle_sf_128x4(row, g128 * 8 + 4, pad_sc)) =
            s4 | (s5 << 8) | (s6 << 16) | (s7 << 24);
    }
}

// 将 16x64 打包 per-tensor FP8 权重纯整数重排至 L2 常驻行主序 E4M3（零浮点开销，供 Blackwell 670 TFLOPS 原生 cublasLt FP8）。
__global__ void unpack_fp8_to_lt(Matrix w, uint8_t * __restrict__ dst_w8, int row_off, int strip_rows) {
    int tile_m = (row_off >> 4) + blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = blockIdx.y * 4 + warp;
    int k_groups = w.cols >> 6;
    if (g >= k_groups)
        return;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    size_t ti = size_t(tile_m) * k_groups + g;
    uint4 wlo = __ldg(w.pw + (ti * 32 + lane) * 2 + 0);
    uint4 whi = __ldg(w.pw + (ti * 32 + lane) * 2 + 1);
    __align__(16) __shared__ u32 s_w8[4][16][16];
    s_w8[warp][gid][0 + tid4] = wlo.x;
    s_w8[warp][gid][4 + tid4] = wlo.y;
    s_w8[warp][gid][8 + tid4] = wlo.z;
    s_w8[warp][gid][12 + tid4] = wlo.w;
    s_w8[warp][gid + 8][0 + tid4] = whi.x;
    s_w8[warp][gid + 8][4 + tid4] = whi.y;
    s_w8[warp][gid + 8][8 + tid4] = whi.z;
    s_w8[warp][gid + 8][12 + tid4] = whi.w;
    __syncwarp();
    int row_base = blockIdx.x * 16;
    int k_off = g << 6;
    int r8 = lane >> 2;  // 0..7
    int c4 = lane & 3;   // 0..3 (four uint4 = 64 bytes per row)
    for (int rb = 0; rb < 16; rb += 8) {
        int rr = row_base + rb + r8;
        if (rr < strip_rows && (row_off + rr) < w.rows) {
            reinterpret_cast<uint4 *>(dst_w8 + size_t(rr) * w.cols + k_off)[c4] =
                reinterpret_cast<const uint4 *>(s_w8[warp][rb + r8])[c4];
        }
    }
}

__global__ void quantize_x_to_fp8_lt(const float * __restrict__ x, uint8_t * __restrict__ dst_x8,
                                     const float * __restrict__ lt_scales, size_t count4) {
    float inv_s = 1.f / lt_scales[1];
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count4)
        return;
    float4 v = __ldg(reinterpret_cast<const float4 *>(x) + i);
    uint16_t lo = float2_to_fp8x2(v.x * inv_s, v.y * inv_s);
    uint16_t hi = float2_to_fp8x2(v.z * inv_s, v.w * inv_s);
    reinterpret_cast<u32 *>(dst_x8)[i] = u32(lo) | (u32(hi) << 16);
}

__global__ void quantize_x_bf16_to_fp8_lt(const bf16 * __restrict__ x, uint8_t * __restrict__ dst_x8,
                                          const float * __restrict__ lt_scales, size_t count4) {
    float inv_s = 1.f / lt_scales[1];
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count4)
        return;
    uint2 raw = __ldg(reinterpret_cast<const uint2 *>(x) + i);
    float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
    float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
    uint16_t lo = float2_to_fp8x2(v0.x * inv_s, v0.y * inv_s);
    uint16_t hi = float2_to_fp8x2(v1.x * inv_s, v1.y * inv_s);
    reinterpret_cast<u32 *>(dst_x8)[i] = u32(lo) | (u32(hi) << 16);
}

inline bool linear_uses_fp4_lt(const Device &gpu, const Matrix &w, int count) {
    if (gpu.fp4_lt_min_count <= 0 || (!w.pw && !w.lt_w) || (w.bits != 5 && w.bits != 10))
        return false;
    if ((w.rows >= 65536 && !(w.lt_w && w.lt_sw)) || count < gpu.fp4_lt_min_count)
        return false;
    if ((w.rows & 127) != 0 || (w.cols & 127) != 0)
        return false;
    return lt_rows_fit(count, w.rows, w.cols, true, w.lt_w && w.lt_sw, gpu.lt_pad,
                       Device::ScratchX4Bytes, Device::ScratchSX4Bytes, Device::ScratchW4Bytes);
}

inline bool linear_uses_fp8_lt(const Device &gpu, const Matrix &w, int count) {
    if ((!w.pw && !w.lt_w) || w.bits != 9 || !w.fp8_per_tensor)
        return false;
    if (w.rows >= 65536 || count < gpu.fp8_cublas_min_count)
        return false;
    if ((w.rows & 15) != 0 || (w.cols & 63) != 0)
        return false;
    return lt_rows_fit(count, w.rows, w.cols, false, w.lt_w != nullptr, gpu.lt_pad,
                       Device::ScratchX4Bytes, Device::ScratchSX4Bytes, Device::ScratchW4Bytes);
}

// Direct weights do not use scratch_w4. Stage the padded result there and expose
// only real rows to the caller. All operations stay on the graph's compute stream.
template <typename Run>
inline void run_direct_lt(Device &gpu, const Matrix &w, int count, size_t input_stride,
                          float *out, bf16 *out_bf16, Run run) {
    void *dst = out_bf16 ? static_cast<void *>(out_bf16) : static_cast<void *>(out);
    if ((count & 15) == 0) {
        run(count, dst);
        return;
    }
    const int padded = lt_rounded_rows(count);
    // Both NVFP4 activation quantizers already zero the unused scale slots.
    check(cudaMemsetAsync(gpu.scratch_x4.as<uint8_t>() + size_t(count) * input_stride, 0,
                          size_t(padded - count) * input_stride, gpu.stream));
    run(padded, gpu.scratch_w4.ptr);
    // Report the first actual use per row count so A/B runs can detect fallback.
    if (!gpu.lt_pad_reported[count]) {
        gpu.lt_pad_reported.set(count);
        std::fprintf(stderr, "nflux:lt-pad %d\n", count);
    }
    size_t bytes = size_t(count) * w.rows * (out_bf16 ? sizeof(bf16) : sizeof(float));
    check(cudaMemcpyAsync(dst, gpu.scratch_w4.ptr, bytes, cudaMemcpyDeviceToDevice, gpu.stream));
}

inline void linear_fp4_cublaslt(Device &gpu, const Matrix &w, const float *x, float *out, int count,
                                bool x_ready, bool amax_ready = false, const bf16 *x_bf16 = nullptr,
                                bf16 *out_bf16 = nullptr) {
    uint8_t *x4 = gpu.scratch_x4.as<uint8_t>();
    uint8_t *sx4 = gpu.scratch_sx4.as<uint8_t>();
    u32 *amax_bits = gpu.lt_scales.as<u32>();
    float *lt_sc = gpu.lt_scales.as<float>();
    int k_groups = w.cols >> 6;
    int pad_n = ((count + 127) / 128) * 128;
    float w_scale2 = (w.bits == 10) ? (1.f / 256.f) : w.global_scale;
    if (!x_ready) {
        if (!amax_ready) {
            size_t count4 = (size_t(count) * size_t(w.cols)) >> 2;
            int rblks = int(std::min<size_t>(512, (count4 + 255) / 256));
            lt_zero_amax<<<1, 1, 0, gpu.stream>>>(amax_bits);
            lt_reduce_amax<<<rblks, 256, 0, gpu.stream>>>(x, count4, amax_bits);
        }
        lt_set_alpha<<<1, 1, 0, gpu.stream>>>(amax_bits, lt_sc, 1.f / (6.f * 448.f), w_scale2);
        if (x_bf16) {
            quantize_x_bf16_to_nvfp4<<<dim3(((w.cols >> 7) + 3) / 4, pad_n), 128, 0, gpu.stream>>>(
                x_bf16, x4, sx4, lt_sc, count, w.cols);
        } else {
            quantize_x_to_nvfp4<<<dim3(((w.cols >> 7) + 3) / 4, pad_n), 128, 0, gpu.stream>>>(
                x, x4, sx4, lt_sc, count, w.cols);
        }
    } else {
        lt_update_alpha_only<<<1, 1, 0, gpu.stream>>>(lt_sc, w_scale2);
    }

    auto &algo_cache = gpu.lt_algorithms;
    auto run_matmul = [&](const uint8_t *a_ptr, const uint8_t *sa_ptr, int strip, int n, void *c_ptr) {
        struct Descriptors {
            cublasLtMatmulDesc_t desc = nullptr;
            cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
            cublasLtMatmulPreference_t pref = nullptr;
            ~Descriptors() {
                if (pref) cublasLtMatmulPreferenceDestroy(pref);
                if (a) cublasLtMatrixLayoutDestroy(a);
                if (b) cublasLtMatrixLayoutDestroy(b);
                if (c) cublasLtMatrixLayoutDestroy(c);
                if (desc) cublasLtMatmulDescDestroy(desc);
            }
        } handles;
        auto &desc = handles.desc;
        check(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        cublasLtPointerMode_t pmode = CUBLASLT_POINTER_MODE_DEVICE;
        check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pmode, sizeof(pmode)));
        int32_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)));
        check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)));
        check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_ptr, sizeof(sa_ptr)));
        check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sx4, sizeof(sx4)));

        auto &lA = handles.a, &lB = handles.b, &lC = handles.c;
        check(cublasLtMatrixLayoutCreate(&lA, CUDA_R_4F_E2M1, w.cols, strip, w.cols));
        check(cublasLtMatrixLayoutCreate(&lB, CUDA_R_4F_E2M1, w.cols, n, w.cols));
        check(cublasLtMatrixLayoutCreate(&lC, out_bf16 ? CUDA_R_16BF : CUDA_R_32F, strip, n, w.rows));

        auto launch = [&](const cublasLtMatmulAlgo_t &algo) {
            return cublasLtMatmul(gpu.blas_lt.value, desc, lt_sc + 2, a_ptr, lA, x4, lB, lt_sc + 3,
                                  c_ptr, lC, c_ptr, lC, &algo, gpu.blas_ws.ptr, gpu.blas_ws.bytes, gpu.stream);
        };
        // Isolate timed direct NVFP4 shapes from MXFP4, unpacked strips and
        // capture-only choices. All buffers on this path are cudaMalloc-aligned.
        bool tune = gpu.nvfp4_lt_tune && w.bits == 5 && w.lt_w && w.lt_sw &&
                    count >= Nvfp4Trial::MinRows && (reinterpret_cast<uintptr_t>(c_ptr) & 255) == 0;
        LtAlgoKey key{tune ? 5 : 4, strip, n, w.cols, w.rows, out_bf16 ? 1 : 0};
        auto it = algo_cache.find(key);
        if (tune && it == algo_cache.end()) {
            cudaStreamCaptureStatus capture;
            check(cudaStreamIsCapturing(gpu.stream, &capture));
            if (capture != cudaStreamCaptureStatusNone) {
                tune = false;
                key.kind = 4;
                it = algo_cache.find(key);
            }
        }
        if (it != algo_cache.end()) {
            check(launch(it->second));
            return;
        }

        auto &pref = handles.pref;
        check(cublasLtMatmulPreferenceCreate(&pref));
        size_t ws_sz = gpu.blas_ws.bytes;
        check(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                   &ws_sz, sizeof(ws_sz)));
        cublasLtMatmulHeuristicResult_t res[Nvfp4Trial::MaxCandidates]{};
        int found = 0;
        auto query = [&](int requested, cublasLtMatmulHeuristicResult_t *results, int *returned) {
            return cublasLtMatmulAlgoGetHeuristic(gpu.blas_lt.value, desc, lA, lB, lC, lC, pref,
                                                  requested, results, returned);
        };
        auto valid = [&](const cublasLtMatmulHeuristicResult_t &r) {
            return r.state == CUBLAS_STATUS_SUCCESS && r.workspaceSize <= ws_sz;
        };
        // Keep the original single-candidate heuristic in slot zero even if
        // requesting a longer list changes the order.
        check(query(1, res, &found));
        require(found == 1 && valid(res[0]), "Blackwell cublasLt FP4 未找到可用算法");
        Nvfp4Trial trial;
        if (tune) {
            cublasLtMatmulHeuristicResult_t extra[Nvfp4Trial::MaxCandidates]{};
            int returned = 0;
            auto status = query(Nvfp4Trial::MaxCandidates, extra, &returned);
            if (status != CUBLAS_STATUS_NOT_SUPPORTED) {
                check(status);
                for (int i = 0; i < returned && found < Nvfp4Trial::MaxCandidates; ++i) {
                    if (!valid(extra[i]))
                        continue;
                    auto same = [&](const cublasLtMatmulHeuristicResult_t &r) {
                        return std::memcmp(&r.algo, &extra[i].algo, sizeof(r.algo)) == 0;
                    };
                    if (std::none_of(res, res + found, same))
                        res[found++] = extra[i];
                }
            }
        }
        if (found > 1) {
            Event start, stop;
            // lt_set_alpha and lt_update_alpha_only set beta=0. Trials can
            // overwrite C/D on the same stream without accumulating into it.
            trial.run(found, [&](int i, float *ms) {
                if (ms)
                    check(cudaEventRecord(start.value, gpu.stream));
                auto result = launch(res[i].algo);
                if (i != 0 && result == CUBLAS_STATUS_NOT_SUPPORTED)
                    return false;
                check(result);
                if (ms) {
                    check(cudaEventRecord(stop.value, gpu.stream));
                    check(cudaEventSynchronize(stop.value));
                    check(cudaEventElapsedTime(ms, start.value, stop.value));
                }
                return true;
            });
        }
        // Execute the winner again. The last trial may have used a different algorithm.
        check(launch(res[trial.selected].algo));
        algo_cache.emplace(key, res[trial.selected].algo);
        if (tune)
            std::fprintf(stderr, "nflux:nvfp4-lt {\"m\":%d,\"n\":%d,\"k\":%d,\"bf16\":%d,"
                         "\"candidates\":%d,\"measured\":%d,\"selected\":%d,"
                         "\"first_ms\":%.9g,\"best_ms\":%.9g}\n",
                         strip, count, w.cols, key.out_bf16, found, trial.measured, trial.selected,
                         trial.first_ms, trial.best_ms);
    };

    if (w.lt_w && w.lt_sw) {
        // 零解包直通 Blackwell 1,290 TFLOPS 原生 FP4 Tensor Core！
        run_direct_lt(gpu, w, count, w.cols >> 1, out, out_bf16,
                      [&](int n, void *dst) { run_matmul(w.lt_w, w.lt_sw, w.rows, n, dst); });
        return;
    }
    uint8_t *w4 = gpu.scratch_w4.as<uint8_t>();
    uint8_t *sw4 = gpu.scratch_sw4.as<uint8_t>();
    int max_strip_w = gpu.dispatch.strip_rows(w.cols >> 1, gpu.scratch_w4.bytes, 128);
    int max_strip_s = gpu.dispatch.strip_rows(w.cols >> 4, gpu.scratch_sw4.bytes, 128);
    int max_strip = std::min(max_strip_w, max_strip_s);
    for (int r0 = 0; r0 < w.rows; r0 += max_strip) {
        int strip = std::min(max_strip, w.rows - r0);
        dim3 ugrid(strip >> 4, (k_groups + 3) / 4);
        if (w.bits == 10)
            unpack_fp4_to_lt<true><<<ugrid, 128, 0, gpu.stream>>>(w, w4, sw4, r0, strip);
        else
            unpack_fp4_to_lt<false><<<ugrid, 128, 0, gpu.stream>>>(w, w4, sw4, r0, strip);
        run_matmul(w4, sw4, strip, count,
                   out_bf16 ? static_cast<void *>(out_bf16 + r0) : static_cast<void *>(out + r0));
    }
}

inline void linear_fp8_cublaslt(Device &gpu, const Matrix &w, const float *x, float *out, int count,
                                bool x_ready, bool amax_ready = false, const bf16 *x_bf16 = nullptr,
                                bf16 *out_bf16 = nullptr) {
    uint8_t *x8 = gpu.scratch_x4.as<uint8_t>();
    u32 *amax_bits = gpu.lt_scales.as<u32>();
    float *lt_sc = gpu.lt_scales.as<float>();
    float *d_one = lt_sc + 4;
    int k_groups = w.cols >> 6;
    size_t count4 = (size_t(count) * size_t(w.cols)) >> 2;
    if (!x_ready) {
        if (!amax_ready) {
            int rblks = int(std::min<size_t>(512, (count4 + 255) / 256));
            lt_zero_amax<<<1, 1, 0, gpu.stream>>>(amax_bits);
            lt_reduce_amax<<<rblks, 256, 0, gpu.stream>>>(x, count4, amax_bits);
        }
        lt_set_alpha<<<1, 1, 0, gpu.stream>>>(amax_bits, lt_sc, 1.f / 448.f, w.fp8_w_scale);
        if (x_bf16) {
            quantize_x_bf16_to_fp8_lt<<<(count4 + 255) / 256, 256, 0, gpu.stream>>>(x_bf16, x8, lt_sc, count4);
        } else {
            quantize_x_to_fp8_lt<<<(count4 + 255) / 256, 256, 0, gpu.stream>>>(x, x8, lt_sc, count4);
        }
    } else {
        lt_update_alpha_only<<<1, 1, 0, gpu.stream>>>(lt_sc, w.fp8_w_scale);
    }

    auto &algo_cache = gpu.lt_algorithms;
    auto run_matmul = [&](const uint8_t *a_ptr, int strip, int n, void *c_ptr) {
        cublasLtMatmulDesc_t desc;
        check(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        int8_t fast_acc = 1;
        check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_acc,
                                             sizeof(fast_acc)));
        cublasLtPointerMode_t pmode = CUBLASLT_POINTER_MODE_DEVICE;
        check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pmode, sizeof(pmode)));
        check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_one, sizeof(d_one)));
        check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_one, sizeof(d_one)));

        cublasLtMatrixLayout_t lA, lB, lC;
        check(cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, w.cols, strip, w.cols));
        check(cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, w.cols, n, w.cols));
        check(cublasLtMatrixLayoutCreate(&lC, out_bf16 ? CUDA_R_16BF : CUDA_R_32F, strip, n, w.rows));

        LtAlgoKey key{8, strip, n, w.cols, w.rows, out_bf16 ? 1 : 0};
        auto it = algo_cache.find(key);
        if (it == algo_cache.end()) {
            cublasLtMatmulPreference_t pref;
            check(cublasLtMatmulPreferenceCreate(&pref));
            size_t ws_sz = gpu.blas_ws.bytes;
            check(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                       &ws_sz, sizeof(ws_sz)));
            cublasLtMatmulHeuristicResult_t res[6]{};
            int found = 0;
            check(cublasLtMatmulAlgoGetHeuristic(gpu.blas_lt.value, desc, lA, lB, lC, lC, pref, 6, res,
                                                 &found));
            cublasLtMatmulPreferenceDestroy(pref);
            require(found > 0, "Blackwell cublasLt FP8 未找到可用算法");
            int best_i = 0;
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (found > 1 && count >= 512 && cudaStreamIsCapturing(gpu.stream, &cap) == cudaSuccess &&
                cap == cudaStreamCaptureStatusNone) {
                float best_ms = 1e9f;
                for (int i = 0; i < found; ++i) {
                    if (cublasLtMatmul(gpu.blas_lt.value, desc, lt_sc + 2, a_ptr, lA, x8, lB, lt_sc + 3,
                                       c_ptr, lC, c_ptr, lC, &res[i].algo, gpu.blas_ws.ptr, gpu.blas_ws.bytes,
                                       gpu.stream) != CUBLAS_STATUS_SUCCESS)
                        continue;
                    check(cudaEventRecord(gpu.ev1.value, gpu.stream));
                    check(cublasLtMatmul(gpu.blas_lt.value, desc, lt_sc + 2, a_ptr, lA, x8, lB, lt_sc + 3,
                                         c_ptr, lC, c_ptr, lC, &res[i].algo, gpu.blas_ws.ptr,
                                         gpu.blas_ws.bytes, gpu.stream));
                    check(cudaEventRecord(gpu.ev2.value, gpu.stream));
                    check(cudaEventSynchronize(gpu.ev2.value));
                    float ms = 0.f;
                    check(cudaEventElapsedTime(&ms, gpu.ev1.value, gpu.ev2.value));
                    if (ms < best_ms) {
                        best_ms = ms;
                        best_i = i;
                    }
                }
            }
            it = algo_cache.emplace(key, res[best_i].algo).first;
        }
        check(cublasLtMatmul(gpu.blas_lt.value, desc, lt_sc + 2, a_ptr, lA, x8, lB, lt_sc + 3, c_ptr, lC,
                             c_ptr, lC, &it->second, gpu.blas_ws.ptr, gpu.blas_ws.bytes, gpu.stream));
        cublasLtMatrixLayoutDestroy(lA);
        cublasLtMatrixLayoutDestroy(lB);
        cublasLtMatrixLayoutDestroy(lC);
        cublasLtMatmulDescDestroy(desc);
    };

    if (w.lt_w) {
        // 零解包直通 Blackwell 828 TFLOPS 原生 FP8 Tensor Core（FAST_ACCUM + 自动择优）！
        run_direct_lt(gpu, w, count, w.cols, out, out_bf16,
                      [&](int n, void *dst) { run_matmul(w.lt_w, w.rows, n, dst); });
        return;
    }
    uint8_t *w8 = gpu.scratch_w4.as<uint8_t>();
    int max_strip = gpu.dispatch.strip_rows(w.cols, gpu.scratch_w4.bytes, 16);
    for (int r0 = 0; r0 < w.rows; r0 += max_strip) {
        int strip = std::min(max_strip, w.rows - r0);
        dim3 ugrid((strip + 15) / 16, (k_groups + 3) / 4);
        unpack_fp8_to_lt<<<ugrid, 128, 0, gpu.stream>>>(w, w8, r0, strip);
        run_matmul(w8, strip, count,
                   out_bf16 ? static_cast<void *>(out_bf16 + r0) : static_cast<void *>(out + r0));
    }
}
#else
inline bool linear_uses_fp4_lt(const Device &, const Matrix &, int) { return false; }
inline bool linear_uses_fp8_lt(const Device &, const Matrix &, int) { return false; }
inline void linear_fp4_cublaslt(Device &, const Matrix &, const float *, float *, int, bool, bool = false,
                                const bf16 * = nullptr, bf16 * = nullptr) {}
inline void linear_fp8_cublaslt(Device &, const Matrix &, const float *, float *, int, bool, bool = false,
                                const bf16 * = nullptr, bf16 * = nullptr) {}
#endif

// === Wave 3C: 原生 Blackwell 688 TFLOPS Blockwise 128x128 x 1x128 W8A8 FP8 Move-37-Ultra（列主序合并缩放 + 零 blk 寄存器 + 3 级单栅栏 2 CTA/SM）===
__global__ void quantize_x_to_fp8_g128(const float * __restrict__ x, uint8_t * __restrict__ dst_x8,
                                       float * __restrict__ dst_sx, int count, int cols) {
    int g = blockIdx.x * 4 + (threadIdx.x >> 5); // 128-elem group
    int s_cols = cols >> 7;
    if (g >= s_cols)
        return;
    int row = blockIdx.y;
    int lane = threadIdx.x & 31;
    const float4 *src = reinterpret_cast<const float4 *>(x + size_t(row) * cols + (g << 7));
    float4 v = __ldg(src + lane);
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    am = warp_max(am);
    float sc = am > 0.f ? (am * (1.f / 448.f)) : 0.f;
    float inv_s = am > 0.f ? (448.f / am) : 0.f;
    uint16_t lo = float2_to_fp8x2(v.x * inv_s, v.y * inv_s);
    uint16_t hi = float2_to_fp8x2(v.z * inv_s, v.w * inv_s);
    reinterpret_cast<u32 *>(dst_x8 + size_t(row) * cols + (g << 7))[lane] = u32(lo) | (u32(hi) << 16);
    if (lane == 0)
        dst_sx[size_t(g) * count + row] = sc;
}

template <bool Bf16Out, bool FullN>
__global__ void __launch_bounds__(256, 2)
gemm_fp8_blk128_w8a8_m37(Matrix w, const uint8_t * __restrict__ x8, const float * __restrict__ sx_col,
                         void * __restrict__ out, int count) {
    int m_blks = w.rows >> 7;
    int n_blks = (count + 127) >> 7;
    int pid = blockIdx.x;
    int num_in_grp = 8 * n_blks;
    int grp = pid / num_in_grp;
    int first_m = grp * 8;
    int grp_m = min(m_blks - first_m, 8);
    int in_grp = pid - grp * num_in_grp;
    int m_idx = first_m + (in_grp % grp_m);
    int n_idx = in_grp / grp_m;
    int m_blk = m_idx * 128;
    int n_blk = n_idx * 128;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    int wm_base = (warp & 3) * 32;
    int wn_base = (warp >> 2) * 64;
    int s_cols = w.cols >> 7;
    int total_st = s_cols * 2;

    extern __shared__ uint8_t dyn_sm[];
    uint8_t (*sA)[128][64] = reinterpret_cast<uint8_t (*)[128][64]>(dyn_sm);
    uint8_t (*sB)[128][64] = reinterpret_cast<uint8_t (*)[128][64]>(dyn_sm + 3 * 128 * 64);
    float (*s_ratio)[128] = reinterpret_cast<float (*)[128]>(dyn_sm + 3 * 256 * 64);

    float acc[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;

    auto issue = [&](int st, int buf) {
        int k_off = st << 6;
#pragma unroll
        for (int idx = tid; idx < 512; idx += 256) {
            int r = idx >> 2, c16 = idx & 3, swz = (c16 ^ ((r >> 1) & 3)) << 4;
            std_cp_async_16(&sA[buf][r][swz], w.lt_w + size_t(m_blk + r) * w.cols + k_off + (c16 << 4));
            if constexpr (FullN) {
                std_cp_async_16(&sB[buf][r][swz], x8 + size_t(n_blk + r) * w.cols + k_off + (c16 << 4));
            } else {
                int tok = n_blk + r;
                if (tok < count) {
                    std_cp_async_16(&sB[buf][r][swz], x8 + size_t(tok) * w.cols + k_off + (c16 << 4));
                } else {
                    *reinterpret_cast<uint4 *>(&sB[buf][r][swz]) = make_uint4(0, 0, 0, 0);
                }
            }
        }
        std_cp_async_commit();
    };

    issue(0, 0);
    if (1 < total_st)
        issue(1, 1);

    float my_prev_s = 0.f;
    if (tid < 128) {
        float sw0 = __ldg(w.fp8_blk_s + size_t(m_idx) * w.fp8_s_cols);
        int tok = n_blk + tid;
        my_prev_s = (FullN || tok < count) ? (sw0 * __ldg(sx_col + tok)) : 0.f;
    }

    int a_r[2] = {wm_base + ((lane >> 3) & 1) * 8 + (lane & 7),
                  wm_base + 16 + ((lane >> 3) & 1) * 8 + (lane & 7)};
    int b_r[4] = {wn_base + (lane >> 4) * 8 + (lane & 7), wn_base + 16 + (lane >> 4) * 8 + (lane & 7),
                  wn_base + 32 + (lane >> 4) * 8 + (lane & 7), wn_base + 48 + (lane >> 4) * 8 + (lane & 7)};

    auto run_half = [&](int buf, int st, bool do_rescale, int rbuf) {
        if (st + 1 < total_st)
            std_cp_async_wait<1>();
        else
            std_cp_async_wait<0>();
        __syncthreads();
        u32 ra0[2][4], rb0[4][4], ra1[2][4], rb1[4][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            std_ldmatrix_x4(ra0[mt], &sA[buf][a_r[mt]][((lane >> 4) ^ ((a_r[mt] >> 1) & 3)) << 4]);
#pragma unroll
        for (int np = 0; np < 4; ++np)
            std_ldmatrix_x4(rb0[np], &sB[buf][b_r[np]][(((lane >> 3) & 1) ^ ((b_r[np] >> 1) & 3)) << 4]);
        if (do_rescale) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float r0 = s_ratio[rbuf][wn_base + nt * 8 + c0];
                float r1 = s_ratio[rbuf][wn_base + nt * 8 + c1];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    acc[mt][nt][0] *= r0;
                    acc[mt][nt][1] *= r1;
                    acc[mt][nt][2] *= r0;
                    acc[mt][nt][3] *= r1;
                }
            }
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            std_ldmatrix_x4(ra1[mt], &sA[buf][a_r[mt]][((2 + (lane >> 4)) ^ ((a_r[mt] >> 1) & 3)) << 4]);
#pragma unroll
        for (int np = 0; np < 4; ++np)
            std_ldmatrix_x4(rb1[np], &sB[buf][b_r[np]][((2 + ((lane >> 3) & 1)) ^ ((b_r[np] >> 1) & 3)) << 4]);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                mma_m16n8k32_e4m3(acc[mt][np * 2 + 0], ra0[mt], &rb0[np][0], acc[mt][np * 2 + 0]);
                mma_m16n8k32_e4m3(acc[mt][np * 2 + 1], ra0[mt], &rb0[np][2], acc[mt][np * 2 + 1]);
            }
        }
        int nxt = st + 2;
        if (nxt < total_st)
            issue(nxt, (buf + 2 >= 3) ? (buf - 1) : (buf + 2));
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                mma_m16n8k32_e4m3(acc[mt][np * 2 + 0], ra1[mt], &rb1[np][0], acc[mt][np * 2 + 0]);
                mma_m16n8k32_e4m3(acc[mt][np * 2 + 1], ra1[mt], &rb1[np][2], acc[mt][np * 2 + 1]);
            }
        }
    };

    auto prep_next_ratio = [&](int next_kb) {
        if (next_kb < s_cols && tid < 128) {
            float sw = __ldg(w.fp8_blk_s + size_t(m_idx) * w.fp8_s_cols + next_kb);
            int tok = n_blk + tid;
            float cur = (FullN || tok < count) ? (sw * __ldg(sx_col + size_t(next_kb) * count + tok)) : 0.f;
            float r = 1.f;
            if (cur > 1e-30f) {
                r = __fdividef(my_prev_s, cur);
                my_prev_s = cur;
            }
            s_ratio[next_kb & 1][tid] = r;
        }
    };

    run_half(0, 0, false, 0);
    prep_next_ratio(1);
    run_half(1, 1, false, 0);
    int buf = 2;

    for (int kb = 1; kb < s_cols; ++kb) {
        run_half(buf, kb * 2, true, kb & 1);
        buf = (buf == 2) ? 0 : (buf + 1);
        prep_next_ratio(kb + 1);
        run_half(buf, kb * 2 + 1, false, 0);
        buf = (buf == 2) ? 0 : (buf + 1);
    }

    __syncthreads();
    if (tid < 128)
        s_ratio[0][tid] = my_prev_s;
    __syncthreads();

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r_lo = m_blk + wm_base + mt * 16 + gid;
        int r_hi = r_lo + 8;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int tok0 = n_blk + wn_base + nt * 8 + c0;
            int tok1 = n_blk + wn_base + nt * 8 + c1;
            float s0 = s_ratio[0][wn_base + nt * 8 + c0];
            float s1 = s_ratio[0][wn_base + nt * 8 + c1];
            if constexpr (Bf16Out) {
                bf16 *c16 = reinterpret_cast<bf16 *>(out);
                if (FullN || tok0 < count) {
                    c16[size_t(tok0) * w.rows + r_lo] = __float2bfloat16_rn(acc[mt][nt][0] * s0);
                    c16[size_t(tok0) * w.rows + r_hi] = __float2bfloat16_rn(acc[mt][nt][2] * s0);
                }
                if (FullN || tok1 < count) {
                    c16[size_t(tok1) * w.rows + r_lo] = __float2bfloat16_rn(acc[mt][nt][1] * s1);
                    c16[size_t(tok1) * w.rows + r_hi] = __float2bfloat16_rn(acc[mt][nt][3] * s1);
                }
            } else {
                float *c32 = reinterpret_cast<float *>(out);
                if (FullN || tok0 < count) {
                    c32[size_t(tok0) * w.rows + r_lo] = acc[mt][nt][0] * s0;
                    c32[size_t(tok0) * w.rows + r_hi] = acc[mt][nt][2] * s0;
                }
                if (FullN || tok1 < count) {
                    c32[size_t(tok1) * w.rows + r_lo] = acc[mt][nt][1] * s1;
                    c32[size_t(tok1) * w.rows + r_hi] = acc[mt][nt][3] * s1;
                }
            }
        }
    }
}

// BM=64 动态 Split-K 块级 FP8 W8A8（3 级单栅栏 + 列主序合并缩放，覆盖 B=16..128 与窄 M 形状）。
template <int BN, bool Bf16Out = false>
__global__ void __launch_bounds__(BN == 64 ? 128 : 64, 4)
gemm_fp8_blk128_w8a8_splitk(Matrix w, const uint8_t * __restrict__ x8, const float * __restrict__ sx_col,
                            void * __restrict__ out, int count) {
    constexpr int Threads = (BN == 64) ? 128 : 64;
    int m_blks = w.rows >> 6;
    int n_blks = (count + BN - 1) / BN;
    int pid = blockIdx.x;
    int num_in_grp = 8 * n_blks;
    int grp = pid / num_in_grp;
    int first_m = grp * 8;
    int grp_m = min(m_blks - first_m, 8);
    int in_grp = pid - grp * num_in_grp;
    int m_idx = first_m + (in_grp % grp_m);
    int n_idx = in_grp / grp_m;
    int m_blk = m_idx * 64;
    int n_blk = n_idx * BN;
    int s_cols = w.cols >> 7;
    int num_sp = gridDim.z;
    int sp = blockIdx.z;
    int kb_per = (s_cols + num_sp - 1) / num_sp;
    int kb_start = sp * kb_per;
    int kb_end = min(s_cols, kb_start + kb_per);
    if (kb_start >= kb_end)
        return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    int warp_m = warp & 1;
    int warp_n = warp >> 1;
    int wm_base = warp_m * 32;
    int wn_base = warp_n * 32;

    __align__(16) __shared__ uint8_t sA[3][64][64];
    __align__(16) __shared__ uint8_t sB[3][BN][64];

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;

    auto issue_stage = [&](int st, int buf) {
        int k_off = st << 6;
#pragma unroll
        for (int idx = tid; idx < 256; idx += Threads) {
            int r = idx >> 2;
            int c16 = idx & 3;
            int swz = c16 ^ ((r >> 1) & 3);
            std_cp_async_16(&sA[buf][r][swz << 4], w.lt_w + size_t(m_blk + r) * w.cols + k_off + (c16 << 4));
        }
#pragma unroll
        for (int idx = tid; idx < BN * 4; idx += Threads) {
            int r = idx >> 2;
            int c16 = idx & 3;
            int swz = c16 ^ ((r >> 1) & 3);
            int tok = n_blk + r;
            if (tok < count) {
                std_cp_async_16(&sB[buf][r][swz << 4], x8 + size_t(tok) * w.cols + k_off + (c16 << 4));
            } else {
                *reinterpret_cast<uint4 *>(&sB[buf][r][swz << 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        std_cp_async_commit();
    };

    int st_begin = kb_start * 2;
    int st_end = kb_end * 2;
    issue_stage(st_begin, 0);
    if (st_begin + 1 < st_end)
        issue_stage(st_begin + 1, 1);

    int buf = 0;
    for (int kb = kb_start; kb < kb_end; ++kb) {
        float blk[2][4][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                blk[mt][nt][0] = blk[mt][nt][1] = blk[mt][nt][2] = blk[mt][nt][3] = 0.f;

#pragma unroll
        for (int half = 0; half < 2; ++half) {
            int st = kb * 2 + half;
            if (st + 1 < st_end)
                std_cp_async_wait<1>();
            else
                std_cp_async_wait<0>();
            __syncthreads();
            u32 ra0[2][4], rb0[2][4], ra1[2][4], rb1[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r = wm_base + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                std_ldmatrix_x4(ra0[mt], &sA[buf][r][((lane >> 4) ^ ((r >> 1) & 3)) << 4]);
                std_ldmatrix_x4(ra1[mt], &sA[buf][r][((2 + (lane >> 4)) ^ ((r >> 1) & 3)) << 4]);
            }
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                int r = wn_base + np * 16 + (lane >> 4) * 8 + (lane & 7);
                std_ldmatrix_x4(rb0[np], &sB[buf][r][(((lane >> 3) & 1) ^ ((r >> 1) & 3)) << 4]);
                std_ldmatrix_x4(rb1[np], &sB[buf][r][((2 + ((lane >> 3) & 1)) ^ ((r >> 1) & 3)) << 4]);
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                mma_m16n8k32_e4m3(blk[mt][0], ra0[mt], &rb0[0][0], blk[mt][0]);
                mma_m16n8k32_e4m3(blk[mt][1], ra0[mt], &rb0[0][2], blk[mt][1]);
                mma_m16n8k32_e4m3(blk[mt][2], ra0[mt], &rb0[1][0], blk[mt][2]);
                mma_m16n8k32_e4m3(blk[mt][3], ra0[mt], &rb0[1][2], blk[mt][3]);
            }
            if (st + 2 < st_end)
                issue_stage(st + 2, (buf + 2 >= 3) ? (buf - 1) : (buf + 2));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                mma_m16n8k32_e4m3(blk[mt][0], ra1[mt], &rb1[0][0], blk[mt][0]);
                mma_m16n8k32_e4m3(blk[mt][1], ra1[mt], &rb1[0][2], blk[mt][1]);
                mma_m16n8k32_e4m3(blk[mt][2], ra1[mt], &rb1[1][0], blk[mt][2]);
                mma_m16n8k32_e4m3(blk[mt][3], ra1[mt], &rb1[1][2], blk[mt][3]);
            }
            buf = (buf == 2) ? 0 : (buf + 1);
        }

        float sw = __ldg(w.fp8_blk_s + size_t(m_idx >> 1) * w.fp8_s_cols + kb);
        const float *sxb = sx_col + size_t(kb) * count;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int tok0 = n_blk + wn_base + nt * 8 + c0;
            int tok1 = n_blk + wn_base + nt * 8 + c1;
            float s0 = tok0 < count ? (sw * __ldg(sxb + tok0)) : 0.f;
            float s1 = tok1 < count ? (sw * __ldg(sxb + tok1)) : 0.f;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                acc[mt][nt][0] = fmaf(s0, blk[mt][nt][0], acc[mt][nt][0]);
                acc[mt][nt][1] = fmaf(s1, blk[mt][nt][1], acc[mt][nt][1]);
                acc[mt][nt][2] = fmaf(s0, blk[mt][nt][2], acc[mt][nt][2]);
                acc[mt][nt][3] = fmaf(s1, blk[mt][nt][3], acc[mt][nt][3]);
            }
        }
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r_lo = m_blk + wm_base + mt * 16 + gid;
        int r_hi = r_lo + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int tok0 = n_blk + wn_base + nt * 8 + c0;
            int tok1 = n_blk + wn_base + nt * 8 + c1;
            if constexpr (Bf16Out) {
                bf16 *c16 = reinterpret_cast<bf16 *>(out);
                if (tok0 < count) {
                    c16[size_t(tok0) * w.rows + r_lo] = __float2bfloat16_rn(acc[mt][nt][0]);
                    c16[size_t(tok0) * w.rows + r_hi] = __float2bfloat16_rn(acc[mt][nt][2]);
                }
                if (tok1 < count) {
                    c16[size_t(tok1) * w.rows + r_lo] = __float2bfloat16_rn(acc[mt][nt][1]);
                    c16[size_t(tok1) * w.rows + r_hi] = __float2bfloat16_rn(acc[mt][nt][3]);
                }
            } else {
                float *c32 = reinterpret_cast<float *>(out);
                if (num_sp == 1) {
                    if (tok0 < count) {
                        c32[size_t(tok0) * w.rows + r_lo] = acc[mt][nt][0];
                        c32[size_t(tok0) * w.rows + r_hi] = acc[mt][nt][2];
                    }
                    if (tok1 < count) {
                        c32[size_t(tok1) * w.rows + r_lo] = acc[mt][nt][1];
                        c32[size_t(tok1) * w.rows + r_hi] = acc[mt][nt][3];
                    }
                } else {
                    if (tok0 < count) {
                        atomicAdd(&c32[size_t(tok0) * w.rows + r_lo], acc[mt][nt][0]);
                        atomicAdd(&c32[size_t(tok0) * w.rows + r_hi], acc[mt][nt][2]);
                    }
                    if (tok1 < count) {
                        atomicAdd(&c32[size_t(tok1) * w.rows + r_lo], acc[mt][nt][1]);
                        atomicAdd(&c32[size_t(tok1) * w.rows + r_hi], acc[mt][nt][3]);
                    }
                }
            }
        }
    }
}

inline bool linear_uses_fp8_blk_w8a8(const Device &gpu, const Matrix &w, int count) {
    if (!gpu.fp8_blk_w8a8 || !w.lt_w || w.bits != 9 || !w.fp8_blk_s || w.fp8_per_tensor)
        return false;
    if (w.rows >= 65536 || count < gpu.fp8_cublas_min_count)
        return false;
    if ((w.rows & 127) != 0 || (w.cols & 127) != 0)
        return false;
    return size_t(count) * size_t(w.cols) <= Device::ScratchX4Bytes &&
           size_t(count) * size_t(w.cols >> 7) * sizeof(float) <= Device::ScratchSX4Bytes;
}

inline void linear_fp8_blk128_w8a8(Device &gpu, const Matrix &w, const float *x, float *out, int count,
                                   bool x_ready, bf16 *out_bf16 = nullptr) {
    uint8_t *x8 = gpu.scratch_x4.as<uint8_t>();
    float *sx = gpu.scratch_sx4.as<float>();
    int s_cols = w.cols >> 7;
    if (!x_ready) {
        quantize_x_to_fp8_g128<<<dim3((s_cols + 3) / 4, count), 128, 0, gpu.stream>>>(x, x8, sx, count, w.cols);
    }
    int m128 = w.rows >> 7;
    int n128 = (count + 127) >> 7;
    if (count >= 128 && m128 * n128 >= gpu.dispatch.m37_ctas) {
        constexpr int SmemBytes = 3 * 256 * 64 + 1024;
        if (!gpu.m37_smem_ready) {
            check(cudaFuncSetAttribute(gemm_fp8_blk128_w8a8_m37<false, true>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes));
            check(cudaFuncSetAttribute(gemm_fp8_blk128_w8a8_m37<false, false>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes));
            check(cudaFuncSetAttribute(gemm_fp8_blk128_w8a8_m37<true, true>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes));
            check(cudaFuncSetAttribute(gemm_fp8_blk128_w8a8_m37<true, false>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes));
            gpu.m37_smem_ready = true;
        }
        bool full_n = ((count & 127) == 0);
        if (out_bf16) {
            if (full_n)
                gemm_fp8_blk128_w8a8_m37<true, true><<<m128 * n128, 256, SmemBytes, gpu.stream>>>(
                    w, x8, sx, out_bf16, count);
            else
                gemm_fp8_blk128_w8a8_m37<true, false><<<m128 * n128, 256, SmemBytes, gpu.stream>>>(
                    w, x8, sx, out_bf16, count);
        } else {
            if (full_n)
                gemm_fp8_blk128_w8a8_m37<false, true><<<m128 * n128, 256, SmemBytes, gpu.stream>>>(
                    w, x8, sx, out, count);
            else
                gemm_fp8_blk128_w8a8_m37<false, false><<<m128 * n128, 256, SmemBytes, gpu.stream>>>(
                    w, x8, sx, out, count);
        }
        return;
    }
    int m64 = w.rows >> 6;
    if (count > 64) {
        int nb = (count + 63) / 64;
        int base_ctas = m64 * nb;
        int sp = gpu.dispatch.fp8_splits(base_ctas, s_cols, out_bf16 != nullptr);
        if (out_bf16) {
            gemm_fp8_blk128_w8a8_splitk<64, true><<<dim3(base_ctas, 1, 1), 128, 0, gpu.stream>>>(
                w, x8, sx, out_bf16, count);
            return;
        }
        if (sp > 1)
            check(cudaMemsetAsync(out, 0, size_t(count) * w.rows * sizeof(float), gpu.stream));
        gemm_fp8_blk128_w8a8_splitk<64, false><<<dim3(base_ctas, 1, sp), 128, 0, gpu.stream>>>(
            w, x8, sx, out, count);
    } else {
        int nb = (count + 31) / 32;
        int base_ctas = m64 * nb;
        int sp = gpu.dispatch.fp8_splits(base_ctas, s_cols, out_bf16 != nullptr);
        if (out_bf16) {
            gemm_fp8_blk128_w8a8_splitk<32, true><<<dim3(base_ctas, 1, 1), 64, 0, gpu.stream>>>(
                w, x8, sx, out_bf16, count);
            return;
        }
        if (sp > 1)
            check(cudaMemsetAsync(out, 0, size_t(count) * w.rows * sizeof(float), gpu.stream));
        gemm_fp8_blk128_w8a8_splitk<32, false><<<dim3(base_ctas, 1, sp), 64, 0, gpu.stream>>>(
            w, x8, sx, out, count);
    }
}

// === 原生行主序 FP4 (MXFP4/NVFP4) 与 Per-Tensor / Blockwise FP8 零解包高带宽 GEMV 家族（零 SMEM 2-Row/Warp L1 + PDL）===
__device__ __forceinline__ float fp4_dot8_h2(u32 w, const __half2 *hx) {
    u32 q0 = decode_e2m1_f16(w, 0), q1 = decode_e2m1_f16(w, 4);
    u32 q2 = decode_e2m1_f16(w, 8), q3 = decode_e2m1_f16(w, 12);
    __half2 a = __hmul2(*reinterpret_cast<const __half2 *>(&q0), hx[0]);
    a = __hfma2(*reinterpret_cast<const __half2 *>(&q1), hx[1], a);
    a = __hfma2(*reinterpret_cast<const __half2 *>(&q2), hx[2], a);
    a = __hfma2(*reinterpret_cast<const __half2 *>(&q3), hx[3], a);
    float2 f = __half22float2(a);
    return f.x + f.y;
}

__device__ __forceinline__ float fp4_dot8_u4(u32 w, uint4 hx) {
    u32 q0 = decode_e2m1_f16(w, 0), q1 = decode_e2m1_f16(w, 4);
    u32 q2 = decode_e2m1_f16(w, 8), q3 = decode_e2m1_f16(w, 12);
    __half2 a = __hmul2(*reinterpret_cast<const __half2 *>(&q0), *reinterpret_cast<const __half2 *>(&hx.x));
    a = __hfma2(*reinterpret_cast<const __half2 *>(&q1), *reinterpret_cast<const __half2 *>(&hx.y), a);
    a = __hfma2(*reinterpret_cast<const __half2 *>(&q2), *reinterpret_cast<const __half2 *>(&hx.z), a);
    a = __hfma2(*reinterpret_cast<const __half2 *>(&q3), *reinterpret_cast<const __half2 *>(&hx.w), a);
    float2 f = __half22float2(a);
    return f.x + f.y;
}

// 1-Row/Warp 高驻留版（用于 rows<=6144 如 down_proj/o_proj/lin_out，2560 CTAs 达 27 warps/SM，带宽从 1.25 拉满至 ~1.50 TB/s）。
template <bool IsMx>
__global__ void gemv_fp4_rm_n1_l1_r1(Matrix w, const __half2 * __restrict__ x_h2, float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 2 + warp;
    if (row >= w.rows)
        return;
    int half_cols = w.cols >> 1;
    int s_cols = w.cols >> 5;
    int pad_sc = w.cols >> 4;
    const uint8_t *w_row = w.lt_w + size_t(row) * half_cols;
    const uint8_t *s_row = IsMx ? (w.raw_s + size_t(row) * s_cols) : nullptr;
    pdl_wait();
    float acc = 0.f;
#pragma unroll 2
    for (int gk = lane * 32; gk < w.cols; gk += 1024) {
        const uint4 *xh = reinterpret_cast<const uint4 *>(x_h2 + (gk >> 1));
        uint4 wq = __ldcs(reinterpret_cast<const uint4 *>(w_row + (gk >> 1)));
        uint4 hx0 = __ldg(xh + 0), hx1 = __ldg(xh + 1), hx2 = __ldg(xh + 2), hx3 = __ldg(xh + 3);
        if constexpr (IsMx) {
            float sc = ue8m0_to_f32(__ldcs(s_row + (gk >> 5)));
            float d = (fp4_dot8_u4(wq.x, hx0) + fp4_dot8_u4(wq.y, hx1)) +
                      (fp4_dot8_u4(wq.z, hx2) + fp4_dot8_u4(wq.w, hx3));
            acc = fmaf(sc, d, acc);
        } else {
            uint16_t sb = __ldcs(
                reinterpret_cast<const uint16_t *>(w.lt_sw + swizzle_sf_128x4(row, gk >> 4, pad_sc)));
            u32 hs = decode_fp8_f16(u32(sb), 0);
            float2 sf = __half22float2(*reinterpret_cast<const __half2 *>(&hs));
            acc = fmaf(sf.x, fp4_dot8_u4(wq.x, hx0) + fp4_dot8_u4(wq.y, hx1),
                       fmaf(sf.y, fp4_dot8_u4(wq.z, hx2) + fp4_dot8_u4(wq.w, hx3), acc));
        }
    }
    float s = warp_sum(acc);
    if (lane == 0)
        out[row] = s * (IsMx ? 4.f : (4.f * w.global_scale));
    pdl_signal();
}

template <bool Blockwise = false>
__global__ void gemv_fp8_rm_n1_l1_r1(Matrix w, const float * __restrict__ x, float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 2 + warp;
    if (row >= w.rows)
        return;
    const uint8_t *w_row = w.lt_w + size_t(row) * w.cols;
    const float *s_row = Blockwise ? (w.fp8_blk_s + size_t(row >> 7) * w.fp8_s_cols) : nullptr;
    pdl_wait();
    float acc = 0.f;
    auto dot4 = [](u32 word, float4 xv) -> float {
        u32 h0 = decode_fp8_f16(word, 0), h1 = decode_fp8_f16(word, 16);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h1));
        return fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, f1.y * xv.w)));
    };
#pragma unroll 2
    for (int gk = lane * 16; gk < w.cols; gk += 512) {
        const float4 *xp = reinterpret_cast<const float4 *>(x + gk);
        uint4 wv = __ldcs(reinterpret_cast<const uint4 *>(w_row + gk));
        float4 x0 = __ldg(xp + 0), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
        float d = (dot4(wv.x, x0) + dot4(wv.y, x1)) + (dot4(wv.z, x2) + dot4(wv.w, x3));
        if constexpr (Blockwise)
            acc = fmaf(__ldg(s_row + (gk >> 7)), d, acc);
        else
            acc += d;
    }
    float s = warp_sum(acc);
    if (lane == 0)
        out[row] = s * (Blockwise ? 1.f : w.fp8_w_scale);
    pdl_signal();
}

// 零 SMEM / 零 __syncthreads() / 2-Row/Warp / 64 线程块（188 SM 97.3% 均衡 + 128KB L1 满缓存 + PDL）。
template <bool IsMx>
__global__ void gemv_fp4_rm_n1_l1(Matrix w, const __half2 * __restrict__ x_h2, float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = blockIdx.x * 4 + warp * 2;
    int row1 = row0 + 1;
    bool v0 = row0 < w.rows;
    bool v1 = row1 < w.rows;
    if (!v0)
        return;
    int half_cols = w.cols >> 1;
    int s_cols = w.cols >> 5;
    int pad_sc = w.cols >> 4;
    const uint8_t *w_row0 = w.lt_w + size_t(row0) * half_cols;
    const uint8_t *w_row1 = v1 ? (w.lt_w + size_t(row1) * half_cols) : nullptr;
    const uint8_t *s_row0 = IsMx ? (w.raw_s + size_t(row0) * s_cols) : nullptr;
    const uint8_t *s_row1 = (IsMx && v1) ? (w.raw_s + size_t(row1) * s_cols) : nullptr;
    pdl_wait();
    float acc0 = 0.f, acc1 = 0.f;
    for (int gk = lane * 32; gk < w.cols; gk += 1024) {
        const uint4 *xh = reinterpret_cast<const uint4 *>(x_h2 + (gk >> 1));
        uint4 hx0 = __ldg(xh + 0);
        uint4 hx1 = __ldg(xh + 1);
        uint4 hx2 = __ldg(xh + 2);
        uint4 hx3 = __ldg(xh + 3);
        uint4 wq0 = __ldcs(reinterpret_cast<const uint4 *>(w_row0 + (gk >> 1)));
        uint4 wq1 = v1 ? __ldcs(reinterpret_cast<const uint4 *>(w_row1 + (gk >> 1))) : make_uint4(0, 0, 0, 0);
        if constexpr (IsMx) {
            float sc0 = ue8m0_to_f32(__ldcs(s_row0 + (gk >> 5)));
            float sc1 = v1 ? ue8m0_to_f32(__ldcs(s_row1 + (gk >> 5))) : 0.f;
            float d0 = (fp4_dot8_u4(wq0.x, hx0) + fp4_dot8_u4(wq0.y, hx1)) +
                       (fp4_dot8_u4(wq0.z, hx2) + fp4_dot8_u4(wq0.w, hx3));
            acc0 = fmaf(sc0, d0, acc0);
            if (v1) {
                float d1 = (fp4_dot8_u4(wq1.x, hx0) + fp4_dot8_u4(wq1.y, hx1)) +
                           (fp4_dot8_u4(wq1.z, hx2) + fp4_dot8_u4(wq1.w, hx3));
                acc1 = fmaf(sc1, d1, acc1);
            }
        } else {
            uint16_t sb0 = __ldcs(reinterpret_cast<const uint16_t *>(
                w.lt_sw + swizzle_sf_128x4(row0, gk >> 4, pad_sc)));
            uint16_t sb1 = v1 ? __ldcs(reinterpret_cast<const uint16_t *>(
                                    w.lt_sw + swizzle_sf_128x4(row1, gk >> 4, pad_sc)))
                              : 0u;
            u32 hs0 = decode_fp8_f16(u32(sb0), 0);
            float2 sf0 = __half22float2(*reinterpret_cast<const __half2 *>(&hs0));
            float a0 = fp4_dot8_u4(wq0.x, hx0) + fp4_dot8_u4(wq0.y, hx1);
            float b0 = fp4_dot8_u4(wq0.z, hx2) + fp4_dot8_u4(wq0.w, hx3);
            acc0 = fmaf(sf0.x, a0, fmaf(sf0.y, b0, acc0));
            if (v1) {
                u32 hs1 = decode_fp8_f16(u32(sb1), 0);
                float2 sf1 = __half22float2(*reinterpret_cast<const __half2 *>(&hs1));
                float a1 = fp4_dot8_u4(wq1.x, hx0) + fp4_dot8_u4(wq1.y, hx1);
                float b1 = fp4_dot8_u4(wq1.z, hx2) + fp4_dot8_u4(wq1.w, hx3);
                acc1 = fmaf(sf1.x, a1, fmaf(sf1.y, b1, acc1));
            }
        }
    }
    float scale = IsMx ? 4.f : (4.f * w.global_scale);
    float s0 = warp_sum(acc0);
    float s1 = v1 ? warp_sum(acc1) : 0.f;
    if (lane == 0) {
        out[row0] = s0 * scale;
        if (v1)
            out[row1] = s1 * scale;
    }
    pdl_signal();
}

template <bool IsMx>
__global__ void gemv_gate_up_swiglu_fp4_rm_n1_l1(Matrix gate, Matrix up, const __half2 * __restrict__ x_h2,
                                                 float * __restrict__ out, __half2 * __restrict__ x_h2_out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = blockIdx.x * 4 + warp * 2;
    int row1 = row0 + 1;
    bool v0 = row0 < gate.rows;
    bool v1 = row1 < gate.rows;
    if (!v0)
        return;
    int half_cols = gate.cols >> 1;
    int s_cols = gate.cols >> 5;
    int pad_sc = gate.cols >> 4;
    const uint8_t *gw0 = gate.lt_w + size_t(row0) * half_cols;
    const uint8_t *gw1 = v1 ? (gate.lt_w + size_t(row1) * half_cols) : nullptr;
    const uint8_t *uw0 = up.lt_w + size_t(row0) * half_cols;
    const uint8_t *uw1 = v1 ? (up.lt_w + size_t(row1) * half_cols) : nullptr;
    const uint8_t *gs0 = IsMx ? (gate.raw_s + size_t(row0) * s_cols) : nullptr;
    const uint8_t *gs1 = (IsMx && v1) ? (gate.raw_s + size_t(row1) * s_cols) : nullptr;
    const uint8_t *us0 = IsMx ? (up.raw_s + size_t(row0) * s_cols) : nullptr;
    const uint8_t *us1 = (IsMx && v1) ? (up.raw_s + size_t(row1) * s_cols) : nullptr;
    pdl_wait();
    float ag0 = 0.f, au0 = 0.f, ag1 = 0.f, au1 = 0.f;
    for (int gk = lane * 32; gk < gate.cols; gk += 1024) {
        const uint4 *xh = reinterpret_cast<const uint4 *>(x_h2 + (gk >> 1));
        uint4 hx0 = __ldg(xh + 0);
        uint4 hx1 = __ldg(xh + 1);
        uint4 hx2 = __ldg(xh + 2);
        uint4 hx3 = __ldg(xh + 3);
        uint4 gq0 = __ldcs(reinterpret_cast<const uint4 *>(gw0 + (gk >> 1)));
        uint4 uq0 = __ldcs(reinterpret_cast<const uint4 *>(uw0 + (gk >> 1)));
        uint4 gq1 = v1 ? __ldcs(reinterpret_cast<const uint4 *>(gw1 + (gk >> 1))) : make_uint4(0, 0, 0, 0);
        uint4 uq1 = v1 ? __ldcs(reinterpret_cast<const uint4 *>(uw1 + (gk >> 1))) : make_uint4(0, 0, 0, 0);
        if constexpr (IsMx) {
            float gsc0 = ue8m0_to_f32(__ldcs(gs0 + (gk >> 5)));
            float usc0 = ue8m0_to_f32(__ldcs(us0 + (gk >> 5)));
            ag0 = fmaf(gsc0,
                       (fp4_dot8_u4(gq0.x, hx0) + fp4_dot8_u4(gq0.y, hx1)) +
                           (fp4_dot8_u4(gq0.z, hx2) + fp4_dot8_u4(gq0.w, hx3)),
                       ag0);
            au0 = fmaf(usc0,
                       (fp4_dot8_u4(uq0.x, hx0) + fp4_dot8_u4(uq0.y, hx1)) +
                           (fp4_dot8_u4(uq0.z, hx2) + fp4_dot8_u4(uq0.w, hx3)),
                       au0);
            if (v1) {
                float gsc1 = ue8m0_to_f32(__ldcs(gs1 + (gk >> 5)));
                float usc1 = ue8m0_to_f32(__ldcs(us1 + (gk >> 5)));
                ag1 = fmaf(gsc1,
                           (fp4_dot8_u4(gq1.x, hx0) + fp4_dot8_u4(gq1.y, hx1)) +
                               (fp4_dot8_u4(gq1.z, hx2) + fp4_dot8_u4(gq1.w, hx3)),
                           ag1);
                au1 = fmaf(usc1,
                           (fp4_dot8_u4(uq1.x, hx0) + fp4_dot8_u4(uq1.y, hx1)) +
                               (fp4_dot8_u4(uq1.z, hx2) + fp4_dot8_u4(uq1.w, hx3)),
                           au1);
            }
        } else {
            size_t sf0 = swizzle_sf_128x4(row0, gk >> 4, pad_sc);
            u32 ghs0 = decode_fp8_f16(u32(__ldcs(reinterpret_cast<const uint16_t *>(gate.lt_sw + sf0))), 0);
            u32 uhs0 = decode_fp8_f16(u32(__ldcs(reinterpret_cast<const uint16_t *>(up.lt_sw + sf0))), 0);
            float2 gsf0 = __half22float2(*reinterpret_cast<const __half2 *>(&ghs0));
            float2 usf0 = __half22float2(*reinterpret_cast<const __half2 *>(&uhs0));
            ag0 = fmaf(gsf0.x, fp4_dot8_u4(gq0.x, hx0) + fp4_dot8_u4(gq0.y, hx1),
                       fmaf(gsf0.y, fp4_dot8_u4(gq0.z, hx2) + fp4_dot8_u4(gq0.w, hx3), ag0));
            au0 = fmaf(usf0.x, fp4_dot8_u4(uq0.x, hx0) + fp4_dot8_u4(uq0.y, hx1),
                       fmaf(usf0.y, fp4_dot8_u4(uq0.z, hx2) + fp4_dot8_u4(uq0.w, hx3), au0));
            if (v1) {
                size_t sf1 = swizzle_sf_128x4(row1, gk >> 4, pad_sc);
                u32 ghs1 = decode_fp8_f16(u32(__ldcs(reinterpret_cast<const uint16_t *>(gate.lt_sw + sf1))), 0);
                u32 uhs1 = decode_fp8_f16(u32(__ldcs(reinterpret_cast<const uint16_t *>(up.lt_sw + sf1))), 0);
                float2 gsf1 = __half22float2(*reinterpret_cast<const __half2 *>(&ghs1));
                float2 usf1 = __half22float2(*reinterpret_cast<const __half2 *>(&uhs1));
                ag1 = fmaf(gsf1.x, fp4_dot8_u4(gq1.x, hx0) + fp4_dot8_u4(gq1.y, hx1),
                           fmaf(gsf1.y, fp4_dot8_u4(gq1.z, hx2) + fp4_dot8_u4(gq1.w, hx3), ag1));
                au1 = fmaf(usf1.x, fp4_dot8_u4(uq1.x, hx0) + fp4_dot8_u4(uq1.y, hx1),
                           fmaf(usf1.y, fp4_dot8_u4(uq1.z, hx2) + fp4_dot8_u4(uq1.w, hx3), au1));
            }
        }
    }
    float sg0 = warp_sum(ag0), su0 = warp_sum(au0);
    float sg1 = v1 ? warp_sum(ag1) : 0.f, su1 = v1 ? warp_sum(au1) : 0.f;
    if (lane == 0) {
        float g2g = IsMx ? 4.f : (4.f * gate.global_scale);
        float g2u = IsMx ? 4.f : (4.f * up.global_scale);
        float y0 = silu(sg0 * g2g) * (su0 * g2u);
        out[row0] = y0;
        float y1 = 0.f;
        if (v1) {
            y1 = silu(sg1 * g2g) * (su1 * g2u);
            out[row1] = y1;
        }
        if (x_h2_out) {
            x_h2_out[row0 >> 1] =
                __float22half2_rn(make_float2(clamp_f16(y0 * 0.25f), clamp_f16(y1 * 0.25f)));
        }
    }
    pdl_signal();
}

template <bool IsMx>
__global__ void gemv_head_pages_fp4_rm_n1_l1(Matrix w, const __half2 * __restrict__ x_h2,
                                             const uint8_t * __restrict__ pages, float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int out_row0 = blockIdx.x * 4 + warp * 2;
    int pg = out_row0 >> 13;
    int row0 = int(pages[pg]) * 8192 + (out_row0 & 8191);
    int row1 = row0 + 1;
    bool v0 = row0 < w.rows;
    bool v1 = row1 < w.rows;
    if (!v0)
        return;
    int half_cols = w.cols >> 1;
    int s_cols = w.cols >> 5;
    int pad_sc = w.cols >> 4;
    const uint8_t *w_row0 = w.lt_w + size_t(row0) * half_cols;
    const uint8_t *w_row1 = v1 ? (w.lt_w + size_t(row1) * half_cols) : nullptr;
    const uint8_t *s_row0 = IsMx ? (w.raw_s + size_t(row0) * s_cols) : nullptr;
    const uint8_t *s_row1 = (IsMx && v1) ? (w.raw_s + size_t(row1) * s_cols) : nullptr;
    pdl_wait();
    float acc0 = 0.f, acc1 = 0.f;
    for (int gk = lane * 32; gk < w.cols; gk += 1024) {
        const uint4 *xh = reinterpret_cast<const uint4 *>(x_h2 + (gk >> 1));
        uint4 hx0 = __ldg(xh + 0);
        uint4 hx1 = __ldg(xh + 1);
        uint4 hx2 = __ldg(xh + 2);
        uint4 hx3 = __ldg(xh + 3);
        uint4 wq0 = __ldcs(reinterpret_cast<const uint4 *>(w_row0 + (gk >> 1)));
        uint4 wq1 = v1 ? __ldcs(reinterpret_cast<const uint4 *>(w_row1 + (gk >> 1))) : make_uint4(0, 0, 0, 0);
        if constexpr (IsMx) {
            float sc0 = ue8m0_to_f32(__ldcs(s_row0 + (gk >> 5)));
            float sc1 = v1 ? ue8m0_to_f32(__ldcs(s_row1 + (gk >> 5))) : 0.f;
            acc0 = fmaf(sc0,
                        (fp4_dot8_u4(wq0.x, hx0) + fp4_dot8_u4(wq0.y, hx1)) +
                            (fp4_dot8_u4(wq0.z, hx2) + fp4_dot8_u4(wq0.w, hx3)),
                        acc0);
            if (v1) {
                acc1 = fmaf(sc1,
                            (fp4_dot8_u4(wq1.x, hx0) + fp4_dot8_u4(wq1.y, hx1)) +
                                (fp4_dot8_u4(wq1.z, hx2) + fp4_dot8_u4(wq1.w, hx3)),
                            acc1);
            }
        } else {
            u32 hs0 = decode_fp8_f16(
                u32(__ldcs(reinterpret_cast<const uint16_t *>(w.lt_sw + swizzle_sf_128x4(row0, gk >> 4, pad_sc)))),
                0);
            float2 sf0 = __half22float2(*reinterpret_cast<const __half2 *>(&hs0));
            acc0 = fmaf(sf0.x, fp4_dot8_u4(wq0.x, hx0) + fp4_dot8_u4(wq0.y, hx1),
                        fmaf(sf0.y, fp4_dot8_u4(wq0.z, hx2) + fp4_dot8_u4(wq0.w, hx3), acc0));
            if (v1) {
                u32 hs1 = decode_fp8_f16(
                    u32(__ldcs(
                        reinterpret_cast<const uint16_t *>(w.lt_sw + swizzle_sf_128x4(row1, gk >> 4, pad_sc)))),
                    0);
                float2 sf1 = __half22float2(*reinterpret_cast<const __half2 *>(&hs1));
                acc1 = fmaf(sf1.x, fp4_dot8_u4(wq1.x, hx0) + fp4_dot8_u4(wq1.y, hx1),
                            fmaf(sf1.y, fp4_dot8_u4(wq1.z, hx2) + fp4_dot8_u4(wq1.w, hx3), acc1));
            }
        }
    }
    float scale = IsMx ? 4.f : (4.f * w.global_scale);
    float s0 = warp_sum(acc0);
    float s1 = v1 ? warp_sum(acc1) : 0.f;
    if (lane == 0) {
        out[out_row0] = s0 * scale;
        if (v1)
            out[out_row0 + 1] = s1 * scale;
    }
    pdl_signal();
}

// 零 SMEM / 2-Row/Warp / L1 复用 / PDL Per-Tensor & Blockwise 128x128 FP8 单步 GEMV（全程 FP32 累加）。
template <bool Blockwise = false>
__global__ void gemv_fp8_rm_n1_l1(Matrix w, const float * __restrict__ x, float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = blockIdx.x * 4 + warp * 2;
    int row1 = row0 + 1;
    bool v0 = row0 < w.rows;
    bool v1 = row1 < w.rows;
    if (!v0)
        return;
    const uint8_t *w_row0 = w.lt_w + size_t(row0) * w.cols;
    const uint8_t *w_row1 = v1 ? (w.lt_w + size_t(row1) * w.cols) : nullptr;
    const float *s_row = Blockwise ? (w.fp8_blk_s + size_t(row0 >> 7) * w.fp8_s_cols) : nullptr;
    pdl_wait();
    float acc0 = 0.f, acc1 = 0.f;
    auto dot4 = [](u32 word, float4 xv) -> float {
        u32 h0 = decode_fp8_f16(word, 0), h1 = decode_fp8_f16(word, 16);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h1));
        return fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, f1.y * xv.w)));
    };
    for (int gk = lane * 16; gk < w.cols; gk += 512) {
        const float4 *xp = reinterpret_cast<const float4 *>(x + gk);
        float4 x0 = __ldg(xp + 0), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
        uint4 wv0 = __ldcs(reinterpret_cast<const uint4 *>(w_row0 + gk));
        uint4 wv1 = v1 ? __ldcs(reinterpret_cast<const uint4 *>(w_row1 + gk)) : make_uint4(0, 0, 0, 0);
        float d0 = (dot4(wv0.x, x0) + dot4(wv0.y, x1)) + (dot4(wv0.z, x2) + dot4(wv0.w, x3));
        float d1 = v1 ? ((dot4(wv1.x, x0) + dot4(wv1.y, x1)) + (dot4(wv1.z, x2) + dot4(wv1.w, x3))) : 0.f;
        if constexpr (Blockwise) {
            float sc = __ldg(s_row + (gk >> 7));
            acc0 = fmaf(sc, d0, acc0);
            if (v1)
                acc1 = fmaf(sc, d1, acc1);
        } else {
            acc0 += d0;
            if (v1)
                acc1 += d1;
        }
    }
    float s0 = warp_sum(acc0);
    float s1 = v1 ? warp_sum(acc1) : 0.f;
    if (lane == 0) {
        float sc = Blockwise ? 1.f : w.fp8_w_scale;
        out[row0] = s0 * sc;
        if (v1)
            out[row1] = s1 * sc;
    }
    pdl_signal();
}

template <bool Blockwise = false>
__global__ void gemv_gate_up_swiglu_fp8_rm_n1_l1(Matrix gate, Matrix up, const float * __restrict__ x,
                                                 float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = blockIdx.x * 4 + warp * 2;
    int row1 = row0 + 1;
    bool v0 = row0 < gate.rows;
    bool v1 = row1 < gate.rows;
    if (!v0)
        return;
    const uint8_t *gw0 = gate.lt_w + size_t(row0) * gate.cols;
    const uint8_t *gw1 = v1 ? (gate.lt_w + size_t(row1) * gate.cols) : nullptr;
    const uint8_t *uw0 = up.lt_w + size_t(row0) * up.cols;
    const uint8_t *uw1 = v1 ? (up.lt_w + size_t(row1) * up.cols) : nullptr;
    const float *gs_row = Blockwise ? (gate.fp8_blk_s + size_t(row0 >> 7) * gate.fp8_s_cols) : nullptr;
    const float *us_row = Blockwise ? (up.fp8_blk_s + size_t(row0 >> 7) * up.fp8_s_cols) : nullptr;
    pdl_wait();
    float ag0 = 0.f, au0 = 0.f, ag1 = 0.f, au1 = 0.f;
    auto dot4 = [](u32 word, float4 xv) -> float {
        u32 h0 = decode_fp8_f16(word, 0), h1 = decode_fp8_f16(word, 16);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h1));
        return fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, f1.y * xv.w)));
    };
    for (int gk = lane * 16; gk < gate.cols; gk += 512) {
        const float4 *xp = reinterpret_cast<const float4 *>(x + gk);
        float4 x0 = __ldg(xp + 0), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
        uint4 g0 = __ldcs(reinterpret_cast<const uint4 *>(gw0 + gk));
        uint4 u0 = __ldcs(reinterpret_cast<const uint4 *>(uw0 + gk));
        uint4 g1 = v1 ? __ldcs(reinterpret_cast<const uint4 *>(gw1 + gk)) : make_uint4(0, 0, 0, 0);
        uint4 u1 = v1 ? __ldcs(reinterpret_cast<const uint4 *>(uw1 + gk)) : make_uint4(0, 0, 0, 0);
        float dg0 = (dot4(g0.x, x0) + dot4(g0.y, x1)) + (dot4(g0.z, x2) + dot4(g0.w, x3));
        float du0 = (dot4(u0.x, x0) + dot4(u0.y, x1)) + (dot4(u0.z, x2) + dot4(u0.w, x3));
        if constexpr (Blockwise) {
            float gsc = __ldg(gs_row + (gk >> 7));
            float usc = __ldg(us_row + (gk >> 7));
            ag0 = fmaf(gsc, dg0, ag0);
            au0 = fmaf(usc, du0, au0);
            if (v1) {
                ag1 = fmaf(gsc, (dot4(g1.x, x0) + dot4(g1.y, x1)) + (dot4(g1.z, x2) + dot4(g1.w, x3)), ag1);
                au1 = fmaf(usc, (dot4(u1.x, x0) + dot4(u1.y, x1)) + (dot4(u1.z, x2) + dot4(u1.w, x3)), au1);
            }
        } else {
            ag0 += dg0;
            au0 += du0;
            if (v1) {
                ag1 += (dot4(g1.x, x0) + dot4(g1.y, x1)) + (dot4(g1.z, x2) + dot4(g1.w, x3));
                au1 += (dot4(u1.x, x0) + dot4(u1.y, x1)) + (dot4(u1.z, x2) + dot4(u1.w, x3));
            }
        }
    }
    float gsc_e = Blockwise ? 1.f : gate.fp8_w_scale;
    float usc_e = Blockwise ? 1.f : up.fp8_w_scale;
    float sg0 = warp_sum(ag0) * gsc_e, su0 = warp_sum(au0) * usc_e;
    float sg1 = v1 ? (warp_sum(ag1) * gsc_e) : 0.f;
    float su1 = v1 ? (warp_sum(au1) * usc_e) : 0.f;
    if (lane == 0) {
        out[row0] = silu(sg0) * su0;
        if (v1)
            out[row1] = silu(sg1) * su1;
    }
    pdl_signal();
}

template <bool IsMx>
__global__ void gemv_fp4_rm_n1(Matrix w, const float * __restrict__ x, float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    bool valid = row < w.rows;
    const uint8_t *w_row = valid ? (w.lt_w + size_t(row) * (w.cols >> 1)) : nullptr;
    const uint8_t *s_row = (valid && IsMx) ? (w.raw_s + size_t(row) * (w.cols >> 5)) : nullptr;
    int pad_sc = w.cols >> 4;
    __align__(16) __shared__ __half2 s_x[64 * 17]; // 2048 elems -> 64 groups * 17 (__half2), 0-way bank conflict
    float acc = 0.f;
    for (int k0 = 0; k0 < w.cols; k0 += 2048) {
        int cnt = min(2048, w.cols - k0);
        int pairs = cnt >> 1;
        for (int j = threadIdx.x; j < pairs; j += 128) {
            float2 xv = __ldg(reinterpret_cast<const float2 *>(x + k0 + j * 2));
            s_x[j + (j >> 4)] = __float22half2_rn(make_float2(xv.x * 0.25f, xv.y * 0.25f));
        }
        __syncthreads();
        if (valid) {
            for (int k_loc = lane * 32; k_loc < cnt; k_loc += 1024) {
                int gk = k0 + k_loc;
                uint4 wq = __ldcs(reinterpret_cast<const uint4 *>(w_row + (gk >> 1)));
                const __half2 *hx = s_x + (k_loc >> 5) * 17;
                float d0 = fp4_dot8_h2(wq.x, hx) + fp4_dot8_h2(wq.y, hx + 4);
                float d1 = fp4_dot8_h2(wq.z, hx + 8) + fp4_dot8_h2(wq.w, hx + 12);
                if constexpr (IsMx) {
                    acc = fmaf(ue8m0_to_f32(__ldcs(s_row + (gk >> 5))), d0 + d1, acc);
                } else {
                    uint16_t sb2 = __ldcs(reinterpret_cast<const uint16_t *>(
                        w.lt_sw + swizzle_sf_128x4(row, gk >> 4, pad_sc)));
                    u32 hs = decode_fp8_f16(u32(sb2), 0);
                    float2 sf = __half22float2(*reinterpret_cast<const __half2 *>(&hs));
                    acc = fmaf(sf.x, d0, fmaf(sf.y, d1, acc));
                }
            }
        }
        __syncthreads();
    }
    if (valid) {
        float s = warp_sum(acc);
        if (lane == 0)
            out[row] = s * (IsMx ? 4.f : (4.f * w.global_scale));
    }
}

template <bool IsMx, int N>
__global__ void gemv_fp4_rm_small(Matrix w, const float * __restrict__ x, float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    bool valid = row < w.rows;
    const uint8_t *w_row = valid ? (w.lt_w + size_t(row) * (w.cols >> 1)) : nullptr;
    const uint8_t *s_row = (valid && IsMx) ? (w.raw_s + size_t(row) * (w.cols >> 5)) : nullptr;
    int pad_sc = w.cols >> 4;
    __align__(16) __shared__ __half2 s_x[N][32 * 17];
    float acc[N] = {};
    for (int k0 = 0; k0 < w.cols; k0 += 1024) {
        int cnt = min(1024, w.cols - k0);
        int pairs = cnt >> 1;
        for (int t = 0; t < N; ++t) {
            const float *xt = x + size_t(t) * w.cols + k0;
            for (int j = threadIdx.x; j < pairs; j += 128) {
                float2 xv = __ldg(reinterpret_cast<const float2 *>(xt + j * 2));
                s_x[t][j + (j >> 4)] = __float22half2_rn(make_float2(xv.x * 0.25f, xv.y * 0.25f));
            }
        }
        __syncthreads();
        int k_loc = lane * 32;
        if (valid && k_loc < cnt) {
            int gk = k0 + k_loc;
            uint4 wq = __ldcs(reinterpret_cast<const uint4 *>(w_row + (gk >> 1)));
            __half2 q[16];
            auto dec4 = [&](u32 word, int o) {
                u32 u0 = decode_e2m1_f16(word, 0), u1 = decode_e2m1_f16(word, 4);
                u32 u2 = decode_e2m1_f16(word, 8), u3 = decode_e2m1_f16(word, 12);
                q[o + 0] = *reinterpret_cast<const __half2 *>(&u0);
                q[o + 1] = *reinterpret_cast<const __half2 *>(&u1);
                q[o + 2] = *reinterpret_cast<const __half2 *>(&u2);
                q[o + 3] = *reinterpret_cast<const __half2 *>(&u3);
            };
            dec4(wq.x, 0); dec4(wq.y, 4); dec4(wq.z, 8); dec4(wq.w, 12);
            float s0, s1;
            if constexpr (IsMx) {
                s0 = s1 = ue8m0_to_f32(__ldcs(s_row + (gk >> 5)));
            } else {
                uint16_t sb2 = __ldcs(reinterpret_cast<const uint16_t *>(
                    w.lt_sw + swizzle_sf_128x4(row, gk >> 4, pad_sc)));
                u32 hs = decode_fp8_f16(u32(sb2), 0);
                float2 sf = __half22float2(*reinterpret_cast<const __half2 *>(&hs));
                s0 = sf.x; s1 = sf.y;
            }
            int hx_off = lane * 17;
#pragma unroll
            for (int t = 0; t < N; ++t) {
                const __half2 *hx = s_x[t] + hx_off;
                __half2 a0 = __hfma2(q[3], hx[3], __hfma2(q[2], hx[2], __hfma2(q[1], hx[1], __hmul2(q[0], hx[0]))));
                __half2 a1 = __hfma2(q[7], hx[7], __hfma2(q[6], hx[6], __hfma2(q[5], hx[5], __hmul2(q[4], hx[4]))));
                __half2 a2 = __hfma2(q[11], hx[11], __hfma2(q[10], hx[10], __hfma2(q[9], hx[9], __hmul2(q[8], hx[8]))));
                __half2 a3 = __hfma2(q[15], hx[15], __hfma2(q[14], hx[14], __hfma2(q[13], hx[13], __hmul2(q[12], hx[12]))));
                float2 f0 = __half22float2(a0), f1 = __half22float2(a1);
                float2 f2 = __half22float2(a2), f3 = __half22float2(a3);
                float d0 = (f0.x + f0.y) + (f1.x + f1.y);
                float d1 = (f2.x + f2.y) + (f3.x + f3.y);
                acc[t] = fmaf(s0, d0, fmaf(s1, d1, acc[t]));
            }
        }
        __syncthreads();
    }
    if (valid) {
        float scale = IsMx ? 4.f : (4.f * w.global_scale);
#pragma unroll
        for (int t = 0; t < N; ++t) {
            float s = warp_sum(acc[t]);
            if (lane == 0)
                out[size_t(t) * w.rows + row] = s * scale;
        }
    }
}

template <bool IsMx>
__global__ void gemv_gate_up_swiglu_fp4_rm_n1(Matrix gate, Matrix up, const float * __restrict__ x,
                                              float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    bool valid = row < gate.rows;
    const uint8_t *gw_row = valid ? (gate.lt_w + size_t(row) * (gate.cols >> 1)) : nullptr;
    const uint8_t *uw_row = valid ? (up.lt_w + size_t(row) * (up.cols >> 1)) : nullptr;
    const uint8_t *gs_row = (valid && IsMx) ? (gate.raw_s + size_t(row) * (gate.cols >> 5)) : nullptr;
    const uint8_t *us_row = (valid && IsMx) ? (up.raw_s + size_t(row) * (up.cols >> 5)) : nullptr;
    int pad_sc = gate.cols >> 4;
    __align__(16) __shared__ __half2 s_x[64 * 17];
    float acc_g = 0.f, acc_u = 0.f;
    for (int k0 = 0; k0 < gate.cols; k0 += 2048) {
        int cnt = min(2048, gate.cols - k0);
        int pairs = cnt >> 1;
        for (int j = threadIdx.x; j < pairs; j += 128) {
            float2 xv = __ldg(reinterpret_cast<const float2 *>(x + k0 + j * 2));
            s_x[j + (j >> 4)] = __float22half2_rn(make_float2(xv.x * 0.25f, xv.y * 0.25f));
        }
        __syncthreads();
        if (valid) {
            for (int k_loc = lane * 32; k_loc < cnt; k_loc += 1024) {
                int gk = k0 + k_loc;
                uint4 gwq = __ldcs(reinterpret_cast<const uint4 *>(gw_row + (gk >> 1)));
                uint4 uwq = __ldcs(reinterpret_cast<const uint4 *>(uw_row + (gk >> 1)));
                const __half2 *hx = s_x + (k_loc >> 5) * 17;
                float gd0 = fp4_dot8_h2(gwq.x, hx) + fp4_dot8_h2(gwq.y, hx + 4);
                float gd1 = fp4_dot8_h2(gwq.z, hx + 8) + fp4_dot8_h2(gwq.w, hx + 12);
                float ud0 = fp4_dot8_h2(uwq.x, hx) + fp4_dot8_h2(uwq.y, hx + 4);
                float ud1 = fp4_dot8_h2(uwq.z, hx + 8) + fp4_dot8_h2(uwq.w, hx + 12);
                if constexpr (IsMx) {
                    acc_g = fmaf(ue8m0_to_f32(__ldcs(gs_row + (gk >> 5))), gd0 + gd1, acc_g);
                    acc_u = fmaf(ue8m0_to_f32(__ldcs(us_row + (gk >> 5))), ud0 + ud1, acc_u);
                } else {
                    size_t sf_off = swizzle_sf_128x4(row, gk >> 4, pad_sc);
                    u32 ghs = decode_fp8_f16(u32(__ldcs(reinterpret_cast<const uint16_t *>(gate.lt_sw + sf_off))), 0);
                    u32 uhs = decode_fp8_f16(u32(__ldcs(reinterpret_cast<const uint16_t *>(up.lt_sw + sf_off))), 0);
                    float2 gsf = __half22float2(*reinterpret_cast<const __half2 *>(&ghs));
                    float2 usf = __half22float2(*reinterpret_cast<const __half2 *>(&uhs));
                    acc_g = fmaf(gsf.x, gd0, fmaf(gsf.y, gd1, acc_g));
                    acc_u = fmaf(usf.x, ud0, fmaf(usf.y, ud1, acc_u));
                }
            }
        }
        __syncthreads();
    }
    if (valid) {
        float sg = warp_sum(acc_g);
        float su = warp_sum(acc_u);
        if (lane == 0) {
            float g2g = IsMx ? 4.f : (4.f * gate.global_scale);
            float g2u = IsMx ? 4.f : (4.f * up.global_scale);
            out[row] = silu(sg * g2g) * (su * g2u);
        }
    }
}

template <bool IsMx, int N>
__global__ void gemv_gate_up_swiglu_fp4_rm_small(Matrix gate, Matrix up, const float * __restrict__ x,
                                                 float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    bool valid = row < gate.rows;
    const uint8_t *gw_row = valid ? (gate.lt_w + size_t(row) * (gate.cols >> 1)) : nullptr;
    const uint8_t *uw_row = valid ? (up.lt_w + size_t(row) * (up.cols >> 1)) : nullptr;
    const uint8_t *gs_row = (valid && IsMx) ? (gate.raw_s + size_t(row) * (gate.cols >> 5)) : nullptr;
    const uint8_t *us_row = (valid && IsMx) ? (up.raw_s + size_t(row) * (up.cols >> 5)) : nullptr;
    int pad_sc = gate.cols >> 4;
    __align__(16) __shared__ __half2 s_x[N][32 * 17];
    float acc_g[N] = {}, acc_u[N] = {};
    for (int k0 = 0; k0 < gate.cols; k0 += 1024) {
        int cnt = min(1024, gate.cols - k0);
        int pairs = cnt >> 1;
        for (int t = 0; t < N; ++t) {
            const float *xt = x + size_t(t) * gate.cols + k0;
            for (int j = threadIdx.x; j < pairs; j += 128) {
                float2 xv = __ldg(reinterpret_cast<const float2 *>(xt + j * 2));
                s_x[t][j + (j >> 4)] = __float22half2_rn(make_float2(xv.x * 0.25f, xv.y * 0.25f));
            }
        }
        __syncthreads();
        int k_loc = lane * 32;
        if (valid && k_loc < cnt) {
            int gk = k0 + k_loc;
            uint4 gwq = __ldcs(reinterpret_cast<const uint4 *>(gw_row + (gk >> 1)));
            uint4 uwq = __ldcs(reinterpret_cast<const uint4 *>(uw_row + (gk >> 1)));
            float gs0, gs1, us0, us1;
            if constexpr (IsMx) {
                gs0 = gs1 = ue8m0_to_f32(__ldcs(gs_row + (gk >> 5)));
                us0 = us1 = ue8m0_to_f32(__ldcs(us_row + (gk >> 5)));
            } else {
                size_t sf_off = swizzle_sf_128x4(row, gk >> 4, pad_sc);
                u32 ghs = decode_fp8_f16(u32(__ldcs(reinterpret_cast<const uint16_t *>(gate.lt_sw + sf_off))), 0);
                u32 uhs = decode_fp8_f16(u32(__ldcs(reinterpret_cast<const uint16_t *>(up.lt_sw + sf_off))), 0);
                float2 gsf = __half22float2(*reinterpret_cast<const __half2 *>(&ghs));
                float2 usf = __half22float2(*reinterpret_cast<const __half2 *>(&uhs));
                gs0 = gsf.x; gs1 = gsf.y; us0 = usf.x; us1 = usf.y;
            }
            int hx_off = lane * 17;
            auto accum_mat = [&](uint4 wq, float s0, float s1, float *acc) {
                __half2 q[16];
                auto dec4 = [&](u32 word, int o) {
                    u32 u0 = decode_e2m1_f16(word, 0), u1 = decode_e2m1_f16(word, 4);
                    u32 u2 = decode_e2m1_f16(word, 8), u3 = decode_e2m1_f16(word, 12);
                    q[o + 0] = *reinterpret_cast<const __half2 *>(&u0);
                    q[o + 1] = *reinterpret_cast<const __half2 *>(&u1);
                    q[o + 2] = *reinterpret_cast<const __half2 *>(&u2);
                    q[o + 3] = *reinterpret_cast<const __half2 *>(&u3);
                };
                dec4(wq.x, 0); dec4(wq.y, 4); dec4(wq.z, 8); dec4(wq.w, 12);
#pragma unroll
                for (int t = 0; t < N; ++t) {
                    const __half2 *hx = s_x[t] + hx_off;
                    __half2 a0 = __hfma2(q[3], hx[3], __hfma2(q[2], hx[2], __hfma2(q[1], hx[1], __hmul2(q[0], hx[0]))));
                    __half2 a1 = __hfma2(q[7], hx[7], __hfma2(q[6], hx[6], __hfma2(q[5], hx[5], __hmul2(q[4], hx[4]))));
                    __half2 a2 = __hfma2(q[11], hx[11], __hfma2(q[10], hx[10], __hfma2(q[9], hx[9], __hmul2(q[8], hx[8]))));
                    __half2 a3 = __hfma2(q[15], hx[15], __hfma2(q[14], hx[14], __hfma2(q[13], hx[13], __hmul2(q[12], hx[12]))));
                    float2 f0 = __half22float2(a0), f1 = __half22float2(a1);
                    float2 f2 = __half22float2(a2), f3 = __half22float2(a3);
                    acc[t] = fmaf(s0, (f0.x + f0.y) + (f1.x + f1.y), fmaf(s1, (f2.x + f2.y) + (f3.x + f3.y), acc[t]));
                }
            };
            accum_mat(gwq, gs0, gs1, acc_g);
            accum_mat(uwq, us0, us1, acc_u);
        }
        __syncthreads();
    }
    if (valid) {
        float g2g = IsMx ? 4.f : (4.f * gate.global_scale);
        float g2u = IsMx ? 4.f : (4.f * up.global_scale);
#pragma unroll
        for (int t = 0; t < N; ++t) {
            float sg = warp_sum(acc_g[t]);
            float su = warp_sum(acc_u[t]);
            if (lane == 0)
                out[size_t(t) * gate.rows + row] = silu(sg * g2g) * (su * g2u);
        }
    }
}

template <bool IsMx>
__global__ void gemv_head_pages_fp4_rm_n1(Matrix w, const float * __restrict__ x,
                                          const uint8_t * __restrict__ pages, float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int out_row = blockIdx.x * 4 + warp;
    int pg = out_row >> 13;
    int row = int(pages[pg]) * 8192 + (out_row & 8191);
    bool valid = row < w.rows;
    const uint8_t *w_row = valid ? (w.lt_w + size_t(row) * (w.cols >> 1)) : nullptr;
    const uint8_t *s_row = (valid && IsMx) ? (w.raw_s + size_t(row) * (w.cols >> 5)) : nullptr;
    int pad_sc = w.cols >> 4;
    __align__(16) __shared__ __half2 s_x[64 * 17];
    float acc = 0.f;
    for (int k0 = 0; k0 < w.cols; k0 += 2048) {
        int cnt = min(2048, w.cols - k0);
        int pairs = cnt >> 1;
        for (int j = threadIdx.x; j < pairs; j += 128) {
            float2 xv = __ldg(reinterpret_cast<const float2 *>(x + k0 + j * 2));
            s_x[j + (j >> 4)] = __float22half2_rn(make_float2(xv.x * 0.25f, xv.y * 0.25f));
        }
        __syncthreads();
        if (valid) {
            for (int k_loc = lane * 32; k_loc < cnt; k_loc += 1024) {
                int gk = k0 + k_loc;
                uint4 wq = __ldcs(reinterpret_cast<const uint4 *>(w_row + (gk >> 1)));
                const __half2 *hx = s_x + (k_loc >> 5) * 17;
                float d0 = fp4_dot8_h2(wq.x, hx) + fp4_dot8_h2(wq.y, hx + 4);
                float d1 = fp4_dot8_h2(wq.z, hx + 8) + fp4_dot8_h2(wq.w, hx + 12);
                if constexpr (IsMx) {
                    acc = fmaf(ue8m0_to_f32(__ldcs(s_row + (gk >> 5))), d0 + d1, acc);
                } else {
                    uint16_t sb2 = __ldcs(reinterpret_cast<const uint16_t *>(
                        w.lt_sw + swizzle_sf_128x4(row, gk >> 4, pad_sc)));
                    u32 hs = decode_fp8_f16(u32(sb2), 0);
                    float2 sf = __half22float2(*reinterpret_cast<const __half2 *>(&hs));
                    acc = fmaf(sf.x, d0, fmaf(sf.y, d1, acc));
                }
            }
        }
        __syncthreads();
    }
    if (valid) {
        float s = warp_sum(acc);
        if (lane == 0)
            out[out_row] = s * (IsMx ? 4.f : (4.f * w.global_scale));
    }
}

template <int N>
__global__ void gemv_fp8_rm_small(Matrix w, const float * __restrict__ x, float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    bool valid = row < w.rows;
    const uint8_t *w_row = valid ? (w.lt_w + size_t(row) * w.cols) : nullptr;
    __shared__ float s_x[N][32][17]; // 512 cols per tile, 0-way bank conflict, full FP32 (zero overflow)
    float acc[N] = {};
    for (int k0 = 0; k0 < w.cols; k0 += 512) {
        int cnt = min(512, w.cols - k0);
        for (int t = 0; t < N; ++t) {
            const float *xt = x + size_t(t) * w.cols + k0;
            for (int j = threadIdx.x; j < cnt; j += 128)
                s_x[t][j >> 4][j & 15] = __ldg(xt + j);
        }
        __syncthreads();
        int k_loc = lane * 16;
        if (valid && k_loc < cnt) {
            uint4 wv = __ldcs(reinterpret_cast<const uint4 *>(w_row + k0 + k_loc));
            float2 wq[8];
            auto dec4 = [&](u32 word, int o) {
                u32 h0 = decode_fp8_f16(word, 0), h1 = decode_fp8_f16(word, 16);
                wq[o + 0] = __half22float2(*reinterpret_cast<const __half2 *>(&h0));
                wq[o + 1] = __half22float2(*reinterpret_cast<const __half2 *>(&h1));
            };
            dec4(wv.x, 0); dec4(wv.y, 2); dec4(wv.z, 4); dec4(wv.w, 6);
#pragma unroll
            for (int t = 0; t < N; ++t) {
                const float *xp = s_x[t][lane];
                float a = acc[t];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    a = fmaf(wq[i].x, xp[i * 2], fmaf(wq[i].y, xp[i * 2 + 1], a));
                }
                acc[t] = a;
            }
        }
        __syncthreads();
    }
    if (valid) {
#pragma unroll
        for (int t = 0; t < N; ++t) {
            float s = warp_sum(acc[t]);
            if (lane == 0)
                out[size_t(t) * w.rows + row] = s * w.fp8_w_scale;
        }
    }
}

template <int N>
__global__ void gemv_gate_up_swiglu_fp8_rm_small(Matrix gate, Matrix up, const float * __restrict__ x,
                                                 float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    bool valid = row < gate.rows;
    const uint8_t *gw_row = valid ? (gate.lt_w + size_t(row) * gate.cols) : nullptr;
    const uint8_t *uw_row = valid ? (up.lt_w + size_t(row) * up.cols) : nullptr;
    __shared__ float s_x[N][32][17];
    float acc_g[N] = {}, acc_u[N] = {};
    for (int k0 = 0; k0 < gate.cols; k0 += 512) {
        int cnt = min(512, gate.cols - k0);
        for (int t = 0; t < N; ++t) {
            const float *xt = x + size_t(t) * gate.cols + k0;
            for (int j = threadIdx.x; j < cnt; j += 128)
                s_x[t][j >> 4][j & 15] = __ldg(xt + j);
        }
        __syncthreads();
        int k_loc = lane * 16;
        if (valid && k_loc < cnt) {
            auto accum = [&](const uint8_t *wr, float *acc) {
                uint4 wv = __ldcs(reinterpret_cast<const uint4 *>(wr + k0 + k_loc));
                float2 wq[8];
                auto dec4 = [&](u32 word, int o) {
                    u32 h0 = decode_fp8_f16(word, 0), h1 = decode_fp8_f16(word, 16);
                    wq[o + 0] = __half22float2(*reinterpret_cast<const __half2 *>(&h0));
                    wq[o + 1] = __half22float2(*reinterpret_cast<const __half2 *>(&h1));
                };
                dec4(wv.x, 0); dec4(wv.y, 2); dec4(wv.z, 4); dec4(wv.w, 6);
#pragma unroll
                for (int t = 0; t < N; ++t) {
                    const float *xp = s_x[t][lane];
                    float a = acc[t];
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        a = fmaf(wq[i].x, xp[i * 2], fmaf(wq[i].y, xp[i * 2 + 1], a));
                    acc[t] = a;
                }
            };
            accum(gw_row, acc_g);
            accum(uw_row, acc_u);
        }
        __syncthreads();
    }
    if (valid) {
#pragma unroll
        for (int t = 0; t < N; ++t) {
            float sg = warp_sum(acc_g[t]) * gate.fp8_w_scale;
            float su = warp_sum(acc_u[t]) * up.fp8_w_scale;
            if (lane == 0)
                out[size_t(t) * gate.rows + row] = silu(sg) * su;
        }
    }
}

// 原生行主序 FP4 (MXFP4/NVFP4) 128B 全缓存行合并读 + Tensor Core MMA（n=2..8，330 TFLOPS，每次吞吐 16x256=2048B 满带宽）。
template <int Warps, bool IsMx>
__global__ void gemv_fp4_rm_mma(Matrix w, const uint4 * __restrict__ xp, float * __restrict__ out, int n) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int k_groups = w.cols >> 6;
    int k_chunks = (k_groups + 3) >> 2; // 256 cols = 128 bytes per row = 1 full GDDR7 cache line
    int half_cols = w.cols >> 1;
    int pad_sc = w.cols >> 4;
    int s_cols = w.cols >> 5;
    int r_lo = tile_m * 16 + gid;
    int r_hi = r_lo + 8;
    int r4 = lane >> 3; // 0..3
    int c8 = lane & 7;  // 0..7 (8 * uint4 = 128 contiguous bytes!)
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    bool active = gid < n;
    __align__(16) __shared__ uint8_t sw[Warps][16][128];
    pdl_wait();
    float d[4] = {0.f, 0.f, 0.f, 0.f};

    for (int ch = warp; ch < k_chunks; ch += Warps) {
        int g0 = ch << 2;
        int byte_off = g0 << 5; // ch * 128
        int max_c8 = min(8, (k_groups - g0) << 1);
#pragma unroll
        for (int rb = 0; rb < 16; rb += 4) {
            int row_l = rb + r4;
            int gr = tile_m * 16 + row_l;
            int swz_c8 = c8 ^ (row_l & 7);
            if (gr < w.rows && c8 < max_c8) {
                reinterpret_cast<uint4 *>(sw[warp][row_l])[swz_c8] =
                    __ldcs(reinterpret_cast<const uint4 *>(w.lt_w + size_t(gr) * half_cols + byte_off) + c8);
            } else {
                reinterpret_cast<uint4 *>(sw[warp][row_l])[swz_c8] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncwarp();
        int g_end = min(4, k_groups - g0);
        int swz_off = (gid & 7) << 4;
        for (int sg = 0; sg < g_end; ++sg) {
            int g = g0 + sg;
            float sl[4], sh[4];
            if constexpr (IsMx) {
                uint16_t s_lo = r_lo < w.rows ? __ldcs(reinterpret_cast<const uint16_t *>(w.raw_s + size_t(r_lo) * s_cols + g * 2)) : 0xffffu;
                uint16_t s_hi = r_hi < w.rows ? __ldcs(reinterpret_cast<const uint16_t *>(w.raw_s + size_t(r_hi) * s_cols + g * 2)) : 0xffffu;
                sl[0] = sl[1] = ue8m0_to_f32(u32(s_lo)) * F16InvPackScale;
                sl[2] = sl[3] = ue8m0_to_f32(u32(s_lo) >> 8) * F16InvPackScale;
                sh[0] = sh[1] = ue8m0_to_f32(u32(s_hi)) * F16InvPackScale;
                sh[2] = sh[3] = ue8m0_to_f32(u32(s_hi) >> 8) * F16InvPackScale;
            } else {
                u32 s_lo = r_lo < w.rows ? __ldcs(reinterpret_cast<const u32 *>(w.lt_sw + swizzle_sf_128x4(r_lo, g * 4, pad_sc))) : 0u;
                u32 s_hi = r_hi < w.rows ? __ldcs(reinterpret_cast<const u32 *>(w.lt_sw + swizzle_sf_128x4(r_hi, g * 4, pad_sc))) : 0u;
                float4 fl = decode_e4m3x4_f32(s_lo), fh = decode_e4m3x4_f32(s_hi);
                sl[0] = fl.x * F16InvPackScale; sl[1] = fl.y * F16InvPackScale;
                sl[2] = fl.z * F16InvPackScale; sl[3] = fl.w * F16InvPackScale;
                sh[0] = fh.x * F16InvPackScale; sh[1] = fh.y * F16InvPackScale;
                sh[2] = fh.z * F16InvPackScale; sh[3] = fh.w * F16InvPackScale;
            }
            const uint4 *xg = xp + g * 128 + lane;
            int sg_off = sg * 32;
            if constexpr (IsMx) {
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    float q[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        int s = pair * 2 + sub;
                        uint4 xb = active ? __ldg(xg + s * 32) : make_uint4(0, 0, 0, 0);
                        u32 bhi[2] = {xb.x, xb.y};
                        int b0 = (sg_off + s * 8 + tid4) ^ swz_off;
                        int b1 = b0 + 4;
                        u32 a[4] = {
                            decode_e2m1_f16(u32(sw[warp][gid][b0]), 0),
                            decode_e2m1_f16(u32(sw[warp][gid + 8][b0]), 0),
                            decode_e2m1_f16(u32(sw[warp][gid][b1]), 0),
                            decode_e2m1_f16(u32(sw[warp][gid + 8][b1]), 0),
                        };
                        mma_m16n8k16_f16(q, a, bhi, q);
                    }
                    int si = pair * 2;
                    d[0] = fmaf(sl[si], q[0], d[0]);
                    d[1] = fmaf(sl[si], q[1], d[1]);
                    d[2] = fmaf(sh[si], q[2], d[2]);
                    d[3] = fmaf(sh[si], q[3], d[3]);
                }
            } else {
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    uint4 xb = active ? __ldg(xg + s * 32) : make_uint4(0, 0, 0, 0);
                    u32 bhi[2] = {xb.x, xb.y};
                    int b0 = (sg_off + s * 8 + tid4) ^ swz_off;
                    int b1 = b0 + 4;
                    u32 a[4] = {
                        decode_e2m1_f16(u32(sw[warp][gid][b0]), 0),
                        decode_e2m1_f16(u32(sw[warp][gid + 8][b0]), 0),
                        decode_e2m1_f16(u32(sw[warp][gid][b1]), 0),
                        decode_e2m1_f16(u32(sw[warp][gid + 8][b1]), 0),
                    };
                    float q[4] = {0.f, 0.f, 0.f, 0.f};
                    mma_m16n8k16_f16(q, a, bhi, q);
                    d[0] = fmaf(sl[s], q[0], d[0]);
                    d[1] = fmaf(sl[s], q[1], d[1]);
                    d[2] = fmaf(sh[s], q[2], d[2]);
                    d[3] = fmaf(sh[s], q[3], d[3]);
                }
            }
        }
        __syncwarp();
    }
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
    float g2 = IsMx ? 1.f : w.global_scale;
    if (r_lo < w.rows) {
        if (c0 < n) out[size_t(c0) * w.rows + r_lo] = d[0] * g2;
        if (c1 < n) out[size_t(c1) * w.rows + r_lo] = d[1] * g2;
    }
    if (r_hi < w.rows) {
        if (c0 < n) out[size_t(c0) * w.rows + r_hi] = d[2] * g2;
        if (c1 < n) out[size_t(c1) * w.rows + r_hi] = d[3] * g2;
    }
    pdl_signal();
}

template <int Warps, bool IsMx>
__global__ void gemv_gate_up_swiglu_fp4_rm_mma(Matrix gate, Matrix up, const uint4 * __restrict__ xp,
                                               float * __restrict__ out, int n) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int k_groups = gate.cols >> 6;
    int k_chunks = (k_groups + 3) >> 2;
    int half_cols = gate.cols >> 1;
    int pad_sc = gate.cols >> 4;
    int s_cols = gate.cols >> 5;
    int r_lo = tile_m * 16 + gid;
    int r_hi = r_lo + 8;
    int r4 = lane >> 3;
    int c8 = lane & 7;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    bool active = gid < n;
    __align__(16) __shared__ uint8_t sgw[Warps][16][128];
    __align__(16) __shared__ uint8_t suw[Warps][16][128];
    pdl_wait();
    float dg[4] = {0.f, 0.f, 0.f, 0.f};
    float du[4] = {0.f, 0.f, 0.f, 0.f};

    for (int ch = warp; ch < k_chunks; ch += Warps) {
        int g0 = ch << 2;
        int byte_off = g0 << 5;
        int max_c8 = min(8, (k_groups - g0) << 1);
#pragma unroll
        for (int rb = 0; rb < 16; rb += 4) {
            int row_l = rb + r4;
            int gr = tile_m * 16 + row_l;
            int swz_c8 = c8 ^ (row_l & 7);
            if (gr < gate.rows && c8 < max_c8) {
                reinterpret_cast<uint4 *>(sgw[warp][row_l])[swz_c8] =
                    __ldcs(reinterpret_cast<const uint4 *>(gate.lt_w + size_t(gr) * half_cols + byte_off) + c8);
                reinterpret_cast<uint4 *>(suw[warp][row_l])[swz_c8] =
                    __ldcs(reinterpret_cast<const uint4 *>(up.lt_w + size_t(gr) * half_cols + byte_off) + c8);
            } else {
                reinterpret_cast<uint4 *>(sgw[warp][row_l])[swz_c8] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4 *>(suw[warp][row_l])[swz_c8] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncwarp();
        int g_end = min(4, k_groups - g0);
        int swz_off = (gid & 7) << 4;
        for (int sg = 0; sg < g_end; ++sg) {
            int g = g0 + sg;
            float gsl[4], gsh[4], usl[4], ush[4];
            if constexpr (IsMx) {
                uint16_t gs_lo = r_lo < gate.rows ? __ldcs(reinterpret_cast<const uint16_t *>(gate.raw_s + size_t(r_lo) * s_cols + g * 2)) : 0xffffu;
                uint16_t gs_hi = r_hi < gate.rows ? __ldcs(reinterpret_cast<const uint16_t *>(gate.raw_s + size_t(r_hi) * s_cols + g * 2)) : 0xffffu;
                uint16_t us_lo = r_lo < up.rows ? __ldcs(reinterpret_cast<const uint16_t *>(up.raw_s + size_t(r_lo) * s_cols + g * 2)) : 0xffffu;
                uint16_t us_hi = r_hi < up.rows ? __ldcs(reinterpret_cast<const uint16_t *>(up.raw_s + size_t(r_hi) * s_cols + g * 2)) : 0xffffu;
                gsl[0] = gsl[1] = ue8m0_to_f32(u32(gs_lo)) * F16InvPackScale;
                gsl[2] = gsl[3] = ue8m0_to_f32(u32(gs_lo) >> 8) * F16InvPackScale;
                gsh[0] = gsh[1] = ue8m0_to_f32(u32(gs_hi)) * F16InvPackScale;
                gsh[2] = gsh[3] = ue8m0_to_f32(u32(gs_hi) >> 8) * F16InvPackScale;
                usl[0] = usl[1] = ue8m0_to_f32(u32(us_lo)) * F16InvPackScale;
                usl[2] = usl[3] = ue8m0_to_f32(u32(us_lo) >> 8) * F16InvPackScale;
                ush[0] = ush[1] = ue8m0_to_f32(u32(us_hi)) * F16InvPackScale;
                ush[2] = ush[3] = ue8m0_to_f32(u32(us_hi) >> 8) * F16InvPackScale;
            } else {
                size_t off_lo = swizzle_sf_128x4(r_lo, g * 4, pad_sc);
                size_t off_hi = swizzle_sf_128x4(r_hi, g * 4, pad_sc);
                float4 gfl = decode_e4m3x4_f32(r_lo < gate.rows ? __ldcs(reinterpret_cast<const u32 *>(gate.lt_sw + off_lo)) : 0u);
                float4 gfh = decode_e4m3x4_f32(r_hi < gate.rows ? __ldcs(reinterpret_cast<const u32 *>(gate.lt_sw + off_hi)) : 0u);
                float4 ufl = decode_e4m3x4_f32(r_lo < up.rows ? __ldcs(reinterpret_cast<const u32 *>(up.lt_sw + off_lo)) : 0u);
                float4 ufh = decode_e4m3x4_f32(r_hi < up.rows ? __ldcs(reinterpret_cast<const u32 *>(up.lt_sw + off_hi)) : 0u);
                gsl[0] = gfl.x * F16InvPackScale; gsl[1] = gfl.y * F16InvPackScale;
                gsl[2] = gfl.z * F16InvPackScale; gsl[3] = gfl.w * F16InvPackScale;
                gsh[0] = gfh.x * F16InvPackScale; gsh[1] = gfh.y * F16InvPackScale;
                gsh[2] = gfh.z * F16InvPackScale; gsh[3] = gfh.w * F16InvPackScale;
                usl[0] = ufl.x * F16InvPackScale; usl[1] = ufl.y * F16InvPackScale;
                usl[2] = ufl.z * F16InvPackScale; usl[3] = ufl.w * F16InvPackScale;
                ush[0] = ufh.x * F16InvPackScale; ush[1] = ufh.y * F16InvPackScale;
                ush[2] = ufh.z * F16InvPackScale; ush[3] = ufh.w * F16InvPackScale;
            }
            const uint4 *xg = xp + g * 128 + lane;
            int sg_off = sg * 32;
            if constexpr (IsMx) {
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    float qg[4] = {0.f, 0.f, 0.f, 0.f}, qu[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        int s = pair * 2 + sub;
                        uint4 xb = active ? __ldg(xg + s * 32) : make_uint4(0, 0, 0, 0);
                        u32 bhi[2] = {xb.x, xb.y};
                        int b0 = (sg_off + s * 8 + tid4) ^ swz_off;
                        int b1 = b0 + 4;
                        u32 ag[4] = {
                            decode_e2m1_f16(u32(sgw[warp][gid][b0]), 0),
                            decode_e2m1_f16(u32(sgw[warp][gid + 8][b0]), 0),
                            decode_e2m1_f16(u32(sgw[warp][gid][b1]), 0),
                            decode_e2m1_f16(u32(sgw[warp][gid + 8][b1]), 0),
                        };
                        u32 au[4] = {
                            decode_e2m1_f16(u32(suw[warp][gid][b0]), 0),
                            decode_e2m1_f16(u32(suw[warp][gid + 8][b0]), 0),
                            decode_e2m1_f16(u32(suw[warp][gid][b1]), 0),
                            decode_e2m1_f16(u32(suw[warp][gid + 8][b1]), 0),
                        };
                        mma_m16n8k16_f16(qg, ag, bhi, qg);
                        mma_m16n8k16_f16(qu, au, bhi, qu);
                    }
                    int si = pair * 2;
                    dg[0] = fmaf(gsl[si], qg[0], dg[0]); dg[1] = fmaf(gsl[si], qg[1], dg[1]);
                    dg[2] = fmaf(gsh[si], qg[2], dg[2]); dg[3] = fmaf(gsh[si], qg[3], dg[3]);
                    du[0] = fmaf(usl[si], qu[0], du[0]); du[1] = fmaf(usl[si], qu[1], du[1]);
                    du[2] = fmaf(ush[si], qu[2], du[2]); du[3] = fmaf(ush[si], qu[3], du[3]);
                }
            } else {
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    uint4 xb = active ? __ldg(xg + s * 32) : make_uint4(0, 0, 0, 0);
                    u32 bhi[2] = {xb.x, xb.y};
                    int b0 = (sg_off + s * 8 + tid4) ^ swz_off;
                    int b1 = b0 + 4;
                    u32 ag[4] = {
                        decode_e2m1_f16(u32(sgw[warp][gid][b0]), 0),
                        decode_e2m1_f16(u32(sgw[warp][gid + 8][b0]), 0),
                        decode_e2m1_f16(u32(sgw[warp][gid][b1]), 0),
                        decode_e2m1_f16(u32(sgw[warp][gid + 8][b1]), 0),
                    };
                    u32 au[4] = {
                        decode_e2m1_f16(u32(suw[warp][gid][b0]), 0),
                        decode_e2m1_f16(u32(suw[warp][gid + 8][b0]), 0),
                        decode_e2m1_f16(u32(suw[warp][gid][b1]), 0),
                        decode_e2m1_f16(u32(suw[warp][gid + 8][b1]), 0),
                    };
                    float qg[4] = {0.f, 0.f, 0.f, 0.f}, qu[4] = {0.f, 0.f, 0.f, 0.f};
                    mma_m16n8k16_f16(qg, ag, bhi, qg);
                    mma_m16n8k16_f16(qu, au, bhi, qu);
                    dg[0] = fmaf(gsl[s], qg[0], dg[0]); dg[1] = fmaf(gsl[s], qg[1], dg[1]);
                    dg[2] = fmaf(gsh[s], qg[2], dg[2]); dg[3] = fmaf(gsh[s], qg[3], dg[3]);
                    du[0] = fmaf(usl[s], qu[0], du[0]); du[1] = fmaf(usl[s], qu[1], du[1]);
                    du[2] = fmaf(ush[s], qu[2], du[2]); du[3] = fmaf(ush[s], qu[3], du[3]);
                }
            }
        }
        __syncwarp();
    }
    __shared__ float smem[Warps][32][8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        smem[warp][lane][i] = dg[i];
        smem[warp][lane][i + 4] = du[i];
    }
    __syncthreads();
    if (warp != 0)
        return;
#pragma unroll
    for (int ww = 1; ww < Warps; ++ww)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dg[i] += smem[ww][lane][i];
            du[i] += smem[ww][lane][i + 4];
        }
    float g2g = IsMx ? 1.f : gate.global_scale;
    float g2u = IsMx ? 1.f : up.global_scale;
    if (r_lo < gate.rows) {
        if (c0 < n) out[size_t(c0) * gate.rows + r_lo] = silu(dg[0] * g2g) * (du[0] * g2u);
        if (c1 < n) out[size_t(c1) * gate.rows + r_lo] = silu(dg[1] * g2g) * (du[1] * g2u);
    }
    if (r_hi < gate.rows) {
        if (c0 < n) out[size_t(c0) * gate.rows + r_hi] = silu(dg[2] * g2g) * (du[2] * g2u);
        if (c1 < n) out[size_t(c1) * gate.rows + r_hi] = silu(dg[3] * g2g) * (du[3] * g2u);
    }
    pdl_signal();
}

// 原生行主序 Per-Tensor & Blockwise 128x128 FP8 128B 全缓存行合并读 + Tensor Core MMA（n=2..8，330 TFLOPS）。
template <int Warps, bool Blockwise = false>
__global__ void gemv_fp8_rm_mma(Matrix w, const uint4 * __restrict__ xp, float * __restrict__ out, int n) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int k_groups = w.cols >> 6;
    int k_chunks = (k_groups + 1) >> 1; // 128 cols = 128 bytes per row = 1 full GDDR7 cache line = 1 FP8 scale block
    int r_lo = tile_m * 16 + gid;
    int r_hi = r_lo + 8;
    int r4 = lane >> 3;
    int c8 = lane & 7;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    bool active = gid < n;
    __align__(16) __shared__ uint8_t sw[Warps][16][128];
    pdl_wait();
    float d[4] = {0.f, 0.f, 0.f, 0.f};

    for (int ch = warp; ch < k_chunks; ch += Warps) {
        int g0 = ch << 1;
        int byte_off = g0 << 6;
        int max_c8 = min(8, (k_groups - g0) << 2);
#pragma unroll
        for (int rb = 0; rb < 16; rb += 4) {
            int row_l = rb + r4;
            int gr = tile_m * 16 + row_l;
            int swz_c8 = c8 ^ (row_l & 7);
            if (gr < w.rows && c8 < max_c8) {
                reinterpret_cast<uint4 *>(sw[warp][row_l])[swz_c8] =
                    __ldcs(reinterpret_cast<const uint4 *>(w.lt_w + size_t(gr) * w.cols + byte_off) + c8);
            } else {
                reinterpret_cast<uint4 *>(sw[warp][row_l])[swz_c8] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncwarp();
        int g_end = min(2, k_groups - g0);
        int swz_off = (gid & 7) << 4;
        float q[4] = {0.f, 0.f, 0.f, 0.f};
        for (int sg = 0; sg < g_end; ++sg) {
            int g = g0 + sg;
            const uint4 *xg = xp + g * 128 + lane;
            int sg_off = sg * 64;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint4 xb = active ? __ldg(xg + s * 32) : make_uint4(0, 0, 0, 0);
                u32 bhi[2] = {xb.x, xb.y};
                int b0 = (sg_off + s * 16 + tid4 * 2) ^ swz_off;
                int b1 = b0 + 8;
                u32 a[4] = {
                    decode_fp8_f16(u32(*reinterpret_cast<const uint16_t *>(&sw[warp][gid][b0])), 0),
                    decode_fp8_f16(u32(*reinterpret_cast<const uint16_t *>(&sw[warp][gid + 8][b0])), 0),
                    decode_fp8_f16(u32(*reinterpret_cast<const uint16_t *>(&sw[warp][gid][b1])), 0),
                    decode_fp8_f16(u32(*reinterpret_cast<const uint16_t *>(&sw[warp][gid + 8][b1])), 0),
                };
                if constexpr (Blockwise)
                    mma_m16n8k16_f16(q, a, bhi, q);
                else
                    mma_m16n8k16_f16(d, a, bhi, d);
            }
        }
        if constexpr (Blockwise) {
            float sc = __ldg(w.fp8_blk_s + size_t(tile_m >> 3) * w.fp8_s_cols + ch);
            d[0] = fmaf(sc, q[0], d[0]);
            d[1] = fmaf(sc, q[1], d[1]);
            d[2] = fmaf(sc, q[2], d[2]);
            d[3] = fmaf(sc, q[3], d[3]);
        }
        __syncwarp();
    }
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
    float sc = (Blockwise ? 1.f : w.fp8_w_scale) * F16InvPackScale;
    if (r_lo < w.rows) {
        if (c0 < n) out[size_t(c0) * w.rows + r_lo] = d[0] * sc;
        if (c1 < n) out[size_t(c1) * w.rows + r_lo] = d[1] * sc;
    }
    if (r_hi < w.rows) {
        if (c0 < n) out[size_t(c0) * w.rows + r_hi] = d[2] * sc;
        if (c1 < n) out[size_t(c1) * w.rows + r_hi] = d[3] * sc;
    }
    pdl_signal();
}

template <int Warps, bool Blockwise = false>
__global__ void gemv_gate_up_swiglu_fp8_rm_mma(Matrix gate, Matrix up, const uint4 * __restrict__ xp,
                                               float * __restrict__ out, int n) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int k_groups = gate.cols >> 6;
    int k_chunks = (k_groups + 1) >> 1;
    int r_lo = tile_m * 16 + gid;
    int r_hi = r_lo + 8;
    int r4 = lane >> 3;
    int c8 = lane & 7;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    bool active = gid < n;
    __align__(16) __shared__ uint8_t sgw[Warps][16][128];
    __align__(16) __shared__ uint8_t suw[Warps][16][128];
    pdl_wait();
    float dg[4] = {0.f, 0.f, 0.f, 0.f};
    float du[4] = {0.f, 0.f, 0.f, 0.f};

    for (int ch = warp; ch < k_chunks; ch += Warps) {
        int g0 = ch << 1;
        int byte_off = g0 << 6;
        int max_c8 = min(8, (k_groups - g0) << 2);
#pragma unroll
        for (int rb = 0; rb < 16; rb += 4) {
            int row_l = rb + r4;
            int gr = tile_m * 16 + row_l;
            int swz_c8 = c8 ^ (row_l & 7);
            if (gr < gate.rows && c8 < max_c8) {
                reinterpret_cast<uint4 *>(sgw[warp][row_l])[swz_c8] =
                    __ldcs(reinterpret_cast<const uint4 *>(gate.lt_w + size_t(gr) * gate.cols + byte_off) + c8);
                reinterpret_cast<uint4 *>(suw[warp][row_l])[swz_c8] =
                    __ldcs(reinterpret_cast<const uint4 *>(up.lt_w + size_t(gr) * up.cols + byte_off) + c8);
            } else {
                reinterpret_cast<uint4 *>(sgw[warp][row_l])[swz_c8] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4 *>(suw[warp][row_l])[swz_c8] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncwarp();
        int g_end = min(2, k_groups - g0);
        int swz_off = (gid & 7) << 4;
        float qg[4] = {0.f, 0.f, 0.f, 0.f}, qu[4] = {0.f, 0.f, 0.f, 0.f};
        for (int sg = 0; sg < g_end; ++sg) {
            int g = g0 + sg;
            const uint4 *xg = xp + g * 128 + lane;
            int sg_off = sg * 64;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint4 xb = active ? __ldg(xg + s * 32) : make_uint4(0, 0, 0, 0);
                u32 bhi[2] = {xb.x, xb.y};
                int b0 = (sg_off + s * 16 + tid4 * 2) ^ swz_off;
                int b1 = b0 + 8;
                u32 ag[4] = {
                    decode_fp8_f16(u32(*reinterpret_cast<const uint16_t *>(&sgw[warp][gid][b0])), 0),
                    decode_fp8_f16(u32(*reinterpret_cast<const uint16_t *>(&sgw[warp][gid + 8][b0])), 0),
                    decode_fp8_f16(u32(*reinterpret_cast<const uint16_t *>(&sgw[warp][gid][b1])), 0),
                    decode_fp8_f16(u32(*reinterpret_cast<const uint16_t *>(&sgw[warp][gid + 8][b1])), 0),
                };
                u32 au[4] = {
                    decode_fp8_f16(u32(*reinterpret_cast<const uint16_t *>(&suw[warp][gid][b0])), 0),
                    decode_fp8_f16(u32(*reinterpret_cast<const uint16_t *>(&suw[warp][gid + 8][b0])), 0),
                    decode_fp8_f16(u32(*reinterpret_cast<const uint16_t *>(&suw[warp][gid][b1])), 0),
                    decode_fp8_f16(u32(*reinterpret_cast<const uint16_t *>(&suw[warp][gid + 8][b1])), 0),
                };
                if constexpr (Blockwise) {
                    mma_m16n8k16_f16(qg, ag, bhi, qg);
                    mma_m16n8k16_f16(qu, au, bhi, qu);
                } else {
                    mma_m16n8k16_f16(dg, ag, bhi, dg);
                    mma_m16n8k16_f16(du, au, bhi, du);
                }
            }
        }
        if constexpr (Blockwise) {
            float gsc = __ldg(gate.fp8_blk_s + size_t(tile_m >> 3) * gate.fp8_s_cols + ch);
            float usc = __ldg(up.fp8_blk_s + size_t(tile_m >> 3) * up.fp8_s_cols + ch);
            dg[0] = fmaf(gsc, qg[0], dg[0]); dg[1] = fmaf(gsc, qg[1], dg[1]);
            dg[2] = fmaf(gsc, qg[2], dg[2]); dg[3] = fmaf(gsc, qg[3], dg[3]);
            du[0] = fmaf(usc, qu[0], du[0]); du[1] = fmaf(usc, qu[1], du[1]);
            du[2] = fmaf(usc, qu[2], du[2]); du[3] = fmaf(usc, qu[3], du[3]);
        }
        __syncwarp();
    }
    __shared__ float smem[Warps][32][8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        smem[warp][lane][i] = dg[i];
        smem[warp][lane][i + 4] = du[i];
    }
    __syncthreads();
    if (warp != 0)
        return;
#pragma unroll
    for (int ww = 1; ww < Warps; ++ww)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dg[i] += smem[ww][lane][i];
            du[i] += smem[ww][lane][i + 4];
        }
    float gsc = (Blockwise ? 1.f : gate.fp8_w_scale) * F16InvPackScale;
    float usc = (Blockwise ? 1.f : up.fp8_w_scale) * F16InvPackScale;
    if (r_lo < gate.rows) {
        if (c0 < n) out[size_t(c0) * gate.rows + r_lo] = silu(dg[0] * gsc) * (du[0] * usc);
        if (c1 < n) out[size_t(c1) * gate.rows + r_lo] = silu(dg[1] * gsc) * (du[1] * usc);
    }
    if (r_hi < gate.rows) {
        if (c0 < n) out[size_t(c0) * gate.rows + r_hi] = silu(dg[2] * gsc) * (du[2] * usc);
        if (c1 < n) out[size_t(c1) * gate.rows + r_hi] = silu(dg[3] * gsc) * (du[3] * usc);
    }
    pdl_signal();
}

template <bool IsMx>
inline void launch_fp4_rm_small(Device &gpu, Matrix w, const float *x, float *out, int count, uint4 *xp,
                                float4 *gsum, bool x_ready, const __half2 *x_h2_ptr = nullptr) {
    if (count == 1) {
        const __half2 *xh = x_h2_ptr;
        if (!xh) {
            __half2 *dst = gpu.scratch_x16.as<__half2>();
            if (!x_ready) {
                size_t c4 = size_t(w.cols) >> 2;
                launch_pdl((c4 + 255) / 256, 256, gpu.stream, f32_to_h2_scaled4, x, dst, c4);
            }
            xh = dst;
        }
        if (w.rows <= 6144 && w.cols >= 4096)
            launch_pdl((w.rows + 1) / 2, 64, gpu.stream, gemv_fp4_rm_n1_l1_r1<IsMx>, w, xh, out);
        else
            launch_pdl((w.rows + 3) / 4, 64, gpu.stream, gemv_fp4_rm_n1_l1<IsMx>, w, xh, out);
        return;
    }
    if (xp && gsum) {
        int tiles = (w.rows + 15) / 16;
        for (int t0 = 0; t0 < count; t0 += 8) {
            int n = std::min(8, count - t0);
            const float *xt = x + size_t(t0) * w.cols;
            float *ot = out + size_t(t0) * w.rows;
            if (!(x_ready && count <= DraftWidth))
                prepare_x_k16<<<w.cols / 64, 128, 0, gpu.stream>>>(xt, xp, gsum, w.cols, n);
            if (w.rows <= 6144 && w.cols >= 2048)
                launch_pdl(tiles, 256, gpu.stream, gemv_fp4_rm_mma<8, IsMx>, w, (const uint4 *)xp, ot, n);
            else
                launch_pdl(tiles, 128, gpu.stream, gemv_fp4_rm_mma<4, IsMx>, w, (const uint4 *)xp, ot, n);
        }
        return;
    }
    int blocks = (w.rows + 3) / 4;
    for (int t0 = 0; t0 < count; t0 += 8) {
        int n = std::min(8, count - t0);
        const float *xt = x + size_t(t0) * w.cols;
        float *ot = out + size_t(t0) * w.rows;
        switch (n) {
        case 1: gemv_fp4_rm_n1<IsMx><<<blocks, 128, 0, gpu.stream>>>(w, xt, ot); break;
        case 2: gemv_fp4_rm_small<IsMx, 2><<<blocks, 128, 0, gpu.stream>>>(w, xt, ot); break;
        case 3: gemv_fp4_rm_small<IsMx, 3><<<blocks, 128, 0, gpu.stream>>>(w, xt, ot); break;
        case 4: gemv_fp4_rm_small<IsMx, 4><<<blocks, 128, 0, gpu.stream>>>(w, xt, ot); break;
        case 5: gemv_fp4_rm_small<IsMx, 5><<<blocks, 128, 0, gpu.stream>>>(w, xt, ot); break;
        case 6: gemv_fp4_rm_small<IsMx, 6><<<blocks, 128, 0, gpu.stream>>>(w, xt, ot); break;
        case 7: gemv_fp4_rm_small<IsMx, 7><<<blocks, 128, 0, gpu.stream>>>(w, xt, ot); break;
        default: gemv_fp4_rm_small<IsMx, 8><<<blocks, 128, 0, gpu.stream>>>(w, xt, ot); break;
        }
    }
}

inline void launch_fp8_rm_small(Device &gpu, Matrix w, const float *x, float *out, int count, uint4 *xp,
                                float4 *gsum, bool x_ready) {
    bool blk = (w.fp8_blk_s != nullptr);
    if (count == 1) {
        if (w.rows <= 6144 && w.cols >= 4096) {
            if (blk)
                launch_pdl((w.rows + 1) / 2, 64, gpu.stream, gemv_fp8_rm_n1_l1_r1<true>, w, x, out);
            else
                launch_pdl((w.rows + 1) / 2, 64, gpu.stream, gemv_fp8_rm_n1_l1_r1<false>, w, x, out);
        } else {
            if (blk)
                launch_pdl((w.rows + 3) / 4, 64, gpu.stream, gemv_fp8_rm_n1_l1<true>, w, x, out);
            else
                launch_pdl((w.rows + 3) / 4, 64, gpu.stream, gemv_fp8_rm_n1_l1<false>, w, x, out);
        }
        return;
    }
    if (xp && gsum) {
        int tiles = (w.rows + 15) / 16;
        for (int t0 = 0; t0 < count; t0 += 8) {
            int n = std::min(8, count - t0);
            const float *xt = x + size_t(t0) * w.cols;
            float *ot = out + size_t(t0) * w.rows;
            if (!(x_ready && count <= DraftWidth))
                prepare_x_k16<<<w.cols / 64, 128, 0, gpu.stream>>>(xt, xp, gsum, w.cols, n);
            if (blk) {
                if (w.rows <= 6144 && w.cols >= 2048)
                    launch_pdl(tiles, 256, gpu.stream, gemv_fp8_rm_mma<8, true>, w, (const uint4 *)xp, ot, n);
                else
                    launch_pdl(tiles, 128, gpu.stream, gemv_fp8_rm_mma<4, true>, w, (const uint4 *)xp, ot, n);
            } else {
                if (w.rows <= 6144 && w.cols >= 2048)
                    launch_pdl(tiles, 256, gpu.stream, gemv_fp8_rm_mma<8, false>, w, (const uint4 *)xp, ot, n);
                else
                    launch_pdl(tiles, 128, gpu.stream, gemv_fp8_rm_mma<4, false>, w, (const uint4 *)xp, ot, n);
            }
        }
        return;
    }
    int blocks = (w.rows + 3) / 4;
    for (int t0 = 0; t0 < count; t0 += 8) {
        int n = std::min(8, count - t0);
        const float *xt = x + size_t(t0) * w.cols;
        float *ot = out + size_t(t0) * w.rows;
        switch (n) {
        case 1: gemv_fp8_rm_small<1><<<blocks, 128, 0, gpu.stream>>>(w, xt, ot); break;
        case 2: gemv_fp8_rm_small<2><<<blocks, 128, 0, gpu.stream>>>(w, xt, ot); break;
        case 3: gemv_fp8_rm_small<3><<<blocks, 128, 0, gpu.stream>>>(w, xt, ot); break;
        case 4: gemv_fp8_rm_small<4><<<blocks, 128, 0, gpu.stream>>>(w, xt, ot); break;
        case 5: gemv_fp8_rm_small<5><<<blocks, 128, 0, gpu.stream>>>(w, xt, ot); break;
        case 6: gemv_fp8_rm_small<6><<<blocks, 128, 0, gpu.stream>>>(w, xt, ot); break;
        case 7: gemv_fp8_rm_small<7><<<blocks, 128, 0, gpu.stream>>>(w, xt, ot); break;
        default: gemv_fp8_rm_small<8><<<blocks, 128, 0, gpu.stream>>>(w, xt, ot); break;
        }
    }
}

// 融合 MTP 验证（n = 2..8）FP4 gate + up + SwiGLU 单核（1-pass MMA + 1周期 cvt.e2m1x2，省 64 次核启动与 SwiGLU 写回）。
template <int Warps, bool IsMx>
__global__ void gemv_gate_up_swiglu_fp4_k16(Matrix gate, Matrix up, const uint4 * __restrict__ xp,
                                            float * __restrict__ out, int n) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int k_groups = gate.cols >> 6;
    const uint4 *gw_tile = gate.pw + size_t(tile_m) * k_groups * 32;
    const uint4 *uw_tile = up.pw + size_t(tile_m) * k_groups * 32;
    const uint2 *gsb_nv = gate.psb + size_t(tile_m) * k_groups * 8;
    const uint2 *usb_nv = up.psb + size_t(tile_m) * k_groups * 8;
    const u32 *gsb_mx = reinterpret_cast<const u32 *>(gate.psb) + size_t(tile_m) * k_groups * 8;
    const u32 *usb_mx = reinterpret_cast<const u32 *>(up.psb) + size_t(tile_m) * k_groups * 8;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    bool active = gid < n;
    float dg[4] = {0.f, 0.f, 0.f, 0.f};
    float du[4] = {0.f, 0.f, 0.f, 0.f};

    for (int g = warp; g < k_groups; g += Warps) {
        uint4 gwq = __ldcs(gw_tile + g * 32 + lane);
        uint4 uwq = __ldcs(uw_tile + g * 32 + lane);
        const uint4 *xg = xp + g * 128 + lane;
        float gsl[4], gsh[4], usl[4], ush[4];
        if constexpr (IsMx) {
            u32 gsb = __ldcs(gsb_mx + g * 8 + gid);
            u32 usb = __ldcs(usb_mx + g * 8 + gid);
            gsl[0] = gsl[1] = ue8m0_to_f32(gsb) * F16InvPackScale;
            gsl[2] = gsl[3] = ue8m0_to_f32(gsb >> 8) * F16InvPackScale;
            gsh[0] = gsh[1] = ue8m0_to_f32(gsb >> 16) * F16InvPackScale;
            gsh[2] = gsh[3] = ue8m0_to_f32(gsb >> 24) * F16InvPackScale;
            usl[0] = usl[1] = ue8m0_to_f32(usb) * F16InvPackScale;
            usl[2] = usl[3] = ue8m0_to_f32(usb >> 8) * F16InvPackScale;
            ush[0] = ush[1] = ue8m0_to_f32(usb >> 16) * F16InvPackScale;
            ush[2] = ush[3] = ue8m0_to_f32(usb >> 24) * F16InvPackScale;
        } else {
            uint2 gsb = __ldcs(gsb_nv + g * 8 + gid);
            uint2 usb = __ldcs(usb_nv + g * 8 + gid);
            float4 gfl = decode_e4m3x4_f32(gsb.x), gfh = decode_e4m3x4_f32(gsb.y);
            float4 ufl = decode_e4m3x4_f32(usb.x), ufh = decode_e4m3x4_f32(usb.y);
            gsl[0] = gfl.x * F16InvPackScale; gsl[1] = gfl.y * F16InvPackScale;
            gsl[2] = gfl.z * F16InvPackScale; gsl[3] = gfl.w * F16InvPackScale;
            gsh[0] = gfh.x * F16InvPackScale; gsh[1] = gfh.y * F16InvPackScale;
            gsh[2] = gfh.z * F16InvPackScale; gsh[3] = gfh.w * F16InvPackScale;
            usl[0] = ufl.x * F16InvPackScale; usl[1] = ufl.y * F16InvPackScale;
            usl[2] = ufl.z * F16InvPackScale; usl[3] = ufl.w * F16InvPackScale;
            ush[0] = ufh.x * F16InvPackScale; ush[1] = ufh.y * F16InvPackScale;
            ush[2] = ufh.z * F16InvPackScale; ush[3] = ufh.w * F16InvPackScale;
        }
        auto sub = [&](u32 gwl, u32 gwh, u32 uwl, u32 uwh, int s0, int s1, int off, int sb_idx) {
            uint4 xb = active ? __ldg(xg + off) : make_uint4(0, 0, 0, 0);
            u32 bhi[2] = {xb.x, xb.y};
            u32 ag[4] = {decode_e2m1_f16(gwl, s0), decode_e2m1_f16(gwh, s0), decode_e2m1_f16(gwl, s1),
                         decode_e2m1_f16(gwh, s1)};
            u32 au[4] = {decode_e2m1_f16(uwl, s0), decode_e2m1_f16(uwh, s0), decode_e2m1_f16(uwl, s1),
                         decode_e2m1_f16(uwh, s1)};
            float qg[4] = {0.f, 0.f, 0.f, 0.f}, qu[4] = {0.f, 0.f, 0.f, 0.f};
            mma_m16n8k16_f16(qg, ag, bhi, qg);
            mma_m16n8k16_f16(qu, au, bhi, qu);
            dg[0] = fmaf(gsl[sb_idx], qg[0], dg[0]);
            dg[1] = fmaf(gsl[sb_idx], qg[1], dg[1]);
            dg[2] = fmaf(gsh[sb_idx], qg[2], dg[2]);
            dg[3] = fmaf(gsh[sb_idx], qg[3], dg[3]);
            du[0] = fmaf(usl[sb_idx], qu[0], du[0]);
            du[1] = fmaf(usl[sb_idx], qu[1], du[1]);
            du[2] = fmaf(ush[sb_idx], qu[2], du[2]);
            du[3] = fmaf(ush[sb_idx], qu[3], du[3]);
        };
        sub(gwq.x, gwq.z, uwq.x, uwq.z, 0, 4, 0, 0);
        sub(gwq.x, gwq.z, uwq.x, uwq.z, 8, 12, 32, 1);
        sub(gwq.y, gwq.w, uwq.y, uwq.w, 0, 4, 64, 2);
        sub(gwq.y, gwq.w, uwq.y, uwq.w, 8, 12, 96, 3);
    }
    __shared__ float smem[Warps][32][8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        smem[warp][lane][i] = dg[i];
        smem[warp][lane][i + 4] = du[i];
    }
    __syncthreads();
    if (warp != 0)
        return;
#pragma unroll
    for (int ww = 1; ww < Warps; ++ww) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dg[i] += smem[ww][lane][i];
            du[i] += smem[ww][lane][i + 4];
        }
    }
    float g2g = IsMx ? 1.f : gate.global_scale;
    float g2u = IsMx ? 1.f : up.global_scale;
    int r_lo = tile_m * 16 + gid, r_hi = r_lo + 8;
    if (r_lo < gate.rows) {
        if (c0 < n)
            out[size_t(c0) * gate.rows + r_lo] = silu(dg[0] * g2g) * (du[0] * g2u);
        if (c1 < n)
            out[size_t(c1) * gate.rows + r_lo] = silu(dg[1] * g2g) * (du[1] * g2u);
    }
    if (r_hi < gate.rows) {
        if (c0 < n)
            out[size_t(c0) * gate.rows + r_hi] = silu(dg[2] * g2g) * (du[2] * g2u);
        if (c1 < n)
            out[size_t(c1) * gate.rows + r_hi] = silu(dg[3] * g2g) * (du[3] * g2u);
    }
}

inline bool linear_uses_cublas(const Device &gpu, const Matrix &w, int count) {
    if (linear_uses_fp4_lt(gpu, w, count) || linear_uses_fp8_lt(gpu, w, count) ||
        linear_uses_fp8_blk_w8a8(gpu, w, count))
        return true;
    if ((!w.pw && !w.lt_w) || size_t(count) * size_t(w.cols) > Device::ScratchX16Elems)
        return false;
    if (w.bits == 9)
        return count >= gpu.fp8_cublas_min_count;
    if (w.bits == 5 || w.bits == 10 || w.bits == 6 || w.bits == 7)
        return count >= 32;
    return count >= gpu.cublas_min_count && (w.bits == 4 || w.bits == 8) &&
           (w.rows <= 16384 || count >= 192);
}

inline void linear(Device &gpu, Matrix w, const float *x, float *out, int count, uint4 *xp = nullptr,
                   float4 *gsum = nullptr, bool x_ready = false, bool stream_w = false,
                   bool amax_ready = false, const __half2 *x_h2_ptr = nullptr,
                   const bf16 *x_bf16_ptr = nullptr, bf16 *out_bf16 = nullptr) {
    if (linear_uses_fp4_lt(gpu, w, count)) {
        linear_fp4_cublaslt(gpu, w, x, out, count, x_ready, amax_ready, x_bf16_ptr, out_bf16);
        return;
    }
    if (linear_uses_fp8_lt(gpu, w, count)) {
        linear_fp8_cublaslt(gpu, w, x, out, count, x_ready, amax_ready, x_bf16_ptr, out_bf16);
        return;
    }
    if (linear_uses_fp8_blk_w8a8(gpu, w, count)) {
        linear_fp8_blk128_w8a8(gpu, w, x, out, count, x_ready, out_bf16);
        return;
    }
    if (linear_uses_cublas(gpu, w, count)) {
        __half *x16 = gpu.scratch_x16.as<__half>();
        __half *w16 = gpu.scratch_w16.as<__half>();
        if (!x_ready) {
            size_t total = size_t(count) * size_t(w.cols);
            f32_to_f16_vec<<<(total + 1023) / 1024, 256, 0, gpu.stream>>>(x, x16, total);
        }
        int k_groups = w.cols >> 6;
        int max_strip = gpu.dispatch.strip_rows(size_t(w.cols) * sizeof(__half), gpu.scratch_w16.bytes, 16);
        const float alpha = 1.f, beta = 0.f;
        for (int r0 = 0; r0 < w.rows; r0 += max_strip) {
            int strip = std::min(max_strip, w.rows - r0);
            if (w.lt_w) {
                if (w.bits == 9) {
                    int vecs = w.cols >> 3;
                    unpack_fp8_rm_to_f16<<<dim3(strip, (vecs + 255) / 256), 256, 0, gpu.stream>>>(
                        w, w16, r0, strip);
                } else {
                    int vecs = w.cols >> 4;
                    if (w.bits == 10)
                        unpack_fp4_rm_to_f16<true><<<dim3(strip, (vecs + 255) / 256), 256, 0, gpu.stream>>>(
                            w, w16, r0, strip);
                    else
                        unpack_fp4_rm_to_f16<false><<<dim3(strip, (vecs + 255) / 256), 256, 0, gpu.stream>>>(
                            w, w16, r0, strip);
                }
            } else {
                dim3 ugrid((strip + 15) / 16, (k_groups + 3) / 4);
                if (w.bits == 9)
                    unpack_fp8_to_f16<<<ugrid, 128, 0, gpu.stream>>>(w, w16, r0, strip);
                else if (w.bits == 5)
                    unpack_fp4_to_f16<false><<<ugrid, 128, 0, gpu.stream>>>(w, w16, r0, strip);
                else if (w.bits == 10)
                    unpack_fp4_to_f16<true><<<ugrid, 128, 0, gpu.stream>>>(w, w16, r0, strip);
                else if (w.bits == 6)
                    unpack_g32_to_f16<true><<<ugrid, 128, 0, gpu.stream>>>(w, w16, r0, strip);
                else if (w.bits == 7)
                    unpack_g32_to_f16<false><<<ugrid, 128, 0, gpu.stream>>>(w, w16, r0, strip);
                else if (w.bits == 4)
                    unpack_pw_to_f16<4><<<ugrid, 128, 0, gpu.stream>>>(w, w16, r0, strip);
                else
                    unpack_pw_to_f16<8><<<ugrid, 128, 0, gpu.stream>>>(w, w16, r0, strip);
            }
            check(cublasGemmEx(gpu.blas_tc.value, CUBLAS_OP_T, CUBLAS_OP_N, strip, count, w.cols, &alpha,
                               w16, CUDA_R_16F, w.cols, x16, CUDA_R_16F, w.cols, &beta, out + r0,
                               CUDA_R_32F, w.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        return;
    }
    if (w.lt_w) {
        if (w.bits == 10)
            launch_fp4_rm_small<true>(gpu, w, x, out, count, xp, gsum, x_ready, x_h2_ptr);
        else if (w.bits == 5)
            launch_fp4_rm_small<false>(gpu, w, x, out, count, xp, gsum, x_ready, x_h2_ptr);
        else
            launch_fp8_rm_small(gpu, w, x, out, count, xp, gsum, x_ready);
        return;
    }
    if (count > DraftWidth && w.pw && xp && gsum) {
        int nb = (count + 7) / 8;
        int tiles = (w.rows + 15) / 16;
        int width = gpu.dispatch.packed_width(tiles, nb);
        if (w.bits == 9) {
            float *xsc = reinterpret_cast<float *>(gsum);
            if (!x_ready)
                prepare_x_fp8_k32_batch<<<dim3(w.cols / 64, nb), 32, 0, gpu.stream>>>(x, xp, xsc, w.cols,
                                                                                      count);
            if (width == 4) {
                dim3 grid(tiles, (nb + 3) / 4);
                if (stream_w)
                    gemm_fp8_w8a8_k32<4, 4, true><<<grid, 128, 0, gpu.stream>>>(w, xp, xsc, out, count);
                else
                    gemm_fp8_w8a8_k32<4, 4, false><<<grid, 128, 0, gpu.stream>>>(w, xp, xsc, out, count);
            } else if (width == 2) {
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
        if (w.bits == 5 || w.bits == 10 || w.bits == 6 || w.bits == 7) {
            if (w.bits == 5 || w.bits == 10) {
                bool mx = (w.bits == 10);
                if (width == 4) {
                    if (mx)
                        gemm_fp4_batch<4, 4, true, false><<<dim3(tiles, (nb + 3) / 4), 128, 0, gpu.stream>>>(
                            w, xp, out, count);
                    else
                        gemm_fp4_batch<4, 4, false, false><<<dim3(tiles, (nb + 3) / 4), 128, 0, gpu.stream>>>(
                            w, xp, out, count);
                } else if (width == 2) {
                    if (mx)
                        gemm_fp4_batch<4, 2, true, false><<<dim3(tiles, (nb + 1) / 2), 128, 0, gpu.stream>>>(
                            w, xp, out, count);
                    else
                        gemm_fp4_batch<4, 2, false, false><<<dim3(tiles, (nb + 1) / 2), 128, 0, gpu.stream>>>(
                            w, xp, out, count);
                } else {
                    if (mx)
                        gemm_fp4_batch<4, 1, true, false><<<dim3(tiles, nb), 128, 0, gpu.stream>>>(
                            w, xp, out, count);
                    else
                        gemm_fp4_batch<4, 1, false, false><<<dim3(tiles, nb), 128, 0, gpu.stream>>>(
                            w, xp, out, count);
                }
                return;
            }
            bool b4 = (w.bits == 6);
            if (width == 4) {
                if (b4)
                    gemm_g32_batch<4, true, 4, false><<<dim3(tiles, (nb + 3) / 4), 128, 0, gpu.stream>>>(
                        w, xp, gsum, out, count);
                else
                    gemm_g32_batch<4, false, 4, false><<<dim3(tiles, (nb + 3) / 4), 128, 0, gpu.stream>>>(
                        w, xp, gsum, out, count);
            } else if (width == 2) {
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
        if (width == 4) {
            dim3 grid(tiles, (nb + 3) / 4);
            if (w.bits == 4) {
                if (stream_w)
                    gemm_k16_batch<4, 4, 4, true><<<grid, 128, 0, gpu.stream>>>(w, xp, gsum, out, count);
                else
                    gemm_k16_batch<4, 4, 4, false><<<grid, 128, 0, gpu.stream>>>(w, xp, gsum, out, count);
            } else {
                gemm_k16_batch<4, 8, 4, false><<<grid, 128, 0, gpu.stream>>>(w, xp, gsum, out, count);
            }
        } else if (width == 2) {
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
        if (count == 1 && (w.bits == 5 || w.bits == 10)) {
            if (w.bits == 10)
                gemv_fp4_n1<8, true><<<tiles, 256, 0, gpu.stream>>>(w, x, out);
            else
                gemv_fp4_n1<8, false><<<tiles, 256, 0, gpu.stream>>>(w, x, out);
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
        if (w.bits == 5 || w.bits == 10) {
            bool mx = (w.bits == 10);
            if (w.rows <= 2048 && w.cols >= 2048) {
                if (mx)
                    gemv_fp4_k16<8, true, false><<<tiles, 256, 0, gpu.stream>>>(w, xp, out, count);
                else
                    gemv_fp4_k16<8, false, false><<<tiles, 256, 0, gpu.stream>>>(w, xp, out, count);
            } else if (stream_w) {
                if (mx)
                    gemv_fp4_k16<4, true, true><<<tiles, 128, 0, gpu.stream>>>(w, xp, out, count);
                else
                    gemv_fp4_k16<4, false, true><<<tiles, 128, 0, gpu.stream>>>(w, xp, out, count);
            } else {
                if (mx)
                    gemv_fp4_k16<4, true, false><<<tiles, 128, 0, gpu.stream>>>(w, xp, out, count);
                else
                    gemv_fp4_k16<4, false, false><<<tiles, 128, 0, gpu.stream>>>(w, xp, out, count);
            }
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
            launch_pdl((w.rows + 3) / 4, 64, gpu.stream, gemv_bf16_n1,
                       reinterpret_cast<const bf16 *>(w.packed), x, out, w.rows, w.cols);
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

// 融合多投影单步 GEMV（q+k+v 或 lin_qkv+lin_z 单次启动，消除 k_proj/v_proj 64 块 SM 饥饿并省 80 次核启动）。
struct MultiMat3 {
    Matrix m[3];
    float *out[3];
    int off[4];
    int count;
};

__global__ void gemv_multi_bf16_n1(MultiMat3 mm, const float * __restrict__ x) {
    int b = blockIdx.x;
    int idx = 0;
    if (mm.count > 1 && b >= mm.off[1])
        idx = 1;
    if (mm.count > 2 && b >= mm.off[2])
        idx = 2;
    Matrix w = mm.m[idx];
    float *out = mm.out[idx];
    int local_b = b - mm.off[idx];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = local_b * 4 + warp;
    if (row >= w.rows)
        return;
    const uint4 *wr = reinterpret_cast<const uint4 *>(reinterpret_cast<const bf16 *>(w.packed) +
                                                      size_t(row) * w.cols);
    const float4 *xv = reinterpret_cast<const float4 *>(x);
    int vecs = w.cols >> 3;
    float acc = 0.f;
    for (int v = lane; v < vecs; v += 32) {
        uint4 wv = __ldcs(wr + v);
        float4 x0 = __ldg(xv + v * 2);
        float4 x1 = __ldg(xv + v * 2 + 1);
        float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.x));
        float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.y));
        float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.z));
        float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv.w));
        acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc))));
        acc = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc))));
    }
    float s = warp_sum(acc);
    if (lane == 0)
        out[row] = s;
}

template <int Warps>
__global__ void gemv_multi_fp8_n1(MultiMat3 mm, const float * __restrict__ x) {
    int b = blockIdx.x;
    int idx = 0;
    if (mm.count > 1 && b >= mm.off[1])
        idx = 1;
    if (mm.count > 2 && b >= mm.off[2])
        idx = 2;
    Matrix w = mm.m[idx];
    float *out = mm.out[idx];
    int tile_m = b - mm.off[idx];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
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
        acc_lo = fmaf(sc.x,
                      (dot_u32(wlo.x, x0) + dot_u32(wlo.y, x1)) + (dot_u32(wlo.z, x2) + dot_u32(wlo.w, x3)),
                      acc_lo);
        acc_hi = fmaf(sc.y,
                      (dot_u32(whi.x, x0) + dot_u32(whi.y, x1)) + (dot_u32(whi.z, x2) + dot_u32(whi.w, x3)),
                      acc_hi);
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

template <int Warps, bool IsMx>
__global__ void gemv_multi_fp4_n1(MultiMat3 mm, const float * __restrict__ x) {
    int b = blockIdx.x;
    int idx = 0;
    if (mm.count > 1 && b >= mm.off[1])
        idx = 1;
    if (mm.count > 2 && b >= mm.off[2])
        idx = 2;
    Matrix w = mm.m[idx];
    float *out = mm.out[idx];
    int tile_m = b - mm.off[idx];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int k_groups = w.cols >> 6;
    const uint4 *w_tile = w.pw + size_t(tile_m) * k_groups * 32;
    const uint2 *sb_nv = w.psb + size_t(tile_m) * k_groups * 8;
    const u32 *sb_mx = reinterpret_cast<const u32 *>(w.psb) + size_t(tile_m) * k_groups * 8;
    float acc_lo = 0.f, acc_hi = 0.f;
    int t2 = tid4 * 2;
    for (int g = warp; g < k_groups; g += Warps) {
        uint4 wq = __ldcs(w_tile + g * 32 + lane);
        const float *xg = x + (g << 6) + t2;
        float sl[4], sh[4];
        auto dot_sub = [&](u32 wl, u32 wh, int s0, int s1, int k_off, int s_i) {
            float2 x0 = __ldg(reinterpret_cast<const float2 *>(xg + k_off));
            float2 x1 = __ldg(reinterpret_cast<const float2 *>(xg + k_off + 8));
            __half2 hx0 = __float22half2_rn(make_float2(x0.x * 0.25f, x0.y * 0.25f));
            __half2 hx1 = __float22half2_rn(make_float2(x1.x * 0.25f, x1.y * 0.25f));
            sl[s_i] = fp4_dot4_h2(wl, s0, s1, hx0, hx1);
            sh[s_i] = fp4_dot4_h2(wh, s0, s1, hx0, hx1);
        };
        dot_sub(wq.x, wq.z, 0, 4, 0, 0);
        dot_sub(wq.x, wq.z, 8, 12, 16, 1);
        dot_sub(wq.y, wq.w, 0, 4, 32, 2);
        dot_sub(wq.y, wq.w, 8, 12, 48, 3);
        if constexpr (IsMx) {
            u32 sb = __ldcs(sb_mx + g * 8 + gid);
            acc_lo = fmaf(ue8m0_to_f32(sb), sl[0] + sl[1], acc_lo);
            acc_lo = fmaf(ue8m0_to_f32(sb >> 8), sl[2] + sl[3], acc_lo);
            acc_hi = fmaf(ue8m0_to_f32(sb >> 16), sh[0] + sh[1], acc_hi);
            acc_hi = fmaf(ue8m0_to_f32(sb >> 24), sh[2] + sh[3], acc_hi);
        } else {
            uint2 sb = __ldcs(sb_nv + g * 8 + gid);
            float4 fl = decode_e4m3x4_f32(sb.x);
            float4 fh = decode_e4m3x4_f32(sb.y);
            acc_lo = fmaf(fl.x, sl[0], fmaf(fl.y, sl[1], fmaf(fl.z, sl[2], fmaf(fl.w, sl[3], acc_lo))));
            acc_hi = fmaf(fh.x, sh[0], fmaf(fh.y, sh[1], fmaf(fh.z, sh[2], fmaf(fh.w, sh[3], acc_hi))));
        }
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
            out[r] = sum * (IsMx ? 4.f : (4.f * w.global_scale));
        }
    }
}

template <bool IsMx>
__global__ void gemv_multi_fp4_rm_n1(MultiMat3 mm, const float * __restrict__ x) {
    int b = blockIdx.x;
    int idx = 0;
    if (mm.count > 1 && b >= mm.off[1])
        idx = 1;
    if (mm.count > 2 && b >= mm.off[2])
        idx = 2;
    Matrix w = mm.m[idx];
    float *out = mm.out[idx];
    int local_b = b - mm.off[idx];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = local_b * 4 + warp;
    bool valid = row < w.rows;
    const uint8_t *w_row = valid ? (w.lt_w + size_t(row) * (w.cols >> 1)) : nullptr;
    const uint8_t *s_row = (valid && IsMx) ? (w.raw_s + size_t(row) * (w.cols >> 5)) : nullptr;
    int pad_sc = w.cols >> 4;
    __align__(16) __shared__ __half2 s_x[64 * 17];
    float acc = 0.f;
    for (int k0 = 0; k0 < w.cols; k0 += 2048) {
        int cnt = min(2048, w.cols - k0);
        int pairs = cnt >> 1;
        for (int j = threadIdx.x; j < pairs; j += 128) {
            float2 xv = __ldg(reinterpret_cast<const float2 *>(x + k0 + j * 2));
            s_x[j + (j >> 4)] = __float22half2_rn(make_float2(xv.x * 0.25f, xv.y * 0.25f));
        }
        __syncthreads();
        if (valid) {
            for (int k_loc = lane * 32; k_loc < cnt; k_loc += 1024) {
                int gk = k0 + k_loc;
                uint4 wq = __ldcs(reinterpret_cast<const uint4 *>(w_row + (gk >> 1)));
                const __half2 *hx = s_x + (k_loc >> 5) * 17;
                float d0 = fp4_dot8_h2(wq.x, hx) + fp4_dot8_h2(wq.y, hx + 4);
                float d1 = fp4_dot8_h2(wq.z, hx + 8) + fp4_dot8_h2(wq.w, hx + 12);
                if constexpr (IsMx) {
                    acc = fmaf(ue8m0_to_f32(__ldcs(s_row + (gk >> 5))), d0 + d1, acc);
                } else {
                    uint16_t sb2 = __ldcs(reinterpret_cast<const uint16_t *>(
                        w.lt_sw + swizzle_sf_128x4(row, gk >> 4, pad_sc)));
                    u32 hs = decode_fp8_f16(u32(sb2), 0);
                    float2 sf = __half22float2(*reinterpret_cast<const __half2 *>(&hs));
                    acc = fmaf(sf.x, d0, fmaf(sf.y, d1, acc));
                }
            }
        }
        __syncthreads();
    }
    if (valid) {
        float s = warp_sum(acc);
        if (lane == 0)
            out[row] = s * (IsMx ? 4.f : (4.f * w.global_scale));
    }
}

__global__ void gemv_multi_fp8_rm_n1(MultiMat3 mm, const float * __restrict__ x) {
    int b = blockIdx.x;
    int idx = 0;
    if (mm.count > 1 && b >= mm.off[1])
        idx = 1;
    if (mm.count > 2 && b >= mm.off[2])
        idx = 2;
    Matrix w = mm.m[idx];
    float *out = mm.out[idx];
    int local_b = b - mm.off[idx];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = local_b * 4 + warp;
    bool valid = row < w.rows;
    const uint8_t *w_row = valid ? (w.lt_w + size_t(row) * w.cols) : nullptr;
    __shared__ float s_x[32][17];
    float acc = 0.f;
    for (int k0 = 0; k0 < w.cols; k0 += 512) {
        int cnt = min(512, w.cols - k0);
        for (int j = threadIdx.x; j < cnt; j += 128)
            s_x[j >> 4][j & 15] = __ldg(x + k0 + j);
        __syncthreads();
        int k_loc = lane * 16;
        if (valid && k_loc < cnt) {
            uint4 wv = __ldcs(reinterpret_cast<const uint4 *>(w_row + k0 + k_loc));
            const float *xp = s_x[lane];
            auto dot4 = [&](u32 word, int o) {
                u32 h0 = decode_fp8_f16(word, 0), h1 = decode_fp8_f16(word, 16);
                float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h0));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h1));
                acc = fmaf(f0.x, xp[o], fmaf(f0.y, xp[o + 1], fmaf(f1.x, xp[o + 2], fmaf(f1.y, xp[o + 3], acc))));
            };
            dot4(wv.x, 0); dot4(wv.y, 4); dot4(wv.z, 8); dot4(wv.w, 12);
        }
        __syncthreads();
    }
    if (valid) {
        float s = warp_sum(acc);
        if (lane == 0)
            out[row] = s * w.fp8_w_scale;
    }
}

// 零 SMEM 2-Row/Warp L1 + PDL 融合多投影单步 GEMV（q+k+v / lin_qkv+lin_z）。
template <bool IsMx>
__global__ void gemv_multi_fp4_rm_n1_l1(MultiMat3 mm, const __half2 * __restrict__ x_h2) {
    int b = blockIdx.x;
    int idx = 0;
    if (mm.count > 1 && b >= mm.off[1])
        idx = 1;
    if (mm.count > 2 && b >= mm.off[2])
        idx = 2;
    Matrix w = mm.m[idx];
    float *out = mm.out[idx];
    int local_b = b - mm.off[idx];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = local_b * 4 + warp * 2;
    int row1 = row0 + 1;
    bool v0 = row0 < w.rows;
    bool v1 = row1 < w.rows;
    if (!v0)
        return;
    int half_cols = w.cols >> 1;
    int s_cols = w.cols >> 5;
    int pad_sc = w.cols >> 4;
    const uint8_t *w_row0 = w.lt_w + size_t(row0) * half_cols;
    const uint8_t *w_row1 = v1 ? (w.lt_w + size_t(row1) * half_cols) : nullptr;
    const uint8_t *s_row0 = IsMx ? (w.raw_s + size_t(row0) * s_cols) : nullptr;
    const uint8_t *s_row1 = (IsMx && v1) ? (w.raw_s + size_t(row1) * s_cols) : nullptr;
    pdl_wait();
    float acc0 = 0.f, acc1 = 0.f;
    for (int gk = lane * 32; gk < w.cols; gk += 1024) {
        const uint4 *xh = reinterpret_cast<const uint4 *>(x_h2 + (gk >> 1));
        uint4 hx0 = __ldg(xh + 0);
        uint4 hx1 = __ldg(xh + 1);
        uint4 hx2 = __ldg(xh + 2);
        uint4 hx3 = __ldg(xh + 3);
        uint4 wq0 = __ldcs(reinterpret_cast<const uint4 *>(w_row0 + (gk >> 1)));
        uint4 wq1 = v1 ? __ldcs(reinterpret_cast<const uint4 *>(w_row1 + (gk >> 1))) : make_uint4(0, 0, 0, 0);
        if constexpr (IsMx) {
            float sc0 = ue8m0_to_f32(__ldcs(s_row0 + (gk >> 5)));
            float sc1 = v1 ? ue8m0_to_f32(__ldcs(s_row1 + (gk >> 5))) : 0.f;
            acc0 = fmaf(sc0,
                        (fp4_dot8_u4(wq0.x, hx0) + fp4_dot8_u4(wq0.y, hx1)) +
                            (fp4_dot8_u4(wq0.z, hx2) + fp4_dot8_u4(wq0.w, hx3)),
                        acc0);
            if (v1) {
                acc1 = fmaf(sc1,
                            (fp4_dot8_u4(wq1.x, hx0) + fp4_dot8_u4(wq1.y, hx1)) +
                                (fp4_dot8_u4(wq1.z, hx2) + fp4_dot8_u4(wq1.w, hx3)),
                            acc1);
            }
        } else {
            u32 hs0 = decode_fp8_f16(
                u32(__ldcs(reinterpret_cast<const uint16_t *>(w.lt_sw + swizzle_sf_128x4(row0, gk >> 4, pad_sc)))),
                0);
            float2 sf0 = __half22float2(*reinterpret_cast<const __half2 *>(&hs0));
            acc0 = fmaf(sf0.x, fp4_dot8_u4(wq0.x, hx0) + fp4_dot8_u4(wq0.y, hx1),
                        fmaf(sf0.y, fp4_dot8_u4(wq0.z, hx2) + fp4_dot8_u4(wq0.w, hx3), acc0));
            if (v1) {
                u32 hs1 = decode_fp8_f16(
                    u32(__ldcs(
                        reinterpret_cast<const uint16_t *>(w.lt_sw + swizzle_sf_128x4(row1, gk >> 4, pad_sc)))),
                    0);
                float2 sf1 = __half22float2(*reinterpret_cast<const __half2 *>(&hs1));
                acc1 = fmaf(sf1.x, fp4_dot8_u4(wq1.x, hx0) + fp4_dot8_u4(wq1.y, hx1),
                            fmaf(sf1.y, fp4_dot8_u4(wq1.z, hx2) + fp4_dot8_u4(wq1.w, hx3), acc1));
            }
        }
    }
    float scale = IsMx ? 4.f : (4.f * w.global_scale);
    float s0 = warp_sum(acc0);
    float s1 = v1 ? warp_sum(acc1) : 0.f;
    if (lane == 0) {
        out[row0] = s0 * scale;
        if (v1)
            out[row1] = s1 * scale;
    }
    pdl_signal();
}

template <bool Blockwise = false>
__global__ void gemv_multi_fp8_rm_n1_l1(MultiMat3 mm, const float * __restrict__ x) {
    int b = blockIdx.x;
    int idx = 0;
    if (mm.count > 1 && b >= mm.off[1])
        idx = 1;
    if (mm.count > 2 && b >= mm.off[2])
        idx = 2;
    Matrix w = mm.m[idx];
    float *out = mm.out[idx];
    int local_b = b - mm.off[idx];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = local_b * 4 + warp * 2;
    int row1 = row0 + 1;
    bool v0 = row0 < w.rows;
    bool v1 = row1 < w.rows;
    if (!v0)
        return;
    const uint8_t *w_row0 = w.lt_w + size_t(row0) * w.cols;
    const uint8_t *w_row1 = v1 ? (w.lt_w + size_t(row1) * w.cols) : nullptr;
    const float *s_row = Blockwise ? (w.fp8_blk_s + size_t(row0 >> 7) * w.fp8_s_cols) : nullptr;
    pdl_wait();
    float acc0 = 0.f, acc1 = 0.f;
    auto dot4 = [](u32 word, float4 xv) -> float {
        u32 h0 = decode_fp8_f16(word, 0), h1 = decode_fp8_f16(word, 16);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h1));
        return fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, f1.y * xv.w)));
    };
    for (int gk = lane * 16; gk < w.cols; gk += 512) {
        const float4 *xp = reinterpret_cast<const float4 *>(x + gk);
        float4 x0 = __ldg(xp + 0), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
        uint4 wv0 = __ldcs(reinterpret_cast<const uint4 *>(w_row0 + gk));
        uint4 wv1 = v1 ? __ldcs(reinterpret_cast<const uint4 *>(w_row1 + gk)) : make_uint4(0, 0, 0, 0);
        float d0 = (dot4(wv0.x, x0) + dot4(wv0.y, x1)) + (dot4(wv0.z, x2) + dot4(wv0.w, x3));
        float d1 = v1 ? ((dot4(wv1.x, x0) + dot4(wv1.y, x1)) + (dot4(wv1.z, x2) + dot4(wv1.w, x3))) : 0.f;
        if constexpr (Blockwise) {
            float sc = __ldg(s_row + (gk >> 7));
            acc0 = fmaf(sc, d0, acc0);
            if (v1)
                acc1 = fmaf(sc, d1, acc1);
        } else {
            acc0 += d0;
            if (v1)
                acc1 += d1;
        }
    }
    float s0 = warp_sum(acc0);
    float s1 = v1 ? warp_sum(acc1) : 0.f;
    if (lane == 0) {
        float sc = Blockwise ? 1.f : w.fp8_w_scale;
        out[row0] = s0 * sc;
        if (v1)
            out[row1] = s1 * sc;
    }
    pdl_signal();
}

// 融合多投影 n=2..8 行主序 FP4 Tensor Core MMA（单次启动覆盖 q+k+v 或 lin_qkv+lin_z，消除 k/v 64-CTA 饥饿并省 80 次核启动）。
template <int Warps, bool IsMx>
__global__ void gemv_multi_fp4_rm_mma(MultiMat3 mm, const uint4 * __restrict__ xp, int n) {
    int b = blockIdx.x;
    int idx = 0;
    if (mm.count > 1 && b >= mm.off[1])
        idx = 1;
    if (mm.count > 2 && b >= mm.off[2])
        idx = 2;
    Matrix w = mm.m[idx];
    float *out = mm.out[idx];
    int tile_m = b - mm.off[idx];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int k_groups = w.cols >> 6;
    int k_chunks = (k_groups + 3) >> 2;
    int half_cols = w.cols >> 1;
    int pad_sc = w.cols >> 4;
    int s_cols = w.cols >> 5;
    int r_lo = tile_m * 16 + gid;
    int r_hi = r_lo + 8;
    int r4 = lane >> 3;
    int c8 = lane & 7;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    bool active = gid < n;
    __align__(16) __shared__ uint8_t sw[Warps][16][128];
    pdl_wait();
    float d[4] = {0.f, 0.f, 0.f, 0.f};

    for (int ch = warp; ch < k_chunks; ch += Warps) {
        int g0 = ch << 2;
        int byte_off = g0 << 5;
        int max_c8 = min(8, (k_groups - g0) << 1);
#pragma unroll
        for (int rb = 0; rb < 16; rb += 4) {
            int row_l = rb + r4;
            int gr = tile_m * 16 + row_l;
            int swz_c8 = c8 ^ (row_l & 7);
            if (gr < w.rows && c8 < max_c8) {
                reinterpret_cast<uint4 *>(sw[warp][row_l])[swz_c8] =
                    __ldcs(reinterpret_cast<const uint4 *>(w.lt_w + size_t(gr) * half_cols + byte_off) + c8);
            } else {
                reinterpret_cast<uint4 *>(sw[warp][row_l])[swz_c8] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncwarp();
        int g_end = min(4, k_groups - g0);
        int swz_off = (gid & 7) << 4;
        for (int sg = 0; sg < g_end; ++sg) {
            int g = g0 + sg;
            float sl[4], sh[4];
            if constexpr (IsMx) {
                uint16_t s_lo = r_lo < w.rows ? __ldcs(reinterpret_cast<const uint16_t *>(w.raw_s + size_t(r_lo) * s_cols + g * 2)) : 0xffffu;
                uint16_t s_hi = r_hi < w.rows ? __ldcs(reinterpret_cast<const uint16_t *>(w.raw_s + size_t(r_hi) * s_cols + g * 2)) : 0xffffu;
                sl[0] = sl[1] = ue8m0_to_f32(u32(s_lo)) * F16InvPackScale;
                sl[2] = sl[3] = ue8m0_to_f32(u32(s_lo) >> 8) * F16InvPackScale;
                sh[0] = sh[1] = ue8m0_to_f32(u32(s_hi)) * F16InvPackScale;
                sh[2] = sh[3] = ue8m0_to_f32(u32(s_hi) >> 8) * F16InvPackScale;
            } else {
                u32 s_lo = r_lo < w.rows ? __ldcs(reinterpret_cast<const u32 *>(w.lt_sw + swizzle_sf_128x4(r_lo, g * 4, pad_sc))) : 0u;
                u32 s_hi = r_hi < w.rows ? __ldcs(reinterpret_cast<const u32 *>(w.lt_sw + swizzle_sf_128x4(r_hi, g * 4, pad_sc))) : 0u;
                float4 fl = decode_e4m3x4_f32(s_lo), fh = decode_e4m3x4_f32(s_hi);
                sl[0] = fl.x * F16InvPackScale; sl[1] = fl.y * F16InvPackScale;
                sl[2] = fl.z * F16InvPackScale; sl[3] = fl.w * F16InvPackScale;
                sh[0] = fh.x * F16InvPackScale; sh[1] = fh.y * F16InvPackScale;
                sh[2] = fh.z * F16InvPackScale; sh[3] = fh.w * F16InvPackScale;
            }
            const uint4 *xg = xp + g * 128 + lane;
            int sg_off = sg * 32;
            if constexpr (IsMx) {
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    float q[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        int s = pair * 2 + sub;
                        uint4 xb = active ? __ldg(xg + s * 32) : make_uint4(0, 0, 0, 0);
                        u32 bhi[2] = {xb.x, xb.y};
                        int b0 = (sg_off + s * 8 + tid4) ^ swz_off;
                        int b1 = b0 + 4;
                        u32 a[4] = {
                            decode_e2m1_f16(u32(sw[warp][gid][b0]), 0),
                            decode_e2m1_f16(u32(sw[warp][gid + 8][b0]), 0),
                            decode_e2m1_f16(u32(sw[warp][gid][b1]), 0),
                            decode_e2m1_f16(u32(sw[warp][gid + 8][b1]), 0),
                        };
                        mma_m16n8k16_f16(q, a, bhi, q);
                    }
                    int si = pair * 2;
                    d[0] = fmaf(sl[si], q[0], d[0]); d[1] = fmaf(sl[si], q[1], d[1]);
                    d[2] = fmaf(sh[si], q[2], d[2]); d[3] = fmaf(sh[si], q[3], d[3]);
                }
            } else {
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    uint4 xb = active ? __ldg(xg + s * 32) : make_uint4(0, 0, 0, 0);
                    u32 bhi[2] = {xb.x, xb.y};
                    int b0 = (sg_off + s * 8 + tid4) ^ swz_off;
                    int b1 = b0 + 4;
                    u32 a[4] = {
                        decode_e2m1_f16(u32(sw[warp][gid][b0]), 0),
                        decode_e2m1_f16(u32(sw[warp][gid + 8][b0]), 0),
                        decode_e2m1_f16(u32(sw[warp][gid][b1]), 0),
                        decode_e2m1_f16(u32(sw[warp][gid + 8][b1]), 0),
                    };
                    float q[4] = {0.f, 0.f, 0.f, 0.f};
                    mma_m16n8k16_f16(q, a, bhi, q);
                    d[0] = fmaf(sl[s], q[0], d[0]); d[1] = fmaf(sl[s], q[1], d[1]);
                    d[2] = fmaf(sh[s], q[2], d[2]); d[3] = fmaf(sh[s], q[3], d[3]);
                }
            }
        }
        __syncwarp();
    }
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
    float g2 = IsMx ? 1.f : w.global_scale;
    if (r_lo < w.rows) {
        if (c0 < n) out[size_t(c0) * w.rows + r_lo] = d[0] * g2;
        if (c1 < n) out[size_t(c1) * w.rows + r_lo] = d[1] * g2;
    }
    if (r_hi < w.rows) {
        if (c0 < n) out[size_t(c0) * w.rows + r_hi] = d[2] * g2;
        if (c1 < n) out[size_t(c1) * w.rows + r_hi] = d[3] * g2;
    }
    pdl_signal();
}

template <int Warps, bool Blockwise = false>
__global__ void gemv_multi_fp8_rm_mma(MultiMat3 mm, const uint4 * __restrict__ xp, int n) {
    int b = blockIdx.x;
    int idx = 0;
    if (mm.count > 1 && b >= mm.off[1])
        idx = 1;
    if (mm.count > 2 && b >= mm.off[2])
        idx = 2;
    Matrix w = mm.m[idx];
    float *out = mm.out[idx];
    int tile_m = b - mm.off[idx];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int k_groups = w.cols >> 6;
    int k_chunks = (k_groups + 1) >> 1;
    int r_lo = tile_m * 16 + gid;
    int r_hi = r_lo + 8;
    int r4 = lane >> 3;
    int c8 = lane & 7;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    bool active = gid < n;
    __align__(16) __shared__ uint8_t sw[Warps][16][128];
    pdl_wait();
    float d[4] = {0.f, 0.f, 0.f, 0.f};

    for (int ch = warp; ch < k_chunks; ch += Warps) {
        int g0 = ch << 1;
        int byte_off = g0 << 6;
        int max_c8 = min(8, (k_groups - g0) << 2);
#pragma unroll
        for (int rb = 0; rb < 16; rb += 4) {
            int row_l = rb + r4;
            int gr = tile_m * 16 + row_l;
            int swz_c8 = c8 ^ (row_l & 7);
            if (gr < w.rows && c8 < max_c8) {
                reinterpret_cast<uint4 *>(sw[warp][row_l])[swz_c8] =
                    __ldcs(reinterpret_cast<const uint4 *>(w.lt_w + size_t(gr) * w.cols + byte_off) + c8);
            } else {
                reinterpret_cast<uint4 *>(sw[warp][row_l])[swz_c8] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncwarp();
        int g_end = min(2, k_groups - g0);
        int swz_off = (gid & 7) << 4;
        float q[4] = {0.f, 0.f, 0.f, 0.f};
        for (int sg = 0; sg < g_end; ++sg) {
            int g = g0 + sg;
            const uint4 *xg = xp + g * 128 + lane;
            int sg_off = sg * 64;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint4 xb = active ? __ldg(xg + s * 32) : make_uint4(0, 0, 0, 0);
                u32 bhi[2] = {xb.x, xb.y};
                int b0 = (sg_off + s * 16 + tid4 * 2) ^ swz_off;
                int b1 = b0 + 8;
                u32 a[4] = {
                    decode_fp8_f16(u32(*reinterpret_cast<const uint16_t *>(&sw[warp][gid][b0])), 0),
                    decode_fp8_f16(u32(*reinterpret_cast<const uint16_t *>(&sw[warp][gid + 8][b0])), 0),
                    decode_fp8_f16(u32(*reinterpret_cast<const uint16_t *>(&sw[warp][gid][b1])), 0),
                    decode_fp8_f16(u32(*reinterpret_cast<const uint16_t *>(&sw[warp][gid + 8][b1])), 0),
                };
                if constexpr (Blockwise)
                    mma_m16n8k16_f16(q, a, bhi, q);
                else
                    mma_m16n8k16_f16(d, a, bhi, d);
            }
        }
        if constexpr (Blockwise) {
            float sc = __ldg(w.fp8_blk_s + size_t(tile_m >> 3) * w.fp8_s_cols + ch);
            d[0] = fmaf(sc, q[0], d[0]);
            d[1] = fmaf(sc, q[1], d[1]);
            d[2] = fmaf(sc, q[2], d[2]);
            d[3] = fmaf(sc, q[3], d[3]);
        }
        __syncwarp();
    }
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
    float sc = (Blockwise ? 1.f : w.fp8_w_scale) * F16InvPackScale;
    if (r_lo < w.rows) {
        if (c0 < n) out[size_t(c0) * w.rows + r_lo] = d[0] * sc;
        if (c1 < n) out[size_t(c1) * w.rows + r_lo] = d[1] * sc;
    }
    if (r_hi < w.rows) {
        if (c0 < n) out[size_t(c0) * w.rows + r_hi] = d[2] * sc;
        if (c1 < n) out[size_t(c1) * w.rows + r_hi] = d[3] * sc;
    }
    pdl_signal();
}

inline bool linear_multi_small(Device &gpu, const Matrix *mats, float *const *outs, int count, const float *x,
                               int n, uint4 *xp = nullptr, float4 *gsum = nullptr,
                               const __half2 *x_h2_ptr = nullptr) {
    if (count < 2 || count > 3 || n <= 0 || n > DraftWidth)
        return false;
    int bits = mats[0].bits;
    int cols = mats[0].cols;
    for (int i = 1; i < count; ++i) {
        if (mats[i].bits != bits || mats[i].cols != cols)
            return false;
    }
    MultiMat3 mm{};
    mm.count = count;
    mm.off[0] = 0;
    if (n == 1) {
        if (bits == 16 && (cols & 7) == 0) {
            for (int i = 0; i < count; ++i) {
                if (mats[i].dense)
                    return false;
                mm.m[i] = mats[i];
                mm.out[i] = outs[i];
                mm.off[i + 1] = mm.off[i] + (mats[i].rows + 3) / 4;
            }
            gemv_multi_bf16_n1<<<mm.off[count], 128, 0, gpu.stream>>>(mm, x);
            return true;
        }
        if (bits != 9 && bits != 5 && bits != 10)
            return false;
        bool all_lt = true;
        for (int i = 0; i < count; ++i)
            all_lt = all_lt && (mats[i].lt_w != nullptr);
        if (all_lt) {
            for (int i = 0; i < count; ++i) {
                mm.m[i] = mats[i];
                mm.out[i] = outs[i];
                mm.off[i + 1] = mm.off[i] + (mats[i].rows + 3) / 4;
            }
            if (bits == 9) {
                bool blk = (mats[0].fp8_blk_s != nullptr);
                for (int i = 1; i < count; ++i)
                    if ((mats[i].fp8_blk_s != nullptr) != blk)
                        return false;
                if (blk)
                    launch_pdl(mm.off[count], 64, gpu.stream, gemv_multi_fp8_rm_n1_l1<true>, mm, x);
                else
                    launch_pdl(mm.off[count], 64, gpu.stream, gemv_multi_fp8_rm_n1_l1<false>, mm, x);
                return true;
            }
            const __half2 *xh = x_h2_ptr;
            if (!xh) {
                __half2 *dst = gpu.scratch_x16.as<__half2>();
                size_t c4 = size_t(cols) >> 2;
                launch_pdl((c4 + 255) / 256, 256, gpu.stream, f32_to_h2_scaled4, x, dst, c4);
                xh = dst;
            }
            if (bits == 10)
                launch_pdl(mm.off[count], 64, gpu.stream, gemv_multi_fp4_rm_n1_l1<true>, mm, xh);
            else
                launch_pdl(mm.off[count], 64, gpu.stream, gemv_multi_fp4_rm_n1_l1<false>, mm, xh);
            return true;
        }
        for (int i = 0; i < count; ++i) {
            if (!mats[i].pw)
                return false;
            mm.m[i] = mats[i];
            mm.out[i] = outs[i];
            mm.off[i + 1] = mm.off[i] + (mats[i].rows + 15) / 16;
        }
        if (bits == 9) {
            gemv_multi_fp8_n1<8><<<mm.off[count], 256, 0, gpu.stream>>>(mm, x);
            return true;
        }
        if (bits == 10) {
            gemv_multi_fp4_n1<8, true><<<mm.off[count], 256, 0, gpu.stream>>>(mm, x);
            return true;
        }
        gemv_multi_fp4_n1<8, false><<<mm.off[count], 256, 0, gpu.stream>>>(mm, x);
        return true;
    }
    if (!xp || !gsum || (bits != 5 && bits != 10 && bits != 9))
        return false;
    bool all_lt = true;
    for (int i = 0; i < count; ++i)
        all_lt = all_lt && (mats[i].lt_w != nullptr);
    if (!all_lt)
        return false;
    for (int i = 0; i < count; ++i) {
        mm.m[i] = mats[i];
        mm.out[i] = outs[i];
        mm.off[i + 1] = mm.off[i] + (mats[i].rows + 15) / 16;
    }
    prepare_x_k16<<<cols / 64, 128, 0, gpu.stream>>>(x, xp, gsum, cols, n);
    int total_tiles = mm.off[count];
    if (bits == 9) {
        bool blk = (mats[0].fp8_blk_s != nullptr);
        for (int i = 1; i < count; ++i)
            if ((mats[i].fp8_blk_s != nullptr) != blk)
                return false;
        if (blk) {
            if (total_tiles <= 512 && cols >= 2048)
                launch_pdl(total_tiles, 256, gpu.stream, gemv_multi_fp8_rm_mma<8, true>, mm, (const uint4 *)xp, n);
            else
                launch_pdl(total_tiles, 128, gpu.stream, gemv_multi_fp8_rm_mma<4, true>, mm, (const uint4 *)xp, n);
        } else {
            if (total_tiles <= 512 && cols >= 2048)
                launch_pdl(total_tiles, 256, gpu.stream, gemv_multi_fp8_rm_mma<8, false>, mm, (const uint4 *)xp, n);
            else
                launch_pdl(total_tiles, 128, gpu.stream, gemv_multi_fp8_rm_mma<4, false>, mm, (const uint4 *)xp, n);
        }
        return true;
    }
    if (bits == 10) {
        if (total_tiles <= 512 && cols >= 2048)
            launch_pdl(total_tiles, 256, gpu.stream, gemv_multi_fp4_rm_mma<8, true>, mm, (const uint4 *)xp, n);
        else
            launch_pdl(total_tiles, 128, gpu.stream, gemv_multi_fp4_rm_mma<4, true>, mm, (const uint4 *)xp, n);
        return true;
    }
    if (total_tiles <= 512 && cols >= 2048)
        launch_pdl(total_tiles, 256, gpu.stream, gemv_multi_fp4_rm_mma<8, false>, mm, (const uint4 *)xp, n);
    else
        launch_pdl(total_tiles, 128, gpu.stream, gemv_multi_fp4_rm_mma<4, false>, mm, (const uint4 *)xp, n);
    return true;
}

inline bool linear_multi_n1(Device &gpu, const Matrix *mats, float *const *outs, int count, const float *x,
                            const __half2 *x_h2_ptr = nullptr) {
    return linear_multi_small(gpu, mats, outs, count, x, 1, nullptr, nullptr, x_h2_ptr);
}

// 融合单步或 MTP 验证 (n=1..8) MLP gate + up + SwiGLU 入口（覆盖 BF16 / FP8 / NVFP4 / MXFP4，支持零解包行主序）。
inline bool linear_gate_up_swiglu_small(Device &gpu, Matrix gate, Matrix up, const float *x, float *out,
                                        int n, uint4 *xp, float4 *gsum, const __half2 *x_h2_in = nullptr,
                                        __half2 *x_h2_out = nullptr) {
    if (gate.bits != up.bits || gate.rows != up.rows || gate.cols != up.cols)
        return false;
    if (n <= DraftWidth && gate.lt_w && up.lt_w && (gate.bits == 5 || gate.bits == 10 || gate.bits == 9)) {
        if (n == 1) {
            int blocks = (gate.rows + 3) / 4;
            if (gate.bits == 9) {
                bool blk = (gate.fp8_blk_s != nullptr);
                if (blk != (up.fp8_blk_s != nullptr))
                    return false;
                if (blk)
                    launch_pdl(blocks, 64, gpu.stream, gemv_gate_up_swiglu_fp8_rm_n1_l1<true>, gate, up, x, out);
                else
                    launch_pdl(blocks, 64, gpu.stream, gemv_gate_up_swiglu_fp8_rm_n1_l1<false>, gate, up, x, out);
                return true;
            }
            const __half2 *xh = x_h2_in;
            if (!xh) {
                __half2 *dst = gpu.scratch_x16.as<__half2>();
                size_t c4 = size_t(gate.cols) >> 2;
                launch_pdl((c4 + 255) / 256, 256, gpu.stream, f32_to_h2_scaled4, x, dst, c4);
                xh = dst;
            }
            if (gate.bits == 10)
                launch_pdl(blocks, 64, gpu.stream, gemv_gate_up_swiglu_fp4_rm_n1_l1<true>, gate, up, xh, out,
                           x_h2_out);
            else
                launch_pdl(blocks, 64, gpu.stream, gemv_gate_up_swiglu_fp4_rm_n1_l1<false>, gate, up, xh, out,
                           x_h2_out);
            return true;
        }
        if (xp && gsum) {
            if (gate.bits == 9) {
                bool blk = (gate.fp8_blk_s != nullptr);
                if (blk != (up.fp8_blk_s != nullptr))
                    return false;
                prepare_x_k16<<<gate.cols / 64, 128, 0, gpu.stream>>>(x, xp, gsum, gate.cols, n);
                int tiles = (gate.rows + 15) / 16;
                if (blk)
                    launch_pdl(tiles, 128, gpu.stream, gemv_gate_up_swiglu_fp8_rm_mma<4, true>, gate, up,
                               (const uint4 *)xp, out, n);
                else
                    launch_pdl(tiles, 128, gpu.stream, gemv_gate_up_swiglu_fp8_rm_mma<4, false>, gate, up,
                               (const uint4 *)xp, out, n);
                return true;
            }
            prepare_x_k16<<<gate.cols / 64, 128, 0, gpu.stream>>>(x, xp, gsum, gate.cols, n);
            int tiles = (gate.rows + 15) / 16;
            if (gate.bits == 10)
                launch_pdl(tiles, 128, gpu.stream, gemv_gate_up_swiglu_fp4_rm_mma<4, true>, gate, up,
                           (const uint4 *)xp, out, n);
            else
                launch_pdl(tiles, 128, gpu.stream, gemv_gate_up_swiglu_fp4_rm_mma<4, false>, gate, up,
                           (const uint4 *)xp, out, n);
            return true;
        }
        return false;
    }
    if (n == 1) {
        if (gate.bits == 16 && !gate.dense && (gate.cols & 7) == 0) {
            gemv_gate_up_swiglu_bf16_n1<<<(gate.rows + 3) / 4, 128, 0, gpu.stream>>>(
                reinterpret_cast<const bf16 *>(gate.packed), reinterpret_cast<const bf16 *>(up.packed), x, out,
                gate.rows, gate.cols);
            return true;
        }
        if (!gate.pw || !up.pw)
            return false;
        int tiles = (gate.rows + 15) / 16;
        if (gate.bits == 9) {
            gemv_gate_up_swiglu_fp8_n1<8><<<tiles, 256, 0, gpu.stream>>>(gate, up, x, out);
            return true;
        }
        if (gate.bits == 5) {
            gemv_gate_up_swiglu_fp4_n1<8, false><<<tiles, 256, 0, gpu.stream>>>(gate, up, x, out);
            return true;
        }
        if (gate.bits == 10) {
            gemv_gate_up_swiglu_fp4_n1<8, true><<<tiles, 256, 0, gpu.stream>>>(gate, up, x, out);
            return true;
        }
        return false;
    }
    if (n <= DraftWidth && gate.pw && up.pw && (gate.bits == 5 || gate.bits == 10) && xp && gsum) {
        prepare_x_k16<<<gate.cols / 64, 128, 0, gpu.stream>>>(x, xp, gsum, gate.cols, n);
        int tiles = (gate.rows + 15) / 16;
        if (gate.bits == 10)
            gemv_gate_up_swiglu_fp4_k16<4, true><<<tiles, 128, 0, gpu.stream>>>(gate, up, xp, out, n);
        else
            gemv_gate_up_swiglu_fp4_k16<4, false><<<tiles, 128, 0, gpu.stream>>>(gate, up, xp, out, n);
        return true;
    }
    return false;
}

// 通用 8K 热词页稀疏 lm_head 单步投影（支持 BF16 / NVFP4 / MXFP4，含零解包行主序；其它格式自动回落全词表）。
inline bool linear_head_pages_n1(Device &gpu, Matrix head, const float *x, const uint8_t *pages, int num_pages,
                                 const u32 *tail, int tail_cnt, float *out, const __half2 *x_h2_ptr = nullptr) {
    if (num_pages <= 0)
        return false;
    int base = num_pages * 8192;
    if (head.bits == 16 && !head.dense && (head.cols & 7) == 0) {
        gemv_head_pages_bf16_n1<<<base / 4, 128, 0, gpu.stream>>>(
            reinterpret_cast<const bf16 *>(head.packed), x, pages, head.cols, head.rows, out);
        if (tail_cnt > 0)
            gemv_head_tail_n1<<<(tail_cnt + 3) / 4, 128, 0, gpu.stream>>>(head, x, tail, tail_cnt, out + base);
        return true;
    }
    if (head.lt_w && (head.bits == 5 || head.bits == 10)) {
        const __half2 *xh = x_h2_ptr;
        if (!xh) {
            __half2 *dst = gpu.scratch_x16.as<__half2>();
            size_t c4 = size_t(head.cols) >> 2;
            launch_pdl((c4 + 255) / 256, 256, gpu.stream, f32_to_h2_scaled4, x, dst, c4);
            xh = dst;
        }
        if (head.bits == 10)
            launch_pdl(base / 4, 64, gpu.stream, gemv_head_pages_fp4_rm_n1_l1<true>, head, xh, pages, out);
        else
            launch_pdl(base / 4, 64, gpu.stream, gemv_head_pages_fp4_rm_n1_l1<false>, head, xh, pages, out);
        if (tail_cnt > 0)
            gemv_head_tail_n1<<<(tail_cnt + 3) / 4, 128, 0, gpu.stream>>>(head, x, tail, tail_cnt, out + base);
        return true;
    }
    if (head.pw && (head.bits == 5 || head.bits == 10)) {
        if (head.bits == 10)
            gemv_head_pages_fp4_n1<8, true><<<base / 16, 256, 0, gpu.stream>>>(head, x, pages, out);
        else
            gemv_head_pages_fp4_n1<8, false><<<base / 16, 256, 0, gpu.stream>>>(head, x, pages, out);
        if (tail_cnt > 0)
            gemv_head_tail_n1<<<(tail_cnt + 3) / 4, 128, 0, gpu.stream>>>(head, x, tail, tail_cnt, out + base);
        return true;
    }
    return false;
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
// As in the CPU greedy scan, ignore NaNs but let an unmasked +inf win:
// the final reduction then reports an invalid maximum instead of a different token.
__global__ void local_best(const float *logits, Winner *winners, u32 a, u32 b) {
    u32 id = blockIdx.x * 256 + threadIdx.x;
    float x = logits[blockIdx.y * Vocab + id];
    auto winner = best({id == a || id == b || isnan(x) ? -INFINITY : x, id});
    if (threadIdx.x == 0)
        winners[blockIdx.y * VocabBlocks + blockIdx.x] = winner;
}

__global__ void local_best_params(const Params *p, const float *logits, Winner *winners) {
    u32 id = blockIdx.x * 256 + threadIdx.x;
    pdl_wait();
    float x = logits[blockIdx.y * Vocab + id];
    auto winner = best({id == p->mask0 || id == p->mask1 || isnan(x) ? -INFINITY : x, id});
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
    auto winner = best({id == bs.mask0 || id == bs.mask1 || isnan(x) ? -INFINITY : x, id});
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
