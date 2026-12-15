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

// 乘以精确的 2 次幂 64.0f 抬高尾数残差，避免 |x|<0.05 时双段 FP16 低半段跌入非规格化区间丢失有效位。
constexpr float F16PackScale = 64.f;
constexpr float F16InvPackScale = 1.f / 64.f;

__device__ __forceinline__ uint4 split_f16_pair(float2 v0, float2 v1) {
    float2 s0 = make_float2(v0.x * F16PackScale, v0.y * F16PackScale);
    float2 s1 = make_float2(v1.x * F16PackScale, v1.y * F16PackScale);
    __half2 h0 = __float22half2_rn(s0), h1 = __float22half2_rn(s1);
    float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    __half2 l0 = __float22half2_rn(make_float2(s0.x - f0.x, s0.y - f0.y));
    __half2 l1 = __float22half2_rn(make_float2(s1.x - f1.x, s1.y - f1.y));
    return make_uint4(*reinterpret_cast<const u32 *>(&h0), *reinterpret_cast<const u32 *>(&h1),
                      *reinterpret_cast<const u32 *>(&l0), *reinterpret_cast<const u32 *>(&l1));
}

__device__ __forceinline__ uint4 split_f16_pair_raw(float2 v0, float2 v1) {
    __half2 h0 = __float22half2_rn(v0), h1 = __float22half2_rn(v1);
    float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    __half2 l0 = __float22half2_rn(make_float2(v0.x - f0.x, v0.y - f0.y));
    __half2 l1 = __float22half2_rn(make_float2(v1.x - f1.x, v1.y - f1.y));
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

// 加载时将 G64 4-bit 权重重排为 m16n8k16 交错半字块（每 lane 一次 uint4 128-bit 读入），保留原量化精度。
__global__ void pack_tile_4bit_k16(const u32 *src_w, const bf16 *src_s, const bf16 *src_b, uint4 *dst_w,
                                   uint2 *dst_sb, int total_rows, int cols) {
    int k_groups = cols >> 6;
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
        bf16 sl = r_lo < total_rows ? src_s[size_t(r_lo) * k_groups + g] : bf16(0.f);
        bf16 bl = r_lo < total_rows ? src_b[size_t(r_lo) * k_groups + g] : bf16(0.f);
        bf16 sh = r_hi < total_rows ? src_s[size_t(r_hi) * k_groups + g] : bf16(0.f);
        bf16 bh = r_hi < total_rows ? src_b[size_t(r_hi) * k_groups + g] : bf16(0.f);
        __nv_bfloat162 lp = __halves2bfloat162(sl, bl);
        __nv_bfloat162 hp = __halves2bfloat162(sh, bh);
        dst_sb[ti * 8 + gid] =
            make_uint2(*reinterpret_cast<const u32 *>(&lp), *reinterpret_cast<const u32 *>(&hp));
    }
}

// 加载时将 G64/G128 8-bit 权重重排为 m16n8k16 块（每 lane 两次 uint4 读入，0..255 在 FP16 中精确表示）。
__global__ void pack_tile_8bit_k16(const u32 *src_w, const bf16 *src_s, const bf16 *src_b, uint4 *dst_w,
                                   uint2 *dst_sb, int total_rows, int cols, int group) {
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
        bf16 sl = r_lo < total_rows ? src_s[size_t(r_lo) * sb_cols + sb_g] : bf16(0.f);
        bf16 bl = r_lo < total_rows ? src_b[size_t(r_lo) * sb_cols + sb_g] : bf16(0.f);
        bf16 sh = r_hi < total_rows ? src_s[size_t(r_hi) * sb_cols + sb_g] : bf16(0.f);
        bf16 bh = r_hi < total_rows ? src_b[size_t(r_hi) * sb_cols + sb_g] : bf16(0.f);
        __nv_bfloat162 lp = __halves2bfloat162(sl, bl);
        __nv_bfloat162 hp = __halves2bfloat162(sh, bh);
        dst_sb[ti * 8 + gid] =
            make_uint2(*reinterpret_cast<const u32 *>(&lp), *reinterpret_cast<const u32 *>(&hp));
    }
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

    Matrix pack_mma(Matrix m, int experts) {
        int total_rows = experts * m.rows;
        int tiles = (total_rows + 15) / 16;
        int k_groups = m.cols / 64;
        size_t w_units = size_t(tiles) * k_groups * (m.bits == 8 ? 64 : 32);
        expanded.push_back(std::make_unique<Buffer>(w_units * sizeof(uint4)));
        uint4 *dst_w = expanded.back()->as<uint4>();
        expanded.push_back(std::make_unique<Buffer>(size_t(tiles) * k_groups * 8 * sizeof(uint2)));
        uint2 *dst_sb = expanded.back()->as<uint2>();
        if (m.bits == 4) {
            pack_tile_4bit_k16<<<dim3(tiles, k_groups), 32>>>(m.packed, m.scale, m.bias, dst_w, dst_sb,
                                                              total_rows, m.cols);
        } else {
            pack_tile_8bit_k16<<<dim3(tiles, k_groups), 32>>>(m.packed, m.scale, m.bias, dst_w, dst_sb,
                                                              total_rows, m.cols, m.group);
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
        }
        release_queue.clear();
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
        if (expand && experts == 1)
            m = expand_dense(m);
        if (pack && ((m.bits == 4 && m.group == 64) || (m.bits == 8 && (m.group == 64 || m.group == 128))) &&
            (m.cols % 64 == 0)) {
            m = pack_mma(m, experts);
            if (!keep_raw && experts > 1)
                release_queue.push_back(stem);
        }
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
    float2 lo_sb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb.x));
    float2 hi_sb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb.y));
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
    const uint4 *w_tile = pw + size_t(w_tile_m) * k_groups * (Bits == 8 ? 64 : 32);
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

inline void linear(Device &gpu, Matrix w, const float *x, float *out, int count, uint4 *xp = nullptr,
                   float4 *gsum = nullptr, bool x_ready = false, bool stream_w = false) {
    if (count > DraftWidth && w.dense) {
        const float alpha = 1, beta = 0;
        check(cublasSgemm(gpu.blas.value, CUBLAS_OP_T, CUBLAS_OP_N, w.rows, count, w.cols, &alpha,
                          w.dense, w.cols, x, w.cols, &beta, out, w.rows));
    } else if (count <= DraftWidth && w.pw && xp && gsum && w.rows >= 512) {
        if (!x_ready)
            prepare_x_k16<<<w.cols / 64, 128, 0, gpu.stream>>>(x, xp, gsum, w.cols, count);
        int tiles = (w.rows + 15) / 16;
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
    if (n <= DraftWidth && bits != 16 && bits == b.w.bits && bits == c.w.bits && bits == d.w.bits) {
        int i = a.blocks(), j = i + b.blocks(), k = j + c.blocks();
        dim3 grid(n, k + d.blocks());
        if (bits == 4)
            project_four<4><<<grid, 256, 0, gpu.stream>>>(x, a, b, c, d, i, j, k);
        else
            project_four<8><<<grid, 256, 0, gpu.stream>>>(x, a, b, c, d, i, j, k);
    } else {
        for (auto &p : {a, b, c, d})
            linear(gpu, p.w, x, p.out, n, xp, gsum, x_ready);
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

__global__ void inject(float *streams, const float *x, const float *gate) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int b = blockIdx.y;
    int index = b * Hidden + i;
    streams[index] += 2.f * sigmoid(gate[b] * 0.25f) * x[(b / 4) * Hidden + i];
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
        if (n <= DraftWidth && (!gain || down.bits == gains.bits) && down.bits != 16) {
            dim3 grid(n, gain ? 260 : 256);
            if (down.bits == 4)
                mixer_input<4><<<grid, 256, 0, gpu.stream>>>(down, gains, norm, low, gain);
            else
                mixer_input<8><<<grid, 256, 0, gpu.stream>>>(down, gains, norm, low, gain);
        } else {
            linear(gpu, down, norm, low, n);
            if (gain)
                linear(gpu, gains, norm, gain, n);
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
        inject<<<dim3(Hidden / 256, n * 4), 256, 0, gpu.stream>>>(streams, block, gain);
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
}
