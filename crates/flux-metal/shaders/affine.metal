#include <metal_stdlib>
using namespace metal;

namespace affine {

// 量化字沿输入维连续排列。每个 SIMD 组把激活向量复用于四个输出通道。
template<uint Bits>
inline void mv(device const uint *w, device const bfloat *scales, device const bfloat *biases,
               device const float *x, device float *y, uint4 p, uint2 g, uint lane, uint sg) {
    constexpr uint pack = 32 / Bits;
    uint first = g.x * 16 + sg * 4;
    if (first >= p.y) return;
    float4 acc = 0;
    for (uint col = lane * pack; col < p.x; col += 32 * pack) {
        device const float4 *in = (device const float4 *)(x + g.y * p.x + col);
        float4 a = in[0], b = Bits == 4 ? in[1] : 0.0f;
        float4 even = float4(a.xz, b.xz);
        float4 odd = float4(a.yw, b.yw);
        float sum = dot(a + b, float4(1));
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            uint at = (first + i) * p.x + col;
            uint word = w[at / pack];
            float v;
            if (Bits == 4) {
                v = dot(float4(as_type<uchar4>(word & 0x0f0f0f0fu)), even)
                  + dot(float4(as_type<uchar4>((word >> 4) & 0x0f0f0f0fu)), odd);
            } else {
                v = dot(float4(as_type<uchar4>(word)), a);
            }
            acc[i] = fma(float(scales[at / p.w]), v, fma(float(biases[at / p.w]), sum, acc[i]));
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) *(device float4 *)(y + g.y * p.y + first) = acc;
}

// W × Xᵀ。相邻两项沿输入维存储在同一个量化字内，解包后直接装入矩阵寄存器。
template<uint Bits, uint Tiles>
inline void mm(device const uint *w, device const bfloat *scales, device const bfloat *biases,
               device const float *x, device float *y, uint4 p, uint2 g, uint lane) {
    constexpr uint pack = 32 / Bits;
    uint r = ((lane & 16) >> 2) + ((lane & 4) >> 1) + ((lane & 2) >> 1);
    uint c = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint base = g.x * 32;
    uint t = g.y * (8 * Tiles);
    simdgroup_float8x8 acc[4][Tiles];
    for (uint j = 0; j < 4; ++j)
        for (uint m = 0; m < Tiles; ++m)
            acc[j][m] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint stride = p.x / p.w;
    for (uint group = 0; group < stride; ++group) {
        float4 scale, bias;
        for (uint j = 0; j < 4; ++j) {
            uint at = (base + j * 8 + r) * stride + group;
            scale[j] = float(scales[at]);
            bias[j] = float(biases[at]);
        }
        for (uint k = group * p.w; k < (group + 1) * p.w; k += 8) {
            simdgroup_float8x8 b[Tiles];
            for (uint m = 0; m < Tiles; ++m) {
                uint row = t + 8 * m;
                if (row + 8 <= p.z) {
                    simdgroup_load(b[m], x + row * p.x + k, p.x, ulong2(0), true);
                } else {
                    for (uint i = 0; i < 2; ++i) {
                        uint id = row + c + i;
                        b[m].thread_elements()[i] = id < p.z ? x[id * p.x + k + r] : 0.0f;
                    }
                }
            }
            for (uint j = 0; j < 4; ++j) {
                uint at = (base + j * 8 + r) * p.x + k + c;
                uint v = w[at / pack] >> ((c % pack) * Bits);
                float2 q = Bits == 4 ? float2(v & 15, (v >> 4) & 15) : float2(v & 255, (v >> 8) & 255);
                float2 weight = fma(q, float2(scale[j]), float2(bias[j]));
                simdgroup_float8x8 a;
                a.thread_elements()[0] = weight.x;
                a.thread_elements()[1] = weight.y;
                for (uint m = 0; m < Tiles; ++m)
                    simdgroup_multiply_accumulate(acc[j][m], a, b[m], acc[j][m]);
            }
        }
    }
    for (uint j = 0; j < 4; ++j) {
        for (uint m = 0; m < Tiles; ++m) {
            uint row = t + m * 8;
            if (row + 8 <= p.z) {
                simdgroup_store(acc[j][m], y + row * p.y + base + j * 8, p.y, ulong2(0), true);
            } else {
                for (uint i = 0; i < 2; ++i) {
                    uint id = row + c + i;
                    if (id < p.z) y[id * p.y + base + j * 8 + r] = acc[j][m].thread_elements()[i];
                }
            }
        }
    }
}
}

template<uint Bits, uint Tiles>
kernel void affine_linear(device const uint *words [[buffer(0)]],
                          device const bfloat *scales [[buffer(1)]],
                          device const bfloat *biases [[buffer(2)]],
                          device const float *x [[buffer(3)]],
                          device float *y [[buffer(4)]],
                          constant uint4 &p [[buffer(5)]],
                          uint2 g [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    if (Tiles == 0)
        affine::mv<Bits>(words,scales,biases,x,y,p,g,lane,sg);
    else
        affine::mm<Bits,(Tiles > 0 ? Tiles : 1)>(words,scales,biases,x,y,p,g,lane);
}

#define AFFINE_IMPL(NAME, BITS, TILES) \
    template [[host_name(NAME)]] kernel void affine_linear<BITS,TILES>( \
        device const uint *,device const bfloat *,device const bfloat *,device const float *, \
        device float *,constant uint4 &,uint2,uint,uint);
AFFINE_IMPL("affine4_mv", 4, 0)
AFFINE_IMPL("affine8_mv", 8, 0)
AFFINE_IMPL("affine4_verify", 4, 1)
AFFINE_IMPL("affine8_verify", 8, 1)

inline float2 affine_pair(uint2 pack, uint index) {
    return float2((pack >> (4 * index)) & 15u);
}

inline float2 affine_pair(uint4 pack, uint index) {
    uint2 halves(pack[index / 4], pack[2 + index / 4]);
    return float2((halves >> (8 * (index % 4))) & 255u);
}

// 每次处理完整的 64 元素仿射组。权重和输入按同一顺序重排，
// 一个通道可连续读 16 个值，在寄存器中完成 8 次矩阵乘加。
template<uint Partitions, uint Tiles, typename Pack>
kernel void affine_rows(device const Pack *words [[buffer(0)]],
                         device const bfloat *scales [[buffer(1)]],
                         device const bfloat *biases [[buffer(2)]],
                         device const float4 *x [[buffer(3)]],
                         device float *out [[buffer(4)]],
                         constant uint4 &shape [[buffer(5)]],
                         uint2 block [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint part [[simdgroup_index_in_threadgroup]]) {
    uint r = ((lane & 16) >> 2) + ((lane & 4) >> 1) + ((lane & 2) >> 1);
    uint c = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint first = block.x * (Tiles * 8) + r;
    uint row = block.y * 8 + c;
    uint groups = shape.x / 64;
    threadgroup float2 partial[Partitions * Tiles * 32];
    simdgroup_float8x8 accum[Tiles];
    for (uint j = 0; j < Tiles; ++j)
        accum[j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (uint g = part; g < groups; g += Partitions) {
        Pack pair[Tiles];
        float scale[Tiles], bias[Tiles];
        #pragma unroll
        for (uint j = 0; j < Tiles; ++j) {
            uint id = (first + 8 * j) * groups + g;
            pair[j] = words[id * 4 + c / 2];
            scale[j] = float(scales[id]);
            bias[j] = float(biases[id]);
        }
        uint index = row * (shape.x / 4) + 16 * g + r * 2;
        float4 a = row < shape.z ? x[index] : float4(0);
        float4 b = row < shape.z ? x[index + 1] : float4(0);
        index += shape.x / 4;
        float4 d = row + 1 < shape.z ? x[index] : float4(0);
        float4 e = row + 1 < shape.z ? x[index + 1] : float4(0);
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            simdgroup_float8x8 in;
            in.thread_elements()[0] = (i < 4 ? a : b)[i % 4];
            in.thread_elements()[1] = (i < 4 ? d : e)[i % 4];
            #pragma unroll
            for (uint j = 0; j < Tiles; ++j) {
                float2 q = affine_pair(pair[j], i);
                float2 f = fma(q, float2(scale[j]), float2(bias[j]));
                simdgroup_float8x8 weight;
                weight.thread_elements()[0] = f.x;
                weight.thread_elements()[1] = f.y;
                simdgroup_multiply_accumulate(accum[j], weight, in, accum[j]);
            }
        }
    }
    if (Partitions > 1) {
        for (uint j = 0; j < Tiles; ++j)
            partial[(part * Tiles + j) * 32 + lane] = float2(accum[j].thread_elements()[0], accum[j].thread_elements()[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (part == 0) {
        for (uint j = 0; j < Tiles; ++j) {
            float2 values(accum[j].thread_elements()[0], accum[j].thread_elements()[1]);
            for (uint s = 1; s < Partitions; ++s)
                values += partial[(s * Tiles + j) * 32 + lane];
            if (row < shape.z) out[row * shape.y + first + 8 * j] = values.x;
            if (row + 1 < shape.z) out[(row + 1) * shape.y + first + 8 * j] = values.y;
        }
    }
}

#define AFFINE_ROWS(NAME, PARTS, TILES, PACK) \
    template [[host_name(NAME)]] kernel void affine_rows<PARTS, TILES, PACK>( \
        device const PACK *,device const bfloat *,device const bfloat *,device const float4 *, \
        device float *,constant uint4 &,uint2,uint,uint);
AFFINE_ROWS("affine4_long", 1, 2, uint2)
AFFINE_ROWS("affine4_short", 2, 2, uint2)
AFFINE_ROWS("affine4_wide_k", 8, 2, uint2)
AFFINE_ROWS("affine4_narrow", 8, 1, uint2)
AFFINE_ROWS("affine8_narrow", 8, 1, uint4)

// 四条残差分支的注入矩阵只有四行。按输入通道并行累加再做线程组归约。
kernel void affine4_injection(device const uint *words [[buffer(0)]],
                              device const bfloat *scales [[buffer(1)]],
                              device const bfloat *biases [[buffer(2)]],
                              device const float4 *x [[buffer(3)]],
                              device float *out [[buffer(4)]],
                              constant uint4 &shape [[buffer(5)]],
                              uint2 block [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[8];
    float4 acc = 0;
    for (uint j = tid; j < shape.x / 8; j += 256) {
        uint i = block.x * (shape.x / 8) + j;
        uint q = words[i];
        float4 low = float4(as_type<uchar4>(q & 0x0f0f0f0fu));
        float4 high = float4(as_type<uchar4>((q >> 4) & 0x0f0f0f0fu));
        uint at = block.y * (shape.x / 4) + j * 2;
        float4 a = x[at], b = x[at+1];
        float scale = float(scales[i/8]), bias = float(biases[i/8]);
        acc = fma(fma(low, scale, bias), float4(a.xz,b.xz), acc);
        acc = fma(fma(high, scale, bias), float4(a.yw,b.yw), acc);
    }
    float value = simd_sum(dot(acc, float4(1)));
    if (lane == 0) sums[sg] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    value = simd_sum(lane < 8 ? sums[lane] : 0.0f);
    if (tid == 0) out[block.y * shape.y + block.x] = value;
}

// 每个线程组展开 32×32 个原始权重，组内每个 SIMD 组负责 16 个输入行。
// 行尾加 4 个元素，避免转置装载时各行访问同一组共享存储单元。
template<uint Bits, uint Groups>
[[max_total_threads_per_threadgroup(Groups * 32)]]
kernel void affine_mm(device const uint *words [[buffer(0)]],
                      device const bfloat *scales [[buffer(1)]],
                      device const bfloat *biases [[buffer(2)]],
                      device const float *x [[buffer(3)]],
                      device float *out [[buffer(4)]],
                      constant uint *shape [[buffer(5)]],
                      uint2 block [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint pitch = 36;
    threadgroup float weights[32 * pitch];
    uint n = block.x * 32;
    uint m = (block.y * Groups + sg) * 16;
    uint cols = shape[0], inputs = shape[1], group = shape[2];
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (uint base = 0; base < inputs; base += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint id = tid; id < 128; id += 32 * Groups) {
            uint row = id / 4, col = id % 4 * 8;
            uint at = (n + row) * inputs + base + col;
            float scale = float(scales[at / group]), bias = float(biases[at / group]);
            float4 lo, hi;
            if (Bits == 4) {
                uint word = words[at / 8];
                uint4 shifts = uint4(0, 4, 8, 12);
                lo = float4((uint4(word) >> shifts) & 15u);
                hi = float4((uint4(word >> 16) >> shifts) & 15u);
            } else {
                lo = float4(as_type<uchar4>(words[at / 4]));
                hi = float4(as_type<uchar4>(words[at / 4 + 1]));
            }
            threadgroup float4 *dst = (threadgroup float4 *)(weights + row * pitch + col);
            dst[0] = fma(lo, scale, bias);
            dst[1] = fma(hi, scale, bias);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k = 0; k < 32; k += 8) {
            simdgroup_float8x8 a[2];
            for (uint i = 0; i < 2; ++i)
                simdgroup_load(a[i], x + (m + 8 * i) * inputs + base + k, inputs);
            for (uint j = 0; j < 4; ++j) {
                simdgroup_float8x8 b;
                simdgroup_load(b, weights + 8 * j * pitch + k, pitch, ulong2(0), true);
                for (uint i = 0; i < 2; ++i)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b, acc[i][j]);
            }
        }
    }
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], out + (m + 8 * i) * cols + n + j * 8, cols);
}

#define AFFINE_MM(NAME, BITS, GROUPS) \
    template [[host_name(NAME)]] kernel void affine_mm<BITS, GROUPS>( \
        device const uint *,device const bfloat *,device const bfloat *,device const float *, \
        device float *,constant uint *,uint2,uint,uint);
AFFINE_MM("affine4_mm64", 4, 4)
AFFINE_MM("affine4_mm32", 4, 2)
AFFINE_MM("affine8_mm64", 8, 4)
AFFINE_MM("affine8_mm32", 8, 2)
