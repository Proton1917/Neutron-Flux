#include <metal_stdlib>
using namespace metal;

// 每个 SIMD 组读取同一输出行的连续权重，FP32 累加并归约。
kernel void bf16_mv(device const bfloat *w [[buffer(0)]],
                    device const float *x [[buffer(1)]],
                    device float *out [[buffer(2)]],
                    constant uint2 &shape [[buffer(3)]],
                    uint row [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
    uint n = row * 4 + sg;
    if (n >= shape.x) return;
    device const bfloat4 *weights = (device const bfloat4 *)(w + n * shape.y);
    device const float4 *values = (device const float4 *)x;
    float4 sum = 0;
    for (uint k = lane; k < shape.y / 4; k += 32) {
        sum = fma(float4(weights[k]), values[k], sum);
    }
    float y = simd_sum(dot(sum, float4(1)));
    if (lane == 0) out[n] = y;
}

kernel void bf16_block(device const bfloat *w [[buffer(0)]],
                       device const float *x [[buffer(1)]],
                       device float *out [[buffer(2)]],
                       constant uint4 &p [[buffer(3)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    uint n = group.x * 4 + sg;
    if (n >= p.x) return;
    uint first = p.z + group.y * 8;
    uint count = min(8u, p.w - first);
    device const bfloat4 *weights = (device const bfloat4 *)(w + n * p.y);
    device const float4 *values = (device const float4 *)(x + first * p.y);
    float4 sum[8] = {};
    for (uint k = lane; k < p.y / 4; k += 32) {
        float4 v = float4(weights[k]);
        #pragma unroll
        for (uint t = 0; t < 8; ++t) {
            if (t < count) sum[t] = fma(v, values[t * (p.y / 4) + k], sum[t]);
        }
    }
    for (uint t = 0; t < count; ++t) {
        float y = simd_sum(dot(sum[t], float4(1)));
        if (lane == 0) out[(first + t) * p.x + n] = y;
    }
}

// 每个 SIMD 组把同一组输入片段用于 32 行 BF16 权重。
kernel void bf16_eight(device const bfloat *w [[buffer(0)]],
                       device const float *x [[buffer(1)]],
                       device float *out [[buffer(2)]],
                       constant uint2 &shape [[buffer(3)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    uint m = group.y * 8;
    uint n = group.x * 128 + sg * 32;
    if (n >= shape.x) return;
    simdgroup_float8x8 c[4];
    #pragma unroll
    for (uint j = 0; j < 4; ++j)
        c[j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (uint k = 0; k < shape.y; k += 8) {
        simdgroup_float8x8 a;
        simdgroup_load(a, x + m * shape.y + k, shape.y);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_bfloat8x8 b;
            simdgroup_load(b, w + (n + j * 8) * shape.y + k, shape.y, ulong2(0), true);
            simdgroup_multiply_accumulate(c[j], a, b, c[j]);
        }
    }
    for (uint j = 0; j < 4; ++j)
        simdgroup_store(c[j], out + m * shape.x + n + j * 8, shape.x);
}

// 每个线程组计算 64×64 的完整输出块。
kernel void bf16_mm(device const bfloat *w [[buffer(0)]],
                    device const float *x [[buffer(1)]],
                    device float *out [[buffer(2)]],
                    constant uint2 &shape [[buffer(3)]],
                    uint2 group [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
    uint m = group.y * 64 + (sg / 2) * 32;
    uint n = group.x * 64 + (sg % 2) * 32;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (uint k = 0; k < shape.y; k += 8) {
        simdgroup_float8x8 a[4];
        simdgroup_bfloat8x8 b[4];
        for (uint i = 0; i < 4; ++i) {
            simdgroup_load(a[i], x + (m + i * 8) * shape.y + k, shape.y);
            simdgroup_load(b[i], w + (n + i * 8) * shape.y + k, shape.y, ulong2(0), true);
        }
        for (uint i = 0; i < 4; ++i)
            for (uint j = 0; j < 4; ++j)
                simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], out + (m + i * 8) * shape.x + n + j * 8, shape.x);
}

kernel void read_bandwidth(device const uint4 *src [[buffer(0)]],
                           device uint *dst [[buffer(1)]],
                           uint i [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint4 v = src[i];
    uint total = simd_sum(v.x + v.y + v.z + v.w);
    if (lane == 0) dst[i >> 5] = total;
}
