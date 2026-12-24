#include <metal_stdlib>
using namespace metal;

kernel void standard_embed(device const bfloat *table [[buffer(0)]],
                           device const uint *ids [[buffer(1)]],
                           device float *out [[buffer(2)]],
                           constant uint &width [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    for (uint c = tid; c < width; c += 256)
        out[row * width + c] = float(table[ids[row] * width + c]);
}

kernel void standard_norm(device const float *x [[buffer(0)]],
                          device const float *weight [[buffer(1)]],
                          device float *out [[buffer(2)]],
                          constant uint *p [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[8];
    uint base = row * p[0];
    float sum = 0;
    for (uint i = tid; i < p[0]; i += 256) {
        float v = x[base + i];
        sum = fma(v, v, sum);
    }
    sum = simd_sum(sum);
    if (lane == 0) sums[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(simd_sum(lane < 8 ? sums[lane] : 0.f) / float(p[0]) + as_type<float>(p[1]));
    for (uint i = tid; i < p[0]; i += 256)
        out[base + i] = x[base + i] * inv * (weight[i] + float(p[2]));
}
