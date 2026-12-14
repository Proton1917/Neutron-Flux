#include <metal_stdlib>
using namespace metal;

struct Best {
    float score;
    uint token;
};

inline Best higher(Best a, Best b) {
    return b.score > a.score || (b.score == a.score && b.token < a.token) ? b : a;
}

inline Best reduce_best(Best value) {
    float score = simd_max(value.score);
    uint token = simd_min(value.score == score ? value.token : UINT_MAX);
    return {score, token};
}

kernel void greedy_tiles(device const float *logits [[buffer(0)]],
                         device Best *tiles [[buffer(1)]],
                         constant uint4 &params [[buffer(2)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup Best partial[8];
    Best best = {-INFINITY, UINT_MAX};
    uint first = group.x * 2048;
    for (uint token = first + tid; token < min(first + 2048, params.x); token += 256) {
        if (token != params.z && token != params.w)
            best = higher(best, Best{logits[group.y * params.x + token], token});
    }
    best = reduce_best(best);
    if (lane == 0) partial[sg] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        best = reduce_best(lane < 8 ? partial[lane] : Best{-INFINITY, UINT_MAX});
        if (lane == 0) tiles[group.y * params.y + group.x] = best;
    }
}

kernel void greedy_tokens(device const Best *tiles [[buffer(0)]],
                          device uint *tokens [[buffer(1)]],
                          constant uint &count [[buffer(2)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    Best best = {-INFINITY, UINT_MAX};
    for (uint i = lane; i < count; i += 32)
        best = higher(best, tiles[row * count + i]);
    best = reduce_best(best);
    if (lane == 0) tokens[row] = isfinite(best.score) ? best.token : UINT_MAX;
}

// 对应首选 token 的未归一化权重为 1。分块计算分母，给递归草稿估计继续预测的收益。
kernel void draft_mass(device const float *logits [[buffer(0)]],
                       device const uint *token [[buffer(1)]],
                       device float *mass [[buffer(2)]],
                       constant uint &vocab [[buffer(3)]],
                       uint group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    float peak = logits[min(token[0], vocab - 1)];
    float sum = 0;
    uint first = 2048 * group;
    for (uint i = first + tid; i < min(first + 2048, vocab); i += 256)
        sum += exp(logits[i] - peak);
    sum = simd_sum(sum);
    if (lane == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        sum = simd_sum(lane < 8 ? part[lane] : 0.0f);
        if (lane == 0) mass[group] = sum;
    }
}
