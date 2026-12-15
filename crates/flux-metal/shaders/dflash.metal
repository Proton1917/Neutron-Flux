#include <metal_stdlib>
using namespace metal;

constant uint DF_HIDDEN = 2048;
constant uint DF_HEADS = 16;
constant uint DF_KV_HEADS = 2;
constant uint DF_HEAD = 128;
constant uint DF_KV = DF_KV_HEADS * DF_HEAD;
constant uint DF_WINDOW = 2048;
constant uint DF_PART = 64;
constant uint DF_PART_STRIDE = DF_HEAD + 4;
constant uint DF_GROUP = 16;
constant uint DF_CONV_GROUPS = DF_HIDDEN / DF_GROUP;
constant uint DF_CONV_COEFFICIENTS = 4 * DF_CONV_GROUPS;
constant uint DF_RANK = 256;
constant uint DF_TOPK = 16;
constant uint DF_PROPOSALS = 7;
constant uint DF_TOPK_TILE = 256;
constant float DF_EPS = 1e-6f;

inline float df_bf16(float x) {
    return float(bfloat(x));
}

inline float4 df_bf16(float4 x) {
    return float4(bfloat4(x));
}

kernel void dflash_round_features(device const float *features [[buffer(0)]],
                                  device float *output [[buffer(1)]],
                                  constant uint &count [[buffer(2)]],
                                  uint i [[thread_position_in_grid]]) {
    output[i] = i < count ? df_bf16(features[i]) : 0.0f;
}

kernel void dflash_embed(device const bfloat *embedding [[buffer(0)]],
                         device float *output [[buffer(1)]],
                         uint2 i [[thread_position_in_grid]]) {
    uint token = min(i.y, 1u);
    output[i.y * DF_HIDDEN + i.x] = float(embedding[token * DF_HIDDEN + i.x]);
}

inline float df_rms_scale(float sum, threadgroup float *sums, uint wave, uint lane) {
    float partial = simd_sum(sum);
    if (lane == 0) sums[wave] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return rsqrt((sums[0] + sums[1] + sums[2] + sums[3]) / float(DF_HIDDEN) + DF_EPS);
}

kernel void dflash_rms(device const float *input [[buffer(0)]],
                       device const bfloat *weights [[buffer(1)]],
                       device float *output [[buffer(2)]],
                       uint row [[threadgroup_position_in_grid]],
                       uint thread_id [[thread_position_in_threadgroup]],
                       uint wave [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sums[4];
    float values[16];
    float sum = 0.0f;
    for (uint i = 0; i < 16; ++i) {
        uint column = thread_id + 128 * i;
        float value = df_bf16(input[row * DF_HIDDEN + column]);
        values[i] = value;
        sum = fma(value, value, sum);
    }
    float scale = df_rms_scale(sum, sums, wave, lane);
    for (uint i = 0; i < 16; ++i) {
        uint column = thread_id + 128 * i;
        output[row * DF_HIDDEN + column] = df_bf16(values[i] * scale * float(weights[column]));
    }
}

inline float df_convolve(device const float *input, device const float *coefficients,
                         device const bfloat *base, uint row, uint column, uint side) {
    uint delta = row * DF_CONV_COEFFICIENTS + side * 2 * DF_CONV_GROUPS + column / DF_GROUP;
    uint base_index = side * 2 * DF_HIDDEN + column;
    uint index = row * DF_HIDDEN + column;
    float current = df_bf16(input[index]);
    float weight = float(base[base_index]) + df_bf16(coefficients[delta]);
    float value = current * weight;
    if (row != 0) {
        float previous = df_bf16(input[index - DF_HIDDEN]);
        float previous_weight = float(base[base_index + DF_HIDDEN]) + df_bf16(coefficients[delta + DF_CONV_GROUPS]);
        value = fma(previous, previous_weight, value);
    }
    return df_bf16(value);
}

kernel void dflash_conv_input(device const float *input [[buffer(0)]],
                              device const float *coefficients [[buffer(1)]],
                              device const bfloat *base [[buffer(2)]],
                              device float *output [[buffer(3)]],
                              uint2 i [[thread_position_in_grid]]) {
    output[i.y * DF_HIDDEN + i.x] = df_convolve(input, coefficients, base, i.y, i.x, 0);
}

kernel void dflash_conv_add_rms(device const float *input [[buffer(0)]],
                                device const float *coefficients [[buffer(1)]],
                                device const bfloat *base [[buffer(2)]],
                                device float *residual [[buffer(3)]],
                                device const bfloat *norm [[buffer(4)]],
                                device float *output [[buffer(5)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint thread_id [[thread_position_in_threadgroup]],
                                uint wave [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sums[4];
    float values[16];
    float sum = 0.0f;
    for (uint i = 0; i < 16; ++i) {
        uint column = thread_id + 128 * i;
        uint index = row * DF_HIDDEN + column;
        float value = residual[index] + df_convolve(input, coefficients, base, row, column, 1);
        residual[index] = df_bf16(value);
        values[i] = value;
        sum = fma(value, value, sum);
    }
    float scale = df_rms_scale(sum, sums, wave, lane);
    for (uint i = 0; i < 16; ++i) {
        uint column = thread_id + 128 * i;
        output[row * DF_HIDDEN + column] = df_bf16(values[i] * scale * float(norm[column]));
    }
}

kernel void dflash_swiglu(device float *gate [[buffer(0)]],
                          device const float *up [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    float x = df_bf16(gate[i]);
    gate[i] = df_bf16(x / (1.0f + exp(-x)) * df_bf16(up[i]));
}

kernel void dflash_rope(device const float *frequencies [[buffer(0)]],
                        device float2 *table [[buffer(1)]],
                        constant uint &position [[buffer(2)]],
                        uint2 i [[thread_position_in_grid]]) {
    float angle = float(position + i.y) * frequencies[i.x];
    table[i.y * (DF_HEAD / 2) + i.x] = float2(precise::cos(angle), precise::sin(angle));
}

kernel void dflash_norm_rope(device const float *input [[buffer(0)]],
                             device const bfloat *weights [[buffer(1)]],
                             device const float2 *rope [[buffer(2)]],
                             device bfloat *output [[buffer(3)]],
                             constant uint *params [[buffer(4)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint heads = params[0];
    uint row = group.y;
    uint head = group.x;
    uint from = (row * heads + head) * DF_HEAD;
    uint destination_row = (params[1] + row) & params[2];
    uint to = (destination_row * heads + head) * DF_HEAD;
    float4 values = df_bf16(float4(input[from + lane], input[from + lane + 32],
                                    input[from + lane + 64], input[from + lane + 96]));
    float scale = rsqrt(simd_sum(dot(values, values)) / float(DF_HEAD) + DF_EPS);
    float4 norm = float4(weights[lane], weights[lane + 32], weights[lane + 64], weights[lane + 96]);
    values = df_bf16(values * scale * norm);
    float2 cs0 = rope[row * (DF_HEAD / 2) + lane];
    float2 cs1 = rope[row * (DF_HEAD / 2) + lane + 32];
    output[to + lane] = bfloat(values.x * cs0.x - values.z * cs0.y);
    output[to + lane + 32] = bfloat(values.y * cs1.x - values.w * cs1.y);
    output[to + lane + 64] = bfloat(values.z * cs0.x + values.x * cs0.y);
    output[to + lane + 96] = bfloat(values.w * cs1.x + values.y * cs1.y);
}

kernel void dflash_store_value(device const float *input [[buffer(0)]],
                               device bfloat *value [[buffer(1)]],
                               constant uint2 &params [[buffer(2)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint column [[thread_position_in_threadgroup]]) {
    value[((params.x + row) & params.y) * DF_KV + column] = bfloat(input[row * DF_KV + column]);
}

kernel void dflash_attend_parts(device const bfloat4 *query [[buffer(0)]],
                                device const bfloat4 *prefix_key [[buffer(1)]],
                                device const bfloat4 *prefix_value [[buffer(2)]],
                                device const bfloat4 *block_key [[buffer(3)]],
                                device const bfloat4 *block_value [[buffer(4)]],
                                device float *partials [[buffer(5)]],
                                constant uint *params [[buffer(6)]],
                                uint3 g [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint head = g.x;
    uint row = g.y;
    uint count = min(DF_WINDOW, params[1] + row + 1);
    uint last = params[0] + row + 1;
    uint begin = last - count + g.z * DF_PART;
    uint end = min(last, begin + DF_PART);
    uint kv_head = head / (DF_HEADS / DF_KV_HEADS);
    uint column = kv_head * (DF_HEAD / 4) + lane;
    float4 q = float4(query[(row * DF_HEADS + head) * (DF_HEAD / 4) + lane]);

    // 每个片段维护独立的 softmax 最大值、分母和未归一化向量。
    float maximum = -INFINITY;
    float denominator = 0.0f;
    float4 numerator = 0.0f;
    for (uint position = begin; position < end; ++position) {
        bool verified = position < params[0];
        uint index = verified ? position & (DF_WINDOW - 1) : position - params[0];
        uint offset = index * (DF_KV / 4) + column;
        float4 k = float4(verified ? prefix_key[offset] : block_key[offset]);
        float4 v = float4(verified ? prefix_value[offset] : block_value[offset]);
        float score = simd_sum(dot(q, k)) * 0.08838834764831845f;
        float next_maximum = max(score, maximum);
        float previous_scale = exp(maximum - next_maximum);
        float current_scale = exp(score - next_maximum);
        numerator = fma(numerator, previous_scale, v * current_scale);
        denominator = fma(denominator, previous_scale, current_scale);
        maximum = next_maximum;
    }
    device float *out = partials + ((row * DF_HEADS + head) * params[2] + g.z) * DF_PART_STRIDE;
    reinterpret_cast<device float4 *>(out)[lane] = numerator;
    if (lane == 0) {
        out[DF_HEAD] = maximum;
        out[DF_HEAD + 1] = denominator;
    }
}

kernel void dflash_attend_merge(device const float *partials [[buffer(0)]],
                                device float4 *output [[buffer(1)]],
                                constant uint *params [[buffer(2)]],
                                uint2 g [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint count = min(DF_WINDOW, params[1] + g.y + 1);
    uint parts = (count + DF_PART - 1) / DF_PART;
    uint head_index = g.y * DF_HEADS + g.x;
    device const float *in = partials + head_index * params[2] * DF_PART_STRIDE;
    float maximum = in[DF_HEAD];
    for (uint i = 1; i < parts; ++i) {
        maximum = max(maximum, in[i * DF_PART_STRIDE + DF_HEAD]);
    }
    float4 numerator = 0.0f;
    float denominator = 0.0f;
    for (uint i = 0; i < parts; ++i) {
        device const float *part = in + i * DF_PART_STRIDE;
        float weight = exp(part[DF_HEAD] - maximum);
        numerator = fma(reinterpret_cast<device const float4 *>(part)[lane], weight, numerator);
        denominator = fma(part[DF_HEAD + 1], weight, denominator);
    }
    output[head_index * (DF_HEAD / 4) + lane] = df_bf16(numerator / denominator);
}

struct DFlashCandidate {
    float score;
    uint token;
};

inline void df_topk(thread DFlashCandidate *local, device DFlashCandidate *output, uint lane) {
    for (uint rank = 0; rank < DF_TOPK; ++rank) {
        DFlashCandidate best = {-INFINITY, UINT_MAX};
        uint selected = 0;
        for (uint i = 0; i < DF_TOPK_TILE / 32; ++i) {
            if (local[i].score > best.score || (local[i].score == best.score && local[i].token < best.token)) {
                best = local[i];
                selected = i;
            }
        }
        float score = simd_max(best.score);
        uint token = simd_min(best.score == score ? best.token : UINT_MAX);
        if (lane == 0) output[rank] = DFlashCandidate{score, token};
        if (best.token == token) local[selected] = DFlashCandidate{-INFINITY, UINT_MAX};
    }
}

kernel void dflash_topk_logits(device const float *logits [[buffer(0)]],
                               device DFlashCandidate *output [[buffer(1)]],
                               constant uint &vocabulary [[buffer(2)]],
                               uint2 g [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    DFlashCandidate local[DF_TOPK_TILE / 32];
    for (uint i = 0; i < DF_TOPK_TILE / 32; ++i) {
        uint token = g.x * DF_TOPK_TILE + i * 32 + lane;
        local[i] = token < vocabulary ? DFlashCandidate{df_bf16(logits[g.y * vocabulary + token]), token}
                                    : DFlashCandidate{-INFINITY, UINT_MAX};
    }
    uint tiles = (vocabulary + DF_TOPK_TILE - 1) / DF_TOPK_TILE;
    df_topk(local, output + (g.y * tiles + g.x) * DF_TOPK, lane);
}

kernel void dflash_topk_merge(device const DFlashCandidate *input [[buffer(0)]],
                              device DFlashCandidate *output [[buffer(1)]],
                              constant uint2 &shape [[buffer(2)]],
                              uint2 g [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    DFlashCandidate local[DF_TOPK_TILE / 32];
    for (uint i = 0; i < DF_TOPK_TILE / 32; ++i) {
        uint column = g.x * DF_TOPK_TILE + i * 32 + lane;
        local[i] = column < shape.x ? input[g.y * shape.x + column] : DFlashCandidate{-INFINITY, UINT_MAX};
    }
    df_topk(local, output + (g.y * shape.y + g.x) * DF_TOPK, lane);
}

kernel void dflash_score_edges(device const DFlashCandidate *candidate [[buffer(0)]],
                               device const float4 *hidden [[buffer(1)]],
                               device const bfloat4 *predecessor [[buffer(2)]],
                               device const bfloat4 *successor [[buffer(3)]],
                               device float *edges [[buffer(4)]],
                               constant uint &anchor [[buffer(5)]],
                               uint3 g [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint wave [[simdgroup_index_in_threadgroup]]) {
    uint slot = g.z;
    if (slot == 0 && g.y != 0) return;
    uint c = g.x * 4 + wave;
    DFlashCandidate next = candidate[slot * DF_TOPK + c];
    uint prev = slot == 0 ? anchor : candidate[(slot - 1) * DF_TOPK + g.y].token;
    float4 sum = 0.0f;
    for (uint i = lane; i < DF_RANK / 4; i += 32) {
        float4 left = float4(predecessor[prev * (DF_RANK / 4) + i]);
        float4 right = float4(successor[next.token * (DF_RANK / 4) + i]);
        float4 projected = df_bf16(hidden[slot * (DF_RANK / 4) + i]);
        sum = fma(df_bf16(left * projected), right, sum);
    }
    float score = df_bf16(simd_sum(dot(sum, float4(1))));
    if (lane == 0) edges[(slot * DF_TOPK + g.y) * DF_TOPK + c] = next.score + score;
}

struct DFlashPick {
    uint token;
    float confidence;
};

kernel void dflash_walk_selector(device const DFlashCandidate *candidates [[buffer(0)]],
                                  device const float *edges [[buffer(1)]],
                                  device DFlashPick *picks [[buffer(2)]],
                                  device float *probabilities [[buffer(3)]],
                                  constant float *sampling [[buffer(4)]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint previous = 0;
    float temperature = sampling[0];
    float confidence = 1.0f;
    for (uint slot = 0; slot < DF_PROPOSALS; ++slot) {
        uint offset = (slot * DF_TOPK + previous) * DF_TOPK;
        float score = lane < DF_TOPK ? edges[offset + lane] : -INFINITY;
        float maximum = simd_max(score);
        float probability;
        if (temperature == 0.0f) {
            previous = simd_min(score == maximum ? lane : UINT_MAX);
            probability = lane == previous ? 1.0f : 0.0f;
            confidence /= simd_sum(exp(score - maximum));
        } else {
            float weight = exp((score - maximum) / max(temperature, 1e-5f));
            probability = weight / simd_sum(weight);
            float cdf = simd_prefix_inclusive_sum(probability);
            uint crossed = simd_min(lane < DF_TOPK && cdf > sampling[slot + 1] ? lane : UINT_MAX);
            previous = min(crossed, DF_TOPK - 1);
        }
        if (lane < DF_TOPK) probabilities[slot * DF_TOPK + lane] = probability;
        if (lane == 0) picks[slot] = DFlashPick{candidates[slot * DF_TOPK + previous].token, confidence};
    }
}
