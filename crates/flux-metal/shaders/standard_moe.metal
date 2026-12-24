#include <metal_stdlib>
using namespace metal;

struct ExpertProjection {
    device const uint *weight;
    device const ushort *scales;
    device const ushort *biases;
    uint bits;
    uint group_size;
    uint fp16;
    uint reserved;
};

struct StandardExpert {
    ExpertProjection gate;
    ExpertProjection up;
    ExpertProjection down;
};

// 一组 SIMD 对应一行，支持最多 256 个专家、16 个路由。Qwen3 可用完整
// softmax 分母；Qwen3.5 对选中的专家重新归一化，共享专家有独立门控。
kernel void standard_moe_route(
    device const float *logits [[buffer(0)]],
    device const float *shared_logits [[buffer(1)]],
    device uint *indices [[buffer(2)]],
    device float *weights [[buffer(3)]],
    constant uint4 &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint slots = p.y + p.z;
    float values[8];
    for (uint i = 0; i < 8; ++i) {
        uint id = lane + 32*i;
        values[i] = id < p.x ? logits[row*p.x + id] : -INFINITY;
    }
    float first = 0, numerator = 0, denominator = 0;
    for (uint rank = 0; rank < p.y; ++rank) {
        float best = values[0];
        uint id = lane;
        for (uint i = 1; i < 8; ++i) {
            if (values[i] > best) {
                best = values[i];
                id = lane + 32*i;
            }
        }
        float peak = simd_max(best);
        uint winner = simd_min(best == peak ? id : p.x);
        if (rank == 0) {
            first = peak;
            if (!p.w) {
                float sum = 0;
                for (uint i = 0; i < 8; ++i) sum += exp(values[i] - first);
                denominator = simd_sum(sum);
            }
        }
        if (lane == rank) {
            indices[row*slots + rank] = min(winner, p.x-1);
            numerator = exp(peak - first);
        }
        if (winner < p.x && lane == winner % 32) values[winner/32] = -INFINITY;
    }
    if (p.w) denominator = simd_sum(numerator);
    if (lane < p.y) weights[row*slots + lane] = numerator / denominator;
    if (p.z && lane == p.y) {
        indices[row*slots + lane] = p.x;
        weights[row*slots + lane] = 1.0f / (1.0f + exp(-shared_logits[row]));
    }
}

inline float expert_float(ushort x, uint fp16) {
    return fp16 ? float(as_type<half>(x)) : as_type<float>(uint(x) << 16);
}

// 只读取当前路由命中的权重，每个 SIMD 组完成一行点积。
inline float expert_dot(device const ExpertProjection &m, device const float *x,
                        uint row, uint width, uint lane) {
    float sum = 0;
    if (m.bits == 16) {
        device const ushort *w = (device const ushort *)m.weight + row*width;
        for (uint k = lane; k < width; k += 32) {
            sum = fma(expert_float(w[k], m.fp16), x[k], sum);
        }
    } else {
        uint per_word = 32 / m.bits;
        uint words = width / per_word;
        uint mask = (1u << m.bits) - 1;
        for (uint i = lane; i < words; i += 32) {
            uint k = i * per_word;
            uint g = (row*width + k) / m.group_size;
            float scale = expert_float(m.scales[g], m.fp16);
            float bias = expert_float(m.biases[g], m.fp16);
            uint packed = m.weight[row*words + i];
            for (uint j = 0; j < per_word; ++j) {
                sum = fma(fma(float(packed & mask), scale, bias), x[k+j], sum);
                packed >>= m.bits;
            }
        }
    }
    return simd_sum(sum);
}

kernel void standard_moe_up(
    device const StandardExpert *experts [[buffer(0)]],
    device const uint *indices [[buffer(1)]],
    device const float *input [[buffer(2)]],
    device float *activated [[buffer(3)]],
    constant uint4 &p [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    uint slot = group.z*p.z + group.y;
    uint col = group.x*4 + sg;
    device const StandardExpert &e = experts[indices[slot]];
    input += group.z*p.x;
    float gate = expert_dot(e.gate, input, col, p.x, lane);
    float up = expert_dot(e.up, input, col, p.x, lane);
    if (lane == 0) activated[slot*p.y + col] = up*gate / (1.0f + exp(-gate));
}

// 在下投影内合并各路专家，避免 rows × top_k × hidden 的中间缓冲区。
kernel void standard_moe_down(
    device const StandardExpert *experts [[buffer(0)]],
    device const uint *indices [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device const float *activated [[buffer(3)]],
    device float *output [[buffer(4)]],
    constant uint4 &p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    uint col = group.x*4 + sg;
    float sum = 0;
    for (uint j = 0; j < p.z; ++j) {
        uint slot = group.y*p.z + j;
        device const StandardExpert &e = experts[indices[slot]];
        float result = expert_dot(e.down, activated + slot*p.y, col, p.y, lane);
        sum = fma(weights[slot], result, sum);
    }
    if (lane == 0) output[group.y*p.x + col] = sum;
}
