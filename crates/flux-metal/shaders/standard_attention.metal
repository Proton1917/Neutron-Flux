#include <metal_stdlib>
using namespace metal;

namespace standard_attention {
// 共享 llama::Attention 的九个字段，BF16 KV 页按位置、层、K/V、头排列。
struct Layout {
    uint position, layer, layers, page_tokens;
    uint heads, kv_heads, dim, quantized;
    float theta;
};
struct Params {
    Layout layout;
    uint rotary_dim;
    float eps;
    uint zero_centered, gated, bias, norm;
};

inline device bfloat *row(device const ulong *pages, constant Layout &p, uint t) {
    device bfloat *base = reinterpret_cast<device bfloat *>(pages[t / p.page_tokens]);
    return base + ulong((t % p.page_tokens) * p.layers + p.layer) * 2 * p.kv_heads * p.dim;
}
}

// 每个线程组处理一个 Q 或 KV 头。按头分离交错的 [Q, gate]，只对 Q/K 做归一化与 RoPE。
kernel void standard_prepare_qkv(
    device const float *raw [[buffer(0)]],
    device const float *key [[buffer(1)]],
    device const float *value [[buffer(2)]],
    device float *query [[buffer(3)]],
    device const ulong *pages [[buffer(4)]],
    device const float *qb [[buffer(5)]],
    device const float *kb [[buffer(6)]],
    device const float *vb [[buffer(7)]],
    device const float *qn [[buffer(8)]],
    device const float *kn [[buffer(9)]],
    constant standard_attention::Params &p [[buffer(10)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float components[256];
    threadgroup float sums[8];
    const uint dim = p.layout.dim;
    const uint pos = p.layout.position + g.y;
    const bool is_q = g.x < p.layout.heads;
    const uint h = is_q ? g.x : g.x - p.layout.heads;
    const uint stride = (is_q ? p.layout.heads : p.layout.kv_heads) * dim;
    const uint pitch = is_q && p.gated ? dim * 2 : dim;
    const uint offset = h * pitch + d;
    const uint src = g.y * (is_q ? p.layout.heads : p.layout.kv_heads) * pitch + offset;
    float x = is_q ? raw[src] : key[src];
    if (p.bias) x += is_q ? qb[offset] : kb[offset];
    if (p.norm) {
        float part = simd_sum(x * x);
        if (lane == 0) sums[sg] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum = simd_sum(lane < dim / 32 ? sums[lane] : 0.0f);
        float gain = is_q ? qn[d] : kn[d];
        x *= rsqrt(sum / float(dim) + p.eps) * (gain + float(p.zero_centered));
    }
    components[d] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < p.rotary_dim) {
        uint pairs = p.rotary_dim / 2;
        uint i = d % pairs;
        float angle = float(pos) / precise::pow(p.layout.theta, float(i) / float(pairs));
        float c = precise::cos(angle), s = precise::sin(angle);
        float a = components[i], b = components[i + pairs];
        x = d < pairs ? a * c - b * s : b * c + a * s;
    }
    if (is_q) {
        query[g.y * stride + h * dim + d] = x;
    } else {
        device bfloat *cache = standard_attention::row(pages, p.layout, pos);
        cache[offset] = bfloat(x);
        cache[stride + offset] = bfloat(value[src] + (p.bias ? vb[offset] : 0.0f));
    }
}

kernel void standard_attention_gate(
    device const float *raw [[buffer(0)]],
    device const float *qb [[buffer(1)]],
    device float *context [[buffer(2)]],
    constant standard_attention::Params &p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    uint dim = p.layout.dim;
    uint i = g.y * p.layout.heads + g.x;
    float gate = raw[(2 * i + 1) * dim + d];
    if (p.bias) gate += qb[(2 * g.x + 1) * dim + d];
    context[i * dim + d] *= 1.0f / (1.0f + exp(-gate));
}

// 256 维头由每个 SIMD lane 累加两个 float4。各组在线维护局部最大值和归一化分母。
kernel void standard_gqa256(
    device const float4 *query [[buffer(0)]],
    device const ulong *pages [[buffer(1)]],
    device float4 *output [[buffer(2)]],
    constant standard_attention::Layout &p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float4 partial[8 * 64];
    threadgroup float2 stats[8];
    const uint idx = (g.y * p.heads + g.x) * 64 + lane;
    const uint head = g.x / (p.heads / p.kv_heads);
    const uint last = p.position + g.y;
    float4 q0 = query[idx] / 16.0f, q1 = query[idx + 32] / 16.0f;
    float4 a = 0, b = 0;
    float peak = -INFINITY, mass = 0;
    for (uint t = sg; t <= last; t += 8) {
        device const bfloat4 *k = (device const bfloat4 *)standard_attention::row(pages, p, t)
                                  + head * 64 + lane;
        device const bfloat4 *v = k + p.kv_heads * 64;
        float score = simd_sum(dot(q0, float4(k[0])) + dot(q1, float4(k[32])));
        float next = max(peak, score);
        float old = exp(peak - next), w = exp(score - next);
        a = fma(a, old, float4(v[0]) * w);
        b = fma(b, old, float4(v[32]) * w);
        mass = fma(mass, old, w);
        peak = next;
    }
    partial[sg * 64 + lane] = a;
    partial[sg * 64 + lane + 32] = b;
    if (lane == 0) stats[sg] = float2(peak, mass);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    uint count = min(8u, last + 1);
    for (uint j = 1; j < count; ++j) peak = max(peak, stats[j].x);
    a = 0;
    b = 0;
    mass = 0;
    for (uint j = 0; j < count; ++j) {
        float scale = exp(stats[j].x - peak);
        mass = fma(stats[j].y, scale, mass);
        a = fma(partial[j * 64 + lane], scale, a);
        b = fma(partial[j * 64 + lane + 32], scale, b);
    }
    output[idx] = a / mass;
    output[idx + 32] = b / mass;
}
