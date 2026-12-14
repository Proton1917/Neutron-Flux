#include <metal_stdlib>
using namespace metal;

namespace llama {
inline float coefficient(ushort bits, bool fp16) {
    return fp16 ? float(as_type<half>(bits)) : float(as_type<bfloat>(bits));
}

struct Attention {
    uint position, layer, layers, page_tokens;
    uint heads, kv_heads, dim, quantized;
    float theta;
};

inline device uchar *row(device const ulong *pages, constant Attention &p, uint t) {
    uint size = 2 * p.kv_heads * (p.quantized ? p.dim + 4 : p.dim * 2);
    uint offset = ((t % p.page_tokens) * p.layers + p.layer) * size;
    return reinterpret_cast<device uchar *>(pages[t / p.page_tokens]) + offset;
}

template<typename T>
inline T read(device const uchar *cache, constant Attention &p, uint head, uint lane) {
    using B = vec<bfloat, sizeof(T) / 4>;
    using Q = vec<char, sizeof(T) / 4>;
    uint index = head * 32 + lane;
    if (p.quantized) {
        device const float *scales = (device const float *)(cache + 2 * p.kv_heads * p.dim);
        return T(((device const Q *)cache)[index]) * scales[head];
    }
    return T(((device const B *)cache)[index]);
}
}

kernel void llama_embed(device const uint *words [[buffer(0)]],
                        device const ushort *scales [[buffer(1)]],
                        device const ushort *biases [[buffer(2)]],
                        device const uint *ids [[buffer(3)]],
                        device float *out [[buffer(4)]],
                        constant uint4 &p [[buffer(5)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    uint pack = 32 / p.y;
    for (uint col = tid; col < p.x; col += 256) {
        uint index = ids[row] * p.x + col;
        uint q = (words[index / pack] >> (index % pack * p.y)) & ((1u << p.y) - 1);
        float scale = llama::coefficient(scales[index / p.z], p.w);
        float bias = llama::coefficient(biases[index / p.z], p.w);
        out[row * p.x + col] = fma(float(q), scale, bias);
    }
}

kernel void llama_norm(device const float *x [[buffer(0)]],
                       device const ushort *weight [[buffer(1)]],
                       device float *out [[buffer(2)]],
                       constant uint *p [[buffer(3)]],
                       uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[8];
    uint base = row * p[0];
    float sum = 0;
    for (uint i = tid; i < p[0]; i += 256) {
        float v = x[base + i];
        sum = fma(v, v, sum);
    }
    sum = simd_sum(sum);
    if (lane == 0) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < 8 ? partial[lane] : 0.0f);
    float inv = rsqrt(sum / float(p[0]) + as_type<float>(p[1]));
    for (uint i = tid; i < p[0]; i += 256)
        out[base + i] = x[base + i] * inv * llama::coefficient(weight[i], p[2]);
}

kernel void llama_rope(device float *query [[buffer(0)]],
                       device const float *key [[buffer(1)]],
                       device const float *value [[buffer(2)]],
                       device const ulong *pages [[buffer(3)]],
                       constant llama::Attention &p [[buffer(4)]],
                       uint2 g [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint t = p.position + g.y, half_dim = p.dim / 2;
    uint qbase = (g.y * p.heads + g.x) * p.dim;
    uint kbase = (g.y * p.kv_heads + g.x) * p.dim;
    float2 rotated[2], vals[2];
    float2 peaks = 0;
    for (uint part = 0; part < half_dim / 32; ++part) {
        uint i = part * 32 + lane;
        float angle = float(t) / precise::pow(p.theta, float(i) / half_dim);
        float c = precise::cos(angle), s = precise::sin(angle);
        float a = query[qbase + i], b = query[qbase + i + half_dim];
        query[qbase + i] = a * c - b * s;
        query[qbase + i + half_dim] = b * c + a * s;
        if (g.x < p.kv_heads) {
            a = key[kbase + i];
            b = key[kbase + i + half_dim];
            rotated[part] = float2(a * c - b * s, b * c + a * s);
            vals[part] = float2(value[kbase + i], value[kbase + i + half_dim]);
            peaks = max(peaks, float2(max(abs(rotated[part].x),abs(rotated[part].y)),
                                      max(abs(vals[part].x),abs(vals[part].y))));
        }
    }
    if (g.x >= p.kv_heads) return;
    device uchar *dest = llama::row(pages, p, t);
    for (uint j = 0; j < 2; ++j) {
        uint head = j * p.kv_heads + g.x;
        float scale = p.quantized ? simd_max(peaks[j]) / 127.0f : 0.0f;
        if (p.quantized && lane == 0)
            ((device float *)(dest + 2 * p.kv_heads * p.dim))[head] = scale;
        for (uint part = 0; part < half_dim / 32; ++part) {
            float2 pair = j == 0 ? rotated[part] : vals[part];
            uint at = head * p.dim + part * 32 + lane;
            if (p.quantized) {
                char2 q = scale > 0 ? char2(rint(clamp(pair / scale, -127.0f, 127.0f))) : char2(0);
                ((device char *)dest)[at] = q.x;
                ((device char *)dest)[at + half_dim] = q.y;
            } else {
                ((device bfloat *)dest)[at] = bfloat(pair.x);
                ((device bfloat *)dest)[at + half_dim] = bfloat(pair.y);
            }
        }
    }
}

// 八个 SIMD 组分别归约互不重叠的历史位置，再按共同最大值合并 Softmax。
template<typename T>
kernel void llama_gqa(device const T *query [[buffer(0)]],
                      device const ulong *pages [[buffer(1)]],
                      device T *output [[buffer(2)]],
                      constant llama::Attention &p [[buffer(3)]],
                      uint2 g [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup T partial[8 * 32];
    threadgroup float2 stats[8];
    uint head = g.x / (p.heads / p.kv_heads);
    uint i = (g.y * p.heads + g.x) * 32 + lane;
    T q = query[i] * rsqrt(float(p.dim));
    T numerator = 0;
    float peak = -INFINITY, mass = 0;
    for (uint t = sg; t <= p.position + g.y; t += 8) {
        device const uchar *cache = llama::row(pages,p,t);
        float score = simd_sum(dot(q, llama::read<T>(cache,p,head,lane)));
        float next = max(peak, score);
        float old = exp(peak - next), weight = exp(score - next);
        numerator = fma(numerator, old, llama::read<T>(cache,p,p.kv_heads + head,lane) * weight);
        mass = fma(mass, old, weight);
        peak = next;
    }
    partial[sg * 32 + lane] = numerator;
    if (lane == 0) stats[sg] = float2(peak, mass);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    uint count = min(8u, p.position + g.y + 1);
    for (uint j = 1; j < count; ++j) peak = max(peak, stats[j].x);
    numerator = 0;
    mass = 0;
    for (uint j = 0; j < count; ++j) {
        float scale = exp(stats[j].x - peak);
        mass = fma(stats[j].y, scale, mass);
        numerator = fma(partial[j * 32 + lane], scale, numerator);
    }
    output[i] = numerator / mass;
}

#define GQA(NAME, T) template [[host_name(NAME)]] kernel void llama_gqa<T>( \
    device const T*,device const ulong*,device T*,constant llama::Attention&,uint2,uint,uint);
GQA("llama_gqa64", float2)
GQA("llama_gqa128", float4)

kernel void llama_swiglu(device float4 *gate [[buffer(0)]],
                         device const float4 *up [[buffer(1)]],
                         constant uint &vectors [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    if (i < vectors) gate[i] = (gate[i] / (1.0f + exp(-gate[i]))) * up[i];
}

kernel void llama_add(device float4 *hidden [[buffer(0)]],
                      device const float4 *block [[buffer(1)]],
                      constant uint &vectors [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    if (i < vectors) hidden[i] += block[i];
}
