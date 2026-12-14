#include <metal_stdlib>
using namespace metal;

namespace gdn {

inline float4 conv_tap(device const float4 *current, device const float4 *history,
                       uint pos, uint row, uint index, uint delay) {
    if (row >= delay) return current[(row - delay) * 2048 + index];
    return history[((pos + row + 16 - delay) % 16) * 2048 + index];
}

}

kernel void gdn_conv(device const float4 *raw [[buffer(0)]],
                     device const bfloat4 *taps [[buffer(1)]],
                     device const float4 *history [[buffer(2)]],
                     device const float *a [[buffer(3)]],
                     device const float *b [[buffer(4)]],
                     device const bfloat *log_a [[buffer(5)]],
                     device const bfloat *bias [[buffer(6)]],
                     device float4 *qkv [[buffer(7)]],
                     device float2 *params [[buffer(8)]],
                     constant uint &pos [[buffer(9)]],
                     uint2 group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    uint head = group.x * 4 + sg;
    uint row = group.y, i = head * 32 + lane;
    float4 previous3 = gdn::conv_tap(raw, history, pos, row, i, 3);
    float4 previous2 = gdn::conv_tap(raw, history, pos, row, i, 2);
    float4 previous1 = gdn::conv_tap(raw, history, pos, row, i, 1);
    float4 current = raw[row * 2048 + i];
    float4 v;
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        float4 x(previous3[j], previous2[j], previous1[j], current[j]);
        v[j] = dot(float4(taps[i * 4 + j]), x);
    }
    v /= 1.0f + exp(-v);
    if (head < 32) {
        v *= rsqrt(simd_sum(dot(v, v)) + 1e-6f);
        if (head < 16) v *= rsqrt(128.0f);
    }
    qkv[row * 2048 + i] = v;
    if (head == 0) {
        uint at = row * 32 + lane;
        float dt = a[at] + float(bias[lane]);
        float step = max(dt, 0.0f) + log(1.0f + exp(-abs(dt)));
        params[at] = float2(exp(-exp(float(log_a[lane])) * step), 1.0f / (1.0f + exp(-b[at])));
    }
}

// 状态按照 [值头, 值维, 键维] 排列。一个 SIMD 组持有一整行，连续处理本块所有时刻。
kernel void gdn_scan(device const float4 *qkv [[buffer(0)]],
                     device const float2 *params [[buffer(1)]],
                     device float4 *state [[buffer(2)]],
                     device float *output [[buffer(3)]],
                     device float *updates [[buffer(4)]],
                     constant uint2 &p [[buffer(5)]],
                     uint i [[thread_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint column = i / 32;
    uint head = column / 128;
    uint qk = (head / 2) * 32 + lane;
    float4 s = state[i];
    for (uint t = 0; t < p.x; ++t) {
        float2 gates = params[t * 32 + head];
        float4 q = qkv[t * 2048 + qk];
        float4 k = qkv[t * 2048 + qk + 512];
        float v = ((device const float *)qkv)[t * 8192 + 4096 + column];
        s *= gates.x;
        float delta = (v - simd_sum(dot(k, s))) * gates.y;
        s = fma(k, delta, s);
        float y = simd_sum(dot(q, s));
        if (lane == 0) {
            output[t * 4096 + column] = y;
            if (p.y != 0) updates[t * 4096 + column] = delta;
        }
    }
    if (p.y == 0) state[i] = s;
}

// 验证期间只写入每步的增量。提交时对 30 层的初态并行应用接受前缀。
kernel void gdn_commit(device const float4 *qkv [[buffer(0)]],
                       device const float2 *params [[buffer(1)]],
                       device float4 *state [[buffer(2)]],
                       device const float *updates [[buffer(3)]],
                       constant uint &accepted [[buffer(4)]],
                       uint i [[thread_position_in_grid]]) {
    uint layer = i / (4096 * 32), column = (i / 32) % 4096;
    uint head = column / 128;
    uint k = 512 + (head / 2) * 32 + (i % 32);
    float4 s = state[i];
    for (uint t = 0; t < accepted; ++t) {
        uint row = layer * 8 + t;
        s *= params[row * 32 + head].x;
        s = fma(qkv[row * 2048 + k], updates[row * 4096 + column], s);
    }
    state[i] = s;
}

kernel void gdn_gate(device float4 *values [[buffer(0)]],
                     device const float4 *z [[buffer(1)]],
                     device const bfloat4 *weight [[buffer(2)]],
                     uint i [[thread_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    float4 v = values[i];
    float rms = rsqrt(simd_sum(dot(v, v)) * (1.0f / 128.0f) + 1e-6f);
    values[i] = v * rms * float4(weight[lane]) / (1.0f + exp(-z[i]));
}
