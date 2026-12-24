#include <metal_stdlib>
using namespace metal;

// Qwen3.5 uses SiLU(z) after RMS normalization, unlike Qwen4's sigmoid gate.
// Each SIMD group owns a complete 128-channel head (four scalars per lane).
kernel void std_gdn_prepare(device const float4 *raw [[buffer(0)]],
                            device const float4 *history [[buffer(1)]],
                            device const float4 *taps [[buffer(2)]],
                            device float *alpha [[buffer(3)]],
                            device float *beta [[buffer(4)]],
                            device const float *log_a [[buffer(5)]],
                            device const float *bias [[buffer(6)]],
                            device float4 *qkv [[buffer(7)]],
                            constant uint4 &p [[buffer(8)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint head = group.x, row = group.y, k_heads = p.x, v_heads = p.y, pos = p.z;
    uint width = (2 * k_heads + v_heads) * 32;
    uint col = head * 32 + lane;
    float4 x[4];
    #pragma unroll
    for (uint t = 0; t < 4; ++t) {
        uint delay = 3 - t;
        x[t] = row >= delay ? raw[(row - delay) * width + col]
                            : history[((pos + row + t) % 3) * width + col];
    }
    float4 a;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        a[i] = dot(float4(x[0][i], x[1][i], x[2][i], x[3][i]), taps[col * 4 + i]);
    }
    a /= 1.f + exp(-a);
    if (head < 2 * k_heads) {
        a *= rsqrt(simd_sum(dot(a, a)) + 1e-6f);
        if (head < k_heads) a *= rsqrt(128.f);
    }
    qkv[row * width + col] = a;
    if (head < v_heads && lane == 0) {
        uint at = row * v_heads + head;
        float dt = alpha[at] + bias[head];
        float step = max(dt, 0.f) + log(1.f + exp(-abs(dt)));
        alpha[at] = exp(-exp(log_a[head]) * step);
        beta[at] = 1.f / (1.f + exp(-beta[at]));
    }
}

// Write only the last three raw rows in a separate dispatch. No dispatch
// reads history while any of its SIMD groups is replacing a ring slot.
kernel void std_gdn_remember(device const float4 *raw [[buffer(0)]],
                             device float4 *history [[buffer(1)]],
                             constant uint4 &p [[buffer(2)]],
                             uint2 idx [[thread_position_in_grid]]) {
    uint row = p.y - 1 - idx.y;
    history[((p.z + row) % 3) * p.x + idx.x] = raw[row * p.x + idx.x];
}

// One SIMD group owns a value channel and keeps its state vector in
// registers across all tokens in the chunk. A group of V heads shares Q,K.
kernel void std_gdn_scan(device const float4 *qkv [[buffer(0)]],
                         device const float *decay [[buffer(1)]],
                         device const float *beta [[buffer(2)]],
                         device float4 *state [[buffer(3)]],
                         device float *out [[buffer(4)]],
                         constant uint4 &p [[buffer(5)]],
                         uint tid [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint column = tid / 32, head = column / 128;
    uint k_heads = p.x, v_heads = p.y;
    uint key_head = head / (v_heads / k_heads);
    uint width = (2 * k_heads + v_heads) * 32;
    float4 s = state[tid];
    for (uint row = 0; row < p.z; ++row) {
        uint at = row * v_heads + head;
        uint qbase = row * width + key_head * 32 + lane;
        float4 q = qkv[qbase], k = qkv[qbase + k_heads * 32];
        float v = qkv[row * width + k_heads * 64 + column / 4][column % 4];
        s *= decay[at];
        float delta = (v - simd_sum(dot(k, s))) * beta[at];
        s = fma(k, delta, s);
        float y = simd_sum(dot(q, s));
        if (lane == 0) out[row * v_heads * 128 + column] = y;
    }
    state[tid] = s;
}

kernel void std_gdn_gate(device float4 *values [[buffer(0)]],
                         device const float4 *z [[buffer(1)]],
                         device const float4 *norm [[buffer(2)]],
                         constant float &eps [[buffer(3)]],
                         uint i [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    float4 y = values[i], g = z[i];
    float rms = rsqrt(simd_sum(dot(y, y)) * (1.f / 128.f) + eps);
    values[i] = y * rms * norm[lane] * (g / (1.f + exp(-g)));
}
