#include <metal_stdlib>
using namespace metal;

namespace gdn {

inline float4 conv_tap(device const float4 *current, device const float4 *history,
                       uint pos, uint row, uint index, uint delay) {
    if (row >= delay) return current[(row - delay) * 2048 + index];
    return history[((pos + row + 16 - delay) % 16) * 2048 + index];
}

inline float4 convolve(device const float4 *raw, device const bfloat4 *taps,
                       device const float4 *history, uint pos, uint row, uint i) {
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
    if (i < 1024) {
        v *= rsqrt(simd_sum(dot(v, v)) + 1e-6f);
        if (i < 512) v *= rsqrt(128.0f);
    }
    return v;
}

inline float2 decay_and_beta(float a, float b, bfloat log_a, bfloat bias) {
    float dt = a + float(bias);
    float step = max(dt, 0.0f) + log(1.0f + exp(-abs(dt)));
    return float2(exp(-exp(float(log_a)) * step), 1.0f / (1.0f + exp(-b)));
}

inline float4 apply_gate(float4 v, device const float4 *z, device const bfloat4 *norm,
                         uint i, uint lane) {
    float rms = rsqrt(simd_sum(dot(v, v)) * (1.0f / 128.0f) + 1e-6f);
    return v * rms * float4(norm[lane]) / (1.0f + exp(-z[i]));
}

// 每个推测块只保存键、衰减与门控值、更新向量，顺序与 Rust 的 Verification 一致。
struct Delta {
    float4 key[8 * 512];
    float2 gates[8 * 32];
    float update[8 * 4096];
};

template<uint Columns>
inline void resume(thread float4 *values, device const Delta &prior,
                   uint count, uint column, uint lane) {
    uint head = column / 128;
    for (uint t = 0; t < count; ++t) {
        float decay = prior.gates[t * 32 + head].x;
        float4 key = prior.key[t * 512 + (head / 2) * 32 + lane];
        for (uint j = 0; j < Columns; ++j) {
            values[j] *= decay;
            values[j] = fma(key, prior.update[t * 4096 + column + j], values[j]);
        }
    }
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
    qkv[row * 2048 + i] = gdn::convolve(raw, taps, history, pos, row, i);
    if (head == 0) {
        uint at = row * 32 + lane;
        params[at] = gdn::decay_and_beta(a[at], b[at], log_a[lane], bias[lane]);
    }
}

// 每个 SIMD 组沿键维归约。预填充时让相邻的值维复用同一组 Q、K 和门控值。
template<uint Columns>
kernel void scan_state(device const float4 *qkv [[buffer(0)]],
                     device const float2 *params [[buffer(1)]],
                     device float4 *state [[buffer(2)]],
                     device float *output [[buffer(3)]],
                     device const gdn::Delta &prior [[buffer(4)]],
                     constant uint2 &p [[buffer(5)]],
                     uint i [[thread_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint column = i / 32 * Columns;
    uint head = column / 128;
    uint qk = (head / 2) * 32 + lane;
    float4 s[Columns];
    for (uint j = 0; j < Columns; ++j) s[j] = state[(column + j) * 32 + lane];
    gdn::resume<Columns>(s, prior, p.y, column, lane);
    for (uint t = 0; t < p.x; ++t) {
        float2 gates = params[t * 32 + head];
        float4 q = qkv[t * 2048 + qk];
        float4 k = qkv[t * 2048 + qk + 512];
        float dotk[Columns], v[Columns];
        if (Columns == 4) {
            float4 v4 = qkv[t * 2048 + 1024 + column / 4];
            #pragma unroll
            for (uint j = 0; j < Columns; ++j) {
                v[j] = v4[j];
                s[j] *= gates.x;
                dotk[j] = dot(k, s[j]);
            }
            float4 y4;
            #pragma unroll
            for (uint j = 0; j < Columns; ++j) {
                float delta = (v[j] - simd_sum(dotk[j])) * gates.y;
                s[j] = fma(k, delta, s[j]);
                y4[j] = simd_sum(dot(q, s[j]));
            }
            if (lane == 0) ((device float4 *)output)[t * 1024 + column / 4] = y4;
        } else {
            #pragma unroll
            for (uint j = 0; j < Columns; ++j) {
                v[j] = ((device const float *)qkv)[t * 8192 + 4096 + column + j];
                s[j] *= gates.x;
                dotk[j] = dot(k, s[j]);
            }
            #pragma unroll
            for (uint j = 0; j < Columns; ++j) {
                float delta = (v[j] - simd_sum(dotk[j])) * gates.y;
                s[j] = fma(k, delta, s[j]);
                float y = simd_sum(dot(q, s[j]));
                if (lane == 0) output[t * 4096 + column + j] = y;
            }
        }
    }
    for (uint j = 0; j < Columns; ++j) state[(column + j) * 32 + lane] = s[j];
}

#define GDN_SCAN(NAME,COLUMNS) template [[host_name(NAME)]] kernel void scan_state<COLUMNS>( \
    device const float4 *, device const float2 *, device float4 *, device float *, \
    device const gdn::Delta &, constant uint2 &, uint, uint);
GDN_SCAN("gdn_scan",1)
GDN_SCAN("gdn_scan_four",4)

kernel void gdn_gate(device float4 *values [[buffer(0)]],
                     device const float4 *z [[buffer(1)]],
                     device const bfloat4 *weight [[buffer(2)]],
                     uint i [[thread_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    values[i] = gdn::apply_gate(values[i], z, weight, i, lane);
}

// 短批次每个值头使用一个线程组。卷积、递归和归一化共用组内存。
kernel void gdn_short(device const float4 *raw [[buffer(0)]],
                      device const bfloat4 *taps [[buffer(1)]],
                      device float4 *history [[buffer(2)]],
                      device const float *a [[buffer(3)]],
                      device const float *b [[buffer(4)]],
                      device const bfloat *log_a [[buffer(5)]],
                      device const bfloat *bias [[buffer(6)]],
                      device const float4 *z [[buffer(7)]],
                      device const bfloat4 *norm [[buffer(8)]],
                      device float4 *state [[buffer(9)]],
                      device float4 *output [[buffer(10)]],
                      device const gdn::Delta &prior [[buffer(11)]],
                      device gdn::Delta &saved [[buffer(12)]],
                      constant uint4 &p [[buffer(13)]],
                      uint head [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    uint pos = p.x, rows = p.y, accepted = p.w;
    bool verify = p.z != 0;
    threadgroup float4 query[8 * 32], key[8 * 32], value[8 * 32], result[8 * 32];
    threadgroup float2 gates[8];
    for (uint task = sg; task < rows * 3; task += 16) {
        uint row = task / 3, field = task % 3;
        uint i = (field == 2 ? 1024 + head * 32 : field * 512 + (head / 2) * 32) + lane;
        float4 v = gdn::convolve(raw, taps, history, pos, row, i);
        uint at = row * 32 + lane;
        if (field == 0) query[at] = v;
        else if (field == 2) value[at] = v;
        else {
            key[at] = v;
            if (verify && head % 2 == 0) saved.key[row * 512 + i - 512] = v;
        }
        // 相邻两个值头共享查询和键。16 行历史能同时容纳初始三行和本轮最多八行。
        if (field == 2 || head % 2 == 0)
            history[((pos + row) % 16) * 2048 + i] = raw[row * 2048 + i];
    }
    if (tid < rows) {
        uint at = tid * 32 + head;
        gates[tid] = gdn::decay_and_beta(a[at], b[at], log_a[head], bias[head]);
        if (verify) saved.gates[at] = gates[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint start = sg * 2; start < 128; start += 32) {
        uint column = head * 128 + start;
        float4 s[2];
        for (uint j = 0; j < 2; ++j) s[j] = state[(column + j) * 32 + lane];
        gdn::resume<2>(s, prior, accepted, column, lane);
        if (verify && accepted > 0) {
            for (uint j = 0; j < 2; ++j) state[(column + j) * 32 + lane] = s[j];
        }
        for (uint t = 0; t < rows; ++t) {
            float4 q = query[t * 32 + lane], k = key[t * 32 + lane];
            float2 gate = gates[t];
            float dots[2];
            for (uint j = 0; j < 2; ++j) {
                s[j] *= gate.x;
                dots[j] = dot(k, s[j]);
            }
            for (uint j = 0; j < 2; ++j) {
                float v = ((threadgroup float *)value)[t * 128 + start + j];
                float delta = (v - simd_sum(dots[j])) * gate.y;
                s[j] = fma(k, delta, s[j]);
                float y = simd_sum(dot(q, s[j]));
                if (lane == 0) {
                    ((threadgroup float *)result)[t * 128 + start + j] = y;
                    if (verify) saved.update[t * 4096 + column + j] = delta;
                }
            }
        }
        if (!verify) {
            for (uint j = 0; j < 2; ++j) state[(column + j) * 32 + lane] = s[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < rows) {
        uint i = (sg * 32 + head) * 32 + lane;
        output[i] = gdn::apply_gate(result[sg * 32 + lane], z, norm, i, lane);
    }
}
