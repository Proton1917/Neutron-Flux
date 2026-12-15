#include <metal_stdlib>
using namespace metal;

namespace streams {

inline float4 sigmoid(float4 x) {
    return 1.0f / (1.0f + exp(-x));
}

template<typename T>
inline T reduce_sum(T x, threadgroup T *scratch, uint lane, uint sg) {
    T sum = simd_sum(x);
    if (lane == 0) scratch[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(lane < 8 ? scratch[lane] : T(0));
}

}

kernel void embed_streams(device const bfloat4 *weights [[buffer(0)]],
                          device float4 *streams [[buffer(1)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]]) {
    for (uint i = tid; i < 512; i += 256) {
        float4 v = float4(weights[row * 512 + i]);
        for (uint b = 0; b < 4; ++b) streams[row * 2048 + b * 512 + i] = v;
    }
}

inline void normalize_branch(float4 a, float4 b, device const bfloat4 *weight,
                             device float4 *output, uint branch, uint tid, uint lane,
                             uint sg, threadgroup float *scratch) {
    uint i = branch * 512 + tid;
    uint w = (branch % 4) * 512 + tid;
    float sum = streams::reduce_sum(dot(a, a) + dot(b, b), scratch, lane, sg);
    float inv = rsqrt(sum * (1.0f / 2048.0f) + 1e-6f);
    output[i] = a * inv * (1.0f + float4(weight[w]));
    output[i + 256] = b * inv * (1.0f + float4(weight[w + 256]));
}

kernel void hc_rms(device const float4 *input [[buffer(0)]],
                   device const bfloat4 *weight [[buffer(1)]],
                   device float4 *output [[buffer(2)]],
                   uint branch [[threadgroup_position_in_grid]],
                   uint tid [[thread_position_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    uint i = branch * 512 + tid;
    normalize_branch(input[i], input[i+256], weight, output, branch, tid, lane, sg, scratch);
}

// 残差更新后立即按分支归一化，省去下一层重新读取四路残差。
kernel void hc_residual_rms(device float4 *x [[buffer(0)]],
                            device const bfloat4 *weight [[buffer(1)]],
                            device float4 *output [[buffer(2)]],
                            device const float4 *block [[buffer(3)]],
                            device const float *gate [[buffer(4)]],
                            uint branch [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    uint i = branch * 512 + tid;
    uint j = (branch / 4) * 512 + tid;
    float gain = 2.0f * (1.0f / (1.0f + exp(-gate[branch] * .25f)));
    float4 a = fma(block[j], gain, x[i]);
    float4 b = fma(block[j + 256], gain, x[i + 256]);
    x[i] = a;
    x[i+256] = b;
    normalize_branch(a, b, weight, output, branch, tid, lane, sg, scratch);
}

// 预填充时在归一化寄存器内顺带完成四路注入门的分枝点积，避免后续重读整张 8192 维归一化激活。
inline void normalize_branch_inject(float4 a, float4 b, device const bfloat4 *weight,
                                    device float4 *output, device const uint *inj_words,
                                    device const bfloat *inj_scales, device const bfloat *inj_biases,
                                    device float4 *partials, uint branch, uint tid, uint lane,
                                    uint sg, threadgroup float *scratch, threadgroup float4 *p_scratch) {
    uint base = branch * 512 + tid * 2;
    uint w = (branch % 4) * 512 + tid * 2;
    float sum = streams::reduce_sum(dot(a, a) + dot(b, b), scratch, lane, sg);
    float inv = rsqrt(sum * (1.0f / 2048.0f) + 1e-6f);
    float4 na = a * inv * (1.0f + float4(weight[w]));
    float4 nb = b * inv * (1.0f + float4(weight[w + 1]));
    output[base] = na;
    output[base + 1] = nb;
    float4 ev = float4(na.xz, nb.xz);
    float4 od = float4(na.yw, nb.yw) * (1.0f / 16.0f);
    float total = dot(na + nb, float4(1));
    uint b_id = branch % 4;
    float4 acc;
    #pragma unroll
    for (uint c = 0; c < 4; ++c) {
        uint wi = c * 1024 + b_id * 256 + tid;
        uint q = inj_words[wi];
        float4 lo = float4(as_type<uchar4>(q & 0x0f0f0f0fu));
        float4 hi = float4(as_type<uchar4>(q & 0xf0f0f0f0u));
        float d = dot(lo, ev) + dot(hi, od);
        acc[c] = fma(float(inj_scales[wi / 8]), d, float(inj_biases[wi / 8]) * total);
    }
    float4 sums = streams::reduce_sum(acc, p_scratch, lane, sg);
    if (tid == 0) partials[branch] = sums;
}

kernel void hc_rms_inject(device const float4 *input [[buffer(0)]],
                          device const bfloat4 *weight [[buffer(1)]],
                          device float4 *output [[buffer(2)]],
                          device const uint *inj_words [[buffer(3)]],
                          device const bfloat *inj_scales [[buffer(4)]],
                          device const bfloat *inj_biases [[buffer(5)]],
                          device float4 *partials [[buffer(6)]],
                          uint branch [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    threadgroup float4 p_scratch[8];
    uint base = branch * 512 + tid * 2;
    normalize_branch_inject(input[base], input[base + 1], weight, output, inj_words, inj_scales,
                            inj_biases, partials, branch, tid, lane, sg, scratch, p_scratch);
}

kernel void hc_residual_rms_inject(device float4 *x [[buffer(0)]],
                                   device const bfloat4 *weight [[buffer(1)]],
                                   device float4 *output [[buffer(2)]],
                                   device const float4 *block [[buffer(3)]],
                                   device const float *gate [[buffer(4)]],
                                   device const uint *inj_words [[buffer(5)]],
                                   device const bfloat *inj_scales [[buffer(6)]],
                                   device const bfloat *inj_biases [[buffer(7)]],
                                   device float4 *partials [[buffer(8)]],
                                   uint branch [[threadgroup_position_in_grid]],
                                   uint tid [[thread_position_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    threadgroup float4 p_scratch[8];
    uint base = branch * 512 + tid * 2;
    uint j = (branch / 4) * 512 + tid * 2;
    float gain = 2.0f * (1.0f / (1.0f + exp(-gate[branch] * .25f)));
    float4 a = fma(block[j], gain, x[base]);
    float4 b = fma(block[j + 1], gain, x[base + 1]);
    x[base] = a;
    x[base + 1] = b;
    normalize_branch_inject(a, b, weight, output, inj_words, inj_scales, inj_biases,
                            partials, branch, tid, lane, sg, scratch, p_scratch);
}

kernel void hc_gain_sum(device const float4 *partials [[buffer(0)]],
                        device float4 *gains [[buffer(1)]],
                        constant uint &rows [[buffer(2)]],
                        uint row [[thread_position_in_grid]]) {
    if (row >= rows) return;
    uint base = row * 4;
    gains[row] = partials[base] + partials[base + 1] + partials[base + 2] + partials[base + 3];
}

kernel void hc_silu(device float4 *x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float4 a = x[i] * .25f;
    x[i] = a * streams::sigmoid(a);
}

kernel void hc_mix(device const float4 *normalized [[buffer(0)]],
                   device const float4 *gate [[buffer(1)]],
                   device float4 *mixed [[buffer(2)]],
                   device float4 *taps [[buffer(3)]],
                   constant uint &tap [[buffer(4)]],
                   uint i [[thread_position_in_grid]]) {
    uint row = i / 512;
    uint within = i % 512;
    float4 sum = 0;
    for (uint b = 0; b < 4; ++b) {
        uint at = row * 2048 + b * 512 + within;
        sum = fma(normalized[at], streams::sigmoid(gate[at]), sum);
    }
    mixed[i] = .25f * sum;
    if (tap < 5) taps[(row * 5 + tap) * 512 + within] = .25f * sum;
}

kernel void hc_inject(device float4 *x [[buffer(0)]],
                      device const float4 *block [[buffer(1)]],
                      device const float4 *gate [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    uint row = i / 512;
    uint within = i % 512;
    float4 gains = 2.0f * streams::sigmoid(gate[row] * .25f);
    float4 value = block[i];
    for (uint b = 0; b < 4; ++b) {
        uint at = row * 2048 + b * 512 + within;
        x[at] = fma(value, gains[b], x[at]);
    }
}

kernel void ple_affine_unpack(device const uchar *bytes [[buffer(0)]],
                              device float2 *output [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) {
    device const uchar *row = bytes + (i / 64) * 80;
    device const bfloat *meta = (device const bfloat *)(row + 64);
    uint group = (i % 64) / 32;
    uint word = row[i % 64];
    output[i] = float2(word & 15, word >> 4) * float(meta[group]) + float(meta[2 + group]);
}

kernel void ple_unpack(device const uchar *bytes [[buffer(0)]],
                        device float *output [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    uint row = i / 64;
    uint j = i % 64;
    device const uchar *line = bytes + row * 80;
    device const half *meta = (device const half *)(line + 64);
    uint g = j / 32;
    uint packed = line[j];
    output[row * 128 + j] = float(packed & 15) * float(meta[g]) + float(meta[4 + g]);
    output[row * 128 + j + 64] = float(packed >> 4) * float(meta[g + 2]) + float(meta[6 + g]);
}

// 先分支归约两个平方和与内积，再按权重归一化结果计算 PLE 门。
kernel void ple_gate(device const float4 *x [[buffer(0)]],
                     device const float4 *keys [[buffer(1)]],
                     device const float4 *values [[buffer(2)]],
                     device const bfloat4 *q_weight [[buffer(3)]],
                     device const bfloat4 *k_weight [[buffer(4)]],
                     device const bfloat4 *conv_weight [[buffer(5)]],
                     device float4 *gated [[buffer(6)]],
                     device float4 *normalized [[buffer(7)]],
                     uint branch [[threadgroup_position_in_grid]],
                     uint tid [[thread_position_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float3 scratch[8];
    threadgroup float squares[8];
    float3 acc = 0;
    for (uint i = tid; i < 512; i += 256) {
        uint w = (branch % 4) * 512 + i;
        float4 q = x[branch * 512 + i], k = keys[branch * 512 + i];
        float4 a = q * (1.0f + float4(q_weight[w]));
        float4 b = k * (1.0f + float4(k_weight[w]));
        acc += float3(dot(q, q), dot(k, k), dot(a, b));
    }
    float3 sums = streams::reduce_sum(acc, scratch, lane, sg);
    float score = sums.z * rsqrt(sums.x / 2048 + 1e-6f) * rsqrt(sums.y / 2048 + 1e-6f) * rsqrt(2048.0f);
    float gate = 1.0f / (1.0f + exp(-sign(score) * sqrt(max(abs(score), 1e-6f))));
    uint j = (branch / 4) * 512 + tid;
    float4 a = values[j] * gate, b = values[j + 256] * gate;
    float sq = streams::reduce_sum(dot(a, a) + dot(b, b), squares, lane, sg);
    float inv = rsqrt(sq / 2048 + 1e-6f);
    uint base = branch * 512 + tid, w = (branch % 4) * 512 + tid;
    gated[base] = a;
    gated[base + 256] = b;
    normalized[base] = a * inv * (1.0f + float4(conv_weight[w]));
    normalized[base + 256] = b * inv * (1.0f + float4(conv_weight[w + 256]));
}

kernel void ple_conv(device float *streams [[buffer(0)]],
                     device const float *norm [[buffer(1)]],
                     device const float *gate [[buffer(2)]],
                     device const float *history [[buffer(3)]],
                     device const bfloat4 *weight [[buffer(4)]],
                     constant uint &pos [[buffer(5)]],
                     uint i [[thread_position_in_grid]]) {
    uint t = i / 8192, channel = i % 8192;
    float4 lag;
    for (uint j = 0; j < 4; ++j) {
        uint d = (3 - j) * 3;
        lag[j] = t >= d ? norm[i - d * 8192] : history[((pos + t + 32 - d) % 32) * 8192 + channel];
    }
    float v = dot(lag, float4(weight[channel]));
    streams[i] += gate[i] + v / (1.0f + exp(-v));
}

// 环形区同时保留卷积所需历史和最近一个验证块，部分提交只需调整逻辑位置。
kernel void save_history(device const float4 *x [[buffer(0)]],
                         device float4 *history [[buffer(1)]],
                         constant uint4 &p [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    uint t = i / 2048 + p.y;
    history[((p.x + t) % p.z) * 2048 + (i % 2048)] = x[t * 2048 + (i % 2048)];
}

// MTP 在投影前对整个四分支向量归一化，主干的 HC 在各分支内部归一化。
kernel void mtp_remember(device const float4 *source [[buffer(0)]],
                         device float4 *previous [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    previous[i] = source[i];
}

kernel void mtp_prepare(device const bfloat4 *embedding [[buffer(0)]],
                        device const float4 *prior [[buffer(1)]],
                        device const float4 *streams_in [[buffer(2)]],
                        device const bfloat4 *embedding_weight [[buffer(3)]],
                        device const bfloat4 *hidden_weight [[buffer(4)]],
                        device float4 *embedded [[buffer(5)]],
                        device float4 *hidden [[buffer(6)]],
                        constant uint &use_prior [[buffer(7)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 scratch[8];
    device const float4 *previous = row < use_prior ? prior : streams_in + (row - use_prior) * 2048;
    float2 sq = 0;
    for (uint j = tid; j < 2048; j += 256) {
        float4 v = previous[j];
        sq.x += dot(v, v);
        if (j < 512) {
            float4 e = float4(embedding[row * 512 + j]);
            sq.y += dot(e, e);
        }
    }
    float2 rms = rsqrt(streams::reduce_sum(sq, scratch, lane, sg) / float2(8192, 2048) + 1e-6f);
    for (uint j = tid; j < 2048; j += 256) {
        hidden[row * 2048 + j] = previous[j] * rms.x * (1.0f + float4(hidden_weight[j]));
        if (j < 512) {
            uint p = row * 512 + j;
            embedded[p] = float4(embedding[p]) * rms.y * (1.0f + float4(embedding_weight[j]));
        }
    }
}

kernel void mtp_add(device const float4 *base [[buffer(0)]],
                    device const float4 *projection [[buffer(1)]],
                    device float4 *output [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    output[i] = projection[i] + base[(i / 2048) * 512 + i % 512];
}
