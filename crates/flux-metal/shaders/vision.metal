#include <metal_stdlib>
using namespace metal;

constant uint VisionHidden = 1152;
constant uint VisionHead = 72;

// 相邻的四个 patch 合为一个图像 token，先遍历组内的列和行。
inline uint2 vision_xy(uint patch, uint width) {
    uint group = patch / 4;
    return uint2(group % (width / 2), group / (width / 2)) * 2
        + uint2(patch % 2, patch / 2 % 2);
}

inline bfloat load_bf16_u(device const packed_uchar2 *p, uint idx) {
    return as_type<bfloat>(uchar2(p[idx]));
}

inline float vision_gelu_tanh(float v) {
    float z = 0.7978845608f * v * (1.0f + 0.044715f * v * v);
    return 0.5f * v * (1.0f + tanh(clamp(z, -10.0f, 10.0f)));
}

inline float vision_gelu_exact(float v) {
    float z = abs(v) * 0.70710678118f;
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
                  - 0.284496736f) * t + 0.254829592f) * t;
    float tail = 0.5f * poly * exp(-z * z);
    return v * (v < 0 ? tail : 1.0f - tail);
}

struct VisionPixels {
    uint width, height, mlx;
    float mean[3], stddev[3];
};

kernel void vision_patches(
    device const uchar *rgb [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant VisionPixels &p [[buffer(2)]],
    uint patch [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint2 origin = vision_xy(patch, p.width) * 16;
    for (uint i = tid; i < 768; i += 128) {
        uint2 xy = origin + uint2(i / 3 % 16, i / 48);
        uint c = i % 3;
        float v = float(rgb[(xy.y * p.width * 16 + xy.x) * 3 + c]) / 255.0f;
        v = (v - p.mean[c]) / p.stddev[c];
        // 单图按时间维复制一帧。两种布局分别对应 MLX 和原始 Conv3d。
        uint base = patch * 1536 + (p.mlx ? i : c * 512 + i / 3);
        out[base] = v;
        out[base + (p.mlx ? 768 : 256)] = v;
    }
}

kernel void vision_position(
    device float *x [[buffer(0)]],
    device const packed_uchar2 *table [[buffer(1)]],
    device float2 *rope [[buffer(2)]],
    constant uint4 &p [[buffer(3)]],
    uint patch [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint2 xy = vision_xy(patch, p.x);
    float2 uv = float2(xy * (p.z - 1)) / float2(p.xy - 1);
    uint2 lo = uint2(uv);
    uint2 hi = min(lo + 1, p.z - 1);
    float2 frac = uv - float2(lo);
    for (uint d = tid; d < VisionHidden; d += 128) {
        float a = float(load_bf16_u(table, (lo.y * p.z + lo.x) * VisionHidden + d));
        float b = float(load_bf16_u(table, (lo.y * p.z + hi.x) * VisionHidden + d));
        float c = float(load_bf16_u(table, (hi.y * p.z + lo.x) * VisionHidden + d));
        float e = float(load_bf16_u(table, (hi.y * p.z + hi.x) * VisionHidden + d));
        x[patch * VisionHidden + d] += mix(mix(a, b, frac.x), mix(c, e, frac.x), frac.y);
    }
    if (tid < VisionHead / 2) {
        uint axis = VisionHead / 4;
        float inv = pow(as_type<float>(p.w), -float(tid % axis) / float(axis));
        float angle = float(tid < axis ? xy.y : xy.x) * inv;
        rope[patch * (VisionHead / 2) + tid] = float2(cos(angle), sin(angle));
    }
}

kernel void vision_norm(
    device const float *x [[buffer(0)]],
    device const packed_uchar2 *weight [[buffer(1)]],
    device const packed_uchar2 *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant uint &width [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint base = row * width;
    float sum = 0;
    for (uint i = lane; i < width; i += 32) sum += x[base + i];
    float mean = simd_sum(sum) / float(width);
    float variance = 0;
    for (uint i = lane; i < width; i += 32) {
        float d = x[base + i] - mean;
        variance += d * d;
    }
    float inv = rsqrt(simd_sum(variance) / float(width) + 1e-6f);
    for (uint i = lane; i < width; i += 32) {
        out[base + i] = (x[base + i] - mean) * inv * float(load_bf16_u(weight, i))
                      + float(load_bf16_u(bias, i));
    }
}

inline uint vision_row(uint lane) {
    return ((lane & 16) >> 2) + ((lane & 6) >> 1);
}

inline uint vision_col(uint lane) {
    return ((lane & 8) >> 1) + ((lane & 1) << 1);
}

// Metal 3.2 回退路径：组内四个 SIMD 组共享 32×32 BF16 权重块，保持 FP32 激活并零拷贝读取原始权重。
kernel void vision_linear(
    device const float *x [[buffer(0)]],
    device const packed_uchar4 *weight [[buffer(1)]],
    device const packed_uchar2 *bias [[buffer(2)]],
    device void *out_raw [[buffer(3)]],
    constant uint *p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint inputs = p[0], outputs = p[1], rows = p[2], rph = p[3];
    uint in_stride = p[4], out_stride = p[5], mode = p[6];
    uint m = group.y * 64 + sg * 16;
    uint n = group.x * 32;
    threadgroup bfloat w_tg[32 * 36];
    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0);

    uint c_loc = tid / 4;
    uint k_loc = (tid % 4) * 8;
    uint w_row = min(n + c_loc, outputs - 1);
    for (uint k = 0; k < inputs; k += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint kk = k + k_loc;
        threadgroup uint *dst = (threadgroup uint *)(w_tg + c_loc * 36 + k_loc);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uint elem = kk + j * 2;
            dst[j] = elem < inputs ? as_type<uint>(uchar4(weight[(w_row * inputs + elem) / 2])) : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m < rows) {
            #pragma unroll
            for (uint dk = 0; dk < 32; dk += 8) {
                simdgroup_float8x8 a[2];
                #pragma unroll
                for (uint i = 0; i < 2; ++i)
                    simdgroup_load(a[i], x + (m + i * 8) * in_stride + k + dk, in_stride);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_bfloat8x8 b;
                    simdgroup_load(b, w_tg + (j * 8) * 36 + dk, 36, ulong2(0), true);
                    for (uint i = 0; i < 2; ++i)
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b, acc[i][j]);
                }
            }
        }
    }
    if (m >= rows) return;
    device float *out_f = (device float *)out_raw;
    device bfloat *out_bf = (device bfloat *)out_raw;
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        uint row = m + i * 8 + vision_row(lane);
        if (row >= rows) continue;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uint d0 = n + j * 8 + vision_col(lane);
            for (uint e = 0; e < 2; ++e) {
                uint d = d0 + e;
                if (d < outputs) {
                    float v = acc[i][j].thread_elements()[e] + float(load_bf16_u(bias, d));
                    if (mode == 1) {
                        uint offset = ((d / VisionHead) * rph + row) * VisionHead + d % VisionHead;
                        out_f[offset] = v;
                    } else if (mode == 2) {
                        out_f[row * out_stride + d] += v;
                    } else if (mode == 3) {
                        out_f[row * out_stride + d] = vision_gelu_tanh(v);
                    } else if (mode == 4) {
                        out_f[row * out_stride + d] = vision_gelu_exact(v);
                    } else if (mode == 5) {
                        out_bf[row * out_stride + d] = bfloat(v);
                    } else {
                        out_f[row * out_stride + d] = v;
                    }
                } else if (d < out_stride && mode != 1 && mode != 2 && mode != 5) {
                    out_f[row * out_stride + d] = 0.0f;
                }
            }
        }
    }
}

kernel void vision_rotate(
    device float *qkv [[buffer(0)]],
    device const float2 *rope [[buffer(1)]],
    constant uint2 &p [[buffer(2)]],
    uint2 tid [[thread_position_in_grid]]
) {
    uint row = tid.x / (VisionHead / 2);
    if (row >= p.x) return;
    uint d = tid.x % (VisionHead / 2);
    uint index = (tid.y * p.y + row) * VisionHead + d;
    float2 cs = rope[tid.x];
    float x = qkv[index];
    float y = qkv[index + VisionHead / 2];
    qkv[index] = x * cs.x - y * cs.y;
    qkv[index + VisionHead / 2] = x * cs.y + y * cs.x;
}

// 四个 SIMD 组处理 32 个查询并共享组内存中的 16×72 FP32 K/V 块，保持完整 FP32 精度同时将 K/V 访存压至 1/4。
kernel void vision_attention(
    device const float *qkv [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant uint *p [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint stride = VisionHead;
    constexpr uint kv_pitch = 76;
    constexpr uint tiles = VisionHead / 8;
    uint n = p[0];
    uint first = p[1] + group.x * 32 + sg * 8;
    uint head = group.y * VisionHead;
    device const float *q_base = qkv + head * p[2];
    device const float *k_base = q_base + VisionHidden * p[2];
    device const float *v_base = k_base + VisionHidden * p[2];
    uint col = vision_col(lane);
    float inv_sqrt_d = rsqrt(float(VisionHead));

    // 同时驻留 16×76 FP32 的 K 和 V（合计 9.7 KB），每块仅需两次组屏障。
    threadgroup float k_tg[16 * kv_pitch];
    threadgroup float v_tg[16 * kv_pitch];

    simdgroup_float8x8 query[tiles], acc[tiles];
    uint q_row = min(first, p[2] - 8);
    #pragma unroll
    for (uint d = 0; d < tiles; ++d) {
        simdgroup_load(query[d], q_base + q_row * stride + 8 * d, stride);
        query[d].thread_elements()[0] *= inv_sqrt_d;
        query[d].thread_elements()[1] *= inv_sqrt_d;
        acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    }
    float peak = -INFINITY;
    float total = 0.0f;

    for (uint start = 0; start < n; start += 16) {
        for (uint idx = tid; idx < 16 * 18; idx += 128) {
            uint kr = idx / 18;
            uint d4 = idx % 18;
            uint key_pos = start + kr;
            ((threadgroup float4 *)(k_tg + kr * kv_pitch))[d4] = key_pos < n
                ? ((device const float4 *)(k_base + key_pos * stride))[d4]
                : float4(0.0f);
            ((threadgroup float4 *)(v_tg + kr * kv_pitch))[d4] = key_pos < n
                ? ((device const float4 *)(v_base + key_pos * stride))[d4]
                : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (first < n) {
            simdgroup_float8x8 score[2];
            float next = peak;
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                score[j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
                uint key = start + j * 8;
                #pragma unroll
                for (uint d = 0; d < tiles; ++d) {
                    simdgroup_float8x8 k;
                    simdgroup_load(k, k_tg + (j * 8) * kv_pitch + 8 * d, kv_pitch, ulong2(0), true);
                    simdgroup_multiply_accumulate(score[j], query[d], k, score[j]);
                }
                #pragma unroll
                for (uint i = 0; i < 2; ++i) {
                    float s = key + col + i < n ? score[j].thread_elements()[i] : -INFINITY;
                    score[j].thread_elements()[i] = s;
                    next = max(next, s);
                }
            }
            next = max(next, simd_shuffle_xor(next, 1));
            next = max(next, simd_shuffle_xor(next, 8));
            float scale = exp(peak - next);
            peak = next;
            float sum = 0;
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                #pragma unroll
                for (uint i = 0; i < 2; ++i) {
                    float value = exp(score[j].thread_elements()[i] - peak);
                    score[j].thread_elements()[i] = value;
                    sum += value;
                }
            }
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 8);
            total = total * scale + sum;
            #pragma unroll
            for (uint d = 0; d < tiles; ++d) {
                acc[d].thread_elements()[0] *= scale;
                acc[d].thread_elements()[1] *= scale;
                #pragma unroll
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_float8x8 v;
                    simdgroup_load(v, v_tg + (j * 8) * kv_pitch + 8 * d, kv_pitch);
                    simdgroup_multiply_accumulate(acc[d], score[j], v, acc[d]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (first < n) {
        float inv_total = 1.0f / total;
        #pragma unroll
        for (uint d = 0; d < tiles; ++d) {
            acc[d].thread_elements()[0] *= inv_total;
            acc[d].thread_elements()[1] *= inv_total;
            simdgroup_store(acc[d], out + first * VisionHidden + head + 8 * d, VisionHidden);
        }
    }
}
