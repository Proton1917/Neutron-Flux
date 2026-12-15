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
    device const bfloat *table [[buffer(1)]],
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
        float a = float(table[(lo.y * p.z + lo.x) * VisionHidden + d]);
        float b = float(table[(lo.y * p.z + hi.x) * VisionHidden + d]);
        float c = float(table[(hi.y * p.z + lo.x) * VisionHidden + d]);
        float e = float(table[(hi.y * p.z + hi.x) * VisionHidden + d]);
        x[patch * VisionHidden + d] += mix(mix(a,b,frac.x),mix(c,e,frac.x),frac.y);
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
    device const bfloat *weight [[buffer(1)]],
    device const bfloat *bias [[buffer(2)]],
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
    for (uint i = lane; i < width; i += 32)
        out[base + i] = (x[base + i] - mean) * inv * float(weight[i]) + float(bias[i]);
}

inline uint vision_row(uint lane) {
    return ((lane & 16) >> 2) + ((lane & 6) >> 1);
}

inline uint vision_col(uint lane) {
    return ((lane & 8) >> 1) + ((lane & 1) << 1);
}

// 每个 SIMD 组计算 16×32 个输出，复用同一片输入与权重。
kernel void vision_linear(
    device const float *x [[buffer(0)]],
    device const bfloat *weight [[buffer(1)]],
    device const bfloat *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant uint *p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint m = group.y * 64 + sg * 16;
    if (m >= p[2]) return;
    uint n = group.x * 32;
    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0);
    for (uint k = 0; k < p[0]; k += 8) {
        simdgroup_float8x8 a[2];
        #pragma unroll
        for (uint i = 0; i < 2; ++i)
            simdgroup_load(a[i], x + (m + i * 8) * p[0] + k, p[0]);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            // MLP 宽度为 4304，末块后 16 列复用有效地址，写回时跳过。
            uint base = min(n + j * 8, p[1] - 8);
            simdgroup_bfloat8x8 b;
            simdgroup_load(b, weight + base * p[0] + k, p[0], ulong2(0), true);
            for (uint i = 0; i < 2; ++i)
                simdgroup_multiply_accumulate(acc[i][j], a[i], b, acc[i][j]);
        }
    }
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        uint row = m + i * 8 + vision_row(lane);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uint d = n + j * 8 + vision_col(lane);
            if (row < p[2] && d < p[1]) {
                // QKV 直接按 [3, head, patch, 72] 写入，注意力顺序读取同一头的键值。
                uint offset = p[3] ? ((d / VisionHead) * p[3] + row) * VisionHead + d % VisionHead
                                   : row * p[1] + d;
                out[offset] = acc[i][j].thread_elements()[0] + float(bias[d]);
                out[offset + 1] = acc[i][j].thread_elements()[1] + float(bias[d+1]);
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

// 每个 SIMD 组持有 8 个查询。以 32 个键为一块，在线更新最大值、分母和带权和。
kernel void vision_attention(
    device const float *qkv [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant uint *p [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint stride = VisionHead;
    constexpr uint tiles = VisionHead / 8;
    uint first = p[1] + group.x * 8;
    uint head = group.y * VisionHead;
    device const float *q_base = qkv + head * p[2];
    device const float *k_base = q_base + VisionHidden * p[2];
    device const float *v_base = k_base + VisionHidden * p[2];
    uint col = vision_col(lane);
    simdgroup_float8x8 query[tiles], acc[tiles];
    for (uint d = 0; d < tiles; ++d) {
        simdgroup_load(query[d], q_base + first * stride + 8*d, stride);
        acc[d] = make_filled_simdgroup_matrix<float,8,8>(0);
    }
    float peak = -INFINITY;
    float total = 0.0f;
    for (uint start = 0; start < p[0]; start += 32) {
        simdgroup_float8x8 score[4];
        float next = peak;
        for (uint j = 0; j < 4; ++j) {
            score[j] = make_filled_simdgroup_matrix<float,8,8>(0);
            uint key = start + j*8;
            for (uint d = 0; d < tiles; ++d) {
                simdgroup_float8x8 k;
                simdgroup_load(k, k_base + key * stride + 8*d, stride, ulong2(0), true);
                simdgroup_multiply_accumulate(score[j],query[d],k,score[j]);
            }
            for (uint i = 0; i < 2; ++i) {
                float s = score[j].thread_elements()[i] * rsqrt(float(VisionHead));
                s = key + col + i < p[0] ? s : -INFINITY;
                score[j].thread_elements()[i] = s;
                next = max(next,s);
            }
        }
        next = max(next,simd_shuffle_xor(next,1));
        next = max(next,simd_shuffle_xor(next,8));
        float scale = exp(peak-next);
        peak = next;
        float sum = 0;
        for (uint j = 0; j < 4; ++j) {
            for (uint i = 0; i < 2; ++i) {
                float value = exp(score[j].thread_elements()[i]-peak);
                score[j].thread_elements()[i] = value;
                sum += value;
            }
        }
        sum += simd_shuffle_xor(sum,1);
        sum += simd_shuffle_xor(sum,8);
        total = total * scale + sum;
        for (uint d = 0; d < tiles; ++d) {
            acc[d].thread_elements()[0] *= scale;
            acc[d].thread_elements()[1] *= scale;
            for (uint j = 0; j < 4; ++j) {
                simdgroup_float8x8 v;
                simdgroup_load(v, v_base + (start + j*8)*stride + 8*d, stride);
                simdgroup_multiply_accumulate(acc[d],score[j],v,acc[d]);
            }
        }
    }
    for (uint d = 0; d < tiles; ++d) {
        acc[d].thread_elements()[0] /= total;
        acc[d].thread_elements()[1] /= total;
        simdgroup_store(acc[d], out + first * VisionHidden + head + 8*d, VisionHidden);
    }
}

kernel void vision_add(
    device float *x [[buffer(0)]],
    device const float *delta [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    x[i] += delta[i];
}

kernel void vision_gelu(
    device float *x [[buffer(0)]],
    constant uint &exact [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    float v = x[i];
    if (exact) {
        // Abramowitz & Stegun 7.1.26，erf 绝对误差上界 1.5e-7。
        float z = abs(v) * 0.70710678118f;
        float t = 1.0f / (1.0f + 0.3275911f * z);
        float poly = ((((1.061405429f*t - 1.453152027f)*t + 1.421413741f)*t
                      - 0.284496736f)*t + 0.254829592f)*t;
        float tail = 0.5f * poly * exp(-z*z);
        x[i] = v * (v < 0 ? tail : 1.0f - tail);
    } else {
        // |z| ≥ 10 时 FP32 tanh 已舍入至 ±1，限幅可防止 fast::tanh 的指数溢出。
        float z = 0.7978845608f * v * (1.0f + 0.044715f * v * v);
        x[i] = 0.5f * v * (1.0f + tanh(clamp(z, -10.0f, 10.0f)));
    }
}

kernel void vision_output(
    device const float *x [[buffer(0)]],
    device bfloat *out [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    out[i] = bfloat(x[i]);
}
