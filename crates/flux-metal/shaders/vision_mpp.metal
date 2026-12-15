#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant uint VisionHead = 72;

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

inline bfloat load_bf16_packed(device const packed_uchar2 *p, uint idx) {
    return as_type<bfloat>(uchar2(p[idx]));
}

// 视觉 FP32 激活 × 零拷贝 BF16 权重（Metal 4 MPP 64×64×64）：
// 每次沿内维装入 64 个权重（减少一半屏障），在寄存器后处理中融合偏置、QKV 重排、GELU、残差累加或最终 BF16 输出。
// p: [0]=inputs, [1]=outputs, [2]=rows, [3]=rows_per_head, [4]=in_stride, [5]=out_stride, [6]=mode
// mode: 0=fp32 out, 1=qkv fp32 out, 2=add into fp32 state, 3=tanh-gelu fp32 out, 4=exact-gelu fp32 out, 5=bf16 out
kernel void vision_linear_mpp(
    device float *x [[buffer(0)]],
    device const packed_uchar4 *weight [[buffer(1)]],
    device const packed_uchar2 *bias [[buffer(2)]],
    device void *out_raw [[buffer(3)]],
    constant uint *p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint inputs = p[0], outputs = p[1], rows = p[2], rph = p[3];
    uint in_stride = p[4], out_stride = p[5], mode = p[6];
    uint m = group.y * 64;
    if (m >= rows) return;
    uint n = group.x * 64;

    threadgroup bfloat w_tg[64 * 64]; // 8 KB
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using Matrix = tensor<device float, dextents<int, 2>, tensor_inline>;
    using Weight = tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline>;
    Matrix source(x, dextents<int, 2>(in_stride, (rows + 63) / 64 * 64));
    Weight w_tensor(w_tg, extents<int, 64, 64>());
    using InSlice = decltype(source.slice<64, 64>(0, m));
    auto accum = op.template get_destination_cooperative_tensor<InSlice, Weight, float>();
    #pragma unroll
    for (ushort i = 0; i < accum.get_capacity(); ++i) accum[i] = 0.0f;

    // 128 线程协作装入 64 行 × 64 列 bfloat（每线程 16 个 packed_uchar4 = 32 个 bfloat）。
    uint col_in_tile = tid / 2;       // 0..63
    uint half_k = (tid & 1) * 32;     // 0 or 32
    uint w_row = min(n + col_in_tile, outputs - 1);
    for (uint k = 0; k < inputs; k += 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint kk = k + half_k;
        threadgroup uint *dst = (threadgroup uint *)(w_tg + col_in_tile * 64 + half_k);
        if (kk + 32 <= inputs) {
            device const packed_uchar4 *src = weight + (w_row * inputs + kk) / 2;
            #pragma unroll
            for (uint j = 0; j < 16; ++j) {
                dst[j] = as_type<uint>(uchar4(src[j]));
            }
        } else {
            #pragma unroll
            for (uint j = 0; j < 16; ++j) {
                uint elem = kk + j * 2;
                dst[j] = elem < inputs ? as_type<uint>(uchar4(weight[(w_row * inputs + elem) / 2])) : 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto in_tile = source.slice<64, 64>(k, m);
        op.run(in_tile, w_tensor, accum);
    }

    threadgroup float b_tg[64];
    if (tid < 64) {
        uint d = n + tid;
        b_tg[tid] = d < outputs ? float(load_bf16_packed(bias, d)) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *out_f = (device float *)out_raw;
    device bfloat *out_bf = (device bfloat *)out_raw;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < accum.get_capacity(); ++i) {
        if (accum.is_valid_element(i)) {
            auto idx = accum.get_multidimensional_index(i);
            uint col_loc = idx[0];
            uint row = m + idx[1];
            uint d = n + col_loc;
            if (row >= rows) continue;
            if (d < outputs) {
                float v = accum[i] + b_tg[col_loc];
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
