#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// 每个量化组分两次解包。累积张量贯穿整个 K 维，组内共享原始精度的 FP32 权重块。
template<int Size, int Groups, bool Mix>
inline auto affine_product(device const uint *words, device const bfloat *scales,
                           device const bfloat *biases, device float *x,
                           constant uint *shape, uint2 group, uint tid, threadgroup float *tile) {
    constexpr int block = 32;
    constexpr auto desc = matmul2d_descriptor(Size, Size, block, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<Groups>> op;
    using Matrix = tensor<device float, dextents<int, 2>, tensor_inline>;
    using Weight = tensor<threadgroup float, extents<int, block, Size>, tensor_inline>;
    uint outputs = shape[0], inputs = shape[1], rows = shape[2];
    Matrix source(x, dextents<int, 2>(inputs, rows));
    Weight weight(tile, extents<int, block, Size>());
    uint m = group.y * Size, n = group.x * (Mix ? Size / 4 : Size);
    using Input = decltype(source.slice<block, Size>(0, m));
    auto accum = op.template get_destination_cooperative_tensor<Input, Weight, float>();
    #pragma unroll
    for (ushort i = 0; i < accum.get_capacity(); ++i) accum[i] = 0.0f;
    constexpr uint stride = 32 * Groups;
    constexpr uint packs = Size * block / (8 * stride);
    for (uint k = 0; k < inputs; k += block) {
        // 先取下一块的量化字和系数，等所有 SIMD 组读完上一块再复用组内存。
        uint codes[packs];
        float scales_local[packs], biases_local[packs];
        #pragma unroll
        for (uint j = 0; j < packs; ++j) {
            uint i = tid + stride * j;
            uint col = i / 4;
            if constexpr (Mix) {
                col = col / (Size / 4) * (outputs / 4) + col % (Size / 4);
            }
            uint index = (n + col) * inputs + k + (i % 4) * 8;
            codes[j] = words[index / 8];
            scales_local[j] = float(scales[index / 64]);
            biases_local[j] = float(biases[index / 64]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0; j < packs; ++j) {
            uint word = codes[j];
            float4 lo = float4(as_type<uchar4>(word & 0x0f0f0f0fu));
            float4 hi = float4(as_type<uchar4>(word & 0xf0f0f0f0u));
            float4 even = fma(lo, scales_local[j], biases_local[j]);
            float4 odd = fma(hi, scales_local[j] / 16, biases_local[j]);
            threadgroup float4 *dst = (threadgroup float4 *)tile + 2 * (tid + stride * j);
            dst[0] = float4(even.x, odd.x, even.y, odd.y);
            dst[1] = float4(even.z, odd.z, even.w, odd.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto input = source.slice<block, Size>(k,m);
        op.run(input, weight, accum);
    }
    return accum;
}

template<int Size, int Groups>
kernel void affine_mpp(device const uint *words [[buffer(0)]],
                       device const bfloat *scales [[buffer(1)]],
                       device const bfloat *biases [[buffer(2)]],
                       device float *x [[buffer(3)]],
                       device float *out [[buffer(4)]],
                       constant uint *shape [[buffer(5)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tile[Size * 32];
    auto accum = affine_product<Size, Groups, false>(words, scales, biases, x, shape, group, tid, tile);
    using Matrix = tensor<device float, dextents<int, 2>, tensor_inline>;
    Matrix destination(out, dextents<int, 2>(shape[0], shape[2]));
    auto result = destination.slice<Size, Size>(group.x * Size, group.y * Size);
    accum.store(result);
}

#define MPP_TILE(NAME, SIZE, GROUPS) \
    template [[host_name(NAME)]] kernel void affine_mpp<SIZE,GROUPS>( \
        device const uint *,device const bfloat *,device const bfloat *,device float *, \
        device float *,constant uint *,uint2,uint);
MPP_TILE("affine4_mpp64", 64, 4)
MPP_TILE("affine4_mpp32", 32, 2)

// 长批次的低秩投影只有 256 列。将权重展开一次，供各行块读取。
kernel void hc_expand(device const uint *words [[buffer(0)]],
                      device const bfloat *scales [[buffer(1)]],
                      device const bfloat *biases [[buffer(2)]],
                      device float4 *out [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    uint word = words[i];
    float scale = float(scales[i / 8]), bias = float(biases[i / 8]);
    uint4 shifts(0, 4, 8, 12);
    out[2 * i] = fma(float4((uint4(word) >> shifts) & 15u), scale, bias);
    out[2 * i + 1] = fma(float4((uint4(word >> 16) >> shifts) & 15u), scale, bias);
}

kernel void hc_down(device float *weight [[buffer(0)]],
                    device float *x [[buffer(1)]],
                    device float *out [[buffer(2)]],
                    constant uint &rows [[buffer(3)]],
                    uint2 group [[threadgroup_position_in_grid]]) {
    constexpr int block = 32;
    constexpr auto desc = matmul2d_descriptor(block, block, block, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<2>> op;
    using Matrix = tensor<device float, dextents<int, 2>, tensor_inline>;
    Matrix w(weight, dextents<int, 2>(8192, 256));
    Matrix input(x, dextents<int, 2>(8192, rows));
    Matrix output(out, dextents<int, 2>(256, rows));
    uint m = group.y * block, n = group.x * block;
    using Tile = decltype(input.slice<block, block>(0, m));
    auto acc = op.template get_destination_cooperative_tensor<Tile, Tile, float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (int k = 0; k < 8192; k += block) {
        auto a = input.slice<block, block>(k, m);
        auto b = w.slice<block, block>(k, n);
        op.run(a, b, acc);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            float v = acc[i] * 0.25f;
            acc[i] = v / (1.0f + exp(-v));
        }
    }
    auto result = output.slice<block, block>(n, m);
    acc.store(result);
}

// 四路对应的 16 列放在同一个投影块中。重用解包区保存门值，只写回混合结果。
kernel void hc_affine_mix(device const uint *words [[buffer(0)]],
                          device const bfloat *scales [[buffer(1)]],
                          device const bfloat *biases [[buffer(2)]],
                          device float *x [[buffer(3)]],
                          device const float4 *normalized [[buffer(4)]],
                          device float4 *mixed [[buffer(5)]],
                          device float4 *taps [[buffer(6)]],
                          constant uint *shape [[buffer(7)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tile[64 * 64];
    auto accum = affine_product<64, 4, true>(words, scales, biases, x, shape, group, tid, tile);
    using Gates = tensor<threadgroup float, extents<int, 64, 64>, tensor_inline>;
    Gates gates(tile, extents<int, 64, 64>());
    threadgroup_barrier(mem_flags::mem_threadgroup);
    accum.store(gates);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint stride = shape[0] / 16, tap = shape[3];
    for (uint i = tid; i < 256; i += 128) {
        uint row = group.y * 64 + i / 4, col = group.x * 4 + i % 4;
        float4 sum = 0;
        for (uint b = 0; b < 4; ++b) {
            float4 gate = ((threadgroup const float4 *)tile)[i / 4 * 16 + b * 4 + i % 4];
            float4 gain = 1.0f / (1.0f + exp(-gate));
            sum = fma(normalized[(row * 4 + b) * stride + col], gain, sum);
        }
        mixed[row * stride + col] = sum * .25f;
        if (tap < 5) taps[(row * 5 + tap) * stride + col] = sum * .25f;
    }
}
