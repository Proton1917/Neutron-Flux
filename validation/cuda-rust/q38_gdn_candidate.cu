// nvcc -std=c++17 -O3 -arch=sm_120a -ptx q38_gdn_candidate.cu -o q38_gdn.ptx
// The recurrent-state pointer table addresses the selected layer directly.
#include <cuda_runtime.h>
#include <stdint.h>

static __device__ __forceinline__ float dot(float4 x, float4 y) {
    return (x.x * y.x + x.y * y.y) + (x.z * y.z + x.w * y.w);
}

static __device__ __forceinline__ float sum16(float a) {
#pragma unroll
    for (int delta = 8; delta; delta >>= 1)
        a += __shfl_xor_sync(0xffffffff, a, delta, 16);
    return a;
}

extern "C" __global__ void q38_gdn_i8(uint8_t *const *states, const float *qkv, const float *decay,
                                      const float *beta, float *out, int kh, int vh, int n) {
    int row = blockIdx.y, lane = threadIdx.x % 16;
    int channel = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    int v = vh * 128, k = kh * 128;
    if (channel >= v || row >= n) return;
    int idx = row * vh + channel / 128;
    int offset = (channel / 128 / (vh / kh)) * 128 + lane * 8;
    const float *x = qkv + size_t(row) * (2 * k + v);
    uint8_t *base = states[row];
    float *scale = reinterpret_cast<float *>(base + size_t(v) * 128) + channel;
    int2 *pair = reinterpret_cast<int2 *>(base + channel * 128) + lane;
    int2 raw = __ldcs(pair);
    float sc = *scale, d = decay[idx];
    float4 q0 = *reinterpret_cast<const float4 *>(x + offset);
    float4 q1 = *reinterpret_cast<const float4 *>(x + offset + 4);
    float4 k0 = *reinterpret_cast<const float4 *>(x + k + offset);
    float4 k1 = *reinterpret_cast<const float4 *>(x + k + offset + 4);
    auto unpack = [&](int a) {
        return make_float4((int8_t(a) * sc) * d, (int8_t(a >> 8) * sc) * d,
                           (int8_t(a >> 16) * sc) * d, (int8_t(a >> 24) * sc) * d);
    };
    float4 a = unpack(raw.x), b = unpack(raw.y);
    float err = (x[2 * k + channel] - sum16(dot(a, k0) + dot(b, k1))) * beta[idx];
    auto update = [&](float4 s, float4 key) {
        return make_float4(fmaf(key.x, err, s.x), fmaf(key.y, err, s.y),
                           fmaf(key.z, err, s.z), fmaf(key.w, err, s.w));
    };
    a = update(a, k0);
    b = update(b, k1);
    auto magnitude = [](float4 x) {
        return fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
    };
    float peak = fmaxf(magnitude(a), magnitude(b));
    float y = dot(a, q0) + dot(b, q1);
#pragma unroll
    for (int i = 8; i; i >>= 1) {
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, i, 16));
        y += __shfl_xor_sync(0xffffffff, y, i, 16);
    }
    if (!lane) {
        out[row * v + channel] = y;
        *scale = peak * (1.f / 127.f);
    }
    float inverse = peak ? 127.f / peak : 0;
    auto quant = [&](float val) { return unsigned(max(-127, min(127, __float2int_rn(val * inverse)))) & 255u; };
    auto pack = [&](float4 x) {
        return quant(x.x) | (quant(x.y) << 8) | (quant(x.z) << 16) | (quant(x.w) << 24);
    };
    __stcs(pair, make_int2(int(pack(a)), int(pack(b))));
}
