// C++ launch geometry sweep for the same G64 arithmetic and PTX argument layout.
// nvcc -ptx -arch=native -std=c++17 -O3 -I../../crates/flux-cuda/kernels q4_variants.cu
// ./q4_reference gemv q4_variants.ptx:gemv_w8 1 0 256
#include "linear.cuh"

using namespace flux;

template <int Warps>
__device__ void project(const uint4 *xp, const float4 *gsum, const uint4 *w0, const uint2 *s0, float *y0,
                        const uint4 *w1, const uint2 *s1, float *y1, const uint4 *w2, const uint2 *s2,
                        float *y2, const uint4 *w3, const uint2 *s3, float *y3, int a, int b, int c, int d,
                        int n, int cols) {
    int i = blockIdx.x;
    const uint4 *w = i < a ? w0 : i < b ? w1 : i < c ? w2 : w3;
    const uint2 *s = i < a ? s0 : i < b ? s1 : i < c ? s2 : s3;
    float *y = i < a ? y0 : i < b ? y1 : i < c ? y2 : y3;
    int start = i < a ? 0 : i < b ? a : i < c ? b : c;
    int end = i < a ? a : i < b ? b : i < c ? c : d;
    pdl_wait();
    mma_k16_exec<Warps, 4, true>(w, s, xp, gsum, y, i - start, (end - start) * 16, cols, n);
    pdl_signal();
}

#define VARIANT(W)                                                                                           \
    extern "C" __global__ void gemv_w##W(const uint4 *w, const uint2 *s, const uint4 *xp,                    \
                                         const float4 *gsum, float *out, int rows, int cols, int n) {        \
        if (blockDim.x != W * 32)                                                                            \
            return;                                                                                          \
        pdl_wait();                                                                                          \
        mma_k16_exec<W, 4, false>(w, s, xp, gsum, out, blockIdx.x, rows, cols, n);                           \
        pdl_signal();                                                                                        \
    }                                                                                                        \
    extern "C" __global__ void project_four_w##W(                                                            \
        const uint4 *xp, const float4 *gsum, const uint4 *w0, const uint2 *s0, float *y0, const uint4 *w1,   \
        const uint2 *s1, float *y1, const uint4 *w2, const uint2 *s2, float *y2, const uint4 *w3,            \
        const uint2 *s3, float *y3, int a, int b, int c, int d, int n, int cols) {                           \
        if (blockDim.x != W * 32)                                                                            \
            return;                                                                                          \
        project<W>(xp, gsum, w0, s0, y0, w1, s1, y1, w2, s2, y2, w3, s3, y3, a, b, c, d, n, cols);           \
    }

VARIANT(2)
VARIANT(4)
VARIANT(8)
VARIANT(16)
VARIANT(32)

// Separate the independent tensor-core products from the ordered affine recurrence.
// The reference has four accumulators per output with g = warp, warp+4,...,
// followed by (((lane0 + lane1) + lane2) + lane3). Preserve both rounding orders.
template <int Warps, int Tokens>
__device__ __forceinline__ void ordered(const uint4 *w, const uint2 *sb, const uint4 *xp, const float4 *gsum,
                                        float *out, int rows, int cols, int n) {
    constexpr int max_groups = 4096 / 64;
    int groups = cols / 64;
    if (blockDim.x != Warps * 32 || groups > max_groups || groups % 4 || n > Tokens)
        return;
    // The four lanes in each output group read rows from four successive K groups.
    // An eight-word skew separates their accesses across the shared-memory banks.
    __shared__ float products[max_groups][Tokens * 16 + 8];
    __shared__ u32 params[max_groups][16 + 8];
    __shared__ float sums[max_groups][Tokens];
    int lane = threadIdx.x % 32;
    int gid = lane / 4;
    int c = 2 * (lane % 4);
    pdl_wait();
    for (int g = threadIdx.x / 32; g < groups; g += Warps) {
        int index = blockIdx.x * groups + g;
        uint4 q = __ldg(w + index * 32 + lane);
        if (lane < 8) {
            uint2 pair = __ldg(sb + index * 8 + lane);
            params[g][lane] = pair.x;
            params[g][lane + 8] = pair.y;
        }
        if (lane < n) {
            float4 sum = __ldg(gsum + g * 8 + lane);
            sums[g][lane] = (sum.x + sum.y) + (sum.z + sum.w);
        }
        float d[4] = {};
        auto step = [&](u32 lo, u32 hi, int shift, int offset) {
            uint4 x = gid < n ? __ldg(xp + g * 128 + lane + offset) : make_uint4(0, 0, 0, 0);
            u32 a[4] = {decode4_f16(lo, shift), decode4_f16(hi, shift), decode4_f16(lo, shift + 4),
                        decode4_f16(hi, shift + 4)};
            u32 upper[2] = {x.x, x.y}, lower[2] = {x.z, x.w};
            mma_m16n8k16_f16(d, a, upper, d);
            mma_m16n8k16_f16(d, a, lower, d);
        };
        step(q.x, q.z, 0, 0);
        step(q.x, q.z, 8, 32);
        step(q.y, q.w, 0, 64);
        step(q.y, q.w, 8, 96);
        if (c < n) {
            products[g][c * 16 + gid] = d[0];
            products[g][c * 16 + gid + 8] = d[2];
        }
        if constexpr (Tokens > 1) {
            if (c + 1 < n) {
                products[g][(c + 1) * 16 + gid] = d[1];
                products[g][(c + 1) * 16 + gid + 8] = d[3];
            }
        }
    }
    __syncthreads();
    int item = threadIdx.x / 4;
    int row = item % 16, token = item / 16;
    if (token >= n)
        return;
    float result = 0.f;
#pragma unroll 4
    for (int g = lane % 4; g < groups; g += 4) {
        u32 raw = params[g][row];
        float2 pair = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw));
        result = fmaf(pair.x * F16InvPackScale, products[g][item], fmaf(pair.y, sums[g][token], result));
    }
    float b = __shfl_sync(0xffffffff, result, 1, 4);
    float c2 = __shfl_sync(0xffffffff, result, 2, 4);
    float e = __shfl_sync(0xffffffff, result, 3, 4);
    if (lane % 4 == 0)
        out[token * rows + blockIdx.x * 16 + row] = ((result + b) + c2) + e;
    pdl_signal();
}

#define ORDERED(W, T)                                                                                        \
    extern "C" __global__ __launch_bounds__(W * 32) void gemv_ordered_w##W##_n##T(                           \
        const uint4 *w, const uint2 *s, const uint4 *xp, const float4 *gsum, float *out, int rows, int cols, \
        int n) {                                                                                             \
        ordered<W, T>(w, s, xp, gsum, out, rows, cols, n);                                                   \
    }
ORDERED(16, 1)
ORDERED(32, 1)
ORDERED(16, 8)
ORDERED(32, 8)
