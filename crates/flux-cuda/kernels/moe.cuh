#pragma once
#include "linear.cuh"
#include <cub/block/block_scan.cuh>

namespace flux {
__global__ void top_experts(const float *logits, u32 *ids, float *weights) {
    int row = blockIdx.x;
    int i = threadIdx.x;
    float value = logits[row * 256 + i];
    float peak = 0, denom = 0;
    float probs[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        auto pick = best({value, u32(i)});
        if (k == 0)
            peak = pick.score;
        if (i == 0)
            ids[row * 8 + k] = pick.token;
        if (i == pick.token)
            value = -INFINITY;
        probs[k] = expf(pick.score - peak);
        denom += probs[k];
        __syncthreads();
    }
    if (i < 8)
        weights[row * 8 + i] = probs[i] / denom;
}

// 小批量将每个词的共享专家放在第九个槽位，与路由专家同时投影。
__global__ void expert_router(Matrix router, Matrix shared, const float *x, float *logits,
                              float *weights) {
    int row = blockIdx.y;
    const float *input = x + blockIdx.x * Hidden;
    if (row < 256) {
        float y =
            router.bits == 16 ? dot<16, true>(router, row, input) : dot<8, true>(router, row, input);
        if (threadIdx.x == 0)
            logits[blockIdx.x * 256 + row] = y;
    } else {
        float y = dot<8, true>(shared, 0, input);
        if (threadIdx.x == 0)
            weights[blockIdx.x] = y;
    }
}

template <int SharedBits>
__global__ void routed_up(Matrix gate, Matrix up, Matrix gate_s, Matrix up_s, const float *x,
                          const u32 *ids, float *inner, float *shared) {
    int token = blockIdx.y / 9;
    int rank = blockIdx.y % 9;
    int column = blockIdx.x * 8 + threadIdx.x / 32;
    auto *input = x + token * Hidden;
    if (rank == 8) {
        float a = dot<SharedBits>(gate_s, column, input);
        float b = dot<SharedBits>(up_s, column, input);
        if (!(threadIdx.x & 31))
            shared[token * 512 + column] = silu(a) * b;
    } else {
        int slot = token * 8 + rank;
        int row = ids[slot] * 512 + column;
        float a = 0, b = 0;
        int lane = threadIdx.x & 31;
        // 同一条输入向量同时参与 Gate 和 Up，两个累加器保持各自的归约顺序。
        for (int col = lane * 8; col < Hidden; col += 256) {
            int i = row * Hidden + col;
            u32 left = gate.packed[i / 8], right = up.packed[i / 8];
            float gs = float(gate.scale[i / 64]), gb = float(gate.bias[i / 64]);
            float us = float(up.scale[i / 64]), ub = float(up.bias[i / 64]);
#pragma unroll
            for (int j = 0; j < 8; j += 4) {
                float4 data = *reinterpret_cast<const float4 *>(input + col + j);
                float values[4] = {data.x, data.y, data.z, data.w};
#pragma unroll
                for (int d = 0; d < 4; d++) {
                    int shift = (j + d) * 4;
                    a = fmaf(fmaf(float((left >> shift) & 15), gs, gb), values[d], a);
                    b = fmaf(fmaf(float((right >> shift) & 15), us, ub), values[d], b);
                }
            }
        }
        a = warp_sum(a);
        b = warp_sum(b);
        if (!(threadIdx.x & 31))
            inner[slot * 512 + column] = silu(a) * b;
    }
}

template <int SharedBits>
__global__ void routed_down(Matrix w, Matrix down_s, const float *x, const float *shared, const u32 *ids,
                            float *out, float *y) {
    int token = blockIdx.y / 9;
    int rank = blockIdx.y % 9;
    int column = blockIdx.x * 8 + threadIdx.x / 32;
    if (rank == 8) {
        float v = dot<SharedBits>(down_s, column, shared + token * 512);
        if (!(threadIdx.x & 31))
            y[token * Hidden + column] = v;
    } else {
        int slot = token * 8 + rank;
        float v = dot<4>(w, ids[slot] * Hidden + column, x + slot * 512);
        if (!(threadIdx.x & 31))
            out[slot * Hidden + column] = v;
    }
}

// 每个 token 选出的八个专家各异，同一专家的槽位数至多等于批大小。
struct ExpertTile {
    int expert, offset, count;
};
struct Groups {
    u32 *sizes;
    u32 *slots;
    ExpertTile *tiles;
    u32 *length;
};

__global__ void gather_slots(const u32 *ids, int n, Groups groups) {
    int slot = blockIdx.x * 256 + threadIdx.x;
    if (slot >= n * 8)
        return;
    int e = ids[slot];
    u32 index = atomicAdd(groups.sizes + e, 1u);
    groups.slots[e * n + index] = slot;
}

__global__ void make_tiles(int n, Groups groups) {
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage tmp;
    int e = threadIdx.x;
    int count = groups.sizes[e], first;
    int tiles = (count + 7) / 8;
    Scan(tmp).ExclusiveSum(tiles, first);
    for (int j = 0; j < tiles; ++j)
        groups.tiles[first + j] = {e, e * n + j * 8, min(count - 8 * j, 8)};
    if (e == 255)
        *groups.length = first + tiles;
}

// 按专家把八个槽位放在一起，同一份 4 位权重只解包一次。
template <bool Up>
__global__ void grouped(Matrix left, Matrix right, const float *x, Groups groups, float *out) {
    if (blockIdx.y >= *groups.length)
        return;
    ExpertTile tile = groups.tiles[blockIdx.y];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x / 32;
    int col = blockIdx.x * 8 + warp;
    constexpr int K = Up ? Hidden : 512;
    constexpr int O = Up ? 512 : Hidden;
    int base = (tile.expert * O + col) * K;
    int slot = warp < tile.count ? groups.slots[tile.offset + warp] : 0;
    const float *src = x + (Up ? slot / 8 : slot) * K;
    __shared__ float values[8][8][32];
    float a[8] = {}, b[8] = {};
    for (int k = 0; k < K; k += 256) {
        int at = base + k + lane * 8;
        u32 word = left.packed[at / 8];
        float scale = float(left.scale[at / 64]), bias = float(left.bias[at / 64]);
        u32 up_word = 0;
        float up_scale = 0, up_bias = 0;
        if constexpr (Up) {
            up_word = right.packed[at / 8];
            up_scale = float(right.scale[at / 64]);
            up_bias = float(right.bias[at / 64]);
        }
        float4 lo = *reinterpret_cast<const float4 *>(src + k + lane * 8);
        float4 hi = *reinterpret_cast<const float4 *>(src + k + lane * 8 + 4);
        __syncthreads();
        values[warp][0][lane] = lo.x;
        values[warp][1][lane] = lo.y;
        values[warp][2][lane] = lo.z;
        values[warp][3][lane] = lo.w;
        values[warp][4][lane] = hi.x;
        values[warp][5][lane] = hi.y;
        values[warp][6][lane] = hi.z;
        values[warp][7][lane] = hi.w;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float g = fmaf(float((word >> (4 * i)) & 15), scale, bias);
            float u = fmaf(float((up_word >> (4 * i)) & 15), up_scale, up_bias);
#pragma unroll
            for (int r = 0; r < 8; r++) {
                float v = values[r][i][lane];
                a[r] = fmaf(g, v, a[r]);
                if constexpr (Up)
                    b[r] = fmaf(u, v, b[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 8; r++) {
        float value = warp_sum(a[r]);
        if constexpr (Up)
            value = silu(value) * warp_sum(b[r]);
        if (!lane && r < tile.count)
            out[groups.slots[tile.offset + r] * O + col] = value;
    }
}

__global__ void swiglu(float *x, const float *up) {
    int i = blockIdx.x * 256 + threadIdx.x;
    x[i] = silu(x[i]) * up[i];
}

__global__ void merge_experts(const float *out, const float *routed, const float *weights,
                              const float *gate, float *streams, const float *gains) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int row = i / Hidden;
    float y = 0;
#pragma unroll
    for (int k = 0; k < 8; k++)
        y = fmaf(routed[(row * 8 + k) * Hidden + i % Hidden], weights[row * 8 + k], y);
    float value = y + out[i] * sigmoid(gate[row]);
#pragma unroll
    for (int b = 0; b < 4; b++) {
        streams[row * Width + b * Hidden + i % Hidden] +=
            2.f * sigmoid(gains[row * 4 + b] * 0.25f) * value;
    }
}

struct Moe {
    Matrix router, shared_gate, gate, up, down, gate_s, up_s, down_s;

    Moe(Weights &w, const string &s)
        : router(w.matrix(s + ".gate", 256, Hidden)),
          shared_gate(w.matrix(s + ".shared_expert_gate", 1, Hidden)),
          gate(w.matrix(s + ".switch_mlp.gate_proj", 512, Hidden, 256)),
          up(w.matrix(s + ".switch_mlp.up_proj", 512, Hidden, 256)),
          down(w.matrix(s + ".switch_mlp.down_proj", Hidden, 512, 256)),
          gate_s(w.matrix(s + ".shared_expert.gate_proj", 512, Hidden)),
          up_s(w.matrix(s + ".shared_expert.up_proj", 512, Hidden)),
          down_s(w.matrix(s + ".shared_expert.down_proj", Hidden, 512)) {
        require(gate.bits == 4 && up.bits == 4 && down.bits == 4 && gate.group == 64 && up.group == 64 &&
                    down.group == 64,
                "路由专家需要 G64 的 4 位 affine 权重");
        require((gate_s.bits == 4 || gate_s.bits == 8) && up_s.bits == gate_s.bits &&
                    down_s.bits == gate_s.bits && (router.bits == 8 || router.bits == 16) &&
                    shared_gate.bits == 8,
                "CUDA 专家门控或共享权重精度有误");
    }

    template <int Bits>
    void small(Device &gpu, int n, const float *x, float *out, const u32 *ids, float *inner,
               float *routed, float *shared) const {
        routed_up<Bits>
            <<<dim3(512 / 8, n * 9), 256, 0, gpu.stream>>>(gate, up, gate_s, up_s, x, ids, inner, shared);
        routed_down<Bits><<<dim3(Hidden / 8, n * 9), 256, 0, gpu.stream>>>(down, down_s, inner, shared,
                                                                           ids, routed, out);
    }

    void run(Device &gpu, int n, const float *x, float *out, float *logits, u32 *ids, float *probs,
             float *inner, float *routed, float *shared, float *activation, float *gate_weight,
             Groups groups, float *streams, const float *gains) const {
        if (n < 64) {
            expert_router<<<dim3(n, 257), 256, 0, gpu.stream>>>(router, shared_gate, x, logits,
                                                                gate_weight);
        } else {
            linear(gpu, router, x, logits, n);
        }
        top_experts<<<n, 256, 0, gpu.stream>>>(logits, ids, probs);
        if (n >= 64) {
            check(cudaMemsetAsync(groups.sizes, 0, 256 * sizeof(u32), gpu.stream));
            gather_slots<<<(n * 8 + 255) / 256, 256, 0, gpu.stream>>>(ids, n, groups);
            make_tiles<<<1, 256, 0, gpu.stream>>>(n, groups);
            grouped<true><<<dim3(512 / 8, n + 256), 256, 0, gpu.stream>>>(gate, up, x, groups, inner);
            grouped<false>
                <<<dim3(Hidden / 8, n + 256), 256, 0, gpu.stream>>>(down, {}, inner, groups, routed);
            linear(gpu, shared_gate, x, gate_weight, n);
            linear(gpu, gate_s, x, shared, n);
            linear(gpu, up_s, x, activation, n);
            swiglu<<<n * 512 / 256, 256, 0, gpu.stream>>>(shared, activation);
            linear(gpu, down_s, shared, out, n);
        } else if (gate_s.bits == 4) {
            small<4>(gpu, n, x, out, ids, inner, routed, shared);
        } else {
            small<8>(gpu, n, x, out, ids, inner, routed, shared);
        }
        merge_experts<<<n * Hidden / 256, 256, 0, gpu.stream>>>(out, routed, probs, gate_weight, streams,
                                                                gains);
    }
};
}
