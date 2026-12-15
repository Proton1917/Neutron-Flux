#pragma once
#include "linear.cuh"
#include <cub/block/block_scan.cuh>

namespace flux {
__device__ __forceinline__ float rotary(const Params *p, float x, float mate, int pos, int col) {
    if (col >= 64)
        return x;
    float angle = p->rotary_position(pos, col) * powf(1e7f, -float(col & 31) / 32.f);
    float s, c;
    sincosf(angle, &s, &c);
    return x * c + (col < 32 ? -mate : mate) * s;
}

// MTP 将当前位置的隐藏状态与下一个词配对，shift 将它映射回前一个 KV 位置。
__global__ void prepare_kv(const Params *p, int layer, int shift, float *q, const float *k,
                           const float *v, const bf16 *qw, const bf16 *kw) {
    int head = blockIdx.x;
    int row = blockIdx.y;
    int pos = p->position + shift + row;
    int col = threadIdx.x;
    bool query = head < 16;
    int base = query ? row * Width + head * 512 : row * 512 + (head - 16) * 256;
    const float *x = query ? q + base : k + base;
    const bf16 *weight = query ? qw : kw;
    float a = x[col];
    float b = x[col ^ 32];
    float r = rsqrtf(reduce(a * a) / 256.f + 1e-6f);
    float y =
        rotary(p, a * r * (1.f + float(weight[col])), b * r * (1.f + float(weight[col ^ 32])), pos, col);
    if (query) {
        q[base + col] = y;
    } else {
        auto &page = p->page(layer, pos);
        int i = (head - 16) * 256 + col;
        page.k[pos % PageTokens][i] = bf16(y);
        page.v[pos % PageTokens][i] = bf16(v[base + col]);
    }
}

__global__ void prepare_index(const Params *p, int layer, int shift, float *qk, const bf16 *qw) {
    int row = blockIdx.y;
    int pos = p->position + shift + row;
    int col = threadIdx.x;
    float *src = qk + row * 640 + blockIdx.x * 128;
    if (blockIdx.x == 4) {
        p->page(layer, pos).raw[pos % PageTokens][col] = src[col];
        return;
    }
    float a = src[col], b = src[col ^ 32];
    float r = rsqrtf(reduce(a * a) / 128.f + 1e-6f);
    src[col] = rotary(p, a * r * (1.f + float(qw[col])), b * r * (1.f + float(qw[col ^ 32])), pos, col);
}

__global__ void compress_index(const Params *p, int layer, int shift, const bf16 *weight) {
    int pos = p->position + shift + blockIdx.x;
    if ((pos & 3) != 3)
        return;
    int first = (pos - 3) % PageTokens;
    auto &page = p->page(layer, pos);
    int col = threadIdx.x;
    float a = 0, b = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        a += page.raw[first + i][col] * 0.25f;
        b += page.raw[first + i][col ^ 32] * 0.25f;
    }
    float r = rsqrtf(reduce(a * a) / 128.f + 1e-6f);
    page.compact[first / 4][col] = bf16(rotary(p, a * r * (1.f + float(weight[col])),
                                               b * r * (1.f + float(weight[col ^ 32])), pos - 3, col));
}

__global__ void index_scores(const Params *p, int layer, int shift, const float *qk, float *scores,
                             int pitch) {
    int row = blockIdx.y;
    int groups = (p->position + shift + row + 1) / 4;
    if (groups <= MaxGroups)
        return;
    int lane = threadIdx.x & 31;
    for (int g = blockIdx.x * 8 + (threadIdx.x / 32); g < groups; g += gridDim.x * 8) {
        const auto *k = p->page(layer, g * 4).compact[g % (PageTokens / 4)];
        float total = 0;
#pragma unroll
        for (int h = 0; h < 4; h++) {
            float dot = 0;
#pragma unroll
            for (int i = lane; i < 128; i += 32)
                dot += float(k[i]) * qk[row * 640 + h * 128 + i];
            total += fmaxf(0.f, warp_sum(dot));
        }
        if (lane == 0)
            scores[row * pitch + g] = total;
    }
}

// QSA 分数非负。按最高有效字节逐次缩小第 512 名的范围，保留完整的 FP32 比较精度。
__global__ void select_groups(const Params *p, int shift, const float *scores, int pitch, u32 *selected) {
    int row = blockIdx.x;
    int groups = (p->position + shift + row + 1) / 4;
    if (groups <= MaxGroups)
        return;
    using Scan = cub::BlockScan<u32, 256>;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ u32 counts[256], threshold, needed;
    int t = threadIdx.x;
    scores += row * pitch;
    u32 mask = 0, cut = 0, rank = MaxGroups;
    for (int bit = 24; bit >= 0; bit -= 8) {
        counts[t] = 0;
        __syncthreads();
        for (int base = 0; base < groups; base += 256) {
            int pos = base + t;
            u32 key = pos < groups ? __float_as_uint(scores[pos]) : 0;
            bool relevant = pos < groups && (key & mask) == cut;
            u32 lanes = __ballot_sync(0xffffffff, relevant);
            if (relevant) {
                int bucket = 255 - ((key >> bit) & 255);
                u32 peers = __match_any_sync(lanes, bucket);
                if ((t & 31) == __ffs(peers) - 1)
                    atomicAdd(&counts[bucket], __popc(peers));
            }
        }
        __syncthreads();
        u32 before, count = counts[t];
        Scan(tmp).ExclusiveSum(count, before);
        if (before < rank && rank <= before + count) {
            threshold = cut | (u32(255 - t) << bit);
            needed = rank - before;
        }
        __syncthreads();
        cut = threshold;
        rank = needed;
        mask |= 255u << bit;
    }
    // 每批最多 256 个分数，一个整数同时保存严格大于和等于阈值的两个前缀计数。
    u32 higher = 0, equal = 0;
    for (int base = 0; base < groups; base += 256) {
        int pos = base + t;
        u32 key = pos < groups ? __float_as_uint(scores[pos]) : 0;
        u32 flag = pos >= groups ? 0 : (key > cut ? 1u : (key == cut ? 65536u : 0u));
        u32 before, sum;
        Scan(tmp).ExclusiveSum(flag, before, sum);
        u32 ties = equal + (before >> 16);
        if (flag == 1 || (flag && ties < rank)) {
            u32 k = higher + (before & 65535u) + min(ties, rank);
            selected[row * MaxGroups + k] = pos;
        }
        higher += sum & 65535u;
        equal += sum >> 16;
        __syncthreads();
        if (higher + min(equal, rank) == MaxGroups)
            break;
    }
}

__device__ __forceinline__ int source_token(const u32 *selection, int visible, int i) {
    if (visible / 4 <= MaxGroups)
        return i;
    if (i < 2048)
        return int(selection[i / 4]) * 4 + (i & 3);
    return (visible & ~3) + i - 2048;
}

constexpr int Tile = 64;
constexpr int Parts = (MaxGroups * 4 + 3 + Tile - 1) / Tile;
constexpr int PartSize = 258;

template <bool Split>
__global__ void attention(const Params *p, int layer, int shift, const float *query, const u32 *groups,
                          float *out) {
    int row = blockIdx.y;
    int head = blockIdx.x;
    int visible = p->position + shift + row + 1;
    int first = blockIdx.z * Tile;
    int count = min(visible / 4, MaxGroups) * 4 + visible % 4 - first;
    if (count <= 0)
        return;
    if constexpr (Split)
        count = min(count, Tile);
    int t = threadIdx.x, lane = t & 31;
    const float *q = query + row * Width + head * 512;
    const u32 *selection = groups + row * MaxGroups;
    int key_offset = (head / 8) * 256;
    __shared__ float scores[Split ? Tile : 2051];
    __shared__ const bf16 *values[Split ? Tile : 1];
    if constexpr (Split) {
        if (t < count) {
            int pos = source_token(selection, visible, first + t);
            values[t] = p->page(layer, pos).v[pos % PageTokens] + key_offset;
        }
    }
    float peak = -INFINITY;
    float qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        qv[i] = q[lane + i * 32];
    for (int j = t / 32; j < count; j += 8) {
        int pos = source_token(selection, visible, first + j);
        auto *k = p->page(layer, pos).k[pos % PageTokens] + key_offset;
        float sum = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            sum = fmaf(qv[i], float(k[lane + i * 32]), sum);
        float score = warp_sum(sum) * (1.f / 16.f);
        if (lane == 0)
            scores[j] = score;
        peak = fmaxf(peak, score);
    }
    peak = reduce<true>(peak);
    float denom = 0;
    for (int i = t; i < count; i += 256) {
        float v = expf(scores[i] - peak);
        scores[i] = v;
        denom += v;
    }
    denom = reduce(denom);
    if constexpr (!Split) {
        for (int i = t; i < count; i += 256)
            scores[i] /= denom;
        __syncthreads();
    }
    float sum = 0;
    for (int i = 0; i < count; ++i) {
        float v;
        if constexpr (Split)
            v = float(values[i][t]);
        else {
            int pos = source_token(selection, visible, i);
            v = float(p->page(layer, pos).v[pos % PageTokens][key_offset + t]);
        }
        sum = fmaf(scores[i], v, sum);
    }
    if constexpr (Split) {
        int base = ((row * 16 + head) * Parts + blockIdx.z) * PartSize;
        out[base + t] = sum;
        if (t == 0) {
            out[base + 256] = peak;
            out[base + 257] = denom;
        }
    } else {
        out[row * 4096 + head * 256 + t] = sum * sigmoid(q[256 + t]);
    }
}

// 先按每个分片的局部最大值归一化，再以全局最大值合并，保留完整的 Softmax 分母。
__global__ void merge_attention(const Params *p, int shift, const float *query, const float *shards,
                                float *out) {
    int row = blockIdx.y;
    int head = blockIdx.x;
    int visible = p->position + shift + row + 1;
    int parts = (min(visible / 4, MaxGroups) * 4 + visible % 4 + Tile - 1) / Tile;
    int t = threadIdx.x;
    const float *data = shards + (row * 16 + head) * Parts * PartSize;
    float peak = t < parts ? data[t * PartSize + 256] : -INFINITY;
    float maximum = reduce<true>(peak);
    __shared__ float scales[Parts];
    float denom = 0;
    if (t < parts) {
        scales[t] = expf(peak - maximum);
        denom = scales[t] * data[t * PartSize + 257];
    }
    denom = reduce(denom);
    float y = 0;
    for (int i = 0; i < parts; ++i)
        y = fmaf(data[i * PartSize + t], scales[i], y);
    out[row * 4096 + head * 256 + t] = (y / denom) * sigmoid(query[row * Width + head * 512 + 256 + t]);
}

struct Attention {
    Matrix q, k, v, index, output;
    const bf16 *qw, *kw, *iq, *ik;
    Attention(Weights &w, const string &s)
        : q(w.matrix(s + ".q_proj", Width, Hidden)), k(w.matrix(s + ".k_proj", 512, Hidden)),
          v(w.matrix(s + ".v_proj", 512, Hidden)),
          index(w.matrix(s + ".indexer.index_qk_proj", 640, Hidden)),
          output(w.matrix(s + ".o_proj", Hidden, 4096)), qw(w.param(s + ".q_norm.weight", {256})),
          kw(w.param(s + ".k_norm.weight", {256})), iq(w.param(s + ".indexer.q_layernorm.weight", {128})),
          ik(w.param(s + ".indexer.k_layernorm.weight", {128})) {}

    void run(Device &gpu, const Params *p, int layer, int shift, int n, int end, const float *x, float *y,
             float *query, float *key, float *value, float *qk, float *context, float *scores,
             u32 *selection, float *partial) const {
        projections(gpu, x, n, {q, query}, {k, key}, {v, value}, {index, qk});
        prepare_kv<<<dim3(18, n), 256, 0, gpu.stream>>>(p, layer, shift, query, key, value, qw, kw);
        prepare_index<<<dim3(5, n), 128, 0, gpu.stream>>>(p, layer, shift, qk, iq);
        compress_index<<<n, 128, 0, gpu.stream>>>(p, layer, shift, ik);
        if (!y)
            return;
        if (end / 4 > MaxGroups) {
            int pitch = end / 4;
            index_scores<<<dim3(std::min((pitch + 7) / 8, 256), n), 256, 0, gpu.stream>>>(
                p, layer, shift, qk, scores, pitch);
            select_groups<<<n, 256, 0, gpu.stream>>>(p, shift, scores, pitch, selection);
        }
        if (n <= DraftWidth) {
            attention<true>
                <<<dim3(16, n, Parts), 256, 0, gpu.stream>>>(p, layer, shift, query, selection, partial);
            merge_attention<<<dim3(16, n), 256, 0, gpu.stream>>>(p, shift, query, partial, context);
        } else {
            attention<false>
                <<<dim3(16, n), 256, 0, gpu.stream>>>(p, layer, shift, query, selection, context);
        }
        linear(gpu, output, context, y, n);
    }
};
}
