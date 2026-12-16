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

// 融合 prepare_kv 与 prepare_index，每全注意力层省去一次内核启动。
__global__ void prepare_kv_index(const Params *p, int layer, int shift, float *q, const float *k,
                                 const float *v, float *qk, const bf16 *qw, const bf16 *kw,
                                 const bf16 *iq) {
    pdl_wait();
    int head = blockIdx.x;
    int row = blockIdx.y;
    int pos = p->position + shift + row;
    int col = threadIdx.x;
    if (head < 18) {
        bool query = head < 16;
        int base = query ? row * Width + head * 512 : row * 512 + (head - 16) * 256;
        const float *x = query ? q + base : k + base;
        const bf16 *weight = query ? qw : kw;
        float a = x[col];
        float b = x[col ^ 32];
        float r = rsqrtf(reduce(a * a) / 256.f + 1e-6f);
        float y = rotary(p, a * r * (1.f + float(weight[col])), b * r * (1.f + float(weight[col ^ 32])),
                         pos, col);
        if (query) {
            q[base + col] = y;
        } else {
            auto &page = p->page(layer, pos);
            int i = (head - 16) * 256 + col;
            page.k[pos % PageTokens][i] = bf16(y);
            page.v[pos % PageTokens][i] = bf16(v[base + col]);
        }
        pdl_signal();
        return;
    }
    int ih = head - 18;
    float *src = qk + row * 640 + ih * 128;
    if (ih == 4) {
        if (col < 128)
            p->page(layer, pos).raw[pos % PageTokens][col] = src[col];
        pdl_signal();
        return;
    }
    float a = col < 128 ? src[col] : 0.f;
    float b = col < 128 ? src[col ^ 32] : 0.f;
    float r = rsqrtf(reduce(a * a) / 128.f + 1e-6f);
    if (col < 128)
        src[col] = rotary(p, a * r * (1.f + float(iq[col])), b * r * (1.f + float(iq[col ^ 32])), pos, col);
    pdl_signal();
}

// 树模式 KV 与索引键准备：同时支持主干全注意力（layer 0..9）与批量 MTP 树草拟（layer 10 -> tree_layer 0）。
__global__ void prepare_kv_index_tree(const Params *p, int layer, float *q, const float *k, const float *v,
                                      float *qk, const bf16 *qw, const bf16 *kw, const bf16 *iq) {
    pdl_wait();
    int head = blockIdx.x;
    int row = blockIdx.y;
    int u = p->tree.slot[row];
    int pos = p->position + p->tree.depth[u];
    int tl = layer == 10 ? 0 : layer;
    int col = threadIdx.x;
    if (head < 18) {
        bool query = head < 16;
        int base = query ? row * Width + head * 512 : row * 512 + (head - 16) * 256;
        const float *x = query ? q + base : k + base;
        const bf16 *weight = query ? qw : kw;
        float a = x[col];
        float b = x[col ^ 32];
        float r = rsqrtf(reduce(a * a) / 256.f + 1e-6f);
        float y = rotary(p, a * r * (1.f + float(weight[col])), b * r * (1.f + float(weight[col ^ 32])),
                         pos, col);
        if (query) {
            q[base + col] = y;
        } else {
            int i = (head - 16) * 256 + col;
            int dst = (tl * DraftWidth + u) * 512 + i;
            p->tree.kv_k[dst] = bf16(y);
            p->tree.kv_v[dst] = bf16(v[base + col]);
        }
        pdl_signal();
        return;
    }
    int ih = head - 18;
    float *src = qk + row * 640 + ih * 128;
    if (ih == 4) {
        if (col < 128)
            p->tree.kv_raw[(tl * DraftWidth + u) * 128 + col] = src[col];
        pdl_signal();
        return;
    }
    float a = col < 128 ? src[col] : 0.f;
    float b = col < 128 ? src[col ^ 32] : 0.f;
    float r = rsqrtf(reduce(a * a) / 128.f + 1e-6f);
    if (col < 128)
        src[col] = rotary(p, a * r * (1.f + float(iq[col])), b * r * (1.f + float(iq[col ^ 32])), pos, col);
    pdl_signal();
}

// 树模式分支局部 4-token 压缩索引键：深度 <= 7 的任一分支最多新完成 2 组（g0 = pos/4, g0+1）。
__global__ void tree_compress_index(const Params *p, int layer, const bf16 *weight) {
    pdl_wait();
    int row = blockIdx.x;
    int slot = blockIdx.y;
    int u = p->tree.slot[row];
    int tok_pos = p->position + p->tree.depth[u];
    int g0 = p->position / 4;
    int g = g0 + slot;
    if (g * 4 + 3 > tok_pos)
        return;
    int tl = layer == 10 ? 0 : layer;
    int col = threadIdx.x;
    float a = 0.f, b = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int t = g * 4 + i;
        const float *raw_row =
            t < p->position ? p->page(layer, t).raw[t % PageTokens]
                            : p->tree.kv_raw + (tl * DraftWidth + p->tree.anc[u][t - p->position]) * 128;
        a += raw_row[col] * 0.25f;
        b += raw_row[col ^ 32] * 0.25f;
    }
    float r = rsqrtf(reduce(a * a) / 128.f + 1e-6f);
    p->tree.kv_compact[((tl * DraftWidth + u) * 2 + slot) * 128 + col] =
        bf16(rotary(p, a * r * (1.f + float(weight[col])), b * r * (1.f + float(weight[col ^ 32])), g * 4,
                    col));
    pdl_signal();
}

__global__ void commit_tree_kv(const Params *p) {
    int d = blockIdx.x;
    int layer = blockIdx.y;
    int u = p->commit_path.nodes[d];
    int tok_pos = p->position + d;
    auto &page = p->page(layer, tok_pos);
    int slot = tok_pos % PageTokens;
    int t = threadIdx.x;
    const bf16 *sk = p->tree.kv_k + (layer * DraftWidth + u) * 512;
    const bf16 *sv = p->tree.kv_v + (layer * DraftWidth + u) * 512;
    reinterpret_cast<u32 *>(page.k[slot])[t] = reinterpret_cast<const u32 *>(sk)[t];
    reinterpret_cast<u32 *>(page.v[slot])[t] = reinterpret_cast<const u32 *>(sv)[t];
    if (t < 128)
        page.raw[slot][t] = p->tree.kv_raw[(layer * DraftWidth + u) * 128 + t];
}

// 单核融合 10 层全注意力压缩索引键更新，可直接入图。
__global__ void commit_tree_compress_all(const Params *p, const bf16 *const *iks) {
    int pos = p->position + blockIdx.x;
    if ((pos & 3) != 3)
        return;
    int layer = blockIdx.y;
    const bf16 *weight = iks[layer];
    int first = (pos - 3) % PageTokens;
    auto &page = p->page(layer, pos);
    int col = threadIdx.x;
    float a = 0.f, b = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        a += page.raw[first + i][col] * 0.25f;
        b += page.raw[first + i][col ^ 32] * 0.25f;
    }
    float r = rsqrtf(reduce(a * a) / 128.f + 1e-6f);
    page.compact[first / 4][col] = bf16(rotary(p, a * r * (1.f + float(weight[col])),
                                               b * r * (1.f + float(weight[col ^ 32])), pos - 3, col));
}

__global__ void compress_index(const Params *p, int layer, int shift, const bf16 *weight) {
    pdl_wait();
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
    pdl_signal();
}

__global__ void index_scores(const Params *p, int layer, int shift, const float *qk, float *scores,
                             int pitch) {
    pdl_wait();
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
    pdl_signal();
}

__global__ void index_scores_tree(const Params *p, int layer, const float *qk, float *scores, int pitch) {
    pdl_wait();
    int row = blockIdx.y;
    int u = p->tree.slot[row];
    int groups = (p->position + p->tree.depth[u] + 1) / 4;
    if (groups <= MaxGroups)
        return;
    int g0 = p->position / 4;
    int tl = layer == 10 ? 0 : layer;
    int lane = threadIdx.x & 31;
    for (int g = blockIdx.x * 8 + (threadIdx.x / 32); g < groups; g += gridDim.x * 8) {
        const bf16 *k = g < g0 ? p->page(layer, g * 4).compact[g % (PageTokens / 4)]
                               : p->tree.kv_compact + ((tl * DraftWidth + u) * 2 + (g - g0)) * 128;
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
    pdl_signal();
}

// QSA 分数非负。按最高有效字节逐次缩小第 512 名的范围，保留完整的 FP32 比较精度。
template <bool Tree = false>
__global__ void select_groups(const Params *p, int shift, const float *scores, int pitch, u32 *selected) {
    pdl_wait();
    int row = blockIdx.x;
    int groups =
        (p->position + (Tree ? int(p->tree.depth[p->tree.slot[row]]) : (shift + row)) + 1) / 4;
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
    pdl_signal();
}

__device__ __forceinline__ int source_token(const u32 *selection, int visible, int i) {
    if (visible / 4 <= MaxGroups)
        return i;
    if (i < 2048)
        return int(selection[i / 4]) * 4 + (i & 3);
    return (visible & ~3) + i - 2048;
}

constexpr int Tile = 32;
constexpr int Parts = (MaxGroups * 4 + 3 + Tile - 1) / Tile;
constexpr int PartSize = 260;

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

// 先按每个分片的局部最大值归一化，再以全局最大值合并；短批次直接打包进 xp/gsum 供 o_proj 使用。
template <bool PackX, bool Tree = false>
__global__ void merge_attention(const Params *p, int shift, const float *query, const float *shards,
                                float *out, uint4 *xp, float4 *gsum) {
    pdl_wait();
    int row = blockIdx.y;
    int head = blockIdx.x;
    int visible = p->position + (Tree ? int(p->tree.depth[p->tree.slot[row]]) : (shift + row)) + 1;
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
    float val = (y / denom) * sigmoid(query[row * Width + head * 512 + 256 + t]);
    if constexpr (PackX) {
        __shared__ float s_out[256];
        s_out[t] = val;
        __syncthreads();
        if (t < 64) {
            int g_local = t >> 4;
            int s = (t >> 2) & 3;
            int tid4 = t & 3;
            int k0 = g_local * 64 + s * 16 + tid4 * 2;
            float2 v0 = make_float2(s_out[k0], s_out[k0 + 1]);
            float2 v1 = make_float2(s_out[k0 + 8], s_out[k0 + 9]);
            int g = head * 4 + g_local;
            xp[(g * 4 + s) * 32 + row * 4 + tid4] = split_f16_pair(v0, v1);
            float ls = (v0.x + v0.y) + (v1.x + v1.y);
            ls += __shfl_xor_sync(0xffffffff, ls, 1);
            ls += __shfl_xor_sync(0xffffffff, ls, 2);
            if (tid4 == 0)
                reinterpret_cast<float *>(gsum + g * 8 + row)[s] = ls;
        }
    } else {
        out[row * 4096 + head * 256 + t] = val;
    }
    pdl_signal();
}

// 4-warp GQA-8 Tensor Core BF16 解码注意力（Tile=32，128-bit 协作载入 K/V，Tree 模式零掩码直接按祖先索引读取）。
template <bool Tree = false>
__global__ void attention_gqa_tc(const Params *p, int layer, int shift, const float * __restrict__ query,
                                 const u32 * __restrict__ groups, float * __restrict__ out) {
    pdl_wait();
    int kv_head = blockIdx.x;
    int row = blockIdx.y;
    int part = blockIdx.z;
    int u = Tree ? int(p->tree.slot[row]) : row;
    int visible = p->position + (Tree ? int(p->tree.depth[u]) : (shift + row)) + 1;
    int total_len = min(visible / 4, MaxGroups) * 4 + visible % 4;
    int block_first = part * Tile;
    int block_cnt = min(Tile, total_len - block_first);
    if (block_cnt <= 0)
        return;

    int warp = threadIdx.x >> 5; // 0..3
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    const u32 *selection = groups + row * MaxGroups;
    int key_offset = kv_head * 256;
    int tl = Tree ? (layer == 10 ? 0 : layer) : 0;

    __shared__ int s_pos[Tile];
    if (threadIdx.x < block_cnt)
        s_pos[threadIdx.x] = source_token(selection, visible, block_first + threadIdx.x);
    __syncthreads();

    __align__(16) __shared__ bf16 skv[Tile][256 + 8];
    for (int t = warp; t < Tile; t += 4) {
        if (t < block_cnt) {
            int pos = s_pos[t];
            const bf16 *k_src;
            if constexpr (Tree) {
                if (pos < p->position) {
                    k_src = p->page(layer, pos).k[pos % PageTokens] + key_offset;
                } else {
                    int anc_node = p->tree.anc[u][pos - p->position];
                    k_src = p->tree.kv_k + (tl * DraftWidth + anc_node) * 512 + key_offset;
                }
            } else {
                k_src = p->page(layer, pos).k[pos % PageTokens] + key_offset;
            }
            reinterpret_cast<uint4 *>(skv[t])[lane] = reinterpret_cast<const uint4 *>(k_src)[lane];
        } else {
            reinterpret_cast<uint4 *>(skv[t])[lane] = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    int t_half = warp >> 1;
    int k_half = warp & 1;
    int t0_base = t_half * 16;
    const float *qh = query + row * Width + (kv_head * 8 + gid) * 512 + k_half * 128;
    float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < 128; k += 16) {
        int kk = k_half * 128 + k;
        u32 a[4] = {
            *reinterpret_cast<const u32 *>(&skv[t0_base + gid][kk + tid4 * 2]),
            *reinterpret_cast<const u32 *>(&skv[t0_base + gid + 8][kk + tid4 * 2]),
            *reinterpret_cast<const u32 *>(&skv[t0_base + gid][kk + 8 + tid4 * 2]),
            *reinterpret_cast<const u32 *>(&skv[t0_base + gid + 8][kk + 8 + tid4 * 2]),
        };
        float2 v0 = *reinterpret_cast<const float2 *>(qh + k + tid4 * 2);
        float2 v1 = *reinterpret_cast<const float2 *>(qh + k + 8 + tid4 * 2);
        __nv_bfloat162 h0 = __float22bfloat162_rn(v0), h1 = __float22bfloat162_rn(v1);
        float2 f0 = __bfloat1622float2(h0), f1 = __bfloat1622float2(h1);
        __nv_bfloat162 l0 = __float22bfloat162_rn(make_float2(v0.x - f0.x, v0.y - f0.y));
        __nv_bfloat162 l1 = __float22bfloat162_rn(make_float2(v1.x - f1.x, v1.y - f1.y));
        u32 bhi[2] = {*reinterpret_cast<const u32 *>(&h0), *reinterpret_cast<const u32 *>(&h1)};
        u32 blo[2] = {*reinterpret_cast<const u32 *>(&l0), *reinterpret_cast<const u32 *>(&l1)};
        mma_m16n8k16_bf16(sc, a, bhi, sc);
        mma_m16n8k16_bf16(sc, a, blo, sc);
    }

    __shared__ float s_sc[2][2][8][16];
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    s_sc[t_half][k_half][c0][gid] = sc[0];
    s_sc[t_half][k_half][c1][gid] = sc[1];
    s_sc[t_half][k_half][c0][gid + 8] = sc[2];
    s_sc[t_half][k_half][c1][gid + 8] = sc[3];
    __syncthreads();

    for (int t = warp; t < Tile; t += 4) {
        if (t < block_cnt) {
            int pos = s_pos[t];
            const bf16 *v_src;
            if constexpr (Tree) {
                if (pos < p->position) {
                    v_src = p->page(layer, pos).v[pos % PageTokens] + key_offset;
                } else {
                    int anc_node = p->tree.anc[u][pos - p->position];
                    v_src = p->tree.kv_v + (tl * DraftWidth + anc_node) * 512 + key_offset;
                }
            } else {
                v_src = p->page(layer, pos).v[pos % PageTokens] + key_offset;
            }
            reinterpret_cast<uint4 *>(skv[t])[lane] = reinterpret_cast<const uint4 *>(v_src)[lane];
        } else {
            reinterpret_cast<uint4 *>(skv[t])[lane] = make_uint4(0, 0, 0, 0);
        }
    }

    __shared__ float s_peak[8], s_denom[8];
    __align__(16) __shared__ bf16 s_phi[8][32];
    __align__(16) __shared__ bf16 s_plo[8][32];
    if (threadIdx.x < 64) {
        int h = threadIdx.x >> 3;
        int sub = threadIdx.x & 7;
        int t0 = sub * 4;
        auto get_sc = [&](int idx) -> float {
            if (idx >= block_cnt)
                return -INFINITY;
            int th = idx >> 4, lo = idx & 15;
            return (s_sc[th][0][h][lo] + s_sc[th][1][h][lo]) * (1.f / 16.f);
        };
        float w0 = get_sc(t0), w1 = get_sc(t0 + 1), w2 = get_sc(t0 + 2), w3 = get_sc(t0 + 3);
        float pk = fmaxf(fmaxf(w0, w1), fmaxf(w2, w3));
        pk = fmaxf(pk, __shfl_xor_sync(0xffffffff, pk, 1));
        pk = fmaxf(pk, __shfl_xor_sync(0xffffffff, pk, 2));
        pk = fmaxf(pk, __shfl_xor_sync(0xffffffff, pk, 4));
        w0 = expf(w0 - pk);
        w1 = expf(w1 - pk);
        w2 = expf(w2 - pk);
        w3 = expf(w3 - pk);
        float dm = (w0 + w1) + (w2 + w3);
        dm += __shfl_xor_sync(0xffffffff, dm, 1);
        dm += __shfl_xor_sync(0xffffffff, dm, 2);
        dm += __shfl_xor_sync(0xffffffff, dm, 4);
        if (sub == 0) {
            s_peak[h] = pk;
            s_denom[h] = dm;
        }
        auto split_store = [&](int idx, float v) {
            bf16 hi = __float2bfloat16(v);
            bf16 lo = __float2bfloat16(v - float(hi));
            s_phi[h][idx] = hi;
            s_plo[h][idx] = lo;
        };
        split_store(t0, w0);
        split_store(t0 + 1, w1);
        split_store(t0 + 2, w2);
        split_store(t0 + 3, w3);
    }
    __syncthreads();

    for (int tile = 0; tile < 4; ++tile) {
        int d0 = warp * 64 + tile * 16;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int tk = 0; tk < Tile; tk += 16) {
            auto load_vt = [&](int dm, int t_off) -> u32 {
                __nv_bfloat162 pair = __halves2bfloat162(skv[t_off][dm], skv[t_off + 1][dm]);
                return *reinterpret_cast<const u32 *>(&pair);
            };
            u32 a[4] = {
                load_vt(d0 + gid, tk + tid4 * 2),
                load_vt(d0 + gid + 8, tk + tid4 * 2),
                load_vt(d0 + gid, tk + 8 + tid4 * 2),
                load_vt(d0 + gid + 8, tk + 8 + tid4 * 2),
            };
            u32 bhi[2] = {
                *reinterpret_cast<const u32 *>(&s_phi[gid][tk + tid4 * 2]),
                *reinterpret_cast<const u32 *>(&s_phi[gid][tk + 8 + tid4 * 2]),
            };
            u32 blo[2] = {
                *reinterpret_cast<const u32 *>(&s_plo[gid][tk + tid4 * 2]),
                *reinterpret_cast<const u32 *>(&s_plo[gid][tk + 8 + tid4 * 2]),
            };
            mma_m16n8k16_bf16(acc, a, bhi, acc);
            mma_m16n8k16_bf16(acc, a, blo, acc);
        }
        int base0 = ((row * 16 + kv_head * 8 + c0) * Parts + part) * PartSize;
        int base1 = ((row * 16 + kv_head * 8 + c1) * Parts + part) * PartSize;
        out[base0 + d0 + gid] = acc[0];
        out[base0 + d0 + gid + 8] = acc[2];
        out[base1 + d0 + gid] = acc[1];
        out[base1 + d0 + gid + 8] = acc[3];
    }
    if (threadIdx.x < 8) {
        int h = threadIdx.x;
        int base = ((row * 16 + kv_head * 8 + h) * Parts + part) * PartSize;
        out[base + 256] = s_peak[h];
        out[base + 257] = s_denom[h];
    }
    pdl_signal();
}

// 4-warp GQA-8 Tensor Core 在线 FlashAttention / FlashDecoding：兼顾长预填充（比标量快 ~10x）与大并发批解码。
template <bool BatchSlots, int Split>
__global__ void attention_gqa_tc_online(const Params *p, int layer, int shift,
                                        const float * __restrict__ query,
                                        const u32 * __restrict__ groups, float * __restrict__ out) {
    int kv_head = blockIdx.x;
    int row = blockIdx.y;
    int part = blockIdx.z;
    int visible =
        BatchSlots ? (p->batch_slots[row].position + shift + 1) : (p->position + shift + row + 1);
    int total_len = min(visible / 4, MaxGroups) * 4 + visible % 4;
    int tiles_total = (total_len + Tile - 1) / Tile;
    int t_per = (tiles_total + Split - 1) / Split;
    int tile_start = part * t_per;
    int tile_end = min(tiles_total, tile_start + t_per);

    if (tile_start >= tile_end) {
        if constexpr (Split > 1) {
            if (threadIdx.x < 8) {
                int h = threadIdx.x;
                int base = ((row * 16 + kv_head * 8 + h) * Split + part) * PartSize;
                out[base + 256] = -INFINITY;
                out[base + 257] = 0.f;
            }
        }
        return;
    }

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    const u32 *selection = groups + size_t(row) * MaxGroups;
    int key_offset = kv_head * 256;

    // 预载入当前查询切片并拆为双段 BF16，循环跨所有分块零重复访存。
    int t_half = warp >> 1;
    int k_half = warp & 1;
    int t0_base = t_half * 16;
    const float *qh = query + size_t(row) * Width + (kv_head * 8 + gid) * 512 + k_half * 128;
    u32 qhi[8][2], qlo[8][2];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int k = s * 16;
        float2 v0 = *reinterpret_cast<const float2 *>(qh + k + tid4 * 2);
        float2 v1 = *reinterpret_cast<const float2 *>(qh + k + 8 + tid4 * 2);
        __nv_bfloat162 h0 = __float22bfloat162_rn(v0), h1 = __float22bfloat162_rn(v1);
        float2 f0 = __bfloat1622float2(h0), f1 = __bfloat1622float2(h1);
        __nv_bfloat162 l0 = __float22bfloat162_rn(make_float2(v0.x - f0.x, v0.y - f0.y));
        __nv_bfloat162 l1 = __float22bfloat162_rn(make_float2(v1.x - f1.x, v1.y - f1.y));
        qhi[s][0] = *reinterpret_cast<const u32 *>(&h0);
        qhi[s][1] = *reinterpret_cast<const u32 *>(&h1);
        qlo[s][0] = *reinterpret_cast<const u32 *>(&l0);
        qlo[s][1] = *reinterpret_cast<const u32 *>(&l1);
    }

    __shared__ int s_pos[Tile];
    __align__(16) __shared__ bf16 skv[Tile][256 + 8];
    __shared__ float s_sc[2][2][8][16];
    __shared__ float s_m[8], s_l[8], s_alpha[8];
    __align__(16) __shared__ bf16 s_phi[8][32];
    __align__(16) __shared__ bf16 s_plo[8][32];

    if (threadIdx.x < 8) {
        s_m[threadIdx.x] = -INFINITY;
        s_l[threadIdx.x] = 0.f;
        s_alpha[threadIdx.x] = 0.f;
    }
    __syncthreads();

    float acc[4][4];
#pragma unroll
    for (int tile = 0; tile < 4; ++tile)
        acc[tile][0] = acc[tile][1] = acc[tile][2] = acc[tile][3] = 0.f;

    for (int ti = tile_start; ti < tile_end; ++ti) {
        int block_first = ti * Tile;
        int block_cnt = min(Tile, total_len - block_first);
        if (threadIdx.x < block_cnt)
            s_pos[threadIdx.x] = source_token(selection, visible, block_first + threadIdx.x);
        __syncthreads();

        for (int t = warp; t < Tile; t += 4) {
            if (t < block_cnt) {
                int pos = s_pos[t];
                const bf16 *k_src =
                    BatchSlots ? (p->batch_slots[row].page(layer, pos).k[pos % PageTokens] + key_offset)
                               : (p->page(layer, pos).k[pos % PageTokens] + key_offset);
                reinterpret_cast<uint4 *>(skv[t])[lane] = reinterpret_cast<const uint4 *>(k_src)[lane];
            } else {
                reinterpret_cast<uint4 *>(skv[t])[lane] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            int kk = k_half * 128 + s * 16;
            u32 a[4] = {
                *reinterpret_cast<const u32 *>(&skv[t0_base + gid][kk + tid4 * 2]),
                *reinterpret_cast<const u32 *>(&skv[t0_base + gid + 8][kk + tid4 * 2]),
                *reinterpret_cast<const u32 *>(&skv[t0_base + gid][kk + 8 + tid4 * 2]),
                *reinterpret_cast<const u32 *>(&skv[t0_base + gid + 8][kk + 8 + tid4 * 2]),
            };
            mma_m16n8k16_bf16(sc, a, qhi[s], sc);
            mma_m16n8k16_bf16(sc, a, qlo[s], sc);
        }
        s_sc[t_half][k_half][c0][gid] = sc[0];
        s_sc[t_half][k_half][c1][gid] = sc[1];
        s_sc[t_half][k_half][c0][gid + 8] = sc[2];
        s_sc[t_half][k_half][c1][gid + 8] = sc[3];
        __syncthreads();

        for (int t = warp; t < Tile; t += 4) {
            if (t < block_cnt) {
                int pos = s_pos[t];
                const bf16 *v_src =
                    BatchSlots ? (p->batch_slots[row].page(layer, pos).v[pos % PageTokens] + key_offset)
                               : (p->page(layer, pos).v[pos % PageTokens] + key_offset);
                reinterpret_cast<uint4 *>(skv[t])[lane] = reinterpret_cast<const uint4 *>(v_src)[lane];
            } else {
                reinterpret_cast<uint4 *>(skv[t])[lane] = make_uint4(0, 0, 0, 0);
            }
        }

        if (threadIdx.x < 64) {
            int h = threadIdx.x >> 3;
            int sub = threadIdx.x & 7;
            int t0 = sub * 4;
            auto get_sc = [&](int idx) -> float {
                if (idx >= block_cnt)
                    return -INFINITY;
                int th = idx >> 4, lo = idx & 15;
                return (s_sc[th][0][h][lo] + s_sc[th][1][h][lo]) * (1.f / 16.f);
            };
            float w0 = get_sc(t0), w1 = get_sc(t0 + 1), w2 = get_sc(t0 + 2), w3 = get_sc(t0 + 3);
            float pk = fmaxf(fmaxf(w0, w1), fmaxf(w2, w3));
            pk = fmaxf(pk, __shfl_xor_sync(0xffffffff, pk, 1));
            pk = fmaxf(pk, __shfl_xor_sync(0xffffffff, pk, 2));
            pk = fmaxf(pk, __shfl_xor_sync(0xffffffff, pk, 4));
            float m_old = s_m[h];
            float m_new = fmaxf(m_old, pk);
            float a_old = m_old == -INFINITY ? 0.f : expf(m_old - m_new);
            w0 = expf(w0 - m_new);
            w1 = expf(w1 - m_new);
            w2 = expf(w2 - m_new);
            w3 = expf(w3 - m_new);
            float dm = (w0 + w1) + (w2 + w3);
            dm += __shfl_xor_sync(0xffffffff, dm, 1);
            dm += __shfl_xor_sync(0xffffffff, dm, 2);
            dm += __shfl_xor_sync(0xffffffff, dm, 4);
            if (sub == 0) {
                s_m[h] = m_new;
                s_l[h] = s_l[h] * a_old + dm;
                s_alpha[h] = a_old;
            }
            auto split_store = [&](int idx, float v) {
                bf16 hi = __float2bfloat16(v);
                bf16 lo = __float2bfloat16(v - float(hi));
                s_phi[h][idx] = hi;
                s_plo[h][idx] = lo;
            };
            split_store(t0, w0);
            split_store(t0 + 1, w1);
            split_store(t0 + 2, w2);
            split_store(t0 + 3, w3);
        }
        __syncthreads();

        float a0 = s_alpha[c0], a1 = s_alpha[c1];
#pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            acc[tile][0] *= a0;
            acc[tile][2] *= a0;
            acc[tile][1] *= a1;
            acc[tile][3] *= a1;
            int d0 = warp * 64 + tile * 16;
#pragma unroll
            for (int tk = 0; tk < Tile; tk += 16) {
                auto load_vt = [&](int dm, int t_off) -> u32 {
                    __nv_bfloat162 pair = __halves2bfloat162(skv[t_off][dm], skv[t_off + 1][dm]);
                    return *reinterpret_cast<const u32 *>(&pair);
                };
                u32 a[4] = {
                    load_vt(d0 + gid, tk + tid4 * 2),
                    load_vt(d0 + gid + 8, tk + tid4 * 2),
                    load_vt(d0 + gid, tk + 8 + tid4 * 2),
                    load_vt(d0 + gid + 8, tk + 8 + tid4 * 2),
                };
                u32 bhi[2] = {
                    *reinterpret_cast<const u32 *>(&s_phi[gid][tk + tid4 * 2]),
                    *reinterpret_cast<const u32 *>(&s_phi[gid][tk + 8 + tid4 * 2]),
                };
                u32 blo[2] = {
                    *reinterpret_cast<const u32 *>(&s_plo[gid][tk + tid4 * 2]),
                    *reinterpret_cast<const u32 *>(&s_plo[gid][tk + 8 + tid4 * 2]),
                };
                mma_m16n8k16_bf16(acc[tile], a, bhi, acc[tile]);
                mma_m16n8k16_bf16(acc[tile], a, blo, acc[tile]);
            }
        }
        __syncthreads();
    }

    if constexpr (Split == 1) {
        float inv0 = 1.f / s_l[c0], inv1 = 1.f / s_l[c1];
        const float *qg0 = query + size_t(row) * Width + (kv_head * 8 + c0) * 512 + 256;
        const float *qg1 = query + size_t(row) * Width + (kv_head * 8 + c1) * 512 + 256;
        float *o0 = out + size_t(row) * 4096 + (kv_head * 8 + c0) * 256;
        float *o1 = out + size_t(row) * 4096 + (kv_head * 8 + c1) * 256;
#pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            int d0 = warp * 64 + tile * 16;
            o0[d0 + gid] = (acc[tile][0] * inv0) * sigmoid(qg0[d0 + gid]);
            o0[d0 + gid + 8] = (acc[tile][2] * inv0) * sigmoid(qg0[d0 + gid + 8]);
            o1[d0 + gid] = (acc[tile][1] * inv1) * sigmoid(qg1[d0 + gid]);
            o1[d0 + gid + 8] = (acc[tile][3] * inv1) * sigmoid(qg1[d0 + gid + 8]);
        }
    } else {
        int base0 = ((row * 16 + kv_head * 8 + c0) * Split + part) * PartSize;
        int base1 = ((row * 16 + kv_head * 8 + c1) * Split + part) * PartSize;
#pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            int d0 = warp * 64 + tile * 16;
            out[base0 + d0 + gid] = acc[tile][0];
            out[base0 + d0 + gid + 8] = acc[tile][2];
            out[base1 + d0 + gid] = acc[tile][1];
            out[base1 + d0 + gid + 8] = acc[tile][3];
        }
        if (threadIdx.x < 8) {
            int h = threadIdx.x;
            int base = ((row * 16 + kv_head * 8 + h) * Split + part) * PartSize;
            out[base + 256] = s_m[h];
            out[base + 257] = s_l[h];
        }
    }
}

template <int Split>
__global__ void merge_attention_split(const float * __restrict__ query, const float * __restrict__ shards,
                                      float * __restrict__ out) {
    int row = blockIdx.y;
    int head = blockIdx.x;
    int t = threadIdx.x;
    const float *data = shards + size_t(row * 16 + head) * Split * PartSize;
    float peaks[Split], denoms[Split];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < Split; ++i) {
        peaks[i] = data[i * PartSize + 256];
        denoms[i] = data[i * PartSize + 257];
        maximum = fmaxf(maximum, peaks[i]);
    }
    float total_denom = 0.f, y = 0.f;
#pragma unroll
    for (int i = 0; i < Split; ++i) {
        if (denoms[i] > 0.f) {
            float sc = expf(peaks[i] - maximum);
            total_denom += sc * denoms[i];
            y = fmaf(data[i * PartSize + t], sc, y);
        }
    }
    out[size_t(row) * 4096 + head * 256 + t] =
        (y / total_denom) * sigmoid(query[size_t(row) * Width + head * 512 + 256 + t]);
}

// 并发异构批次全注意力辅助核：每行读写各自会话的 KV 页、压缩键与稀疏分组。
__global__ void prepare_kv_index_batch(const BatchSlot *slots, int layer, int shift, float *q,
                                       const float *k, const float *v, float *qk, const bf16 *qw,
                                       const bf16 *kw, const bf16 *iq) {
    int head = blockIdx.x;
    int row = blockIdx.y;
    BatchSlot bs = slots[row];
    int pos = bs.position + shift;
    if (pos < 0)
        return;
    int col = threadIdx.x;
    if (head < 18) {
        bool query = head < 16;
        size_t base = query ? size_t(row) * Width + head * 512 : size_t(row) * 512 + (head - 16) * 256;
        const float *x = query ? q + base : k + base;
        const bf16 *weight = query ? qw : kw;
        float a = x[col];
        float b = x[col ^ 32];
        float r = rsqrtf(reduce(a * a) / 256.f + 1e-6f);
        float angle =
            col < 64 ? bs.rotary_position(pos, col) * powf(1e7f, -float(col & 31) / 32.f) : 0.f;
        float s_ang = 0.f, c_ang = 1.f;
        if (col < 64)
            sincosf(angle, &s_ang, &c_ang);
        float xa = a * r * (1.f + float(weight[col]));
        float xb = b * r * (1.f + float(weight[col ^ 32]));
        float y = col < 64 ? (xa * c_ang + (col < 32 ? -xb : xb) * s_ang) : xa;
        if (query) {
            q[base + col] = y;
        } else {
            auto &page = bs.page(layer, pos);
            int i = (head - 16) * 256 + col;
            page.k[pos % PageTokens][i] = bf16(y);
            page.v[pos % PageTokens][i] = bf16(v[base + col]);
        }
        return;
    }
    int ih = head - 18;
    float *src = qk + size_t(row) * 640 + ih * 128;
    if (ih == 4) {
        if (col < 128)
            bs.page(layer, pos).raw[pos % PageTokens][col] = src[col];
        return;
    }
    float a = col < 128 ? src[col] : 0.f;
    float b = col < 128 ? src[col ^ 32] : 0.f;
    float r = rsqrtf(reduce(a * a) / 128.f + 1e-6f);
    if (col < 128) {
        float xa = a * r * (1.f + float(iq[col]));
        float xb = b * r * (1.f + float(iq[col ^ 32]));
        if (col < 64) {
            float angle = bs.rotary_position(pos, col) * powf(1e7f, -float(col & 31) / 32.f);
            float s_ang, c_ang;
            sincosf(angle, &s_ang, &c_ang);
            src[col] = xa * c_ang + (col < 32 ? -xb : xb) * s_ang;
        } else {
            src[col] = xa;
        }
    }
}

__global__ void compress_index_batch(const BatchSlot *slots, int layer, int shift, const bf16 *weight) {
    BatchSlot bs = slots[blockIdx.x];
    int pos = bs.position + shift;
    if (pos < 0 || (pos & 3) != 3)
        return;
    int first = (pos - 3) % PageTokens;
    auto &page = bs.page(layer, pos);
    int col = threadIdx.x;
    float a = 0.f, b = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        a += page.raw[first + i][col] * 0.25f;
        b += page.raw[first + i][col ^ 32] * 0.25f;
    }
    float r = rsqrtf(reduce(a * a) / 128.f + 1e-6f);
    float xa = a * r * (1.f + float(weight[col]));
    float xb = b * r * (1.f + float(weight[col ^ 32]));
    if (col < 64) {
        float angle = bs.rotary_position(pos - 3, col) * powf(1e7f, -float(col & 31) / 32.f);
        float s_ang, c_ang;
        sincosf(angle, &s_ang, &c_ang);
        page.compact[first / 4][col] = bf16(xa * c_ang + (col < 32 ? -xb : xb) * s_ang);
    } else {
        page.compact[first / 4][col] = bf16(xa);
    }
}

__global__ void index_scores_batch(const BatchSlot *slots, int layer, int shift, const float *qk,
                                   float *scores, int pitch) {
    int row = blockIdx.y;
    BatchSlot bs = slots[row];
    int groups = (bs.position + shift + 1) / 4;
    if (groups <= MaxGroups)
        return;
    int lane = threadIdx.x & 31;
    for (int g = blockIdx.x * 8 + (threadIdx.x / 32); g < groups; g += gridDim.x * 8) {
        const auto *k = bs.page(layer, g * 4).compact[g % (PageTokens / 4)];
        float total = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = 0.f;
#pragma unroll
            for (int i = lane; i < 128; i += 32)
                dot += float(k[i]) * qk[size_t(row) * 640 + h * 128 + i];
            total += fmaxf(0.f, warp_sum(dot));
        }
        if (lane == 0)
            scores[size_t(row) * pitch + g] = total;
    }
}

__global__ void select_groups_batch(const BatchSlot *slots, int shift, const float *scores, int pitch,
                                    u32 *selected) {
    int row = blockIdx.x;
    int groups = (slots[row].position + shift + 1) / 4;
    if (groups <= MaxGroups)
        return;
    using Scan = cub::BlockScan<u32, 256>;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ u32 counts[256], threshold, needed;
    int t = threadIdx.x;
    scores += size_t(row) * pitch;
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
            selected[size_t(row) * MaxGroups + k] = pos;
        }
        higher += sum & 65535u;
        equal += sum >> 16;
        __syncthreads();
        if (higher + min(equal, rank) == MaxGroups)
            break;
    }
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

    bool run(Device &gpu, const Params *p, int layer, int shift, int n, int end, const float *x, float *y,
             float *query, float *key, float *value, float *qk, float *context, float *scores,
             u32 *selection, float *partial, float *split_part, uint4 *xp, float4 *gsum,
             bool x_ready = false, bool allow_split8 = false, bool tree = false) const {
        projections(gpu, x, n, xp, gsum, x_ready, {q, query}, {k, key}, {v, value}, {index, qk});
        if (tree) {
            launch_pdl(dim3(23, n), 256, gpu.stream, prepare_kv_index_tree, p, layer, query,
                       (const float *)key, (const float *)value, qk, qw, kw, iq);
            if (!y)
                return false;
            if (end / 4 > MaxGroups) {
                int pitch = end / 4;
                launch_pdl(dim3(n, 2), 128, gpu.stream, tree_compress_index, p, layer, ik);
                launch_pdl(dim3(std::min((pitch + 7) / 8, 256), n), 256, gpu.stream, index_scores_tree, p,
                           layer, (const float *)qk, scores, pitch);
                launch_pdl(n, 256, gpu.stream, select_groups<true>, p, 0, (const float *)scores, pitch,
                           selection);
            }
            launch_pdl(dim3(2, n, Parts), 128, gpu.stream, attention_gqa_tc<true>, p, layer, 0,
                       (const float *)query, (const u32 *)selection, partial);
            if (allow_split8 && output.pw) {
                launch_pdl(dim3(16, n), 256, gpu.stream, merge_attention<true, true>, p, 0,
                           (const float *)query, (const float *)partial, context, xp, gsum);
                linear_out_split8(gpu, output, context, split_part, xp, gsum, n, true);
                return true;
            }
            launch_pdl(dim3(16, n), 256, gpu.stream, merge_attention<false, true>, p, 0,
                       (const float *)query, (const float *)partial, context, xp, gsum);
            linear(gpu, output, context, y, n, xp, gsum);
            return false;
        }
        launch_pdl(dim3(23, n), 256, gpu.stream, prepare_kv_index, p, layer, shift, query,
                   (const float *)key, (const float *)value, qk, qw, kw, iq);
        launch_pdl(n, 128, gpu.stream, compress_index, p, layer, shift, ik);
        if (!y)
            return false;
        if (end / 4 > MaxGroups) {
            int pitch = end / 4;
            launch_pdl(dim3(std::min((pitch + 7) / 8, 256), n), 256, gpu.stream, index_scores, p, layer,
                       shift, (const float *)qk, scores, pitch);
            launch_pdl(n, 256, gpu.stream, select_groups<false>, p, shift, (const float *)scores, pitch,
                       selection);
        }
        if (n <= DraftWidth) {
            launch_pdl(dim3(2, n, Parts), 128, gpu.stream, attention_gqa_tc<false>, p, layer, shift,
                       (const float *)query, (const u32 *)selection, partial);
            if (allow_split8 && output.pw) {
                launch_pdl(dim3(16, n), 256, gpu.stream, merge_attention<true, false>, p, shift,
                           (const float *)query, (const float *)partial, context, xp, gsum);
                linear_out_split8(gpu, output, context, split_part, xp, gsum, n, true);
                return true;
            }
            launch_pdl(dim3(16, n), 256, gpu.stream, merge_attention<false, false>, p, shift,
                       (const float *)query, (const float *)partial, context, xp, gsum);
        } else {
            if (n <= 24) {
                attention_gqa_tc_online<false, 8><<<dim3(2, n, 8), 128, 0, gpu.stream>>>(
                    p, layer, shift, query, selection, partial);
                merge_attention_split<8><<<dim3(16, n), 256, 0, gpu.stream>>>(query, partial, context);
            } else if (n <= 64) {
                attention_gqa_tc_online<false, 4><<<dim3(2, n, 4), 128, 0, gpu.stream>>>(
                    p, layer, shift, query, selection, partial);
                merge_attention_split<4><<<dim3(16, n), 256, 0, gpu.stream>>>(query, partial, context);
            } else if (n <= 128) {
                attention_gqa_tc_online<false, 2><<<dim3(2, n, 2), 128, 0, gpu.stream>>>(
                    p, layer, shift, query, selection, partial);
                merge_attention_split<2><<<dim3(16, n), 256, 0, gpu.stream>>>(query, partial, context);
            } else {
                attention_gqa_tc_online<false, 1><<<dim3(2, n, 1), 128, 0, gpu.stream>>>(
                    p, layer, shift, query, selection, context);
            }
        }
        linear(gpu, output, context, y, n, xp, gsum);
        return false;
    }

    void run_batch(Device &gpu, const Params *p, const BatchSlot *slots, int layer, int shift, int n,
                   int max_end, const float *x, float *y, float *query, float *key, float *value, float *qk,
                   float *context, float *scores, u32 *selection, float *partial, uint4 *xp, float4 *gsum,
                   bool x_ready = false) const {
        projections(gpu, x, n, xp, gsum, x_ready, {q, query}, {k, key}, {v, value}, {index, qk});
        prepare_kv_index_batch<<<dim3(23, n), 256, 0, gpu.stream>>>(slots, layer, shift, query, key, value,
                                                                    qk, qw, kw, iq);
        compress_index_batch<<<n, 128, 0, gpu.stream>>>(slots, layer, shift, ik);
        if (!y)
            return;
        if (max_end / 4 > MaxGroups) {
            int pitch = max_end / 4;
            index_scores_batch<<<dim3(std::min((pitch + 7) / 8, 256), n), 256, 0, gpu.stream>>>(
                slots, layer, shift, qk, scores, pitch);
            select_groups_batch<<<n, 256, 0, gpu.stream>>>(slots, shift, scores, pitch, selection);
        }
        if (n <= 8) {
            attention_gqa_tc_online<true, 16><<<dim3(2, n, 16), 128, 0, gpu.stream>>>(
                p, layer, shift, query, selection, partial);
            merge_attention_split<16><<<dim3(16, n), 256, 0, gpu.stream>>>(query, partial, context);
        } else if (n <= 24) {
            attention_gqa_tc_online<true, 8><<<dim3(2, n, 8), 128, 0, gpu.stream>>>(
                p, layer, shift, query, selection, partial);
            merge_attention_split<8><<<dim3(16, n), 256, 0, gpu.stream>>>(query, partial, context);
        } else if (n <= 64) {
            attention_gqa_tc_online<true, 4><<<dim3(2, n, 4), 128, 0, gpu.stream>>>(
                p, layer, shift, query, selection, partial);
            merge_attention_split<4><<<dim3(16, n), 256, 0, gpu.stream>>>(query, partial, context);
        } else if (n <= 128) {
            attention_gqa_tc_online<true, 2><<<dim3(2, n, 2), 128, 0, gpu.stream>>>(
                p, layer, shift, query, selection, partial);
            merge_attention_split<2><<<dim3(16, n), 256, 0, gpu.stream>>>(query, partial, context);
        } else {
            attention_gqa_tc_online<true, 1><<<dim3(2, n, 1), 128, 0, gpu.stream>>>(
                p, layer, shift, query, selection, context);
        }
        linear(gpu, output, context, y, n, xp, gsum);
    }
};
}
