#pragma once
#include "linear.cuh"
#include "moe.cuh"
#include <cub/block/block_scan.cuh>

namespace flux {

constexpr int StdPageTokens = 256;
constexpr int StdMaxLayers = 128;
constexpr int StdMaxTopK = 16;

struct StdConfig {
    int hidden;
    int intermediate;
    int layers;
    int vocab;
    int q_heads;
    int kv_heads;
    int head_dim;
    int num_experts;
    int top_k;
    int moe_intermediate;
    int norm_topk_prob;
    int has_qk_norm;
    int has_qkv_bias;
    int tie_embeddings;
    int quant_kind; // 0=Dense, 1=MLX, 2=AWQ, 3=GPTQ, 4=FP8
    int quant_group;
    int quant_sym;
    int quant_auto_round;
    int fp8_block_n;
    int fp8_block_k;
    int fp8_kv;
    float rms_eps;
    float rope_theta;
    float rope_factor;
    float rope_low_freq;
    float rope_high_freq;
    int rope_orig_max;
    uint8_t layer_is_moe[StdMaxLayers];

    int q_width() const { return q_heads * head_dim; }
    int kv_width() const { return kv_heads * head_dim; }
    size_t kv_layer_bytes() const {
        if (fp8_kv)
            return size_t(2) * StdPageTokens * (size_t(kv_width()) + size_t(kv_heads) * sizeof(float));
        return size_t(2) * StdPageTokens * kv_width() * sizeof(bf16);
    }
    size_t kv_page_bytes() const { return size_t(layers) * kv_layer_bytes(); }
};

struct StdBatchSlot {
    bf16 **pages;
    int position;
    u32 mask0;
    u32 mask1;
    int topk_k; // 0=dense, -1=greedy, 1..64=TopK
};

struct StdParams {
    bf16 **pages;
    int position;
    const StdBatchSlot *batch_slots;
};

struct StdSession {
    size_t context;
    size_t page_bytes;
    std::vector<std::shared_ptr<Buffer>> pages;
    Buffer table;

    StdSession(size_t limit, size_t page_bytes, const StdSession *source)
        : context(limit), page_bytes(page_bytes),
          table(((limit + StdPageTokens - 1) / StdPageTokens) * sizeof(bf16 *)) {
        if (source) {
            require(source->context == context && source->page_bytes == page_bytes,
                    "Standard CUDA 会话配置不一致");
            pages = source->pages;
            if (!pages.empty()) {
                check(cudaMemcpy(table.ptr, source->table.ptr, pages.size() * sizeof(bf16 *),
                                 cudaMemcpyDeviceToDevice));
            }
        }
        check(cudaStreamSynchronize(nullptr));
    }

    void prepare(Device &gpu, size_t pos, size_t count) {
        require(pos + count <= context && count > 0, "Standard CUDA KV 超出上下文上限");
        size_t first = pos / StdPageTokens;
        size_t end = (pos + count + StdPageTokens - 1) / StdPageTokens;
        require(first <= pages.size(), "Standard CUDA KV 缺少历史页");
        for (size_t i = first; i < end; ++i) {
            if (i < pages.size() && pages[i].unique())
                continue;
            auto page = std::make_shared<Buffer>(page_bytes);
            if (i < pages.size()) {
                if (i * StdPageTokens < pos) {
                    check(cudaMemcpyAsync(page->ptr, pages[i]->ptr, page_bytes, cudaMemcpyDeviceToDevice,
                                          gpu.stream));
                }
                pages[i] = page;
            } else {
                pages.push_back(page);
            }
            gpu.upload(table.as<bf16 *>() + i, &page->ptr, sizeof(void *));
        }
    }
};

__global__ void std_embedding(Matrix weight, const u32 *ids, float *out, int hidden) {
    int col = blockIdx.x * 256 + threadIdx.x;
    if (col >= hidden)
        return;
    int row = blockIdx.y;
    out[size_t(row) * hidden + col] = weight.get(size_t(ids[row]) * hidden + col);
}

__global__ void std_rms(const float * __restrict__ x, const bf16 * __restrict__ weight,
                        float * __restrict__ out, int hidden, float eps) {
    int row = blockIdx.x;
    const float4 *src = reinterpret_cast<const float4 *>(x + size_t(row) * hidden);
    float4 *dst = reinterpret_cast<float4 *>(out + size_t(row) * hidden);
    int n4 = hidden >> 2;
    float sum = 0.f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        float4 v = src[i];
        sum = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum))));
    }
    float r = rsqrtf(reduce(sum) / float(hidden) + eps);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        float4 v = src[i];
        float2 w0 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(weight)[i * 2]);
        float2 w1 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(weight)[i * 2 + 1]);
        dst[i] = make_float4(v.x * r * w0.x, v.y * r * w0.y, v.z * r * w1.x, v.w * r * w1.y);
    }
}

__global__ void std_add_rms(float * __restrict__ residual, const float * __restrict__ delta,
                            const bf16 * __restrict__ weight, float * __restrict__ out, int hidden,
                            float eps) {
    int row = blockIdx.x;
    float4 *res = reinterpret_cast<float4 *>(residual + size_t(row) * hidden);
    const float4 *del = reinterpret_cast<const float4 *>(delta + size_t(row) * hidden);
    float4 *dst = reinterpret_cast<float4 *>(out + size_t(row) * hidden);
    int n4 = hidden >> 2;
    float sum = 0.f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        float4 a = res[i], b = del[i];
        float4 v = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        res[i] = v;
        sum = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum))));
    }
    float r = rsqrtf(reduce(sum) / float(hidden) + eps);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        float4 v = res[i];
        float2 w0 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(weight)[i * 2]);
        float2 w1 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(weight)[i * 2 + 1]);
        dst[i] = make_float4(v.x * r * w0.x, v.y * r * w0.y, v.z * r * w1.x, v.w * r * w1.y);
    }
}

__global__ void std_add(float *residual, const float *delta, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        residual[i] += delta[i];
}

__global__ void std_swiglu(float *gate, const float *up, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        gate[i] = silu(gate[i]) * up[i];
}

__device__ __forceinline__ float std_rope_inv_freq(int d, int head_dim, float theta, float factor,
                                                   float low_f, float high_f, int orig_max) {
    float inv_freq = powf(theta, -2.f * float(d) / float(head_dim));
    if (factor > 0.f) {
        float wavelen = 6.28318530717958647692f / inv_freq;
        float low_w = float(orig_max) / low_f;
        float high_w = float(orig_max) / high_f;
        if (wavelen > low_w) {
            inv_freq /= factor;
        } else if (wavelen >= high_w) {
            float smooth = (float(orig_max) / wavelen - low_f) / (high_f - low_f);
            inv_freq = (1.f - smooth) * inv_freq / factor + smooth * inv_freq;
        }
    }
    return inv_freq;
}

// 融合 QKV Bias + QK-RMSNorm (Qwen3) + NeoX/Llama3 RoPE + Paged BF16/FP8 KV 写入（支持单会话与并发批）。
template <bool BatchMode, bool Fp8Kv = false>
__global__ void std_prepare_qkv(const StdParams *p, int layer, int q_heads, int kv_heads, int head_dim,
                                float eps, float theta, float factor, float low_f, float high_f,
                                int orig_max, float *q, const float *k, const float *v, const bf16 *qb,
                                const bf16 *kb, const bf16 *vb, const bf16 *qn, const bf16 *kn) {
    int head = blockIdx.x;
    int row = blockIdx.y;
    int col = threadIdx.x;
    if (col >= head_dim)
        return;
    int half = head_dim >> 1;
    int kv_width = kv_heads * head_dim;
    int pos = BatchMode ? p->batch_slots[row].position : (p->position + row);
    bf16 **pages = BatchMode ? p->batch_slots[row].pages : p->pages;
    bool is_q = head < q_heads;
    int h = is_q ? head : (head - q_heads);
    size_t q_stride = size_t(q_heads) * head_dim;
    float val = is_q ? q[size_t(row) * q_stride + h * head_dim + col]
                     : k[size_t(row) * kv_width + h * head_dim + col];
    if (is_q && qb)
        val += float(qb[h * head_dim + col]);
    if (!is_q && kb)
        val += float(kb[h * head_dim + col]);
    __shared__ float s_head[256];
    s_head[col] = val;
    __syncthreads();

    const bf16 *norm_w = is_q ? qn : kn;
    if (norm_w) {
        float sq = val * val;
        float r = rsqrtf(reduce(sq) / float(head_dim) + eps);
        s_head[col] = val * r * float(norm_w[col]);
        __syncthreads();
    }

    int d = col < half ? col : (col - half);
    float inv_freq = std_rope_inv_freq(d, head_dim, theta, factor, low_f, high_f, orig_max);
    float s_ang, c_ang;
    sincosf(float(pos) * inv_freq, &s_ang, &c_ang);
    float x0 = s_head[d], x1 = s_head[d + half];
    float rot = col < half ? (x0 * c_ang - x1 * s_ang) : (x1 * c_ang + x0 * s_ang);

    if (is_q) {
        q[size_t(row) * q_stride + h * head_dim + col] = rot;
    } else if constexpr (!Fp8Kv) {
        bf16 *page = pages[pos / StdPageTokens];
        size_t layer_base = size_t(layer) * 2 * StdPageTokens * kv_width;
        size_t slot_off = size_t(pos % StdPageTokens) * kv_width + h * head_dim + col;
        page[layer_base + slot_off] = bf16(rot);
        float vv = v[size_t(row) * kv_width + h * head_dim + col];
        if (vb)
            vv += float(vb[h * head_dim + col]);
        page[layer_base + size_t(StdPageTokens) * kv_width + slot_off] = bf16(vv);
    } else {
        uint8_t *page = reinterpret_cast<uint8_t *>(pages[pos / StdPageTokens]);
        size_t layer_bytes =
            size_t(2) * StdPageTokens * (size_t(kv_width) + size_t(kv_heads) * sizeof(float));
        uint8_t *lptr = page + size_t(layer) * layer_bytes;
        uint8_t *k_data = lptr;
        uint8_t *v_data = lptr + size_t(StdPageTokens) * kv_width;
        float *k_scales = reinterpret_cast<float *>(v_data + size_t(StdPageTokens) * kv_width);
        float *v_scales = k_scales + size_t(StdPageTokens) * kv_heads;
        int slot = pos % StdPageTokens;

        float k_amax = reduce<true>(fabsf(rot));
        float k_sc = fmaxf(k_amax * (1.f / 448.f), 1e-6f);
        s_head[col] = rot / k_sc;
        __syncthreads();
        if (col < half) {
            uint16_t two = float2_to_fp8x2(s_head[col * 2], s_head[col * 2 + 1]);
            *reinterpret_cast<uint16_t *>(k_data + size_t(slot) * kv_width + h * head_dim + col * 2) = two;
        }
        if (col == 0)
            k_scales[size_t(slot) * kv_heads + h] = k_sc;
        __syncthreads();

        float vv = v[size_t(row) * kv_width + h * head_dim + col];
        if (vb)
            vv += float(vb[h * head_dim + col]);
        float v_amax = reduce<true>(fabsf(vv));
        float v_sc = fmaxf(v_amax * (1.f / 448.f), 1e-6f);
        s_head[col] = vv / v_sc;
        __syncthreads();
        if (col < half) {
            uint16_t two = float2_to_fp8x2(s_head[col * 2], s_head[col * 2 + 1]);
            *reinterpret_cast<uint16_t *>(v_data + size_t(slot) * kv_width + h * head_dim + col * 2) = two;
        }
        if (col == 0)
            v_scales[size_t(slot) * kv_heads + h] = v_sc;
    }
}

constexpr int StdAttnTile = 32;

// 通用 Blackwell Tensor Core BF16/FP8-KV 在线 FlashAttention / FlashDecoding（支持 HeadDim=64/128/256 与任意 GQA 比例）。
template <bool BatchMode, int Split, int HeadDim, bool Fp8Kv = false>
__global__ void std_attn_tc_online(const StdParams *p, int layer, int q_heads, int kv_heads,
                                   const float * __restrict__ query, float * __restrict__ out) {
    constexpr int HalfD = HeadDim / 2;
    constexpr int KSteps = HalfD / 16;
    constexpr int VTiles = HeadDim / 64; // 1 for 64, 2 for 128, 4 for 256
    constexpr int PartStride = HeadDim + 4;

    int gqa = q_heads / kv_heads;
    int groups_per_kv = (gqa + 7) / 8;
    int kv_head = blockIdx.x / groups_per_kv;
    int sub_g = blockIdx.x % groups_per_kv;
    int q_h0 = kv_head * gqa + sub_g * 8;
    int q_cnt = min(8, (kv_head + 1) * gqa - q_h0);
    int row = blockIdx.y;
    int part = blockIdx.z;

    int visible = BatchMode ? (p->batch_slots[row].position + 1) : (p->position + row + 1);
    int tiles_total = (visible + StdAttnTile - 1) / StdAttnTile;
    int t_per = (tiles_total + Split - 1) / Split;
    int tile_start = part * t_per;
    int tile_end = min(tiles_total, tile_start + t_per);

    if (tile_start >= tile_end) {
        if constexpr (Split > 1) {
            if (threadIdx.x < q_cnt) {
                int h = threadIdx.x;
                size_t base = (size_t(row * q_heads + q_h0 + h) * Split + part) * PartStride;
                out[base + HeadDim] = -INFINITY;
                out[base + HeadDim + 1] = 0.f;
            }
        }
        return;
    }

    bf16 **pages = BatchMode ? p->batch_slots[row].pages : p->pages;
    int kv_width = kv_heads * HeadDim;
    size_t layer_base = size_t(layer) * 2 * StdPageTokens * kv_width;
    size_t v_layer_off = layer_base + size_t(StdPageTokens) * kv_width;
    int key_offset = kv_head * HeadDim;
    size_t q_stride = size_t(q_heads) * HeadDim;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    int t_half = warp >> 1;
    int k_half = warp & 1;
    int t0_base = t_half * 16;

    u32 qhi[KSteps][2], qlo[KSteps][2];
    const float *qh = gid < q_cnt
                          ? (query + size_t(row) * q_stride + size_t(q_h0 + gid) * HeadDim + k_half * HalfD)
                          : nullptr;
#pragma unroll
    for (int s = 0; s < KSteps; ++s) {
        if (qh) {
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
        } else {
            qhi[s][0] = qhi[s][1] = qlo[s][0] = qlo[s][1] = 0u;
        }
    }

    __align__(16) __shared__ bf16 skv[StdAttnTile][HeadDim + 8];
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

    float acc[VTiles][4];
#pragma unroll
    for (int tile = 0; tile < VTiles; ++tile)
        acc[tile][0] = acc[tile][1] = acc[tile][2] = acc[tile][3] = 0.f;

    float inv_sqrt_d = rsqrtf(float(HeadDim));
    constexpr int VecsPerHead = HeadDim / 8; // uint4 holds 8 bf16s (8 for 64, 16 for 128, 32 for 256)
    size_t fp8_layer_bytes =
        size_t(2) * StdPageTokens * (size_t(kv_width) + size_t(kv_heads) * sizeof(float));

    auto load_fp8_vec8 = [&](const uint8_t *src, float sc, int vec_idx) -> uint4 {
        uint2 raw8 = reinterpret_cast<const uint2 *>(src)[vec_idx];
        u32 h0 = decode_fp8_f16(raw8.x, 0), h1 = decode_fp8_f16(raw8.x, 16);
        u32 h2 = decode_fp8_f16(raw8.y, 0), h3 = decode_fp8_f16(raw8.y, 16);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h1));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&h2));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&h3));
        __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(f0.x * sc, f0.y * sc));
        __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(f1.x * sc, f1.y * sc));
        __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(f2.x * sc, f2.y * sc));
        __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(f3.x * sc, f3.y * sc));
        return make_uint4(*reinterpret_cast<const u32 *>(&b0), *reinterpret_cast<const u32 *>(&b1),
                          *reinterpret_cast<const u32 *>(&b2), *reinterpret_cast<const u32 *>(&b3));
    };

    for (int ti = tile_start; ti < tile_end; ++ti) {
        int block_first = ti * StdAttnTile;
        int block_cnt = min(StdAttnTile, visible - block_first);

        for (int t = warp; t < StdAttnTile; t += 4) {
            if (lane < VecsPerHead) {
                if (t < block_cnt) {
                    int pos = block_first + t;
                    if constexpr (!Fp8Kv) {
                        const bf16 *k_src = pages[pos / StdPageTokens] + layer_base +
                                            size_t(pos % StdPageTokens) * kv_width + key_offset;
                        reinterpret_cast<uint4 *>(skv[t])[lane] = reinterpret_cast<const uint4 *>(k_src)[lane];
                    } else {
                        const uint8_t *lptr = reinterpret_cast<const uint8_t *>(pages[pos / StdPageTokens]) +
                                              size_t(layer) * fp8_layer_bytes;
                        int slot = pos % StdPageTokens;
                        const uint8_t *k_src = lptr + size_t(slot) * kv_width + key_offset;
                        const float *k_sc =
                            reinterpret_cast<const float *>(lptr + size_t(2) * StdPageTokens * kv_width);
                        float sc = k_sc[size_t(slot) * kv_heads + kv_head];
                        reinterpret_cast<uint4 *>(skv[t])[lane] = load_fp8_vec8(k_src, sc, lane);
                    }
                } else {
                    reinterpret_cast<uint4 *>(skv[t])[lane] = make_uint4(0, 0, 0, 0);
                }
            }
        }
        __syncthreads();

        float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < KSteps; ++s) {
            int kk = k_half * HalfD + s * 16;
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

        for (int t = warp; t < StdAttnTile; t += 4) {
            if (lane < VecsPerHead) {
                if (t < block_cnt) {
                    int pos = block_first + t;
                    if constexpr (!Fp8Kv) {
                        const bf16 *v_src = pages[pos / StdPageTokens] + v_layer_off +
                                            size_t(pos % StdPageTokens) * kv_width + key_offset;
                        reinterpret_cast<uint4 *>(skv[t])[lane] = reinterpret_cast<const uint4 *>(v_src)[lane];
                    } else {
                        const uint8_t *lptr = reinterpret_cast<const uint8_t *>(pages[pos / StdPageTokens]) +
                                              size_t(layer) * fp8_layer_bytes;
                        int slot = pos % StdPageTokens;
                        const uint8_t *v_src =
                            lptr + size_t(StdPageTokens) * kv_width + size_t(slot) * kv_width + key_offset;
                        const float *v_sc =
                            reinterpret_cast<const float *>(lptr + size_t(2) * StdPageTokens * kv_width) +
                            size_t(StdPageTokens) * kv_heads;
                        float scv = v_sc[size_t(slot) * kv_heads + kv_head];
                        reinterpret_cast<uint4 *>(skv[t])[lane] = load_fp8_vec8(v_src, scv, lane);
                    }
                } else {
                    reinterpret_cast<uint4 *>(skv[t])[lane] = make_uint4(0, 0, 0, 0);
                }
            }
        }

        if (threadIdx.x < 64) {
            int h = threadIdx.x >> 3;
            int sub = threadIdx.x & 7;
            int t0 = sub * 4;
            auto get_sc = [&](int idx) -> float {
                if (idx >= block_cnt || h >= q_cnt)
                    return -INFINITY;
                int th = idx >> 4, lo = idx & 15;
                return (s_sc[th][0][h][lo] + s_sc[th][1][h][lo]) * inv_sqrt_d;
            };
            float w0 = get_sc(t0), w1 = get_sc(t0 + 1), w2 = get_sc(t0 + 2), w3 = get_sc(t0 + 3);
            float pk = fmaxf(fmaxf(w0, w1), fmaxf(w2, w3));
            pk = fmaxf(pk, __shfl_xor_sync(0xffffffff, pk, 1));
            pk = fmaxf(pk, __shfl_xor_sync(0xffffffff, pk, 2));
            pk = fmaxf(pk, __shfl_xor_sync(0xffffffff, pk, 4));
            float m_old = s_m[h];
            float m_new = fmaxf(m_old, pk);
            float a_old = m_old == -INFINITY ? 0.f : expf(m_old - m_new);
            if (h < q_cnt) {
                w0 = expf(w0 - m_new);
                w1 = expf(w1 - m_new);
                w2 = expf(w2 - m_new);
                w3 = expf(w3 - m_new);
            } else {
                w0 = w1 = w2 = w3 = 0.f;
            }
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
        for (int tile = 0; tile < VTiles; ++tile) {
            acc[tile][0] *= a0;
            acc[tile][2] *= a0;
            acc[tile][1] *= a1;
            acc[tile][3] *= a1;
            int d0 = warp * (VTiles * 16) + tile * 16;
#pragma unroll
            for (int tk = 0; tk < StdAttnTile; tk += 16) {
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
        float inv0 = c0 < q_cnt ? (1.f / s_l[c0]) : 0.f;
        float inv1 = c1 < q_cnt ? (1.f / s_l[c1]) : 0.f;
        float *o0 = out + size_t(row) * q_stride + size_t(q_h0 + c0) * HeadDim;
        float *o1 = out + size_t(row) * q_stride + size_t(q_h0 + c1) * HeadDim;
#pragma unroll
        for (int tile = 0; tile < VTiles; ++tile) {
            int d0 = warp * (VTiles * 16) + tile * 16;
            if (c0 < q_cnt) {
                o0[d0 + gid] = acc[tile][0] * inv0;
                o0[d0 + gid + 8] = acc[tile][2] * inv0;
            }
            if (c1 < q_cnt) {
                o1[d0 + gid] = acc[tile][1] * inv1;
                o1[d0 + gid + 8] = acc[tile][3] * inv1;
            }
        }
    } else {
        size_t base0 = (size_t(row * q_heads + q_h0 + c0) * Split + part) * PartStride;
        size_t base1 = (size_t(row * q_heads + q_h0 + c1) * Split + part) * PartStride;
#pragma unroll
        for (int tile = 0; tile < VTiles; ++tile) {
            int d0 = warp * (VTiles * 16) + tile * 16;
            if (c0 < q_cnt) {
                out[base0 + d0 + gid] = acc[tile][0];
                out[base0 + d0 + gid + 8] = acc[tile][2];
            }
            if (c1 < q_cnt) {
                out[base1 + d0 + gid] = acc[tile][1];
                out[base1 + d0 + gid + 8] = acc[tile][3];
            }
        }
        if (threadIdx.x < q_cnt) {
            int h = threadIdx.x;
            size_t base = (size_t(row * q_heads + q_h0 + h) * Split + part) * PartStride;
            out[base + HeadDim] = s_m[h];
            out[base + HeadDim + 1] = s_l[h];
        }
    }
}

template <int Split, int HeadDim>
__global__ void std_merge_attn_split(const float * __restrict__ shards, float * __restrict__ out,
                                     int q_heads) {
    constexpr int PartStride = HeadDim + 4;
    int head = blockIdx.x;
    int row = blockIdx.y;
    int t = threadIdx.x;
    const float *data = shards + size_t(row * q_heads + head) * Split * PartStride;
    float peaks[Split], denoms[Split];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < Split; ++i) {
        peaks[i] = data[i * PartStride + HeadDim];
        denoms[i] = data[i * PartStride + HeadDim + 1];
        maximum = fmaxf(maximum, peaks[i]);
    }
    float total_denom = 0.f, y = 0.f;
#pragma unroll
    for (int i = 0; i < Split; ++i) {
        if (denoms[i] > 0.f) {
            float sc = expf(peaks[i] - maximum);
            total_denom += sc * denoms[i];
            y = fmaf(data[i * PartStride + t], sc, y);
        }
    }
    out[size_t(row) * q_heads * HeadDim + head * HeadDim + t] = y / total_denom;
}

// Blackwell True FlashAttention-2 Block-Q (Bq=64, Bk=32) 高占用长预填充核：
// 寄存器驻留 Q + 仅 8.5 KB 单份 skv 共享内存（每 SM 6 块满占用），硬件 SFU __expf + 全可见无掩码快路径，支持 BF16 与 FP8 KV。
template <int HeadDim, bool Fp8Kv = false>
__global__ void std_attn_prefill_fa2(const StdParams *p, int layer, int q_heads, int kv_heads, int n,
                                     const float * __restrict__ query, float * __restrict__ out) {
    constexpr int KSteps = HeadDim / 16;
    constexpr int DTiles = HeadDim / 8;
    constexpr int VecsPerHead = HeadDim / 8;

    int q_h = blockIdx.x;
    int kv_h = q_h / (q_heads / kv_heads);
    int q_blk = blockIdx.y * 64;
    if (q_blk >= n)
        return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;

    int r_lo = q_blk + warp * 16 + gid;
    int r_hi = r_lo + 8;
    size_t q_stride = size_t(q_heads) * HeadDim;
    const float *q_lo = r_lo < n ? (query + size_t(r_lo) * q_stride + size_t(q_h) * HeadDim) : nullptr;
    const float *q_hi = r_hi < n ? (query + size_t(r_hi) * q_stride + size_t(q_h) * HeadDim) : nullptr;

    auto load_bf16x2 = [](const float *ptr, int off) -> u32 {
        if (!ptr)
            return 0u;
        __nv_bfloat162 v = __float22bfloat162_rn(make_float2(ptr[off], ptr[off + 1]));
        return *reinterpret_cast<const u32 *>(&v);
    };
    u32 qf[KSteps][4];
#pragma unroll
    for (int s = 0; s < KSteps; ++s) {
        int k = s * 16;
        qf[s][0] = load_bf16x2(q_lo, k + tid4 * 2);
        qf[s][1] = load_bf16x2(q_hi, k + tid4 * 2);
        qf[s][2] = load_bf16x2(q_lo, k + 8 + tid4 * 2);
        qf[s][3] = load_bf16x2(q_hi, k + 8 + tid4 * 2);
    }

    int max_vis = p->position + min(n, q_blk + 64);
    int tiles_total = (max_vis + 31) / 32;
    bf16 **pages = p->pages;
    int kv_width = kv_heads * HeadDim;
    size_t layer_base = size_t(layer) * 2 * StdPageTokens * kv_width;
    size_t v_layer_off = layer_base + size_t(StdPageTokens) * kv_width;
    int key_offset = kv_h * HeadDim;
    size_t fp8_layer_bytes =
        size_t(2) * StdPageTokens * (size_t(kv_width) + size_t(kv_heads) * sizeof(float));

    auto load_fp8_vec8 = [&](const uint8_t *src, float sc, int vec_idx) -> uint4 {
        uint2 raw8 = reinterpret_cast<const uint2 *>(src)[vec_idx];
        u32 h0 = decode_fp8_f16(raw8.x, 0), h1 = decode_fp8_f16(raw8.x, 16);
        u32 h2 = decode_fp8_f16(raw8.y, 0), h3 = decode_fp8_f16(raw8.y, 16);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h1));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&h2));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&h3));
        __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(f0.x * sc, f0.y * sc));
        __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(f1.x * sc, f1.y * sc));
        __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(f2.x * sc, f2.y * sc));
        __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(f3.x * sc, f3.y * sc));
        return make_uint4(*reinterpret_cast<const u32 *>(&b0), *reinterpret_cast<const u32 *>(&b1),
                          *reinterpret_cast<const u32 *>(&b2), *reinterpret_cast<const u32 *>(&b3));
    };

    __align__(16) __shared__ bf16 skv[32][HeadDim + 8];
    float acc[DTiles][4];
#pragma unroll
    for (int dn = 0; dn < DTiles; ++dn)
        acc[dn][0] = acc[dn][1] = acc[dn][2] = acc[dn][3] = 0.f;
    float m_lo = -INFINITY, m_hi = -INFINITY;
    float l_lo = 0.f, l_hi = 0.f;
    float inv_sqrt_d = rsqrtf(float(HeadDim));
    int vis_lo = p->position + r_lo;
    int vis_hi = p->position + r_hi;
    int min_vis_blk = p->position + q_blk;

    for (int ti = 0; ti < tiles_total; ++ti) {
        int block_first = ti * 32;
        int block_cnt = min(32, max_vis - block_first);

        for (int t = warp; t < 32; t += 4) {
            if (lane < VecsPerHead) {
                if (t < block_cnt) {
                    int pos = block_first + t;
                    if constexpr (!Fp8Kv) {
                        const bf16 *k_src = pages[pos / StdPageTokens] + layer_base +
                                            size_t(pos % StdPageTokens) * kv_width + key_offset;
                        reinterpret_cast<uint4 *>(skv[t])[lane] = reinterpret_cast<const uint4 *>(k_src)[lane];
                    } else {
                        const uint8_t *lptr = reinterpret_cast<const uint8_t *>(pages[pos / StdPageTokens]) +
                                              size_t(layer) * fp8_layer_bytes;
                        int slot = pos % StdPageTokens;
                        const uint8_t *k_src = lptr + size_t(slot) * kv_width + key_offset;
                        const float *k_sc =
                            reinterpret_cast<const float *>(lptr + size_t(2) * StdPageTokens * kv_width);
                        float sc = k_sc[size_t(slot) * kv_heads + kv_h];
                        reinterpret_cast<uint4 *>(skv[t])[lane] = load_fp8_vec8(k_src, sc, lane);
                    }
                } else {
                    reinterpret_cast<uint4 *>(skv[t])[lane] = make_uint4(0, 0, 0, 0);
                }
            }
        }
        __syncthreads();

        float sc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
            int k_row = nt * 8 + gid;
#pragma unroll
            for (int s = 0; s < KSteps; ++s) {
                int k = s * 16;
                u32 bk[2] = {
                    *reinterpret_cast<const u32 *>(&skv[k_row][k + tid4 * 2]),
                    *reinterpret_cast<const u32 *>(&skv[k_row][k + 8 + tid4 * 2]),
                };
                mma_m16n8k16_bf16(sc[nt], qf[s], bk, sc[nt]);
            }
        }

        float mt_lo = -INFINITY, mt_hi = -INFINITY;
        bool full_unmasked = (block_cnt == 32) && (block_first + 31 <= min_vis_blk);
        if (full_unmasked) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                sc[nt][0] *= inv_sqrt_d;
                sc[nt][1] *= inv_sqrt_d;
                sc[nt][2] *= inv_sqrt_d;
                sc[nt][3] *= inv_sqrt_d;
                mt_lo = fmaxf(mt_lo, fmaxf(sc[nt][0], sc[nt][1]));
                mt_hi = fmaxf(mt_hi, fmaxf(sc[nt][2], sc[nt][3]));
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int k0 = block_first + nt * 8 + c0;
                int k1 = block_first + nt * 8 + c1;
                sc[nt][0] = (k0 < block_first + block_cnt && k0 <= vis_lo) ? (sc[nt][0] * inv_sqrt_d) : -INFINITY;
                sc[nt][1] = (k1 < block_first + block_cnt && k1 <= vis_lo) ? (sc[nt][1] * inv_sqrt_d) : -INFINITY;
                sc[nt][2] = (k0 < block_first + block_cnt && k0 <= vis_hi) ? (sc[nt][2] * inv_sqrt_d) : -INFINITY;
                sc[nt][3] = (k1 < block_first + block_cnt && k1 <= vis_hi) ? (sc[nt][3] * inv_sqrt_d) : -INFINITY;
                mt_lo = fmaxf(mt_lo, fmaxf(sc[nt][0], sc[nt][1]));
                mt_hi = fmaxf(mt_hi, fmaxf(sc[nt][2], sc[nt][3]));
            }
        }
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffff, mt_lo, 1));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffff, mt_lo, 2));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffff, mt_hi, 1));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffff, mt_hi, 2));

        float mn_lo = fmaxf(m_lo, mt_lo);
        float mn_hi = fmaxf(m_hi, mt_hi);
        float al_lo = isfinite(m_lo) ? __expf(m_lo - mn_lo) : 0.f;
        float al_hi = isfinite(m_hi) ? __expf(m_hi - mn_hi) : 0.f;
#pragma unroll
        for (int dn = 0; dn < DTiles; ++dn) {
            acc[dn][0] *= al_lo;
            acc[dn][1] *= al_lo;
            acc[dn][2] *= al_hi;
            acc[dn][3] *= al_hi;
        }
        l_lo *= al_lo;
        l_hi *= al_hi;

        float lt_lo = 0.f, lt_hi = 0.f;
        u32 pf[2][4];
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            int n0 = kb * 2, n1 = kb * 2 + 1;
            float p00 = isfinite(mn_lo) ? __expf(sc[n0][0] - mn_lo) : 0.f;
            float p01 = isfinite(mn_lo) ? __expf(sc[n0][1] - mn_lo) : 0.f;
            float p02 = isfinite(mn_hi) ? __expf(sc[n0][2] - mn_hi) : 0.f;
            float p03 = isfinite(mn_hi) ? __expf(sc[n0][3] - mn_hi) : 0.f;
            float p10 = isfinite(mn_lo) ? __expf(sc[n1][0] - mn_lo) : 0.f;
            float p11 = isfinite(mn_lo) ? __expf(sc[n1][1] - mn_lo) : 0.f;
            float p12 = isfinite(mn_hi) ? __expf(sc[n1][2] - mn_hi) : 0.f;
            float p13 = isfinite(mn_hi) ? __expf(sc[n1][3] - mn_hi) : 0.f;
            lt_lo += (p00 + p01) + (p10 + p11);
            lt_hi += (p02 + p03) + (p12 + p13);
            __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(p00, p01));
            __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(p02, p03));
            __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(p10, p11));
            __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(p12, p13));
            pf[kb][0] = *reinterpret_cast<const u32 *>(&b0);
            pf[kb][1] = *reinterpret_cast<const u32 *>(&b1);
            pf[kb][2] = *reinterpret_cast<const u32 *>(&b2);
            pf[kb][3] = *reinterpret_cast<const u32 *>(&b3);
        }
        lt_lo += __shfl_xor_sync(0xffffffff, lt_lo, 1);
        lt_lo += __shfl_xor_sync(0xffffffff, lt_lo, 2);
        lt_hi += __shfl_xor_sync(0xffffffff, lt_hi, 1);
        lt_hi += __shfl_xor_sync(0xffffffff, lt_hi, 2);
        l_lo += lt_lo;
        l_hi += lt_hi;
        m_lo = mn_lo;
        m_hi = mn_hi;

        __syncthreads();
        for (int t = warp; t < 32; t += 4) {
            if (lane < VecsPerHead) {
                if (t < block_cnt) {
                    int pos = block_first + t;
                    if constexpr (!Fp8Kv) {
                        const bf16 *v_src = pages[pos / StdPageTokens] + v_layer_off +
                                            size_t(pos % StdPageTokens) * kv_width + key_offset;
                        reinterpret_cast<uint4 *>(skv[t])[lane] = reinterpret_cast<const uint4 *>(v_src)[lane];
                    } else {
                        const uint8_t *lptr = reinterpret_cast<const uint8_t *>(pages[pos / StdPageTokens]) +
                                              size_t(layer) * fp8_layer_bytes;
                        int slot = pos % StdPageTokens;
                        const uint8_t *v_src =
                            lptr + size_t(StdPageTokens) * kv_width + size_t(slot) * kv_width + key_offset;
                        const float *v_sc =
                            reinterpret_cast<const float *>(lptr + size_t(2) * StdPageTokens * kv_width) +
                            size_t(StdPageTokens) * kv_heads;
                        float scv = v_sc[size_t(slot) * kv_heads + kv_h];
                        reinterpret_cast<uint4 *>(skv[t])[lane] = load_fp8_vec8(v_src, scv, lane);
                    }
                } else {
                    reinterpret_cast<uint4 *>(skv[t])[lane] = make_uint4(0, 0, 0, 0);
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int dn = 0; dn < DTiles; ++dn) {
            int dcol = dn * 8 + gid;
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                int kb0 = kb * 16;
                __nv_bfloat162 v0 = __halves2bfloat162(skv[kb0 + tid4 * 2][dcol], skv[kb0 + tid4 * 2 + 1][dcol]);
                __nv_bfloat162 v1 =
                    __halves2bfloat162(skv[kb0 + 8 + tid4 * 2][dcol], skv[kb0 + 8 + tid4 * 2 + 1][dcol]);
                u32 bv[2] = {*reinterpret_cast<const u32 *>(&v0), *reinterpret_cast<const u32 *>(&v1)};
                mma_m16n8k16_bf16(acc[dn], pf[kb], bv, acc[dn]);
            }
        }
        __syncthreads();
    }

    float inv_lo = l_lo > 0.f ? (1.f / l_lo) : 0.f;
    float inv_hi = l_hi > 0.f ? (1.f / l_hi) : 0.f;
    if (r_lo < n) {
        float *dst = out + size_t(r_lo) * q_stride + size_t(q_h) * HeadDim;
#pragma unroll
        for (int dn = 0; dn < DTiles; ++dn) {
            dst[dn * 8 + c0] = acc[dn][0] * inv_lo;
            dst[dn * 8 + c1] = acc[dn][1] * inv_lo;
        }
    }
    if (r_hi < n) {
        float *dst = out + size_t(r_hi) * q_stride + size_t(q_h) * HeadDim;
#pragma unroll
        for (int dn = 0; dn < DTiles; ++dn) {
            dst[dn * 8 + c0] = acc[dn][2] * inv_hi;
            dst[dn * 8 + c1] = acc[dn][3] * inv_hi;
        }
    }
}

template <bool BatchMode, int HeadDim, bool Fp8Kv>
inline void launch_std_attn_dim(Device &gpu, const StdParams *p, int layer, int q_heads, int kv_heads,
                                int n, const float *q, float *partial, float *out, size_t partial_cap) {
    if constexpr (!BatchMode && (HeadDim == 64 || HeadDim == 128)) {
        if (n >= 64) {
            std_attn_prefill_fa2<HeadDim, Fp8Kv><<<dim3(q_heads, (n + 63) / 64), 128, 0, gpu.stream>>>(
                p, layer, q_heads, kv_heads, n, q, out);
            return;
        }
    }
    int gqa = q_heads / kv_heads;
    int groups = kv_heads * ((gqa + 7) / 8);
    constexpr int PartStride = HeadDim + 4;
    auto fits = [&](int sp) {
        return size_t(n) * q_heads * sp * PartStride <= partial_cap;
    };
    if (n <= 8 && fits(16)) {
        std_attn_tc_online<BatchMode, 16, HeadDim, Fp8Kv><<<dim3(groups, n, 16), 128, 0, gpu.stream>>>(
            p, layer, q_heads, kv_heads, q, partial);
        std_merge_attn_split<16, HeadDim><<<dim3(q_heads, n), HeadDim, 0, gpu.stream>>>(partial, out,
                                                                                        q_heads);
    } else if (n <= 24 && fits(8)) {
        std_attn_tc_online<BatchMode, 8, HeadDim, Fp8Kv><<<dim3(groups, n, 8), 128, 0, gpu.stream>>>(
            p, layer, q_heads, kv_heads, q, partial);
        std_merge_attn_split<8, HeadDim><<<dim3(q_heads, n), HeadDim, 0, gpu.stream>>>(partial, out,
                                                                                       q_heads);
    } else if (n <= 64 && fits(4)) {
        std_attn_tc_online<BatchMode, 4, HeadDim, Fp8Kv><<<dim3(groups, n, 4), 128, 0, gpu.stream>>>(
            p, layer, q_heads, kv_heads, q, partial);
        std_merge_attn_split<4, HeadDim><<<dim3(q_heads, n), HeadDim, 0, gpu.stream>>>(partial, out,
                                                                                       q_heads);
    } else if (n <= 128 && fits(2)) {
        std_attn_tc_online<BatchMode, 2, HeadDim, Fp8Kv><<<dim3(groups, n, 2), 128, 0, gpu.stream>>>(
            p, layer, q_heads, kv_heads, q, partial);
        std_merge_attn_split<2, HeadDim><<<dim3(q_heads, n), HeadDim, 0, gpu.stream>>>(partial, out,
                                                                                       q_heads);
    } else {
        std_attn_tc_online<BatchMode, 1, HeadDim, Fp8Kv><<<dim3(groups, n, 1), 128, 0, gpu.stream>>>(
            p, layer, q_heads, kv_heads, q, out);
    }
}

// 标准 MoE 路由（Qwen3-MoE：全专家 Softmax 后取 Top-K，按 norm_topk_prob 决定是否重归一化）。
__global__ void std_top_experts(const float *logits, u32 *ids, float *weights, int n, int num_experts,
                                int top_k, int norm_topk) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= n)
        return;
    int lane = threadIdx.x & 31;
    const float *src = logits + size_t(row) * num_experts;
    float vals[8];
    float row_max = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int id = j * 32 + lane;
        float v = id < num_experts ? src[id] : -INFINITY;
        vals[j] = v;
        row_max = fmaxf(row_max, v);
    }
    row_max = warp_max(row_max);
    float full_denom = 0.f;
    float cur_v = -INFINITY;
    u32 cur_id = UINT32_MAX;
    int cur_j = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int id = j * 32 + lane;
        if (id < num_experts) {
            float p = expf(vals[j] - row_max);
            full_denom += p;
            vals[j] = p;
            if (p > cur_v || (p == cur_v && u32(id) < cur_id)) {
                cur_v = p;
                cur_id = u32(id);
                cur_j = j;
            }
        } else {
            vals[j] = -INFINITY;
        }
    }
    full_denom = warp_sum(full_denom);
    float top_sum = 0.f;
    float chosen_p[StdMaxTopK];
    for (int k = 0; k < top_k; ++k) {
        float best_v = warp_max(cur_v);
        u32 best_id = __reduce_min_sync(0xffffffff, cur_v == best_v ? cur_id : UINT32_MAX);
        if (lane == 0)
            ids[size_t(row) * top_k + k] = best_id;
        chosen_p[k] = best_v;
        top_sum += best_v;
        if (cur_id == best_id) {
            vals[cur_j] = -INFINITY;
            cur_v = -INFINITY;
            cur_id = UINT32_MAX;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int id = j * 32 + lane;
                float v = vals[j];
                if (id < num_experts && (v > cur_v || (v == cur_v && u32(id) < cur_id))) {
                    cur_v = v;
                    cur_id = u32(id);
                    cur_j = j;
                }
            }
        }
    }
    float denom = norm_topk ? top_sum : full_denom;
    if (lane < top_k)
        weights[size_t(row) * top_k + lane] = chosen_p[lane] / denom;
}

__global__ void std_gather_slots(const u32 *ids, int n, int top_k, Groups groups) {
    int slot = blockIdx.x * 256 + threadIdx.x;
    if (slot >= n * top_k)
        return;
    int e = ids[slot];
    u32 idx = atomicAdd(groups.sizes + e, 1u);
    groups.slots[size_t(e) * n + idx] = slot;
}

template <int TileTok = 8>
__global__ void std_make_tiles(int n, int num_experts, Groups groups) {
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage tmp;
    int e = threadIdx.x;
    int count = e < num_experts ? int(groups.sizes[e]) : 0;
    int tiles = (count + TileTok - 1) / TileTok;
    int first = 0;
    Scan(tmp).ExclusiveSum(tiles, first);
    if (e < num_experts) {
        for (int j = 0; j < tiles; ++j)
            groups.tiles[first + j] = {e, e * n + j * TileTok, min(count - TileTok * j, TileTok)};
    }
    if (e == num_experts - 1)
        *groups.length = first + tiles;
}

// 标准 FP8 MoE 单步零开销专化核（n=1）：免去 gather/make_tiles 与空块，Warps=8 精确 W8A16 打满 1.79 TB/s GDDR7。
template <int Warps>
__global__ void std_moe_up_fp8_n1(Matrix gate, Matrix up, const float * __restrict__ x,
                                  const u32 * __restrict__ expert_ids, float * __restrict__ inner) {
    int slot = blockIdx.y;
    int expert = int(expert_ids[slot]);
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int inter = gate.rows;
    int hidden = gate.cols;
    int k_groups = hidden >> 6;
    int tiles_m = (inter + 15) / 16;
    size_t base_tile = (size_t(expert) * tiles_m + tile_m) * k_groups;
    const uint4 *gw_tile = gate.pw + base_tile * 64;
    const uint2 *gsb_tile = gate.psb + base_tile * 8;
    const uint4 *uw_tile = up.pw + base_tile * 64;
    const uint2 *usb_tile = up.psb + base_tile * 8;

    float dg_lo = 0.f, dg_hi = 0.f, du_lo = 0.f, du_hi = 0.f;
    auto dot_u32 = [](u32 word, float4 xv) -> float {
        u32 h0 = decode_fp8_f16(word, 0);
        u32 h1 = decode_fp8_f16(word, 16);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h1));
        return fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, f1.y * xv.w)));
    };
    for (int g = warp; g < k_groups; g += Warps) {
        const float *xt = x + (g << 6) + tid4 * 4;
        float4 x0 = __ldg(reinterpret_cast<const float4 *>(xt));
        float4 x1 = __ldg(reinterpret_cast<const float4 *>(xt + 16));
        float4 x2 = __ldg(reinterpret_cast<const float4 *>(xt + 32));
        float4 x3 = __ldg(reinterpret_cast<const float4 *>(xt + 48));
        uint4 glo = __ldcs(gw_tile + (g * 32 + lane) * 2 + 0);
        uint4 ghi = __ldcs(gw_tile + (g * 32 + lane) * 2 + 1);
        uint4 ulo = __ldcs(uw_tile + (g * 32 + lane) * 2 + 0);
        uint4 uhi = __ldcs(uw_tile + (g * 32 + lane) * 2 + 1);
        uint2 gsb = __ldcs(gsb_tile + g * 8 + gid);
        uint2 usb = __ldcs(usb_tile + g * 8 + gid);
        float2 gsc = *reinterpret_cast<const float2 *>(&gsb);
        float2 usc = *reinterpret_cast<const float2 *>(&usb);
        float gl = (dot_u32(glo.x, x0) + dot_u32(glo.y, x1)) + (dot_u32(glo.z, x2) + dot_u32(glo.w, x3));
        float gh = (dot_u32(ghi.x, x0) + dot_u32(ghi.y, x1)) + (dot_u32(ghi.z, x2) + dot_u32(ghi.w, x3));
        float ul = (dot_u32(ulo.x, x0) + dot_u32(ulo.y, x1)) + (dot_u32(ulo.z, x2) + dot_u32(ulo.w, x3));
        float uh = (dot_u32(uhi.x, x0) + dot_u32(uhi.y, x1)) + (dot_u32(uhi.z, x2) + dot_u32(uhi.w, x3));
        dg_lo = fmaf(gsc.x, gl, dg_lo);
        dg_hi = fmaf(gsc.y, gh, dg_hi);
        du_lo = fmaf(usc.x, ul, du_lo);
        du_hi = fmaf(usc.y, uh, du_hi);
    }
    auto r4 = [](float v) {
        v += __shfl_xor_sync(0xffffffff, v, 1);
        v += __shfl_xor_sync(0xffffffff, v, 2);
        return v;
    };
    dg_lo = r4(dg_lo);
    dg_hi = r4(dg_hi);
    du_lo = r4(du_lo);
    du_hi = r4(du_hi);
    __shared__ float smem[Warps][16][2];
    if (tid4 == 0) {
        smem[warp][gid][0] = dg_lo;
        smem[warp][gid][1] = du_lo;
        smem[warp][gid + 8][0] = dg_hi;
        smem[warp][gid + 8][1] = du_hi;
    }
    __syncthreads();
    if (warp == 0 && lane < 16) {
        int r = tile_m * 16 + lane;
        if (r < inter) {
            float gsum = 0.f, usum = 0.f;
#pragma unroll
            for (int ww = 0; ww < Warps; ++ww) {
                gsum += smem[ww][lane][0];
                usum += smem[ww][lane][1];
            }
            inner[size_t(slot) * inter + r] = silu(gsum) * usum;
        }
    }
}

template <int Warps>
__global__ void std_moe_down_fp8_n1(Matrix down, const float * __restrict__ inner,
                                    const u32 * __restrict__ expert_ids, float * __restrict__ out) {
    int slot = blockIdx.y;
    int expert = int(expert_ids[slot]);
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int hidden = down.rows;
    int inter = down.cols;
    int k_groups = inter >> 6;
    int tiles_m = (hidden + 15) / 16;
    size_t base_tile = (size_t(expert) * tiles_m + tile_m) * k_groups;
    const uint4 *w_tile = down.pw + base_tile * 64;
    const uint2 *sb_tile = down.psb + base_tile * 8;
    const float *xg = inner + size_t(slot) * inter;

    float acc_lo = 0.f, acc_hi = 0.f;
    auto dot_u32 = [](u32 word, float4 xv) -> float {
        u32 h0 = decode_fp8_f16(word, 0);
        u32 h1 = decode_fp8_f16(word, 16);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h1));
        return fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, f1.y * xv.w)));
    };
    for (int g = warp; g < k_groups; g += Warps) {
        const float *xt = xg + (g << 6) + tid4 * 4;
        float4 x0 = __ldg(reinterpret_cast<const float4 *>(xt));
        float4 x1 = __ldg(reinterpret_cast<const float4 *>(xt + 16));
        float4 x2 = __ldg(reinterpret_cast<const float4 *>(xt + 32));
        float4 x3 = __ldg(reinterpret_cast<const float4 *>(xt + 48));
        uint4 wlo = __ldcs(w_tile + (g * 32 + lane) * 2 + 0);
        uint4 whi = __ldcs(w_tile + (g * 32 + lane) * 2 + 1);
        uint2 sb = __ldcs(sb_tile + g * 8 + gid);
        float2 sc = *reinterpret_cast<const float2 *>(&sb);
        float sl = (dot_u32(wlo.x, x0) + dot_u32(wlo.y, x1)) + (dot_u32(wlo.z, x2) + dot_u32(wlo.w, x3));
        float sh = (dot_u32(whi.x, x0) + dot_u32(whi.y, x1)) + (dot_u32(whi.z, x2) + dot_u32(whi.w, x3));
        acc_lo = fmaf(sc.x, sl, acc_lo);
        acc_hi = fmaf(sc.y, sh, acc_hi);
    }
    acc_lo += __shfl_xor_sync(0xffffffff, acc_lo, 1);
    acc_lo += __shfl_xor_sync(0xffffffff, acc_lo, 2);
    acc_hi += __shfl_xor_sync(0xffffffff, acc_hi, 1);
    acc_hi += __shfl_xor_sync(0xffffffff, acc_hi, 2);
    __shared__ float smem[Warps][16];
    if (tid4 == 0) {
        smem[warp][gid] = acc_lo;
        smem[warp][gid + 8] = acc_hi;
    }
    __syncthreads();
    if (warp == 0 && lane < 16) {
        int r = tile_m * 16 + lane;
        if (r < hidden) {
            float sum = 0.f;
#pragma unroll
            for (int ww = 0; ww < Warps; ++ww)
                sum += smem[ww][lane];
            out[size_t(slot) * hidden + r] = sum;
        }
    }
}

// 大并发与长预填充 FP8 MoE Gate+Up（16-tok 专家块 + Warps=8 + 复用预量化 FP8 激活 xp 消除 48x 重复量化 + Blackwell 原生 mma.m16n8k32.e4m3）。
__global__ void std_moe_up_fp8_mt2(Matrix gate, Matrix up, const uint4 * __restrict__ xp,
                                   const float * __restrict__ xsc, Groups groups,
                                   float * __restrict__ inner, int top_k) {
    if (blockIdx.y >= *groups.length)
        return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int inter = gate.rows;
    int hidden = gate.cols;
    int k_groups = hidden >> 6;
    int tiles_m = (inter + 15) / 16;

    __shared__ u32 s_slots[16];
    ExpertTile t = groups.tiles[blockIdx.y];
    int cnt = t.count;
    if (threadIdx.x < cnt)
        s_slots[threadIdx.x] = groups.slots[t.offset + threadIdx.x];
    __syncthreads();
    int mt_cnt = (cnt + 7) >> 3;

    size_t base_tile = (size_t(t.expert) * tiles_m + tile_m) * k_groups;
    const uint4 *gw_tile = gate.pw + base_tile * 64;
    const uint2 *gsb_tile = gate.psb + base_tile * 8;
    const uint4 *uw_tile = up.pw + base_tile * 64;
    const uint2 *usb_tile = up.psb + base_tile * 8;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    int tok_gid[2] = {
        gid < cnt ? int(s_slots[gid] / top_k) : -1,
        (8 + gid) < cnt ? int(s_slots[8 + gid] / top_k) : -1,
    };
    int tok_c0[2] = {
        c0 < cnt ? int(s_slots[c0] / top_k) : -1,
        (8 + c0) < cnt ? int(s_slots[8 + c0] / top_k) : -1,
    };
    int tok_c1[2] = {
        c1 < cnt ? int(s_slots[c1] / top_k) : -1,
        (8 + c1) < cnt ? int(s_slots[8 + c1] / top_k) : -1,
    };
    float dg[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float du[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    for (int g = warp; g < k_groups; g += 8) {
        uint4 glo = __ldg(gw_tile + (g * 32 + lane) * 2 + 0);
        uint4 ghi = __ldg(gw_tile + (g * 32 + lane) * 2 + 1);
        uint4 ulo = __ldg(uw_tile + (g * 32 + lane) * 2 + 0);
        uint4 uhi = __ldg(uw_tile + (g * 32 + lane) * 2 + 1);
        uint2 gsb = __ldg(gsb_tile + g * 8 + gid);
        uint2 usb = __ldg(usb_tile + g * 8 + gid);
        float2 gsc = *reinterpret_cast<const float2 *>(&gsb);
        float2 usc = *reinterpret_cast<const float2 *>(&usb);
        u32 ag0[4] = {glo.x, ghi.x, glo.y, ghi.y}, ag1[4] = {glo.z, ghi.z, glo.w, ghi.w};
        u32 au0[4] = {ulo.x, uhi.x, ulo.y, uhi.y}, au1[4] = {ulo.z, uhi.z, ulo.w, uhi.w};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            if (mt < mt_cnt) {
                uint4 xb = make_uint4(0, 0, 0, 0);
                int tg = tok_gid[mt];
                if (tg >= 0) {
                    size_t blk = size_t(tg >> 3) * k_groups + g;
                    xb = __ldg(xp + blk * 32 + (tg & 7) * 4 + tid4);
                }
                u32 b0[2] = {xb.x, xb.y}, b1[2] = {xb.z, xb.w};
                float qg[4] = {0.f, 0.f, 0.f, 0.f}, qu[4] = {0.f, 0.f, 0.f, 0.f};
                mma_m16n8k32_e4m3(qg, ag0, b0, qg);
                mma_m16n8k32_e4m3(qg, ag1, b1, qg);
                mma_m16n8k32_e4m3(qu, au0, b0, qu);
                mma_m16n8k32_e4m3(qu, au1, b1, qu);
                float xsc0 = tok_c0[mt] >= 0 ? __ldg(xsc + (size_t(tok_c0[mt] >> 3) * k_groups + g) * 8 + (tok_c0[mt] & 7)) : 0.f;
                float xsc1 = tok_c1[mt] >= 0 ? __ldg(xsc + (size_t(tok_c1[mt] >> 3) * k_groups + g) * 8 + (tok_c1[mt] & 7)) : 0.f;
                dg[mt][0] = fmaf(gsc.x * xsc0, qg[0], dg[mt][0]);
                dg[mt][1] = fmaf(gsc.x * xsc1, qg[1], dg[mt][1]);
                dg[mt][2] = fmaf(gsc.y * xsc0, qg[2], dg[mt][2]);
                dg[mt][3] = fmaf(gsc.y * xsc1, qg[3], dg[mt][3]);
                du[mt][0] = fmaf(usc.x * xsc0, qu[0], du[mt][0]);
                du[mt][1] = fmaf(usc.x * xsc1, qu[1], du[mt][1]);
                du[mt][2] = fmaf(usc.y * xsc0, qu[2], du[mt][2]);
                du[mt][3] = fmaf(usc.y * xsc1, qu[3], du[mt][3]);
            }
        }
    }
    __shared__ float smem[8][32][8];
    int r_lo = tile_m * 16 + gid, r_hi = r_lo + 8;
    for (int mt = 0; mt < mt_cnt; ++mt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            smem[warp][lane][i] = dg[mt][i];
            smem[warp][lane][i + 4] = du[mt][i];
        }
        __syncthreads();
        if (warp == 0) {
            float fg[4] = {dg[mt][0], dg[mt][1], dg[mt][2], dg[mt][3]};
            float fu[4] = {du[mt][0], du[mt][1], du[mt][2], du[mt][3]};
#pragma unroll
            for (int w = 1; w < 8; ++w)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    fg[i] += smem[w][lane][i];
                    fu[i] += smem[w][lane][i + 4];
                }
            int i0 = mt * 8 + c0, i1 = mt * 8 + c1;
            if (i0 < cnt) {
                u32 s0 = s_slots[i0];
                if (r_lo < inter)
                    inner[size_t(s0) * inter + r_lo] = silu(fg[0]) * fu[0];
                if (r_hi < inter)
                    inner[size_t(s0) * inter + r_hi] = silu(fg[2]) * fu[2];
            }
            if (i1 < cnt) {
                u32 s1 = s_slots[i1];
                if (r_lo < inter)
                    inner[size_t(s1) * inter + r_lo] = silu(fg[1]) * fu[1];
                if (r_hi < inter)
                    inner[size_t(s1) * inter + r_hi] = silu(fg[3]) * fu[3];
            }
        }
        if (mt + 1 < mt_cnt)
            __syncthreads();
    }
}

__global__ void std_moe_down_fp8_mt2(Matrix down, const float * __restrict__ inner, Groups groups,
                                     float * __restrict__ out) {
    if (blockIdx.y >= *groups.length)
        return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int hidden = down.rows;
    int inter = down.cols;
    int k_groups = inter >> 6;
    int tiles_m = (hidden + 15) / 16;

    __shared__ u32 s_slots[16];
    ExpertTile t = groups.tiles[blockIdx.y];
    int cnt = t.count;
    if (threadIdx.x < cnt)
        s_slots[threadIdx.x] = groups.slots[t.offset + threadIdx.x];
    __syncthreads();
    int mt_cnt = (cnt + 7) >> 3;

    size_t base_tile = (size_t(t.expert) * tiles_m + tile_m) * k_groups;
    const uint4 *w_tile = down.pw + base_tile * 64;
    const uint2 *sb_tile = down.psb + base_tile * 8;
    const float *xg[2] = {
        gid < cnt ? (inner + size_t(s_slots[gid]) * inter) : nullptr,
        (8 + gid) < cnt ? (inner + size_t(s_slots[8 + gid]) * inter) : nullptr,
    };
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    float d[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    for (int g = warp; g < k_groups; g += 4) {
        uint4 wlo = __ldg(w_tile + (g * 32 + lane) * 2 + 0);
        uint4 whi = __ldg(w_tile + (g * 32 + lane) * 2 + 1);
        uint2 sb = __ldg(sb_tile + g * 8 + gid);
        float2 sc = *reinterpret_cast<const float2 *>(&sb);
        u32 a0[4] = {wlo.x, whi.x, wlo.y, whi.y}, a1[4] = {wlo.z, whi.z, wlo.w, whi.w};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            if (mt < mt_cnt) {
                const float *xk = xg[mt] ? (xg[mt] + (g << 6)) : nullptr;
                float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0, v2 = v0, v3 = v0;
                float am = 0.f;
                if (xk) {
                    const float *xr = xk + tid4 * 4;
                    v0 = __ldg(reinterpret_cast<const float4 *>(xr));
                    v1 = __ldg(reinterpret_cast<const float4 *>(xr + 16));
                    v2 = __ldg(reinterpret_cast<const float4 *>(xr + 32));
                    v3 = __ldg(reinterpret_cast<const float4 *>(xr + 48));
                    auto fm4 = [](float4 v) {
                        return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                    };
                    am = fmaxf(fmaxf(fm4(v0), fm4(v1)), fmaxf(fm4(v2), fm4(v3)));
                }
                am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 2));
                float xsc = am > 0.f ? (am * (1.f / 448.f)) : 1.f;
                float inv = am > 0.f ? (448.f / am) : 0.f;
                auto pk4 = [&](float4 v) -> u32 {
                    return u32(float2_to_fp8x2(v.x * inv, v.y * inv)) |
                           (u32(float2_to_fp8x2(v.z * inv, v.w * inv)) << 16);
                };
                u32 b0[2] = {pk4(v0), pk4(v1)}, b1[2] = {pk4(v2), pk4(v3)};
                float qd[4] = {0.f, 0.f, 0.f, 0.f};
                mma_m16n8k32_e4m3(qd, a0, b0, qd);
                mma_m16n8k32_e4m3(qd, a1, b1, qd);
                float xsc0 = __shfl_sync(0xffffffff, xsc, c0 * 4);
                float xsc1 = __shfl_sync(0xffffffff, xsc, c1 * 4);
                d[mt][0] = fmaf(sc.x * xsc0, qd[0], d[mt][0]);
                d[mt][1] = fmaf(sc.x * xsc1, qd[1], d[mt][1]);
                d[mt][2] = fmaf(sc.y * xsc0, qd[2], d[mt][2]);
                d[mt][3] = fmaf(sc.y * xsc1, qd[3], d[mt][3]);
            }
        }
    }
    __shared__ float smem[4][32][4];
    int r_lo = tile_m * 16 + gid, r_hi = r_lo + 8;
    for (int mt = 0; mt < mt_cnt; ++mt) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            smem[warp][lane][i] = d[mt][i];
        __syncthreads();
        if (warp == 0) {
            float fd[4] = {d[mt][0], d[mt][1], d[mt][2], d[mt][3]};
#pragma unroll
            for (int w = 1; w < 4; ++w)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    fd[i] += smem[w][lane][i];
            int i0 = mt * 8 + c0, i1 = mt * 8 + c1;
            if (i0 < cnt) {
                u32 s0 = s_slots[i0];
                if (r_lo < hidden)
                    out[size_t(s0) * hidden + r_lo] = fd[0];
                if (r_hi < hidden)
                    out[size_t(s0) * hidden + r_hi] = fd[2];
            }
            if (i1 < cnt) {
                u32 s1 = s_slots[i1];
                if (r_lo < hidden)
                    out[size_t(s1) * hidden + r_lo] = fd[1];
                if (r_hi < hidden)
                    out[size_t(s1) * hidden + r_hi] = fd[3];
            }
        }
        if (mt + 1 < mt_cnt)
            __syncthreads();
    }
}

// 通用标准 MoE Gate+Up+SwiGLU（支持 4-bit MLX/AWQ/GPTQ、8-bit MLX、FP8 与原生 BF16 专家权重）。
template <int Bits>
__global__ void std_moe_up_k16(Matrix gate, Matrix up, const float * __restrict__ x, Groups groups,
                               float * __restrict__ inner, int top_k) {
    if (blockIdx.y >= *groups.length)
        return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int inter = gate.rows;
    int hidden = gate.cols;
    int k_groups = hidden >> 6;
    int tiles_m = (inter + 15) / 16;

    __shared__ u32 s_slots[DraftWidth];
    ExpertTile t = groups.tiles[blockIdx.y];
    int cnt = t.count;
    if (threadIdx.x < cnt)
        s_slots[threadIdx.x] = groups.slots[t.offset + threadIdx.x];
    __syncthreads();

    size_t base_tile = (size_t(t.expert) * tiles_m + tile_m) * k_groups;
    const uint4 *gw_tile = gate.pw + base_tile * ((Bits == 4 || Bits == 5 || Bits == 6) ? 32 : 64);
    const uint2 *gsb_tile = gate.psb + base_tile * (Bits == 5 ? 32 : ((Bits == 6 || Bits == 7) ? 16 : 8));
    const uint4 *uw_tile = up.pw + base_tile * ((Bits == 4 || Bits == 5 || Bits == 6) ? 32 : 64);
    const uint2 *usb_tile = up.psb + base_tile * (Bits == 5 ? 32 : ((Bits == 6 || Bits == 7) ? 16 : 8));
    const float *xg = gid < cnt ? (x + size_t(s_slots[gid] / top_k) * hidden) : nullptr;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;

    float dg[4] = {0.f, 0.f, 0.f, 0.f};
    float du[4] = {0.f, 0.f, 0.f, 0.f};
    for (int g = warp; g < k_groups; g += 4) {
        const float *xk = xg ? (xg + (g << 6)) : nullptr;
        if constexpr (Bits == 9) {
            float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0, v2 = v0, v3 = v0;
            float am = 0.f;
            if (xk) {
                const float *xr = xk + tid4 * 4;
                v0 = *reinterpret_cast<const float4 *>(xr);
                v1 = *reinterpret_cast<const float4 *>(xr + 16);
                v2 = *reinterpret_cast<const float4 *>(xr + 32);
                v3 = *reinterpret_cast<const float4 *>(xr + 48);
                auto fm4 = [](float4 v) {
                    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                };
                am = fmaxf(fmaxf(fm4(v0), fm4(v1)), fmaxf(fm4(v2), fm4(v3)));
            }
            am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 2));
            float xsc = am > 0.f ? (am * (1.f / 448.f)) : 1.f;
            float inv = am > 0.f ? (448.f / am) : 0.f;
            auto pk4 = [&](float4 v) -> u32 {
                return u32(float2_to_fp8x2(v.x * inv, v.y * inv)) |
                       (u32(float2_to_fp8x2(v.z * inv, v.w * inv)) << 16);
            };
            u32 b0[2] = {pk4(v0), pk4(v1)}, b1[2] = {pk4(v2), pk4(v3)};
            uint4 glo = __ldcs(gw_tile + (g * 32 + lane) * 2 + 0);
            uint4 ghi = __ldcs(gw_tile + (g * 32 + lane) * 2 + 1);
            uint4 ulo = __ldcs(uw_tile + (g * 32 + lane) * 2 + 0);
            uint4 uhi = __ldcs(uw_tile + (g * 32 + lane) * 2 + 1);
            u32 ag0[4] = {glo.x, ghi.x, glo.y, ghi.y}, ag1[4] = {glo.z, ghi.z, glo.w, ghi.w};
            u32 au0[4] = {ulo.x, uhi.x, ulo.y, uhi.y}, au1[4] = {ulo.z, uhi.z, ulo.w, uhi.w};
            float qg[4] = {0.f, 0.f, 0.f, 0.f}, qu[4] = {0.f, 0.f, 0.f, 0.f};
            mma_m16n8k32_e4m3(qg, ag0, b0, qg);
            mma_m16n8k32_e4m3(qg, ag1, b1, qg);
            mma_m16n8k32_e4m3(qu, au0, b0, qu);
            mma_m16n8k32_e4m3(qu, au1, b1, qu);
            uint2 gsb = __ldcs(gsb_tile + g * 8 + gid);
            uint2 usb = __ldcs(usb_tile + g * 8 + gid);
            float2 gsc = *reinterpret_cast<const float2 *>(&gsb);
            float2 usc = *reinterpret_cast<const float2 *>(&usb);
            float xsc0 = __shfl_sync(0xffffffff, xsc, c0 * 4);
            float xsc1 = __shfl_sync(0xffffffff, xsc, c1 * 4);
            dg[0] = fmaf(gsc.x * xsc0, qg[0], dg[0]);
            dg[1] = fmaf(gsc.x * xsc1, qg[1], dg[1]);
            dg[2] = fmaf(gsc.y * xsc0, qg[2], dg[2]);
            dg[3] = fmaf(gsc.y * xsc1, qg[3], dg[3]);
            du[0] = fmaf(usc.x * xsc0, qu[0], du[0]);
            du[1] = fmaf(usc.x * xsc1, qu[1], du[1]);
            du[2] = fmaf(usc.y * xsc0, qu[2], du[2]);
            du[3] = fmaf(usc.y * xsc1, qu[3], du[3]);
            continue;
        }
        float xsum_lane = 0.f, xsum_a = 0.f, xsum_b = 0.f;
        uint4 xpack[4];
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            if (xk) {
                float2 v0 = *reinterpret_cast<const float2 *>(xk + st * 16 + tid4 * 2);
                float2 v1 = *reinterpret_cast<const float2 *>(xk + st * 16 + 8 + tid4 * 2);
                float ps = (v0.x + v0.y) + (v1.x + v1.y);
                xsum_lane += ps;
                if (st < 2)
                    xsum_a += ps;
                else
                    xsum_b += ps;
                xpack[st] = split_f16_pair(v0, v1);
            } else {
                xpack[st] = make_uint4(0, 0, 0, 0);
            }
        }
        if constexpr (Bits == 6 || Bits == 7) {
            float qg0[4] = {}, qg1[4] = {}, qu0[4] = {}, qu1[4] = {};
            if constexpr (Bits == 6) {
                uint4 gw = __ldcs(gw_tile + g * 32 + lane);
                uint4 uw = __ldcs(uw_tile + g * 32 + lane);
                auto st4 = [&](u32 gwl, u32 gwh, u32 uwl, u32 uwh, int s0, int s1, int st, float dgp[4],
                               float dup[4]) {
                    u32 bhi[2] = {xpack[st].x, xpack[st].y}, blo[2] = {xpack[st].z, xpack[st].w};
                    u32 ag[4] = {decode4_f16(gwl, s0), decode4_f16(gwh, s0), decode4_f16(gwl, s1),
                                 decode4_f16(gwh, s1)};
                    u32 au[4] = {decode4_f16(uwl, s0), decode4_f16(uwh, s0), decode4_f16(uwl, s1),
                                 decode4_f16(uwh, s1)};
                    mma_m16n8k16_f16(dgp, ag, bhi, dgp);
                    mma_m16n8k16_f16(dgp, ag, blo, dgp);
                    mma_m16n8k16_f16(dup, au, bhi, dup);
                    mma_m16n8k16_f16(dup, au, blo, dup);
                };
                st4(gw.x, gw.z, uw.x, uw.z, 0, 4, 0, qg0, qu0);
                st4(gw.x, gw.z, uw.x, uw.z, 8, 12, 1, qg0, qu0);
                st4(gw.y, gw.w, uw.y, uw.w, 0, 4, 2, qg1, qu1);
                st4(gw.y, gw.w, uw.y, uw.w, 8, 12, 3, qg1, qu1);
            } else {
                uint4 glo = __ldcs(gw_tile + (g * 32 + lane) * 2 + 0);
                uint4 ghi = __ldcs(gw_tile + (g * 32 + lane) * 2 + 1);
                uint4 ulo = __ldcs(uw_tile + (g * 32 + lane) * 2 + 0);
                uint4 uhi = __ldcs(uw_tile + (g * 32 + lane) * 2 + 1);
                auto st8 = [&](u32 gwl, u32 gwh, u32 uwl, u32 uwh, int st, float dgp[4], float dup[4]) {
                    u32 bhi[2] = {xpack[st].x, xpack[st].y}, blo[2] = {xpack[st].z, xpack[st].w};
                    u32 ag[4] = {decode8_f16(gwl, 0), decode8_f16(gwh, 0), decode8_f16(gwl, 8),
                                 decode8_f16(gwh, 8)};
                    u32 au[4] = {decode8_f16(uwl, 0), decode8_f16(uwh, 0), decode8_f16(uwl, 8),
                                 decode8_f16(uwh, 8)};
                    mma_m16n8k16_f16(dgp, ag, bhi, dgp);
                    mma_m16n8k16_f16(dgp, ag, blo, dgp);
                    mma_m16n8k16_f16(dup, au, bhi, dup);
                    mma_m16n8k16_f16(dup, au, blo, dup);
                };
                st8(glo.x, ghi.x, ulo.x, uhi.x, 0, qg0, qu0);
                st8(glo.y, ghi.y, ulo.y, uhi.y, 1, qg0, qu0);
                st8(glo.z, ghi.z, ulo.z, uhi.z, 2, qg1, qu1);
                st8(glo.w, ghi.w, ulo.w, uhi.w, 3, qg1, qu1);
            }
            xsum_a += __shfl_xor_sync(0xffffffff, xsum_a, 1);
            xsum_a += __shfl_xor_sync(0xffffffff, xsum_a, 2);
            xsum_b += __shfl_xor_sync(0xffffffff, xsum_b, 1);
            xsum_b += __shfl_xor_sync(0xffffffff, xsum_b, 2);
            float sa0 = __shfl_sync(0xffffffff, xsum_a, c0 * 4), sa1 = __shfl_sync(0xffffffff, xsum_a, c1 * 4);
            float sb0v = __shfl_sync(0xffffffff, xsum_b, c0 * 4), sb1v = __shfl_sync(0xffffffff, xsum_b, c1 * 4);
            auto acc_pair = [&](uint2 gsb, uint2 usb, const float qg[4], const float qu[4], float x0, float x1) {
                float2 gl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gsb.x));
                float2 gh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gsb.y));
                float2 ul = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&usb.x));
                float2 uh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&usb.y));
                dg[0] = fmaf(gl.x * F16InvPackScale, qg[0], fmaf(gl.y, x0, dg[0]));
                dg[1] = fmaf(gl.x * F16InvPackScale, qg[1], fmaf(gl.y, x1, dg[1]));
                dg[2] = fmaf(gh.x * F16InvPackScale, qg[2], fmaf(gh.y, x0, dg[2]));
                dg[3] = fmaf(gh.x * F16InvPackScale, qg[3], fmaf(gh.y, x1, dg[3]));
                du[0] = fmaf(ul.x * F16InvPackScale, qu[0], fmaf(ul.y, x0, du[0]));
                du[1] = fmaf(ul.x * F16InvPackScale, qu[1], fmaf(ul.y, x1, du[1]));
                du[2] = fmaf(uh.x * F16InvPackScale, qu[2], fmaf(uh.y, x0, du[2]));
                du[3] = fmaf(uh.x * F16InvPackScale, qu[3], fmaf(uh.y, x1, du[3]));
            };
            acc_pair(__ldcs(gsb_tile + (g * 8 + gid) * 2 + 0), __ldcs(usb_tile + (g * 8 + gid) * 2 + 0), qg0,
                     qu0, sa0, sa1);
            acc_pair(__ldcs(gsb_tile + (g * 8 + gid) * 2 + 1), __ldcs(usb_tile + (g * 8 + gid) * 2 + 1), qg1,
                     qu1, sb0v, sb1v);
            continue;
        }
        if constexpr (Bits == 5) {
            uint4 gw = __ldcs(gw_tile + g * 32 + lane);
            uint4 uw = __ldcs(uw_tile + g * 32 + lane);
            auto sub = [&](u32 gwl, u32 gwh, u32 uwl, u32 uwh, int s0, int s1, int st) {
                u32 bhi[2] = {xpack[st].x, xpack[st].y}, blo[2] = {xpack[st].z, xpack[st].w};
                u32 ag[4] = {decode_e2m1_f16(gwl, s0), decode_e2m1_f16(gwh, s0), decode_e2m1_f16(gwl, s1),
                             decode_e2m1_f16(gwh, s1)};
                u32 au[4] = {decode_e2m1_f16(uwl, s0), decode_e2m1_f16(uwh, s0), decode_e2m1_f16(uwl, s1),
                             decode_e2m1_f16(uwh, s1)};
                float qg[4] = {0.f, 0.f, 0.f, 0.f}, qu[4] = {0.f, 0.f, 0.f, 0.f};
                mma_m16n8k16_f16(qg, ag, bhi, qg);
                mma_m16n8k16_f16(qg, ag, blo, qg);
                mma_m16n8k16_f16(qu, au, bhi, qu);
                mma_m16n8k16_f16(qu, au, blo, qu);
                uint2 gsb = __ldcs(gsb_tile + (g * 8 + gid) * 4 + st);
                uint2 usb = __ldcs(usb_tile + (g * 8 + gid) * 4 + st);
                float2 gsc = *reinterpret_cast<const float2 *>(&gsb);
                float2 usc = *reinterpret_cast<const float2 *>(&usb);
                dg[0] = fmaf(gsc.x * F16InvPackScale, qg[0], dg[0]);
                dg[1] = fmaf(gsc.x * F16InvPackScale, qg[1], dg[1]);
                dg[2] = fmaf(gsc.y * F16InvPackScale, qg[2], dg[2]);
                dg[3] = fmaf(gsc.y * F16InvPackScale, qg[3], dg[3]);
                du[0] = fmaf(usc.x * F16InvPackScale, qu[0], du[0]);
                du[1] = fmaf(usc.x * F16InvPackScale, qu[1], du[1]);
                du[2] = fmaf(usc.y * F16InvPackScale, qu[2], du[2]);
                du[3] = fmaf(usc.y * F16InvPackScale, qu[3], du[3]);
            };
            sub(gw.x, gw.z, uw.x, uw.z, 0, 4, 0);
            sub(gw.x, gw.z, uw.x, uw.z, 8, 12, 1);
            sub(gw.y, gw.w, uw.y, uw.w, 0, 4, 2);
            sub(gw.y, gw.w, uw.y, uw.w, 8, 12, 3);
            continue;
        }
        uint2 gsb = __ldcs(gsb_tile + g * 8 + gid);
        uint2 usb = __ldcs(usb_tile + g * 8 + gid);
        float qg[4] = {0.f, 0.f, 0.f, 0.f};
        float qu[4] = {0.f, 0.f, 0.f, 0.f};
        if constexpr (Bits == 4) {
            uint4 gw = __ldcs(gw_tile + g * 32 + lane);
            uint4 uw = __ldcs(uw_tile + g * 32 + lane);
            auto step = [&](u32 gwl, u32 gwh, u32 uwl, u32 uwh, int s0, int s1, int st) {
                u32 bhi[2] = {xpack[st].x, xpack[st].y}, blo[2] = {xpack[st].z, xpack[st].w};
                u32 ag[4] = {decode4_f16(gwl, s0), decode4_f16(gwh, s0), decode4_f16(gwl, s1),
                             decode4_f16(gwh, s1)};
                u32 au[4] = {decode4_f16(uwl, s0), decode4_f16(uwh, s0), decode4_f16(uwl, s1),
                             decode4_f16(uwh, s1)};
                mma_m16n8k16_f16(qg, ag, bhi, qg);
                mma_m16n8k16_f16(qg, ag, blo, qg);
                mma_m16n8k16_f16(qu, au, bhi, qu);
                mma_m16n8k16_f16(qu, au, blo, qu);
            };
            step(gw.x, gw.z, uw.x, uw.z, 0, 4, 0);
            step(gw.x, gw.z, uw.x, uw.z, 8, 12, 1);
            step(gw.y, gw.w, uw.y, uw.w, 0, 4, 2);
            step(gw.y, gw.w, uw.y, uw.w, 8, 12, 3);
        } else {
            uint4 glo = __ldcs(gw_tile + (g * 32 + lane) * 2 + 0);
            uint4 ghi = __ldcs(gw_tile + (g * 32 + lane) * 2 + 1);
            uint4 ulo = __ldcs(uw_tile + (g * 32 + lane) * 2 + 0);
            uint4 uhi = __ldcs(uw_tile + (g * 32 + lane) * 2 + 1);
            auto step = [&](u32 gwl, u32 gwh, u32 uwl, u32 uwh, int st) {
                u32 bhi[2] = {xpack[st].x, xpack[st].y}, blo[2] = {xpack[st].z, xpack[st].w};
                u32 ag[4] = {decode8_f16(gwl, 0), decode8_f16(gwh, 0), decode8_f16(gwl, 8),
                             decode8_f16(gwh, 8)};
                u32 au[4] = {decode8_f16(uwl, 0), decode8_f16(uwh, 0), decode8_f16(uwl, 8),
                             decode8_f16(uwh, 8)};
                mma_m16n8k16_f16(qg, ag, bhi, qg);
                mma_m16n8k16_f16(qg, ag, blo, qg);
                mma_m16n8k16_f16(qu, au, bhi, qu);
                mma_m16n8k16_f16(qu, au, blo, qu);
            };
            step(glo.x, ghi.x, ulo.x, uhi.x, 0);
            step(glo.y, ghi.y, ulo.y, uhi.y, 1);
            step(glo.z, ghi.z, ulo.z, uhi.z, 2);
            step(glo.w, ghi.w, ulo.w, uhi.w, 3);
        }
        xsum_lane += __shfl_xor_sync(0xffffffff, xsum_lane, 1);
        xsum_lane += __shfl_xor_sync(0xffffffff, xsum_lane, 2);
        float sx0 = __shfl_sync(0xffffffff, xsum_lane, c0 * 4);
        float sx1 = __shfl_sync(0xffffffff, xsum_lane, c1 * 4);
        float2 gl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gsb.x));
        float2 gh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gsb.y));
        float2 ul = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&usb.x));
        float2 uh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&usb.y));
        float gl_x = gl.x * F16InvPackScale, gh_x = gh.x * F16InvPackScale;
        float ul_x = ul.x * F16InvPackScale, uh_x = uh.x * F16InvPackScale;
        dg[0] = fmaf(gl_x, qg[0], fmaf(gl.y, sx0, dg[0]));
        dg[1] = fmaf(gl_x, qg[1], fmaf(gl.y, sx1, dg[1]));
        dg[2] = fmaf(gh_x, qg[2], fmaf(gh.y, sx0, dg[2]));
        dg[3] = fmaf(gh_x, qg[3], fmaf(gh.y, sx1, dg[3]));
        du[0] = fmaf(ul_x, qu[0], fmaf(ul.y, sx0, du[0]));
        du[1] = fmaf(ul_x, qu[1], fmaf(ul.y, sx1, du[1]));
        du[2] = fmaf(uh_x, qu[2], fmaf(uh.y, sx0, du[2]));
        du[3] = fmaf(uh_x, qu[3], fmaf(uh.y, sx1, du[3]));
    }
    __shared__ float smem[4][32][8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        smem[warp][lane][i] = dg[i];
        smem[warp][lane][i + 4] = du[i];
    }
    __syncthreads();
    if (warp != 0)
        return;
#pragma unroll
    for (int w = 1; w < 4; ++w)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dg[i] += smem[w][lane][i];
            du[i] += smem[w][lane][i + 4];
        }
    int r_lo = tile_m * 16 + gid, r_hi = r_lo + 8;
    if (c0 < cnt) {
        u32 s0 = s_slots[c0];
        if (r_lo < inter)
            inner[size_t(s0) * inter + r_lo] = silu(dg[0]) * du[0];
        if (r_hi < inter)
            inner[size_t(s0) * inter + r_hi] = silu(dg[2]) * du[2];
    }
    if (c1 < cnt) {
        u32 s1 = s_slots[c1];
        if (r_lo < inter)
            inner[size_t(s1) * inter + r_lo] = silu(dg[1]) * du[1];
        if (r_hi < inter)
            inner[size_t(s1) * inter + r_hi] = silu(dg[3]) * du[3];
    }
}

template <int Bits>
__global__ void std_moe_down_k16(Matrix down, const float * __restrict__ inner, Groups groups,
                                 float * __restrict__ routed) {
    if (blockIdx.y >= *groups.length)
        return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    int hidden = down.rows;
    int inter = down.cols;
    int k_groups = inter >> 6;
    int tiles_m = (hidden + 15) / 16;

    __shared__ u32 s_slots[DraftWidth];
    ExpertTile t = groups.tiles[blockIdx.y];
    int cnt = t.count;
    if (threadIdx.x < cnt)
        s_slots[threadIdx.x] = groups.slots[t.offset + threadIdx.x];
    __syncthreads();

    size_t base_tile = (size_t(t.expert) * tiles_m + tile_m) * k_groups;
    const uint4 *w_tile = down.pw + base_tile * ((Bits == 4 || Bits == 5 || Bits == 6) ? 32 : 64);
    const uint2 *sb_tile = down.psb + base_tile * (Bits == 5 ? 32 : ((Bits == 6 || Bits == 7) ? 16 : 8));
    const float *xg = gid < cnt ? (inner + size_t(s_slots[gid]) * inter) : nullptr;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;

    float d[4] = {0.f, 0.f, 0.f, 0.f};
    for (int g = warp; g < k_groups; g += 4) {
        const float *xk = xg ? (xg + (g << 6)) : nullptr;
        if constexpr (Bits == 9) {
            float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0, v2 = v0, v3 = v0;
            float am = 0.f;
            if (xk) {
                const float *xr = xk + tid4 * 4;
                v0 = *reinterpret_cast<const float4 *>(xr);
                v1 = *reinterpret_cast<const float4 *>(xr + 16);
                v2 = *reinterpret_cast<const float4 *>(xr + 32);
                v3 = *reinterpret_cast<const float4 *>(xr + 48);
                auto fm4 = [](float4 v) {
                    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                };
                am = fmaxf(fmaxf(fm4(v0), fm4(v1)), fmaxf(fm4(v2), fm4(v3)));
            }
            am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 2));
            float xsc = am > 0.f ? (am * (1.f / 448.f)) : 1.f;
            float inv = am > 0.f ? (448.f / am) : 0.f;
            auto pk4 = [&](float4 v) -> u32 {
                return u32(float2_to_fp8x2(v.x * inv, v.y * inv)) |
                       (u32(float2_to_fp8x2(v.z * inv, v.w * inv)) << 16);
            };
            u32 b0[2] = {pk4(v0), pk4(v1)}, b1[2] = {pk4(v2), pk4(v3)};
            uint4 wlo = __ldcs(w_tile + (g * 32 + lane) * 2 + 0);
            uint4 whi = __ldcs(w_tile + (g * 32 + lane) * 2 + 1);
            u32 a0[4] = {wlo.x, whi.x, wlo.y, whi.y}, a1[4] = {wlo.z, whi.z, wlo.w, whi.w};
            float qd[4] = {0.f, 0.f, 0.f, 0.f};
            mma_m16n8k32_e4m3(qd, a0, b0, qd);
            mma_m16n8k32_e4m3(qd, a1, b1, qd);
            uint2 sb = __ldcs(sb_tile + g * 8 + gid);
            float2 sc = *reinterpret_cast<const float2 *>(&sb);
            float xsc0 = __shfl_sync(0xffffffff, xsc, c0 * 4);
            float xsc1 = __shfl_sync(0xffffffff, xsc, c1 * 4);
            d[0] = fmaf(sc.x * xsc0, qd[0], d[0]);
            d[1] = fmaf(sc.x * xsc1, qd[1], d[1]);
            d[2] = fmaf(sc.y * xsc0, qd[2], d[2]);
            d[3] = fmaf(sc.y * xsc1, qd[3], d[3]);
            continue;
        }
        float xsum_lane = 0.f, xsum_a = 0.f, xsum_b = 0.f;
        float2 xv0[4], xv1[4];
        float am = 0.f;
        if (xk) {
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                xv0[st] = *reinterpret_cast<const float2 *>(xk + st * 16 + tid4 * 2);
                xv1[st] = *reinterpret_cast<const float2 *>(xk + st * 16 + 8 + tid4 * 2);
                float ps = (xv0[st].x + xv0[st].y) + (xv1[st].x + xv1[st].y);
                xsum_lane += ps;
                if (st < 2)
                    xsum_a += ps;
                else
                    xsum_b += ps;
                am = fmaxf(am, fmaxf(fmaxf(fabsf(xv0[st].x), fabsf(xv0[st].y)),
                                     fmaxf(fabsf(xv1[st].x), fabsf(xv1[st].y))));
            }
        }
        am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 2));
        float x_scale = am > 256.f ? (am * (1.f / 16384.f)) : F16InvPackScale;
        float inv = am > 256.f ? (1.f / x_scale) : F16PackScale;
        uint4 xpack[4];
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            if (xk) {
                xpack[st] = split_f16_pair_raw(make_float2(xv0[st].x * inv, xv0[st].y * inv),
                                               make_float2(xv1[st].x * inv, xv1[st].y * inv));
            } else {
                xpack[st] = make_uint4(0, 0, 0, 0);
            }
        }
        float sc0 = __shfl_sync(0xffffffff, x_scale, c0 * 4);
        float sc1 = __shfl_sync(0xffffffff, x_scale, c1 * 4);
        if constexpr (Bits == 6 || Bits == 7) {
            float qd0[4] = {}, qd1[4] = {};
            if constexpr (Bits == 6) {
                uint4 wq = __ldcs(w_tile + g * 32 + lane);
                auto st4 = [&](u32 wl, u32 wh, int s0, int s1, int st, float dst[4]) {
                    u32 bhi[2] = {xpack[st].x, xpack[st].y}, blo[2] = {xpack[st].z, xpack[st].w};
                    u32 a[4] = {decode4_f16(wl, s0), decode4_f16(wh, s0), decode4_f16(wl, s1),
                                decode4_f16(wh, s1)};
                    mma_m16n8k16_f16(dst, a, bhi, dst);
                    mma_m16n8k16_f16(dst, a, blo, dst);
                };
                st4(wq.x, wq.z, 0, 4, 0, qd0);
                st4(wq.x, wq.z, 8, 12, 1, qd0);
                st4(wq.y, wq.w, 0, 4, 2, qd1);
                st4(wq.y, wq.w, 8, 12, 3, qd1);
            } else {
                uint4 wlo = __ldcs(w_tile + (g * 32 + lane) * 2 + 0);
                uint4 whi = __ldcs(w_tile + (g * 32 + lane) * 2 + 1);
                auto st8 = [&](u32 wl, u32 wh, int st, float dst[4]) {
                    u32 bhi[2] = {xpack[st].x, xpack[st].y}, blo[2] = {xpack[st].z, xpack[st].w};
                    u32 a[4] = {decode8_f16(wl, 0), decode8_f16(wh, 0), decode8_f16(wl, 8),
                                decode8_f16(wh, 8)};
                    mma_m16n8k16_f16(dst, a, bhi, dst);
                    mma_m16n8k16_f16(dst, a, blo, dst);
                };
                st8(wlo.x, whi.x, 0, qd0);
                st8(wlo.y, whi.y, 1, qd0);
                st8(wlo.z, whi.z, 2, qd1);
                st8(wlo.w, whi.w, 3, qd1);
            }
            xsum_a += __shfl_xor_sync(0xffffffff, xsum_a, 1);
            xsum_a += __shfl_xor_sync(0xffffffff, xsum_a, 2);
            xsum_b += __shfl_xor_sync(0xffffffff, xsum_b, 1);
            xsum_b += __shfl_xor_sync(0xffffffff, xsum_b, 2);
            float sa0 = __shfl_sync(0xffffffff, xsum_a, c0 * 4), sa1 = __shfl_sync(0xffffffff, xsum_a, c1 * 4);
            float sb0v = __shfl_sync(0xffffffff, xsum_b, c0 * 4), sb1v = __shfl_sync(0xffffffff, xsum_b, c1 * 4);
            auto acc_sub = [&](uint2 sb, const float qd[4], float x0, float x1) {
                float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb.x));
                float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb.y));
                d[0] = fmaf(lo.x * sc0, qd[0], fmaf(lo.y, x0, d[0]));
                d[1] = fmaf(lo.x * sc1, qd[1], fmaf(lo.y, x1, d[1]));
                d[2] = fmaf(hi.x * sc0, qd[2], fmaf(hi.y, x0, d[2]));
                d[3] = fmaf(hi.x * sc1, qd[3], fmaf(hi.y, x1, d[3]));
            };
            acc_sub(__ldcs(sb_tile + (g * 8 + gid) * 2 + 0), qd0, sa0, sa1);
            acc_sub(__ldcs(sb_tile + (g * 8 + gid) * 2 + 1), qd1, sb0v, sb1v);
            continue;
        }
        if constexpr (Bits == 5) {
            uint4 wq = __ldcs(w_tile + g * 32 + lane);
            auto sub = [&](u32 wl, u32 wh, int s0, int s1, int st) {
                u32 bhi[2] = {xpack[st].x, xpack[st].y}, blo[2] = {xpack[st].z, xpack[st].w};
                u32 a[4] = {decode_e2m1_f16(wl, s0), decode_e2m1_f16(wh, s0), decode_e2m1_f16(wl, s1),
                            decode_e2m1_f16(wh, s1)};
                float qd[4] = {0.f, 0.f, 0.f, 0.f};
                mma_m16n8k16_f16(qd, a, bhi, qd);
                mma_m16n8k16_f16(qd, a, blo, qd);
                uint2 sb = __ldcs(sb_tile + (g * 8 + gid) * 4 + st);
                float2 sc = *reinterpret_cast<const float2 *>(&sb);
                d[0] = fmaf(sc.x * sc0, qd[0], d[0]);
                d[1] = fmaf(sc.x * sc1, qd[1], d[1]);
                d[2] = fmaf(sc.y * sc0, qd[2], d[2]);
                d[3] = fmaf(sc.y * sc1, qd[3], d[3]);
            };
            sub(wq.x, wq.z, 0, 4, 0);
            sub(wq.x, wq.z, 8, 12, 1);
            sub(wq.y, wq.w, 0, 4, 2);
            sub(wq.y, wq.w, 8, 12, 3);
            continue;
        }
        uint2 sb = __ldcs(sb_tile + g * 8 + gid);
        float qd[4] = {0.f, 0.f, 0.f, 0.f};
        if constexpr (Bits == 4) {
            uint4 wq = __ldcs(w_tile + g * 32 + lane);
            auto step = [&](u32 wl, u32 wh, int s0, int s1, int st) {
                u32 bhi[2] = {xpack[st].x, xpack[st].y}, blo[2] = {xpack[st].z, xpack[st].w};
                u32 a[4] = {decode4_f16(wl, s0), decode4_f16(wh, s0), decode4_f16(wl, s1),
                            decode4_f16(wh, s1)};
                mma_m16n8k16_f16(qd, a, bhi, qd);
                mma_m16n8k16_f16(qd, a, blo, qd);
            };
            step(wq.x, wq.z, 0, 4, 0);
            step(wq.x, wq.z, 8, 12, 1);
            step(wq.y, wq.w, 0, 4, 2);
            step(wq.y, wq.w, 8, 12, 3);
        } else {
            uint4 wlo = __ldcs(w_tile + (g * 32 + lane) * 2 + 0);
            uint4 whi = __ldcs(w_tile + (g * 32 + lane) * 2 + 1);
            auto step = [&](u32 wl, u32 wh, int st) {
                u32 bhi[2] = {xpack[st].x, xpack[st].y}, blo[2] = {xpack[st].z, xpack[st].w};
                u32 a[4] = {decode8_f16(wl, 0), decode8_f16(wh, 0), decode8_f16(wl, 8),
                            decode8_f16(wh, 8)};
                mma_m16n8k16_f16(qd, a, bhi, qd);
                mma_m16n8k16_f16(qd, a, blo, qd);
            };
            step(wlo.x, whi.x, 0);
            step(wlo.y, whi.y, 1);
            step(wlo.z, whi.z, 2);
            step(wlo.w, whi.w, 3);
        }
        xsum_lane += __shfl_xor_sync(0xffffffff, xsum_lane, 1);
        xsum_lane += __shfl_xor_sync(0xffffffff, xsum_lane, 2);
        float sx0 = __shfl_sync(0xffffffff, xsum_lane, c0 * 4);
        float sx1 = __shfl_sync(0xffffffff, xsum_lane, c1 * 4);
        float2 lo_sb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb.x));
        float2 hi_sb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb.y));
        d[0] = fmaf(lo_sb.x * sc0, qd[0], fmaf(lo_sb.y, sx0, d[0]));
        d[1] = fmaf(lo_sb.x * sc1, qd[1], fmaf(lo_sb.y, sx1, d[1]));
        d[2] = fmaf(hi_sb.x * sc0, qd[2], fmaf(hi_sb.y, sx0, d[2]));
        d[3] = fmaf(hi_sb.x * sc1, qd[3], fmaf(hi_sb.y, sx1, d[3]));
    }
    __shared__ float smem[4][32][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        smem[warp][lane][i] = d[i];
    __syncthreads();
    if (warp != 0)
        return;
#pragma unroll
    for (int w = 1; w < 4; ++w)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            d[i] += smem[w][lane][i];
    int r_lo = tile_m * 16 + gid, r_hi = r_lo + 8;
    if (c0 < cnt) {
        u32 s0 = s_slots[c0];
        if (r_lo < hidden)
            routed[size_t(s0) * hidden + r_lo] = d[0];
        if (r_hi < hidden)
            routed[size_t(s0) * hidden + r_hi] = d[2];
    }
    if (c1 < cnt) {
        u32 s1 = s_slots[c1];
        if (r_lo < hidden)
            routed[size_t(s1) * hidden + r_lo] = d[1];
        if (r_hi < hidden)
            routed[size_t(s1) * hidden + r_hi] = d[3];
    }
}

__global__ void std_moe_up_bf16(Matrix gate, Matrix up, const float * __restrict__ x, Groups groups,
                                float * __restrict__ inner, int top_k) {
    if (blockIdx.y >= *groups.length)
        return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    int inter = gate.rows, hidden = gate.cols;
    if (row >= inter)
        return;
    __shared__ u32 s_slots[DraftWidth];
    ExpertTile t = groups.tiles[blockIdx.y];
    int cnt = t.count;
    if (threadIdx.x < cnt)
        s_slots[threadIdx.x] = groups.slots[t.offset + threadIdx.x];
    __syncthreads();
    size_t e_off = (size_t(t.expert) * inter + row) * hidden;
    const uint4 *gw = reinterpret_cast<const uint4 *>(reinterpret_cast<const bf16 *>(gate.packed) + e_off);
    const uint4 *uw = reinterpret_cast<const uint4 *>(reinterpret_cast<const bf16 *>(up.packed) + e_off);
    int vecs = hidden >> 3;
    float ag[DraftWidth] = {}, au[DraftWidth] = {};
    for (int v = lane; v < vecs; v += 32) {
        uint4 gv = __ldcs(gw + v), uv = __ldcs(uw + v);
        float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gv.x));
        float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gv.y));
        float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gv.z));
        float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gv.w));
        float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&uv.x));
        float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&uv.y));
        float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&uv.z));
        float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&uv.w));
        int k = v << 3;
        for (int i = 0; i < cnt; ++i) {
            const float *xi = x + size_t(s_slots[i] / top_k) * hidden + k;
            float4 x0 = __ldg(reinterpret_cast<const float4 *>(xi));
            float4 x1 = __ldg(reinterpret_cast<const float4 *>(xi + 4));
            ag[i] = fmaf(g0.x, x0.x, fmaf(g0.y, x0.y, fmaf(g1.x, x0.z, fmaf(g1.y, x0.w, ag[i]))));
            ag[i] = fmaf(g2.x, x1.x, fmaf(g2.y, x1.y, fmaf(g3.x, x1.z, fmaf(g3.y, x1.w, ag[i]))));
            au[i] = fmaf(u0.x, x0.x, fmaf(u0.y, x0.y, fmaf(u1.x, x0.z, fmaf(u1.y, x0.w, au[i]))));
            au[i] = fmaf(u2.x, x1.x, fmaf(u2.y, x1.y, fmaf(u3.x, x1.z, fmaf(u3.y, x1.w, au[i]))));
        }
    }
    for (int i = 0; i < cnt; ++i) {
        float sg = warp_sum(ag[i]), su = warp_sum(au[i]);
        if (lane == 0)
            inner[size_t(s_slots[i]) * inter + row] = silu(sg) * su;
    }
}

__global__ void std_moe_down_bf16(Matrix down, const float * __restrict__ inner, Groups groups,
                                  float * __restrict__ routed) {
    if (blockIdx.y >= *groups.length)
        return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    int hidden = down.rows, inter = down.cols;
    if (row >= hidden)
        return;
    __shared__ u32 s_slots[DraftWidth];
    ExpertTile t = groups.tiles[blockIdx.y];
    int cnt = t.count;
    if (threadIdx.x < cnt)
        s_slots[threadIdx.x] = groups.slots[t.offset + threadIdx.x];
    __syncthreads();
    size_t e_off = (size_t(t.expert) * hidden + row) * inter;
    const uint4 *dw = reinterpret_cast<const uint4 *>(reinterpret_cast<const bf16 *>(down.packed) + e_off);
    int vecs = inter >> 3;
    float acc[DraftWidth] = {};
    for (int v = lane; v < vecs; v += 32) {
        uint4 dv = __ldcs(dw + v);
        float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&dv.x));
        float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&dv.y));
        float2 d2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&dv.z));
        float2 d3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&dv.w));
        int k = v << 3;
        for (int i = 0; i < cnt; ++i) {
            const float *xi = inner + size_t(s_slots[i]) * inter + k;
            float4 x0 = __ldg(reinterpret_cast<const float4 *>(xi));
            float4 x1 = __ldg(reinterpret_cast<const float4 *>(xi + 4));
            acc[i] = fmaf(d0.x, x0.x, fmaf(d0.y, x0.y, fmaf(d1.x, x0.z, fmaf(d1.y, x0.w, acc[i]))));
            acc[i] = fmaf(d2.x, x1.x, fmaf(d2.y, x1.y, fmaf(d3.x, x1.z, fmaf(d3.y, x1.w, acc[i]))));
        }
    }
    for (int i = 0; i < cnt; ++i) {
        float s = warp_sum(acc[i]);
        if (lane == 0)
            routed[size_t(s_slots[i]) * hidden + row] = s;
    }
}

__global__ void std_merge_experts(const float *routed, const float *probs, float *hidden_buf, int hidden,
                                  int top_k) {
    int col = blockIdx.x * 256 + threadIdx.x;
    if (col >= hidden)
        return;
    int row = blockIdx.y;
    float y = 0.f;
    for (int k = 0; k < top_k; ++k)
        y = fmaf(routed[(size_t(row) * top_k + k) * hidden + col], probs[size_t(row) * top_k + k], y);
    hidden_buf[size_t(row) * hidden + col] += y;
}

// 通用可变词表大小 Top-K / Greedy 批量核（供任意 vocab 的 Standard Transformer 使用）。
__global__ void std_topk_tiles_batch(const StdBatchSlot * __restrict__ slots, int row_offset,
                                     const float * __restrict__ logits, Winner * __restrict__ tile_out,
                                     int cols, int tiles) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tile = blockIdx.x * 4 + warp;
    if (tile >= tiles)
        return;
    int row = blockIdx.y;
    StdBatchSlot bs = slots[row_offset + row];
    int k = bs.topk_k;
    if (k <= 0)
        return;
    const float *src = logits + size_t(row) * cols;
    int base = tile * TopTile;
    float vals[16];
    float best_val = -INFINITY;
    int best_slot = -1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c0 = base + i * 128 + lane * 4;
        float4 v = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        if (c0 + 3 < cols) {
            v = __ldg(reinterpret_cast<const float4 *>(src + c0));
        } else {
            if (c0 < cols)
                v.x = __ldg(src + c0);
            if (c0 + 1 < cols)
                v.y = __ldg(src + c0 + 1);
            if (c0 + 2 < cols)
                v.z = __ldg(src + c0 + 2);
        }
        float tmp[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int j = i * 4 + s;
            u32 id = u32(c0 + s);
            float x = (c0 + s < cols && id != bs.mask0 && id != bs.mask1 && isfinite(tmp[s])) ? tmp[s]
                                                                                              : -INFINITY;
            vals[j] = x;
            if (x > best_val) {
                best_val = x;
                best_slot = j;
            }
        }
    }
    u32 best_id =
        best_slot >= 0 ? u32(base + (best_slot >> 2) * 128 + lane * 4 + (best_slot & 3)) : UINT32_MAX;
    Winner *dst = tile_out + (size_t(row) * tiles + tile) * MaxTop;
    for (int r = 0; r < k; ++r) {
        float gmax = warp_max(best_val);
        u32 gid = (best_val == gmax && gmax > -INFINITY) ? best_id : UINT32_MAX;
        gid = __reduce_min_sync(0xffffffff, gid);
        if (lane == 0)
            dst[r] = {gmax > -INFINITY ? gmax : -INFINITY, gid};
        if (best_id == gid && gid != UINT32_MAX) {
            vals[best_slot] = -INFINITY;
            best_val = -INFINITY;
            best_slot = -1;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (vals[j] > best_val) {
                    best_val = vals[j];
                    best_slot = j;
                }
            }
            best_id = best_slot >= 0 ? u32(base + (best_slot >> 2) * 128 + lane * 4 + (best_slot & 3))
                                     : UINT32_MAX;
        }
    }
}

__global__ void std_topk_merge_batch(const StdBatchSlot * __restrict__ slots, int row_offset,
                                     const Winner * __restrict__ tile_out, Winner * __restrict__ out,
                                     int tiles) {
    int row = blockIdx.x;
    int k = slots[row_offset + row].topk_k;
    if (k <= 0)
        return;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int ptr = 0;
    const Winner *src = tile_out + (size_t(row) * tiles + t) * MaxTop;
    Winner cur = (t < tiles) ? src[0] : Winner{-INFINITY, UINT32_MAX};
    __shared__ float s_val[16];
    __shared__ u32 s_id[16];
    __shared__ float s_gmax;
    __shared__ u32 s_gid;
    for (int r = 0; r < k; ++r) {
        float wmax = warp_max(cur.score);
        u32 wid = (cur.score == wmax && wmax > -INFINITY) ? cur.token : UINT32_MAX;
        wid = __reduce_min_sync(0xffffffff, wid);
        if (lane == 0) {
            s_val[warp] = wmax;
            s_id[warp] = wid;
        }
        __syncthreads();
        if (warp == 0) {
            float v = lane < 16 ? s_val[lane] : -INFINITY;
            u32 id = lane < 16 ? s_id[lane] : UINT32_MAX;
            float gmax = warp_max(v);
            u32 gid = (v == gmax && gmax > -INFINITY) ? id : UINT32_MAX;
            gid = __reduce_min_sync(0xffffffff, gid);
            if (lane == 0) {
                s_gmax = gmax > -INFINITY ? gmax : -INFINITY;
                s_gid = gid;
                out[(row_offset + row) * MaxTop + r] = {s_gmax, s_gid};
            }
        }
        __syncthreads();
        if (t < tiles && cur.token == s_gid && s_gid != UINT32_MAX) {
            ++ptr;
            cur = (ptr < k) ? src[ptr] : Winner{-INFINITY, UINT32_MAX};
        }
    }
}

__global__ void std_local_best_batch(const StdBatchSlot * __restrict__ slots, int row_offset,
                                     const float * __restrict__ logits, Winner * __restrict__ winners,
                                     int vocab, int blocks) {
    int row = blockIdx.y;
    StdBatchSlot bs = slots[row_offset + row];
    if (bs.topk_k != -1)
        return;
    u32 id = blockIdx.x * 256 + threadIdx.x;
    float x = id < u32(vocab) ? logits[size_t(row) * vocab + id] : -INFINITY;
    auto winner = best({id >= u32(vocab) || id == bs.mask0 || id == bs.mask1 || !isfinite(x) ? -INFINITY : x, id});
    if (threadIdx.x == 0)
        winners[size_t(row) * blocks + blockIdx.x] = winner;
}

__global__ void std_global_best_batch(const StdBatchSlot * __restrict__ slots, int row_offset,
                                      const Winner * __restrict__ winners, u32 * __restrict__ ids,
                                      int blocks) {
    int row = blockIdx.x;
    if (slots[row_offset + row].topk_k != -1)
        return;
    Winner value{-INFINITY, UINT32_MAX};
    for (int i = threadIdx.x; i < blocks; i += blockDim.x) {
        auto w = winners[size_t(row) * blocks + i];
        if (w.score > value.score || (w.score == value.score && w.token < value.token))
            value = w;
    }
    auto winner = best(value);
    if (threadIdx.x == 0)
        ids[row_offset + row] = isfinite(winner.score) ? winner.token : UINT32_MAX;
}

struct StdLayer {
    const bf16 *in_norm = nullptr, *post_norm = nullptr;
    const bf16 *q_norm = nullptr, *k_norm = nullptr;
    const bf16 *q_bias = nullptr, *k_bias = nullptr, *v_bias = nullptr;
    Matrix q{}, k{}, v{}, o{};
    bool is_moe = false;
    Matrix gate{}, up{}, down{};
    Matrix router{};

    StdLayer(Weights &w, const StdConfig &c, int idx) : is_moe(c.layer_is_moe[idx] != 0) {
        string s = "model.layers." + std::to_string(idx);
        string sa = s + ".self_attn";
        string ml = s + ".mlp";
        in_norm = w.param_bf16(s + ".input_layernorm.weight", c.hidden);
        post_norm = w.param_bf16(s + ".post_attention_layernorm.weight", c.hidden);
        auto mat = [&](const string &stem, int rows, int cols) {
            return w.std_matrix(stem, rows, cols, c.quant_kind, c.quant_group, c.quant_sym != 0,
                                c.quant_auto_round != 0, c.fp8_block_n, c.fp8_block_k);
        };
        q = mat(sa + ".q_proj", c.q_width(), c.hidden);
        k = mat(sa + ".k_proj", c.kv_width(), c.hidden);
        v = mat(sa + ".v_proj", c.kv_width(), c.hidden);
        o = mat(sa + ".o_proj", c.hidden, c.q_width());
        if (c.has_qk_norm) {
            q_norm = w.param_bf16(sa + ".q_norm.weight", c.head_dim);
            k_norm = w.param_bf16(sa + ".k_norm.weight", c.head_dim);
        }
        if (c.has_qkv_bias) {
            if (w.has(sa + ".q_proj.bias"))
                q_bias = w.param_bf16(sa + ".q_proj.bias", c.q_width());
            if (w.has(sa + ".k_proj.bias"))
                k_bias = w.param_bf16(sa + ".k_proj.bias", c.kv_width());
            if (w.has(sa + ".v_proj.bias"))
                v_bias = w.param_bf16(sa + ".v_proj.bias", c.kv_width());
        }
        if (is_moe) {
            router = mat(ml + ".gate", c.num_experts, c.hidden);
            gate = w.std_experts(ml, "gate_proj", c.num_experts, c.moe_intermediate, c.hidden, c.quant_kind,
                                 c.quant_group, c.quant_sym != 0, c.quant_auto_round != 0, c.fp8_block_n,
                                 c.fp8_block_k);
            up = w.std_experts(ml, "up_proj", c.num_experts, c.moe_intermediate, c.hidden, c.quant_kind,
                               c.quant_group, c.quant_sym != 0, c.quant_auto_round != 0, c.fp8_block_n,
                               c.fp8_block_k);
            down = w.std_experts(ml, "down_proj", c.num_experts, c.hidden, c.moe_intermediate, c.quant_kind,
                                 c.quant_group, c.quant_sym != 0, c.quant_auto_round != 0, c.fp8_block_n,
                                 c.fp8_block_k);
        } else {
            gate = mat(ml + ".gate_proj", c.intermediate, c.hidden);
            up = mat(ml + ".up_proj", c.intermediate, c.hidden);
            down = mat(ml + ".down_proj", c.hidden, c.intermediate);
        }
    }
};

struct StdWork {
    std::vector<std::unique_ptr<Buffer>> buffers;
    template <typename T = float> T *alloc(size_t count) {
        buffers.push_back(std::make_unique<Buffer>(count * sizeof(T)));
        return buffers.back()->as<T>();
    }

    int strip, vocab_blocks, top_tiles;
    size_t partial_cap;
    StdParams *params;
    StdBatchSlot *batch_slots;
    u32 *tokens, *winner_ids;
    float *hidden, *norm, *q, *k, *v, *attn_out, *delta;
    float *mlp_gate, *mlp_up, *logits, *partial;
    float *router_logits, *probs, *moe_inner, *moe_routed;
    u32 *expert_ids;
    uint4 *xp;
    float4 *gsum;
    Winner *winners, *top_a, *top_b;
    Groups groups{};

    StdWork(const StdConfig &c, int batch)
        : strip(std::min(BatchHeadStrip, batch)), vocab_blocks((c.vocab + 255) / 256),
          top_tiles((c.vocab + TopTile - 1) / TopTile) {
        int max_dim = std::max({c.hidden, c.q_width(), c.intermediate, c.moe_intermediate});
        size_t xp_blks = size_t((batch + 7) / 8) * ((max_dim + 63) / 64);
        size_t bf16_u4 = (size_t(batch) * max_dim * sizeof(bf16) + 15) / 16;
        partial_cap = size_t(std::min(batch, 64)) * c.q_heads * 4 * (c.head_dim + 4);
        partial_cap = std::max(partial_cap, size_t(8) * c.q_heads * 16 * (c.head_dim + 4));

        params = alloc<StdParams>(1);
        batch_slots = alloc<StdBatchSlot>(MaxBatch);
        tokens = alloc<u32>(batch);
        winner_ids = alloc<u32>(MaxBatch);
        hidden = alloc(size_t(batch) * c.hidden);
        norm = alloc(size_t(batch) * c.hidden);
        q = alloc(size_t(batch) * c.q_width());
        k = alloc(size_t(batch) * c.kv_width());
        v = alloc(size_t(batch) * c.kv_width());
        attn_out = alloc(size_t(batch) * c.q_width());
        delta = alloc(size_t(batch) * c.hidden);
        int dense_inter = std::max(c.intermediate, 64);
        mlp_gate = alloc(size_t(batch) * dense_inter);
        mlp_up = alloc(size_t(batch) * dense_inter);
        logits = alloc(size_t(strip) * c.vocab);
        partial = alloc(partial_cap);
        xp = alloc<uint4>(std::max(xp_blks * 128, bf16_u4));
        gsum = alloc<float4>(xp_blks * 8);
        winners = alloc<Winner>(size_t(strip) * vocab_blocks);
        top_a = alloc<Winner>(size_t(strip) * top_tiles * MaxTop);
        top_b = alloc<Winner>(size_t(MaxBatch) * MaxTop);

        if (c.num_experts > 0) {
            router_logits = alloc(size_t(batch) * c.num_experts);
            probs = alloc(size_t(batch) * c.top_k);
            expert_ids = alloc<u32>(size_t(batch) * c.top_k);
            moe_inner = alloc(size_t(batch) * c.top_k * c.moe_intermediate);
            moe_routed = alloc(size_t(batch) * c.top_k * c.hidden);
            groups = Groups{
                alloc<u32>(c.num_experts),
                alloc<u32>(size_t(c.num_experts) * batch),
                alloc<ExpertTile>(size_t(batch) * c.top_k + c.num_experts),
                alloc<u32>(1),
            };
        } else {
            router_logits = probs = moe_inner = moe_routed = nullptr;
            expert_ids = nullptr;
        }
    }
};

struct StdPinned {
    StdParams params;
    StdBatchSlot slots[MaxBatch];
    u32 tokens[MaxBatch];
    u32 greedy[MaxBatch];
    Winner winners[MaxBatch * MaxTop];
};

struct StdEngine {
    StdConfig cfg;
    int context, batch;
    Device gpu;
    Weights weights;
    StdWork work;
    StdPinned *pin = nullptr;
    Matrix words{}, head{};
    const bf16 *final_norm = nullptr;
    std::vector<StdLayer> layers;
    std::unordered_map<u32, std::unique_ptr<Graph>> batch_graphs;

    StdEngine(const StdConfig &c, size_t limit, size_t chunk)
        : cfg(c), context(int(limit)), batch(std::max(int(chunk), MaxBatch)), work(c, batch) {
        check(cudaHostAlloc(&pin, sizeof(StdPinned), cudaHostAllocDefault));
    }
    ~StdEngine() {
        if (pin)
            cudaFreeHost(pin);
    }

    void build() {
        words = weights.std_matrix("model.embed_tokens", cfg.vocab, cfg.hidden, cfg.quant_kind,
                                   cfg.quant_group, cfg.quant_sym != 0, cfg.quant_auto_round != 0,
                                   cfg.fp8_block_n, cfg.fp8_block_k, true);
        final_norm = weights.param_bf16("model.norm.weight", cfg.hidden);
        if (cfg.tie_embeddings) {
            head = words;
        } else {
            head = weights.std_matrix("lm_head", cfg.vocab, cfg.hidden, cfg.quant_kind, cfg.quant_group,
                                      cfg.quant_sym != 0, cfg.quant_auto_round != 0, cfg.fp8_block_n,
                                      cfg.fp8_block_k);
        }
        layers.reserve(cfg.layers);
        for (int i = 0; i < cfg.layers; ++i)
            layers.emplace_back(weights, cfg, i);
        check(cudaStreamSynchronize(nullptr));
        weights.release_packed();
    }

    template <bool BatchMode> void run_trunk(int n) {
        std_embedding<<<dim3((cfg.hidden + 255) / 256, n), 256, 0, gpu.stream>>>(words, work.tokens,
                                                                                 work.hidden, cfg.hidden);
        for (int i = 0; i < cfg.layers; ++i) {
            auto &l = layers[i];
            std_rms<<<n, 256, 0, gpu.stream>>>(work.hidden, l.in_norm, work.norm, cfg.hidden, cfg.rms_eps);
            bool share_x = l.q.pw != nullptr;
            bool q_cb = linear_uses_cublas(gpu, l.q, n);
            linear(gpu, l.q, work.norm, work.q, n, work.xp, work.gsum, false);
            linear(gpu, l.k, work.norm, work.k, n, work.xp, work.gsum,
                   share_x && l.k.pw != nullptr && l.k.bits == l.q.bits &&
                       linear_uses_cublas(gpu, l.k, n) == q_cb);
            linear(gpu, l.v, work.norm, work.v, n, work.xp, work.gsum,
                   share_x && l.v.pw != nullptr && l.v.bits == l.q.bits &&
                       linear_uses_cublas(gpu, l.v, n) == q_cb);
            if (cfg.fp8_kv) {
                std_prepare_qkv<BatchMode, true><<<dim3(cfg.q_heads + cfg.kv_heads, n), cfg.head_dim, 0,
                                                   gpu.stream>>>(
                    work.params, i, cfg.q_heads, cfg.kv_heads, cfg.head_dim, cfg.rms_eps, cfg.rope_theta,
                    cfg.rope_factor, cfg.rope_low_freq, cfg.rope_high_freq, cfg.rope_orig_max, work.q,
                    work.k, work.v, l.q_bias, l.k_bias, l.v_bias, l.q_norm, l.k_norm);
                if (cfg.head_dim == 64) {
                    launch_std_attn_dim<BatchMode, 64, true>(gpu, work.params, i, cfg.q_heads, cfg.kv_heads,
                                                             n, work.q, work.partial, work.attn_out,
                                                             work.partial_cap);
                } else if (cfg.head_dim == 128) {
                    launch_std_attn_dim<BatchMode, 128, true>(gpu, work.params, i, cfg.q_heads, cfg.kv_heads,
                                                              n, work.q, work.partial, work.attn_out,
                                                              work.partial_cap);
                } else {
                    launch_std_attn_dim<BatchMode, 256, true>(gpu, work.params, i, cfg.q_heads, cfg.kv_heads,
                                                              n, work.q, work.partial, work.attn_out,
                                                              work.partial_cap);
                }
            } else {
                std_prepare_qkv<BatchMode, false><<<dim3(cfg.q_heads + cfg.kv_heads, n), cfg.head_dim, 0,
                                                    gpu.stream>>>(
                    work.params, i, cfg.q_heads, cfg.kv_heads, cfg.head_dim, cfg.rms_eps, cfg.rope_theta,
                    cfg.rope_factor, cfg.rope_low_freq, cfg.rope_high_freq, cfg.rope_orig_max, work.q,
                    work.k, work.v, l.q_bias, l.k_bias, l.v_bias, l.q_norm, l.k_norm);
                if (cfg.head_dim == 64) {
                    launch_std_attn_dim<BatchMode, 64, false>(gpu, work.params, i, cfg.q_heads, cfg.kv_heads,
                                                              n, work.q, work.partial, work.attn_out,
                                                              work.partial_cap);
                } else if (cfg.head_dim == 128) {
                    launch_std_attn_dim<BatchMode, 128, false>(gpu, work.params, i, cfg.q_heads, cfg.kv_heads,
                                                               n, work.q, work.partial, work.attn_out,
                                                               work.partial_cap);
                } else {
                    launch_std_attn_dim<BatchMode, 256, false>(gpu, work.params, i, cfg.q_heads, cfg.kv_heads,
                                                               n, work.q, work.partial, work.attn_out,
                                                               work.partial_cap);
                }
            }
            linear(gpu, l.o, work.attn_out, work.delta, n, work.xp, work.gsum);
            std_add_rms<<<n, 256, 0, gpu.stream>>>(work.hidden, work.delta, l.post_norm, work.norm,
                                                   cfg.hidden, cfg.rms_eps);
            if (l.is_moe) {
                linear(gpu, l.router, work.norm, work.router_logits, n, work.xp, work.gsum);
                std_top_experts<<<(n + 3) / 4, 128, 0, gpu.stream>>>(
                    work.router_logits, work.expert_ids, work.probs, n, cfg.num_experts, cfg.top_k,
                    cfg.norm_topk_prob);
                int inter_tiles = (cfg.moe_intermediate + 15) / 16;
                int hid_tiles = (cfg.hidden + 15) / 16;
                if (n == 1 && l.gate.pw && l.gate.bits == 9) {
                    std_moe_up_fp8_n1<8><<<dim3(inter_tiles, cfg.top_k), 256, 0, gpu.stream>>>(
                        l.gate, l.up, work.norm, work.expert_ids, work.moe_inner);
                    std_moe_down_fp8_n1<8><<<dim3(hid_tiles, cfg.top_k), 256, 0, gpu.stream>>>(
                        l.down, work.moe_inner, work.expert_ids, work.moe_routed);
                } else {
                    check(cudaMemsetAsync(work.groups.sizes, 0, size_t(cfg.num_experts) * sizeof(u32),
                                          gpu.stream));
                    std_gather_slots<<<(n * cfg.top_k + 255) / 256, 256, 0, gpu.stream>>>(
                        work.expert_ids, n, cfg.top_k, work.groups);
                    if (n > 64 && l.gate.pw && l.gate.bits == 9) {
                        std_make_tiles<16><<<1, 256, 0, gpu.stream>>>(n, cfg.num_experts, work.groups);
                        int max_tiles = std::min(n * cfg.top_k, cfg.num_experts + (n * cfg.top_k) / 16);
                        float *xsc = reinterpret_cast<float *>(work.gsum);
                        prepare_x_fp8_k32_batch<<<dim3(cfg.hidden / 64, (n + 7) / 8), 32, 0, gpu.stream>>>(
                            work.norm, work.xp, xsc, cfg.hidden, n);
                        std_moe_up_fp8_mt2<<<dim3(inter_tiles, max_tiles), 256, 0, gpu.stream>>>(
                            l.gate, l.up, work.xp, xsc, work.groups, work.moe_inner, cfg.top_k);
                        std_moe_down_fp8_mt2<<<dim3(hid_tiles, max_tiles), 128, 0, gpu.stream>>>(
                            l.down, work.moe_inner, work.groups, work.moe_routed);
                    } else {
                        std_make_tiles<8><<<1, 256, 0, gpu.stream>>>(n, cfg.num_experts, work.groups);
                        int max_tiles = std::min(n * cfg.top_k, cfg.num_experts + (n * cfg.top_k) / 8);
                        if (l.gate.pw) {
                            if (l.gate.bits == 4) {
                                std_moe_up_k16<4><<<dim3(inter_tiles, max_tiles), 128, 0, gpu.stream>>>(
                                    l.gate, l.up, work.norm, work.groups, work.moe_inner, cfg.top_k);
                                std_moe_down_k16<4><<<dim3(hid_tiles, max_tiles), 128, 0, gpu.stream>>>(
                                    l.down, work.moe_inner, work.groups, work.moe_routed);
                            } else if (l.gate.bits == 5) {
                                std_moe_up_k16<5><<<dim3(inter_tiles, max_tiles), 128, 0, gpu.stream>>>(
                                    l.gate, l.up, work.norm, work.groups, work.moe_inner, cfg.top_k);
                                std_moe_down_k16<5><<<dim3(hid_tiles, max_tiles), 128, 0, gpu.stream>>>(
                                    l.down, work.moe_inner, work.groups, work.moe_routed);
                            } else if (l.gate.bits == 6) {
                                std_moe_up_k16<6><<<dim3(inter_tiles, max_tiles), 128, 0, gpu.stream>>>(
                                    l.gate, l.up, work.norm, work.groups, work.moe_inner, cfg.top_k);
                                std_moe_down_k16<6><<<dim3(hid_tiles, max_tiles), 128, 0, gpu.stream>>>(
                                    l.down, work.moe_inner, work.groups, work.moe_routed);
                            } else if (l.gate.bits == 7) {
                                std_moe_up_k16<7><<<dim3(inter_tiles, max_tiles), 128, 0, gpu.stream>>>(
                                    l.gate, l.up, work.norm, work.groups, work.moe_inner, cfg.top_k);
                                std_moe_down_k16<7><<<dim3(hid_tiles, max_tiles), 128, 0, gpu.stream>>>(
                                    l.down, work.moe_inner, work.groups, work.moe_routed);
                            } else if (l.gate.bits == 9) {
                                std_moe_up_k16<9><<<dim3(inter_tiles, max_tiles), 128, 0, gpu.stream>>>(
                                    l.gate, l.up, work.norm, work.groups, work.moe_inner, cfg.top_k);
                                std_moe_down_k16<9><<<dim3(hid_tiles, max_tiles), 128, 0, gpu.stream>>>(
                                    l.down, work.moe_inner, work.groups, work.moe_routed);
                            } else {
                                std_moe_up_k16<8><<<dim3(inter_tiles, max_tiles), 128, 0, gpu.stream>>>(
                                    l.gate, l.up, work.norm, work.groups, work.moe_inner, cfg.top_k);
                                std_moe_down_k16<8><<<dim3(hid_tiles, max_tiles), 128, 0, gpu.stream>>>(
                                    l.down, work.moe_inner, work.groups, work.moe_routed);
                            }
                        } else {
                            std_moe_up_bf16<<<dim3((cfg.moe_intermediate + 3) / 4, max_tiles), 128, 0,
                                              gpu.stream>>>(l.gate, l.up, work.norm, work.groups,
                                                            work.moe_inner, cfg.top_k);
                            std_moe_down_bf16<<<dim3((cfg.hidden + 3) / 4, max_tiles), 128, 0, gpu.stream>>>(
                                l.down, work.moe_inner, work.groups, work.moe_routed);
                        }
                    }
                }
                std_merge_experts<<<dim3((cfg.hidden + 255) / 256, n), 256, 0, gpu.stream>>>(
                    work.moe_routed, work.probs, work.hidden, cfg.hidden, cfg.top_k);
            } else {
                bool share_m = l.gate.pw != nullptr;
                bool g_cb = linear_uses_cublas(gpu, l.gate, n);
                linear(gpu, l.gate, work.norm, work.mlp_gate, n, work.xp, work.gsum, false);
                linear(gpu, l.up, work.norm, work.mlp_up, n, work.xp, work.gsum,
                       share_m && l.up.pw != nullptr && l.up.bits == l.gate.bits &&
                           linear_uses_cublas(gpu, l.up, n) == g_cb);
                size_t total = size_t(n) * cfg.intermediate;
                std_swiglu<<<(total + 255) / 256, 256, 0, gpu.stream>>>(work.mlp_gate, work.mlp_up, total);
                linear(gpu, l.down, work.mlp_gate, work.delta, n, work.xp, work.gsum);
                size_t htot = size_t(n) * cfg.hidden;
                std_add<<<(htot + 255) / 256, 256, 0, gpu.stream>>>(work.hidden, work.delta, htot);
            }
        }
        std_rms<<<n, 256, 0, gpu.stream>>>(work.hidden, final_norm, work.norm, cfg.hidden, cfg.rms_eps);
    }

    double forward(StdSession &s, int pos, const u32 *tokens, int n, int rows, float *out_logits,
                   u32 *out_greedy, u32 mask0, u32 mask1, Winner *out_ranked, int k) {
        require(n > 0 && n <= batch && rows <= n, "Standard CUDA 批次超过工作区");
        s.prepare(gpu, size_t(pos), size_t(n));
        pin->params = StdParams{s.table.as<bf16 *>(), pos, work.batch_slots};
        int mode = out_greedy ? -1 : (k > 0 ? k : 0);
        if (rows > 0 && mode != 0) {
            require(rows <= MaxBatch, "Standard CUDA 批量 Greedy/TopK 行数超出上限");
            for (int r = 0; r < rows; ++r)
                pin->slots[r] = StdBatchSlot{s.table.as<bf16 *>(), pos + (n - rows) + r, mask0, mask1, mode};
        }
        gpu.start();
        gpu.upload(work.params, &pin->params, sizeof(StdParams));
        if (rows > 0 && mode != 0)
            gpu.upload(work.batch_slots, pin->slots, size_t(rows) * sizeof(StdBatchSlot));
        if (n <= MaxBatch) {
            std::copy_n(tokens, n, pin->tokens);
            gpu.upload(work.tokens, pin->tokens, size_t(n) * sizeof(u32));
        } else {
            gpu.upload(work.tokens, tokens, size_t(n) * sizeof(u32));
        }

        if (n == 1 && rows == 1 && mode != 0) {
            u32 key = (1u << 3) | (u32(mode > 0) << 1) | u32(mode == -1);
            auto it = batch_graphs.find(key);
            if (it == batch_graphs.end() && batch_graphs.size() < 64)
                it = batch_graphs.emplace(key, std::make_unique<Graph>()).first;
            auto exec_fn = [&] {
                run_trunk<false>(1);
                linear(gpu, head, work.norm, work.logits, 1, work.xp, work.gsum, false, true);
                if (mode > 0) {
                    std_topk_tiles_batch<<<dim3((work.top_tiles + 3) / 4, 1), 128, 0, gpu.stream>>>(
                        work.batch_slots, 0, work.logits, work.top_a, cfg.vocab, work.top_tiles);
                    std_topk_merge_batch<<<1, 512, 0, gpu.stream>>>(work.batch_slots, 0, work.top_a,
                                                                    work.top_b, work.top_tiles);
                } else {
                    std_local_best_batch<<<dim3(work.vocab_blocks, 1), 256, 0, gpu.stream>>>(
                        work.batch_slots, 0, work.logits, work.winners, cfg.vocab, work.vocab_blocks);
                    std_global_best_batch<<<1, 256, 0, gpu.stream>>>(work.batch_slots, 0, work.winners,
                                                                     work.winner_ids, work.vocab_blocks);
                }
            };
            if (it != batch_graphs.end())
                it->second->submit(gpu, exec_fn);
            else
                exec_fn();
        } else {
            run_trunk<false>(n);
            if (rows > 0) {
                int start_row = n - rows;
                for (int off = 0; off < rows; off += work.strip) {
                    int cnt = std::min(work.strip, rows - off);
                    linear(gpu, head, work.norm + size_t(start_row + off) * cfg.hidden, work.logits, cnt,
                           work.xp, work.gsum, false, true);
                    if (mode > 0) {
                        std_topk_tiles_batch<<<dim3((work.top_tiles + 3) / 4, cnt), 128, 0, gpu.stream>>>(
                            work.batch_slots, off, work.logits, work.top_a, cfg.vocab, work.top_tiles);
                        std_topk_merge_batch<<<cnt, 512, 0, gpu.stream>>>(work.batch_slots, off, work.top_a,
                                                                          work.top_b, work.top_tiles);
                    } else if (mode == -1) {
                        std_local_best_batch<<<dim3(work.vocab_blocks, cnt), 256, 0, gpu.stream>>>(
                            work.batch_slots, off, work.logits, work.winners, cfg.vocab, work.vocab_blocks);
                        std_global_best_batch<<<cnt, 256, 0, gpu.stream>>>(work.batch_slots, off,
                                                                           work.winners, work.winner_ids,
                                                                           work.vocab_blocks);
                    } else if (out_logits) {
                        gpu.read(out_logits + size_t(off) * cfg.vocab, work.logits,
                                 size_t(cnt) * cfg.vocab * sizeof(float));
                    }
                }
            }
        }
        if (rows > 0 && mode == -1)
            gpu.read(pin->greedy, work.winner_ids, size_t(rows) * sizeof(u32));
        else if (rows > 0 && mode > 0)
            gpu.read(pin->winners, work.top_b, size_t(rows) * MaxTop * sizeof(Winner));
        double elapsed = gpu.finish();
        if (rows > 0 && mode == -1 && out_greedy) {
            for (int r = 0; r < rows; ++r) {
                require(pin->greedy[r] < u32(cfg.vocab), "Standard CUDA 输出缺少有限 logits");
                out_greedy[r] = pin->greedy[r];
            }
        } else if (rows > 0 && mode > 0 && out_ranked) {
            for (int r = 0; r < rows; ++r)
                std::copy_n(pin->winners + r * MaxTop, k, out_ranked + r * k);
        }
        return elapsed;
    }

    double forward_batch(StdSession *const *sessions, const size_t *positions, const u32 *tokens,
                         const u32 *mask0, const u32 *mask1, const int *topk_k, u32 *out_greedy,
                         Winner *out_ranked, float *out_dense_logits, const int *dense_row_map, int b) {
        require(b > 0 && b <= MaxBatch && b <= batch, "Standard CUDA 并发批次超出容量");
        bool any_greedy = false, any_topk = false, any_dense = false;
        for (int r = 0; r < b; ++r) {
            sessions[r]->prepare(gpu, positions[r], 1);
            int k = topk_k[r];
            require(k >= -1 && k <= MaxTop, "Standard CUDA 批量输出模式超出范围");
            if (k == -1)
                any_greedy = true;
            else if (k > 0)
                any_topk = true;
            else if (dense_row_map && dense_row_map[r] >= 0)
                any_dense = true;
            pin->slots[r] = StdBatchSlot{sessions[r]->table.as<bf16 *>(), int(positions[r]), mask0[r],
                                         mask1[r], k};
        }
        std::copy_n(tokens, b, pin->tokens);
        pin->params = StdParams{nullptr, 0, work.batch_slots};

        gpu.start();
        gpu.upload(work.params, &pin->params, sizeof(StdParams));
        gpu.upload(work.batch_slots, pin->slots, size_t(b) * sizeof(StdBatchSlot));
        gpu.upload(work.tokens, pin->tokens, size_t(b) * sizeof(u32));

        auto run_compute = [&] {
            run_trunk<true>(b);
            for (int off = 0; off < b; off += work.strip) {
                int cnt = std::min(work.strip, b - off);
                linear(gpu, head, work.norm + size_t(off) * cfg.hidden, work.logits, cnt, work.xp, work.gsum,
                       false, true);
                if (any_topk) {
                    std_topk_tiles_batch<<<dim3((work.top_tiles + 3) / 4, cnt), 128, 0, gpu.stream>>>(
                        work.batch_slots, off, work.logits, work.top_a, cfg.vocab, work.top_tiles);
                    std_topk_merge_batch<<<cnt, 512, 0, gpu.stream>>>(work.batch_slots, off, work.top_a,
                                                                      work.top_b, work.top_tiles);
                }
                if (any_greedy) {
                    std_local_best_batch<<<dim3(work.vocab_blocks, cnt), 256, 0, gpu.stream>>>(
                        work.batch_slots, off, work.logits, work.winners, cfg.vocab, work.vocab_blocks);
                    std_global_best_batch<<<cnt, 256, 0, gpu.stream>>>(work.batch_slots, off, work.winners,
                                                                       work.winner_ids, work.vocab_blocks);
                }
                if (any_dense && out_dense_logits && dense_row_map) {
                    for (int j = 0; j < cnt; ++j) {
                        int dst = dense_row_map[off + j];
                        if (dst >= 0) {
                            gpu.read(out_dense_logits + size_t(dst) * cfg.vocab,
                                     work.logits + size_t(j) * cfg.vocab,
                                     size_t(cfg.vocab) * sizeof(float));
                        }
                    }
                }
            }
        };

        if (!any_dense) {
            u32 key = (u32(b) << 3) | (1u << 2) | (u32(any_topk) << 1) | u32(any_greedy);
            auto it = batch_graphs.find(key);
            if (it == batch_graphs.end() && batch_graphs.size() < 64)
                it = batch_graphs.emplace(key, std::make_unique<Graph>()).first;
            if (it != batch_graphs.end())
                it->second->submit(gpu, run_compute);
            else
                run_compute();
        } else {
            run_compute();
        }

        if (any_greedy)
            gpu.read(pin->greedy, work.winner_ids, size_t(b) * sizeof(u32));
        if (any_topk)
            gpu.read(pin->winners, work.top_b, size_t(b) * MaxTop * sizeof(Winner));
        double elapsed = gpu.finish();
        if (any_greedy && out_greedy) {
            for (int r = 0; r < b; ++r) {
                if (topk_k[r] == -1) {
                    require(pin->greedy[r] < u32(cfg.vocab), "Standard CUDA 批量输出缺少有限 logits");
                    out_greedy[r] = pin->greedy[r];
                }
            }
        }
        if (any_topk && out_ranked)
            std::copy_n(pin->winners, size_t(b) * MaxTop, out_ranked);
        return elapsed;
    }
};
} // namespace flux
