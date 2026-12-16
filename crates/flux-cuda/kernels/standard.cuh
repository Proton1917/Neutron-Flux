#pragma once
#include "linear.cuh"
#include "moe.cuh"
#include <cub/block/block_scan.cuh>

namespace flux {

constexpr int StdPageTokens = 256;
constexpr int StdMaxLayers = 128;
constexpr int StdMaxTopK = 16;
constexpr int StdConvHist = 16;

struct StdConfig {
    int hidden;
    int intermediate;
    int layers;
    int vocab;
    int q_heads;
    int kv_heads;
    int head_dim;
    int rotary_dim;
    int num_experts;
    int top_k;
    int moe_intermediate;
    int norm_topk_prob;
    int has_qk_norm;
    int has_qkv_bias;
    int tie_embeddings;
    int zero_centered_rms;
    int attn_output_gate;
    int num_full_layers;
    int num_linear_layers;
    int lin_k_heads;
    int lin_v_heads;
    int lin_head_dim;
    int lin_conv_kernel;
    int has_mtp;
    int quant_kind; // 0=Dense, 1=MLX, 2=AWQ, 3=GPTQ, 4=FP8, 5=NVFP4, 6=GGUF, 7=MXFP4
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
    uint8_t layer_is_linear[StdMaxLayers];

    int q_width() const { return q_heads * head_dim; }
    int kv_width() const { return kv_heads * head_dim; }
    int kv_layers() const { return num_full_layers + (has_mtp ? 1 : 0); }
    int lin_key_dim() const { return lin_k_heads * lin_head_dim; }
    int lin_val_dim() const { return lin_v_heads * lin_head_dim; }
    int lin_conv_dim() const { return lin_key_dim() * 2 + lin_val_dim(); }
    size_t lin_state_per_layer() const {
        return size_t(lin_v_heads) * size_t(lin_head_dim) * size_t(lin_head_dim);
    }
    size_t lin_recurrent_bytes(bool bf16_state = false) const {
        return size_t(num_linear_layers) * lin_state_per_layer() * (bf16_state ? sizeof(bf16) : sizeof(float));
    }
    size_t lin_conv_bytes() const {
        return size_t(num_linear_layers) * size_t(StdConvHist) * size_t(lin_conv_dim()) * sizeof(bf16);
    }
    size_t mtp_prev_bytes() const { return has_mtp ? size_t(DraftWidth) * hidden * sizeof(float) : 0; }
    size_t kv_layer_bytes() const {
        if (fp8_kv)
            return size_t(2) * StdPageTokens * (size_t(kv_width()) + size_t(kv_heads) * sizeof(float));
        return size_t(2) * StdPageTokens * kv_width() * sizeof(bf16);
    }
    size_t kv_page_bytes() const { return size_t(kv_layers()) * kv_layer_bytes(); }
};

struct StdBatchSlot {
    bf16 **pages;
    float *recurrent;
    bf16 *conv;
    float *mtp_prev;
    int position;
    u32 mask0;
    u32 mask1;
    int topk_k; // 0=dense, -1=greedy, 1..64=TopK
};

struct StdParams {
    bf16 **pages;
    float *recurrent;
    bf16 *conv;
    float *mtp_prev;
    float *checkpoints;
    int position;
    int _pad;
    const StdBatchSlot *batch_slots;
    uint8_t draft_pages[16];
};

struct StdSession {
    size_t context;
    size_t page_bytes;
    bool has_mtp;
    std::vector<std::shared_ptr<Buffer>> pages;
    Buffer table;
    Buffer recurrent;
    Buffer conv;
    Buffer mtp_prev;
    std::unique_ptr<Buffer> checkpoints;
    int pending_pos = 0;
    int pending_len = 0;

    StdSession(size_t limit, const StdConfig &cfg, bool gdn_bf16, const StdSession *source)
        : context(limit), page_bytes(cfg.kv_page_bytes()), has_mtp(cfg.has_mtp != 0),
          table(((limit + StdPageTokens - 1) / StdPageTokens) * sizeof(bf16 *)),
          recurrent(cfg.lin_recurrent_bytes(gdn_bf16)), conv(cfg.lin_conv_bytes()),
          mtp_prev(cfg.mtp_prev_bytes()) {
        if (source) {
            require(source->context == context && source->page_bytes == page_bytes &&
                        source->recurrent.bytes == recurrent.bytes && source->conv.bytes == conv.bytes &&
                        source->mtp_prev.bytes == mtp_prev.bytes,
                    "Standard CUDA 会话配置不一致");
            pages = source->pages;
            if (!pages.empty()) {
                check(cudaMemcpy(table.ptr, source->table.ptr, pages.size() * sizeof(bf16 *),
                                 cudaMemcpyDeviceToDevice));
            }
            if (recurrent.bytes)
                check(cudaMemcpy(recurrent.ptr, source->recurrent.ptr, recurrent.bytes,
                                 cudaMemcpyDeviceToDevice));
            if (conv.bytes)
                check(cudaMemcpy(conv.ptr, source->conv.ptr, conv.bytes, cudaMemcpyDeviceToDevice));
            if (mtp_prev.bytes)
                check(cudaMemcpy(mtp_prev.ptr, source->mtp_prev.ptr, mtp_prev.bytes,
                                 cudaMemcpyDeviceToDevice));
        } else {
            if (recurrent.bytes)
                check(cudaMemset(recurrent.ptr, 0, recurrent.bytes));
            if (conv.bytes)
                check(cudaMemset(conv.ptr, 0, conv.bytes));
            if (mtp_prev.bytes)
                check(cudaMemset(mtp_prev.ptr, 0, mtp_prev.bytes));
        }
        check(cudaStreamSynchronize(nullptr));
    }

    size_t private_bytes() const {
        return table.bytes + recurrent.bytes + conv.bytes + mtp_prev.bytes +
               (checkpoints ? checkpoints->bytes : 0);
    }

    void prepare(Device &gpu, size_t pos, size_t count) {
        require(pos + count <= context && count > 0, "Standard CUDA KV 超出上下文上限");
        size_t first = (pos - size_t(has_mtp && pos > 0)) / StdPageTokens;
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

template <bool ZeroCentered = false>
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
        if constexpr (ZeroCentered) {
            w0.x += 1.f;
            w0.y += 1.f;
            w1.x += 1.f;
            w1.y += 1.f;
        }
        dst[i] = make_float4(v.x * r * w0.x, v.y * r * w0.y, v.z * r * w1.x, v.w * r * w1.y);
    }
}

template <bool ZeroCentered = false>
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
        if constexpr (ZeroCentered) {
            w0.x += 1.f;
            w0.y += 1.f;
            w1.x += 1.f;
            w1.y += 1.f;
        }
        dst[i] = make_float4(v.x * r * w0.x, v.y * r * w0.y, v.z * r * w1.x, v.w * r * w1.y);
    }
}

__global__ void std_add(float *residual, const float *delta, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        residual[i] += delta[i];
}

__global__ void std_swiglu(float * __restrict__ gate, const float * __restrict__ up, size_t count) {
    size_t i4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t count4 = count >> 2;
    if (i4 < count4) {
        float4 g = reinterpret_cast<const float4 *>(gate)[i4];
        float4 u = reinterpret_cast<const float4 *>(up)[i4];
        reinterpret_cast<float4 *>(gate)[i4] =
            make_float4(silu(g.x) * u.x, silu(g.y) * u.y, silu(g.z) * u.z, silu(g.w) * u.w);
    }
}

__global__ void std_mul_sigmoid(float * __restrict__ y, const float * __restrict__ gate, size_t count4) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count4)
        return;
    float4 a = reinterpret_cast<const float4 *>(y)[i];
    float4 g = reinterpret_cast<const float4 *>(gate)[i];
    reinterpret_cast<float4 *>(y)[i] =
        make_float4(a.x * sigmoid(g.x), a.y * sigmoid(g.y), a.z * sigmoid(g.z), a.w * sigmoid(g.w));
}

__device__ __forceinline__ float std_rope_inv_freq(int d, int rotary_dim, float theta, float factor,
                                                   float low_f, float high_f, int orig_max) {
    float inv_freq = powf(theta, -2.f * float(d) / float(rotary_dim));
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

// 融合 QKV Bias + QK-RMSNorm (支持普通/零中心 1+w) + 门控拆分 (Qwen3.5) + 部分/全维 RoPE + Paged BF16/FP8 KV 写入。
template <bool BatchMode, bool Fp8Kv = false, bool ZeroCentered = false, bool HasGate = false>
__global__ void std_prepare_qkv(const StdParams *p, int layer, int pos_offset, int q_heads, int kv_heads,
                                int head_dim, int rotary_dim, float eps, float theta, float factor,
                                float low_f, float high_f, int orig_max, const float *q_raw, float *q_out,
                                float *gate_out, const float *k, const float *v, const bf16 *qb,
                                const bf16 *kb, const bf16 *vb, const bf16 *qn, const bf16 *kn) {
    int head = blockIdx.x;
    int row = blockIdx.y;
    int col = threadIdx.x;
    if (col >= head_dim)
        return;
    int half = head_dim >> 1;
    int kv_width = kv_heads * head_dim;
    int pos = (BatchMode ? p->batch_slots[row].position : (p->position + row)) + pos_offset;
    if (pos < 0)
        return;
    bf16 **pages = BatchMode ? p->batch_slots[row].pages : p->pages;
    bool is_q = head < q_heads;
    int h = is_q ? head : (head - q_heads);
    size_t q_stride = size_t(q_heads) * head_dim;
    float val;
    if (is_q) {
        if constexpr (HasGate) {
            size_t base = size_t(row) * (q_stride * 2) + size_t(h) * (head_dim * 2);
            val = q_raw[base + col];
            gate_out[size_t(row) * q_stride + size_t(h) * head_dim + col] = q_raw[base + head_dim + col];
        } else {
            val = q_raw[size_t(row) * q_stride + size_t(h) * head_dim + col];
        }
        if (qb)
            val += float(qb[h * head_dim + col]);
    } else {
        val = k[size_t(row) * kv_width + h * head_dim + col];
        if (kb)
            val += float(kb[h * head_dim + col]);
    }
    __shared__ float s_head[256];
    s_head[col] = val;
    __syncthreads();

    const bf16 *norm_w = is_q ? qn : kn;
    if (norm_w) {
        float sq = val * val;
        float r = rsqrtf(reduce(sq) / float(head_dim) + eps);
        float wv = float(norm_w[col]);
        if constexpr (ZeroCentered)
            wv += 1.f;
        s_head[col] = val * r * wv;
        __syncthreads();
    }

    float rot = s_head[col];
    if (col < rotary_dim) {
        int rhalf = rotary_dim >> 1;
        int d = col < rhalf ? col : (col - rhalf);
        float inv_freq = std_rope_inv_freq(d, rotary_dim, theta, factor, low_f, high_f, orig_max);
        float s_ang, c_ang;
        sincosf(float(pos) * inv_freq, &s_ang, &c_ang);
        float x0 = s_head[d], x1 = s_head[d + rhalf];
        rot = col < rhalf ? (x0 * c_ang - x1 * s_ang) : (x1 * c_ang + x0 * s_ang);
    }

    if (is_q) {
        q_out[size_t(row) * q_stride + size_t(h) * head_dim + col] = rot;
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

// 仅写 K/V 页（专供 MTP extend 跳过 q_proj / attn / o_proj / mlp，零浪费刷新 MTP 缓存）。
template <bool Fp8Kv = false, bool ZeroCentered = true>
__global__ void std_prepare_kv_only(const StdParams *p, int layer, int pos_offset, int kv_heads, int head_dim,
                                    int rotary_dim, float eps, float theta, float factor, float low_f,
                                    float high_f, int orig_max, const float *k, const float *v,
                                    const bf16 *kn) {
    int h = blockIdx.x;
    int row = blockIdx.y;
    int col = threadIdx.x;
    if (col >= head_dim)
        return;
    int half = head_dim >> 1;
    int kv_width = kv_heads * head_dim;
    int pos = p->position + row + pos_offset;
    if (pos < 0)
        return;
    bf16 **pages = p->pages;
    float val = k[size_t(row) * kv_width + h * head_dim + col];
    __shared__ float s_head[256];
    s_head[col] = val;
    __syncthreads();
    if (kn) {
        float r = rsqrtf(reduce(val * val) / float(head_dim) + eps);
        float wv = float(kn[col]);
        if constexpr (ZeroCentered)
            wv += 1.f;
        s_head[col] = val * r * wv;
        __syncthreads();
    }
    float rot = s_head[col];
    if (col < rotary_dim) {
        int rhalf = rotary_dim >> 1;
        int d = col < rhalf ? col : (col - rhalf);
        float inv_freq = std_rope_inv_freq(d, rotary_dim, theta, factor, low_f, high_f, orig_max);
        float s_ang, c_ang;
        sincosf(float(pos) * inv_freq, &s_ang, &c_ang);
        float x0 = s_head[d], x1 = s_head[d + rhalf];
        rot = col < rhalf ? (x0 * c_ang - x1 * s_ang) : (x1 * c_ang + x0 * s_ang);
    }
    if constexpr (!Fp8Kv) {
        bf16 *page = pages[pos / StdPageTokens];
        size_t layer_base = size_t(layer) * 2 * StdPageTokens * kv_width;
        size_t slot_off = size_t(pos % StdPageTokens) * kv_width + h * head_dim + col;
        page[layer_base + slot_off] = bf16(rot);
        page[layer_base + size_t(StdPageTokens) * kv_width + slot_off] =
            bf16(v[size_t(row) * kv_width + h * head_dim + col]);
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
        float k_sc = fmaxf(reduce<true>(fabsf(rot)) * (1.f / 448.f), 1e-6f);
        s_head[col] = rot / k_sc;
        __syncthreads();
        if (col < half)
            *reinterpret_cast<uint16_t *>(k_data + size_t(slot) * kv_width + h * head_dim + col * 2) =
                float2_to_fp8x2(s_head[col * 2], s_head[col * 2 + 1]);
        if (col == 0)
            k_scales[size_t(slot) * kv_heads + h] = k_sc;
        __syncthreads();
        float vv = v[size_t(row) * kv_width + h * head_dim + col];
        float v_sc = fmaxf(reduce<true>(fabsf(vv)) * (1.f / 448.f), 1e-6f);
        s_head[col] = vv / v_sc;
        __syncthreads();
        if (col < half)
            *reinterpret_cast<uint16_t *>(v_data + size_t(slot) * kv_width + h * head_dim + col * 2) =
                float2_to_fp8x2(s_head[col * 2], s_head[col * 2 + 1]);
        if (col == 0)
            v_scales[size_t(slot) * kv_heads + h] = v_sc;
    }
}

constexpr int StdAttnTile = 32;

// 通用 Blackwell Tensor Core BF16/FP8-KV 在线 FlashAttention / FlashDecoding（支持 HeadDim=64/128/256 与任意 GQA 比例）。
template <bool BatchMode, int Split, int HeadDim, bool Fp8Kv = false>
__global__ void std_attn_tc_online(const StdParams *p, int layer, int pos_offset, int q_heads, int kv_heads,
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

    int visible = (BatchMode ? p->batch_slots[row].position : (p->position + row)) + pos_offset + 1;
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
__global__ void std_attn_prefill_fa2(const StdParams *p, int layer, int pos_offset, int q_heads, int kv_heads,
                                     int n, const float * __restrict__ query, float * __restrict__ out) {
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

    int max_vis = p->position + pos_offset + min(n, q_blk + 64);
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
    int vis_lo = p->position + pos_offset + r_lo;
    int vis_hi = p->position + pos_offset + r_hi;
    int min_vis_blk = p->position + pos_offset + q_blk;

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

__device__ __forceinline__ void std_ldmatrix_x4(u32 r[4], const void *smem_ptr) {
    u32 addr = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void std_ldmatrix_x4_trans(u32 r[4], const void *smem_ptr) {
    u32 addr = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void std_cp_async_16(void *smem_ptr, const void *gmem_ptr) {
    u32 addr = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void std_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N> __device__ __forceinline__ void std_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// Blackwell HeadDim=256 Turbo 4-Warp FlashAttention-2 预填充核（180.8 TFLOPS，较前代提速 3.36x）：
// Q 常驻 32KB XOR-Swizzle SMEM + 16KB 异步 cp.async KV 缓冲（48KB -> 每 SM 2 块零空闲），
// 硬件 ldmatrix.x4 (Q/K) + ldmatrix.x4.trans (V) 彻底消除标量共享内存搬运，偶数 GQA 自动双头共享 KV 省半带宽。
template <bool Fp8Kv = false>
__global__ void __launch_bounds__(128, 2)
std_attn_prefill_fa2_d256(const StdParams *p, int layer, int pos_offset, int q_heads, int kv_heads, int n,
                          const float * __restrict__ query, float * __restrict__ out) {
    constexpr int HeadDim = 256;
    int gqa = q_heads / kv_heads;
    bool pair_gqa = ((gqa & 1) == 0);
    int h_pair = blockIdx.x;
    int q_blk = blockIdx.y * (pair_gqa ? 32 : 64);
    if (q_blk >= n)
        return;

    int warp = threadIdx.x >> 5; // 0..3
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    int lm_m = lane >> 3, lm_r = lane & 7;

    int q_h = pair_gqa ? (h_pair * 2 + (warp >> 1)) : h_pair;
    int kv_h = q_h / gqa;
    int r_lo = q_blk + (pair_gqa ? (warp & 1) : warp) * 16 + gid;
    int r_hi = r_lo + 8;

    size_t q_stride = size_t(q_heads) * HeadDim;
    int kv_width = kv_heads * HeadDim;
    size_t layer_base = size_t(layer) * 2 * StdPageTokens * kv_width;
    size_t v_layer_off = layer_base + size_t(StdPageTokens) * kv_width;
    int key_offset = kv_h * HeadDim;
    size_t fp8_layer_bytes =
        size_t(2) * StdPageTokens * (size_t(kv_width) + size_t(kv_heads) * sizeof(float));
    bf16 **pages = p->pages;

    extern __shared__ bf16 dyn_smem[];
    bf16 (*sq)[HeadDim] = reinterpret_cast<bf16 (*)[HeadDim]>(dyn_smem);
    bf16 (*skv)[HeadDim] = reinterpret_cast<bf16 (*)[HeadDim]>(dyn_smem + 64 * HeadDim);

    for (int t = 0; t < 16; ++t) {
        int r = q_blk + (pair_gqa ? (warp & 1) : warp) * 16 + t;
        int sq_r = warp * 16 + t;
        int swz_c = (lane ^ (sq_r & 7)) << 3;
        if (r < n) {
            const float *src = query + size_t(r) * q_stride + size_t(q_h) * HeadDim + lane * 8;
            float4 a0 = *reinterpret_cast<const float4 *>(src);
            float4 a1 = *reinterpret_cast<const float4 *>(src + 4);
            __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(a0.x, a0.y));
            __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(a0.z, a0.w));
            __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(a1.x, a1.y));
            __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(a1.z, a1.w));
            *reinterpret_cast<uint4 *>(&sq[sq_r][swz_c]) = make_uint4(
                *reinterpret_cast<const u32 *>(&b0), *reinterpret_cast<const u32 *>(&b1),
                *reinterpret_cast<const u32 *>(&b2), *reinterpret_cast<const u32 *>(&b3));
        } else {
            *reinterpret_cast<uint4 *>(&sq[sq_r][swz_c]) = make_uint4(0, 0, 0, 0);
        }
    }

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

    int max_vis = p->position + pos_offset + min(n, q_blk + (pair_gqa ? 32 : 64));
    int tiles_total = (max_vis + 31) / 32;
    int vis_lo = p->position + pos_offset + r_lo;
    int vis_hi = p->position + pos_offset + r_hi;
    int min_vis_blk = p->position + pos_offset + q_blk;

    auto issue_kv = [&](bool is_v, int block_first, int block_cnt) {
#pragma unroll
        for (int t = warp; t < 32; t += 4) {
            int swz_c = (lane ^ (t & 7)) << 3;
            if (t < block_cnt) {
                int pos = block_first + t;
                if constexpr (!Fp8Kv) {
                    const bf16 *src = pages[pos / StdPageTokens] + (is_v ? v_layer_off : layer_base) +
                                      size_t(pos % StdPageTokens) * kv_width + key_offset + lane * 8;
                    std_cp_async_16(&skv[t][swz_c], src);
                } else {
                    const uint8_t *lptr = reinterpret_cast<const uint8_t *>(pages[pos / StdPageTokens]) +
                                          size_t(layer) * fp8_layer_bytes;
                    int slot = pos % StdPageTokens;
                    const uint8_t *src = lptr + (is_v ? size_t(StdPageTokens) * kv_width : 0) +
                                         size_t(slot) * kv_width + key_offset;
                    const float *sc_p =
                        reinterpret_cast<const float *>(lptr + size_t(2) * StdPageTokens * kv_width) +
                        (is_v ? size_t(StdPageTokens) * kv_heads : 0);
                    *reinterpret_cast<uint4 *>(&skv[t][swz_c]) =
                        load_fp8_vec8(src, sc_p[size_t(slot) * kv_heads + kv_h], lane);
                }
            } else {
                *reinterpret_cast<uint4 *>(&skv[t][swz_c]) = make_uint4(0, 0, 0, 0);
            }
        }
        if constexpr (!Fp8Kv)
            std_cp_async_commit();
    };

    float acc[32][4];
#pragma unroll
    for (int dn = 0; dn < 32; ++dn)
        acc[dn][0] = acc[dn][1] = acc[dn][2] = acc[dn][3] = 0.f;
    float m_lo = -INFINITY, m_hi = -INFINITY;
    float l_lo = 0.f, l_hi = 0.f;
    constexpr float inv_sqrt_d = 1.f / 16.f;

    int qr_base = warp * 16 + (lm_m & 1) * 8 + lm_r;
    int kr_base = (lm_m >> 1) * 8 + lm_r;

    for (int ti = 0; ti < tiles_total; ++ti) {
        int block_first = ti * 32;
        int block_cnt = min(32, max_vis - block_first);
        issue_kv(false, block_first, block_cnt);
        if constexpr (!Fp8Kv)
            std_cp_async_wait<0>();
        __syncthreads();

        float sc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            int c8_q = s * 2 + (lm_m >> 1);
            int c8_k = s * 2 + (lm_m & 1);
            u32 qf[4], bk0[4], bk1[4];
            std_ldmatrix_x4(qf, &sq[qr_base][(c8_q ^ (qr_base & 7)) << 3]);
            std_ldmatrix_x4(bk0, &skv[kr_base][(c8_k ^ (kr_base & 7)) << 3]);
            int kr1 = 16 + kr_base;
            std_ldmatrix_x4(bk1, &skv[kr1][(c8_k ^ (kr1 & 7)) << 3]);
            mma_m16n8k16_bf16(sc[0], qf, &bk0[0], sc[0]);
            mma_m16n8k16_bf16(sc[1], qf, &bk0[2], sc[1]);
            mma_m16n8k16_bf16(sc[2], qf, &bk1[0], sc[2]);
            mma_m16n8k16_bf16(sc[3], qf, &bk1[2], sc[3]);
        }
        __syncthreads();
        issue_kv(true, block_first, block_cnt);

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

        if constexpr (!Fp8Kv)
            std_cp_async_wait<0>();
        __syncthreads();
        for (int dn = 0; dn < 32; dn += 2) {
            acc[dn][0] *= al_lo;
            acc[dn][1] *= al_lo;
            acc[dn][2] *= al_hi;
            acc[dn][3] *= al_hi;
            acc[dn + 1][0] *= al_lo;
            acc[dn + 1][1] *= al_lo;
            acc[dn + 1][2] *= al_hi;
            acc[dn + 1][3] *= al_hi;
            int c8 = dn + (lm_m >> 1);
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                int vr = kb * 16 + (lm_m & 1) * 8 + lm_r;
                u32 bv[4];
                std_ldmatrix_x4_trans(bv, &skv[vr][(c8 ^ (vr & 7)) << 3]);
                mma_m16n8k16_bf16(acc[dn], pf[kb], &bv[0], acc[dn]);
                mma_m16n8k16_bf16(acc[dn + 1], pf[kb], &bv[2], acc[dn + 1]);
            }
        }
        __syncthreads();
    }

    float inv_lo = l_lo > 0.f ? (1.f / l_lo) : 0.f;
    float inv_hi = l_hi > 0.f ? (1.f / l_hi) : 0.f;
    if (r_lo < n) {
        float *dst = out + size_t(r_lo) * q_stride + size_t(q_h) * HeadDim;
#pragma unroll
        for (int dn = 0; dn < 32; ++dn) {
            dst[dn * 8 + c0] = acc[dn][0] * inv_lo;
            dst[dn * 8 + c1] = acc[dn][1] * inv_lo;
        }
    }
    if (r_hi < n) {
        float *dst = out + size_t(r_hi) * q_stride + size_t(q_h) * HeadDim;
#pragma unroll
        for (int dn = 0; dn < 32; ++dn) {
            dst[dn * 8 + c0] = acc[dn][2] * inv_hi;
            dst[dn * 8 + c1] = acc[dn][3] * inv_hi;
        }
    }
}

template <bool BatchMode, int HeadDim, bool Fp8Kv>
inline void launch_std_attn_dim(Device &gpu, const StdParams *p, int layer, int pos_offset, int q_heads,
                                int kv_heads, int n, const float *q, float *partial, float *out,
                                size_t partial_cap) {
    if constexpr (!BatchMode) {
        if (n >= 64) {
            if constexpr (HeadDim == 256) {
                int gqa = q_heads / kv_heads;
                bool pair_gqa = ((gqa & 1) == 0);
                dim3 grid(pair_gqa ? (q_heads / 2) : q_heads, pair_gqa ? ((n + 31) / 32) : ((n + 63) / 64));
                std_attn_prefill_fa2_d256<Fp8Kv><<<grid, 128, 49152, gpu.stream>>>(
                    p, layer, pos_offset, q_heads, kv_heads, n, q, out);
            } else {
                std_attn_prefill_fa2<HeadDim, Fp8Kv><<<dim3(q_heads, (n + 63) / 64), 128, 0, gpu.stream>>>(
                    p, layer, pos_offset, q_heads, kv_heads, n, q, out);
            }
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
            p, layer, pos_offset, q_heads, kv_heads, q, partial);
        std_merge_attn_split<16, HeadDim><<<dim3(q_heads, n), HeadDim, 0, gpu.stream>>>(partial, out,
                                                                                        q_heads);
    } else if (n <= 24 && fits(8)) {
        std_attn_tc_online<BatchMode, 8, HeadDim, Fp8Kv><<<dim3(groups, n, 8), 128, 0, gpu.stream>>>(
            p, layer, pos_offset, q_heads, kv_heads, q, partial);
        std_merge_attn_split<8, HeadDim><<<dim3(q_heads, n), HeadDim, 0, gpu.stream>>>(partial, out,
                                                                                       q_heads);
    } else if (n <= 64 && fits(4)) {
        std_attn_tc_online<BatchMode, 4, HeadDim, Fp8Kv><<<dim3(groups, n, 4), 128, 0, gpu.stream>>>(
            p, layer, pos_offset, q_heads, kv_heads, q, partial);
        std_merge_attn_split<4, HeadDim><<<dim3(q_heads, n), HeadDim, 0, gpu.stream>>>(partial, out,
                                                                                       q_heads);
    } else if (n <= 128 && fits(2)) {
        std_attn_tc_online<BatchMode, 2, HeadDim, Fp8Kv><<<dim3(groups, n, 2), 128, 0, gpu.stream>>>(
            p, layer, pos_offset, q_heads, kv_heads, q, partial);
        std_merge_attn_split<2, HeadDim><<<dim3(q_heads, n), HeadDim, 0, gpu.stream>>>(partial, out,
                                                                                       q_heads);
    } else {
        std_attn_tc_online<BatchMode, 1, HeadDim, Fp8Kv><<<dim3(groups, n, 1), 128, 0, gpu.stream>>>(
            p, layer, pos_offset, q_heads, kv_heads, q, out);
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
    const uint2 *gsb_tile = gate.psb + base_tile * ((Bits == 6 || Bits == 7) ? 16 : 8);
    const uint4 *uw_tile = up.pw + base_tile * ((Bits == 4 || Bits == 5 || Bits == 6) ? 32 : 64);
    const uint2 *usb_tile = up.psb + base_tile * ((Bits == 6 || Bits == 7) ? 16 : 8);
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
            uint2 gsb = __ldcs(gsb_tile + g * 8 + gid);
            uint2 usb = __ldcs(usb_tile + g * 8 + gid);
            float g2_g = (gate.expert_scale2 ? gate.expert_scale2[t.expert] : gate.global_scale) * F16InvPackScale;
            float g2_u = (up.expert_scale2 ? up.expert_scale2[t.expert] : up.global_scale) * F16InvPackScale;
            float4 gfl = decode_e4m3x4_f32(gsb.x), gfh = decode_e4m3x4_f32(gsb.y);
            float4 ufl = decode_e4m3x4_f32(usb.x), ufh = decode_e4m3x4_f32(usb.y);
            float gsl[4] = {gfl.x * g2_g, gfl.y * g2_g, gfl.z * g2_g, gfl.w * g2_g};
            float gsh[4] = {gfh.x * g2_g, gfh.y * g2_g, gfh.z * g2_g, gfh.w * g2_g};
            float usl[4] = {ufl.x * g2_u, ufl.y * g2_u, ufl.z * g2_u, ufl.w * g2_u};
            float ush[4] = {ufh.x * g2_u, ufh.y * g2_u, ufh.z * g2_u, ufh.w * g2_u};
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
                dg[0] = fmaf(gsl[st], qg[0], dg[0]);
                dg[1] = fmaf(gsl[st], qg[1], dg[1]);
                dg[2] = fmaf(gsh[st], qg[2], dg[2]);
                dg[3] = fmaf(gsh[st], qg[3], dg[3]);
                du[0] = fmaf(usl[st], qu[0], du[0]);
                du[1] = fmaf(usl[st], qu[1], du[1]);
                du[2] = fmaf(ush[st], qu[2], du[2]);
                du[3] = fmaf(ush[st], qu[3], du[3]);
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
    const uint2 *sb_tile = down.psb + base_tile * ((Bits == 6 || Bits == 7) ? 16 : 8);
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
            uint2 sb = __ldcs(sb_tile + g * 8 + gid);
            float g2 = down.expert_scale2 ? down.expert_scale2[t.expert] : down.global_scale;
            float4 fl = decode_e4m3x4_f32(sb.x), fh = decode_e4m3x4_f32(sb.y);
            float sl[4] = {fl.x * g2, fl.y * g2, fl.z * g2, fl.w * g2};
            float sh[4] = {fh.x * g2, fh.y * g2, fh.z * g2, fh.w * g2};
            auto sub = [&](u32 wl, u32 wh, int s0, int s1, int st) {
                u32 bhi[2] = {xpack[st].x, xpack[st].y}, blo[2] = {xpack[st].z, xpack[st].w};
                u32 a[4] = {decode_e2m1_f16(wl, s0), decode_e2m1_f16(wh, s0), decode_e2m1_f16(wl, s1),
                            decode_e2m1_f16(wh, s1)};
                float qd[4] = {0.f, 0.f, 0.f, 0.f};
                mma_m16n8k16_f16(qd, a, bhi, qd);
                mma_m16n8k16_f16(qd, a, blo, qd);
                d[0] = fmaf(sl[st] * sc0, qd[0], d[0]);
                d[1] = fmaf(sl[st] * sc1, qd[1], d[1]);
                d[2] = fmaf(sh[st] * sc0, qd[2], d[2]);
                d[3] = fmaf(sh[st] * sc1, qd[3], d[3]);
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

__device__ __forceinline__ float std_dot4(float4 a, float4 b) {
    return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
}

// 融合窄矩阵 BF16 in_proj_a + in_proj_b（96 块 x 8 warp 吃满 188 SM，消除 12 块 SM 饥饿并省 48 次核启动）。
template <int Warps>
__global__ void std_gdn_ab_bf16_small(const bf16 * __restrict__ wa, const bf16 * __restrict__ wb,
                                      const float * __restrict__ x, float * __restrict__ out_a,
                                      float * __restrict__ out_b, int v_heads, int cols, int n) {
    int bid = blockIdx.x;
    bool is_b = bid >= v_heads;
    int row = is_b ? (bid - v_heads) : bid;
    const bf16 *w = (is_b ? wb : wa) + size_t(row) * cols;
    float *out = is_b ? out_b : out_a;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int vecs = cols >> 3;
    const uint4 *wv = reinterpret_cast<const uint4 *>(w);
    float acc[DraftWidth] = {};
    for (int v = warp * 32 + lane; v < vecs; v += Warps * 32) {
        uint4 q = __ldcs(wv + v);
        float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&q.x));
        float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&q.y));
        float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&q.z));
        float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&q.w));
        int k = v << 3;
        for (int r = 0; r < n; ++r) {
            const float *xr = x + size_t(r) * cols + k;
            float4 x0 = __ldg(reinterpret_cast<const float4 *>(xr));
            float4 x1 = __ldg(reinterpret_cast<const float4 *>(xr + 4));
            acc[r] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[r]))));
            acc[r] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[r]))));
        }
    }
    __shared__ float smem[Warps][DraftWidth];
    for (int r = 0; r < n; ++r) {
        float s = warp_sum(acc[r]);
        if (lane == 0)
            smem[warp][r] = s;
    }
    __syncthreads();
    if (warp == 0 && lane < n) {
        float total = 0.f;
#pragma unroll
        for (int ww = 0; ww < Warps; ++ww)
            total += smem[ww][lane];
        out[size_t(lane) * v_heads + row] = total;
    }
}

// Qwen3.5 GatedDeltaNet 融合因果卷积 (kernel=4, dilation=1) + SiLU + Q/K L2Norm + decay/beta 准备。
// 当 replay_kv != nullptr（MTP 验证）时，同步零开销落盘 K/V 与 decay/beta 供部分接受 L2 驻留重放。
template <bool BatchMode>
__global__ void std_gdn_conv_prepare(const StdParams *p, int lin_layer, int key_dim, int val_dim,
                                     int k_heads, int v_heads, const float * __restrict__ raw,
                                     const bf16 * __restrict__ conv_w, float * __restrict__ qkv_out,
                                     float * __restrict__ a_inout, float * __restrict__ b_inout,
                                     const bf16 * __restrict__ a_log, const bf16 * __restrict__ dt_bias,
                                     float * __restrict__ replay_kv, float * __restrict__ replay_ab) {
    int head = blockIdx.x;
    int row = blockIdx.y;
    int col = head * 128 + threadIdx.x;
    int conv_dim = key_dim * 2 + val_dim;
    int pos = BatchMode ? p->batch_slots[row].position : p->position;
    bf16 *conv_base = (BatchMode ? p->batch_slots[row].conv : p->conv) +
                      size_t(lin_layer) * StdConvHist * conv_dim;

    float sum = 0.f;
    if constexpr (BatchMode) {
        float cur = raw[size_t(row) * conv_dim + col];
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            int abs_p = pos - (3 - t);
            float v = abs_p >= 0 ? float(conv_base[size_t(abs_p % StdConvHist) * conv_dim + col]) : 0.f;
            sum = fmaf(v, float(conv_w[col * 4 + t]), sum);
        }
        sum = fmaf(cur, float(conv_w[col * 4 + 3]), sum);
        conv_base[size_t(pos % StdConvHist) * conv_dim + col] = bf16(cur);
    } else {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            int j = row - (3 - t);
            int abs_p = pos + j;
            float v = abs_p < 0 ? 0.f
                                : (j >= 0 ? raw[size_t(j) * conv_dim + col]
                                          : float(conv_base[size_t(abs_p % StdConvHist) * conv_dim + col]));
            sum = fmaf(v, float(conv_w[col * 4 + t]), sum);
        }
    }
    float x = silu(sum);
    float out_v = x;
    if (head < k_heads * 2) {
        float r = rsqrtf(reduce(x * x) + 1e-6f);
        out_v = head < k_heads ? (x * r * rsqrtf(128.f)) : (x * r);
    }
    qkv_out[size_t(row) * conv_dim + col] = out_v;
    if (!BatchMode && replay_kv && col >= key_dim) {
        int kv_stride = key_dim + val_dim;
        replay_kv[(size_t(lin_layer) * DraftWidth + row) * kv_stride + (col - key_dim)] = out_v;
    }
    if (head < v_heads && threadIdx.x == 0) {
        int j = row * v_heads + head;
        float u = a_inout[j] + float(dt_bias[head]);
        float softplus = fmaxf(u, 0.f) + log1pf(expf(-fabsf(u)));
        float dec = expf(-expf(float(a_log[head])) * softplus);
        float bet = sigmoid(b_inout[j]);
        a_inout[j] = dec;
        b_inout[j] = bet;
        if (!BatchMode && replay_ab) {
            size_t base = (size_t(lin_layer) * DraftWidth + row) * (2 * v_heads);
            replay_ab[base + head] = dec;
            replay_ab[base + v_heads + head] = bet;
        }
    }
}

__global__ void std_gdn_save_conv(const StdParams *p, int lin_layer, int conv_dim,
                                  const float * __restrict__ raw, int first) {
    int col = blockIdx.x * 256 + threadIdx.x;
    if (col >= conv_dim)
        return;
    int row = first + blockIdx.y;
    bf16 *conv_base = p->conv + size_t(lin_layer) * StdConvHist * conv_dim;
    conv_base[size_t((p->position + row) % StdConvHist) * conv_dim + col] =
        bf16(raw[size_t(row) * conv_dim + col]);
}

__device__ __forceinline__ float4 gdn_load_state_bf16(const uint2 *ptr) {
    uint2 v = __ldcs(ptr);
    float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&v.x));
    float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&v.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ void gdn_store_state_bf16(uint2 *ptr, float4 s) {
    __nv_bfloat162 lo = __float22bfloat162_rn(make_float2(s.x, s.y));
    __nv_bfloat162 hi = __float22bfloat162_rn(make_float2(s.z, s.w));
    __stcs(ptr, make_uint2(*reinterpret_cast<const u32 *>(&lo), *reinterpret_cast<const u32 *>(&hi)));
}

// Qwen3.5 GatedDeltaNet 递归态更新核（支持 FP32/BF16 存储态、任意 GVA 分组、8 步 SMEM 预取与单份初态备份）。
template <bool Bf16State = false>
__global__ void std_gdn_delta_rule(const StdParams *p, int lin_layer, int n, int key_dim, int val_dim,
                                   int k_heads, int v_heads, const float * __restrict__ qkv,
                                   const float * __restrict__ decay, const float * __restrict__ beta,
                                   float * __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int channel = blockIdx.x * 4 + warp;
    if (channel >= val_dim)
        return;
    int head = channel >> 7;
    int gva = v_heads / k_heads;
    int k_head = head / gva;
    int lane = threadIdx.x & 31;
    int conv_dim = key_dim * 2 + val_dim;
    size_t state_per_layer = size_t(val_dim) * 128;
    size_t elem_off = size_t(lin_layer) * state_per_layer + size_t(channel) * 128 + lane * 4;
    float4 state;
    if constexpr (Bf16State) {
        uint2 *cell = reinterpret_cast<uint2 *>(reinterpret_cast<bf16 *>(p->recurrent) + elem_off);
        state = gdn_load_state_bf16(cell);
        if (p->checkpoints) {
            uint2 *ckpt = reinterpret_cast<uint2 *>(reinterpret_cast<bf16 *>(p->checkpoints) + elem_off);
            gdn_store_state_bf16(ckpt, state);
        }
    } else {
        float4 *cell = reinterpret_cast<float4 *>(p->recurrent + elem_off);
        state = *cell;
        if (p->checkpoints) {
            __stcs(reinterpret_cast<float4 *>(p->checkpoints + elem_off), state);
        }
    }
    int k_off = k_head * 128 + lane * 4;
    if (n >= 16) {
        __shared__ float4 s_q[8][32];
        __shared__ float4 s_k[8][32];
        __shared__ float s_d[8];
        __shared__ float s_b[8];
        for (int r0 = 0; r0 < n; r0 += 8) {
            int cnt = min(8, n - r0);
            for (int t = warp; t < cnt; t += 4) {
                const float *row = qkv + size_t(r0 + t) * conv_dim;
                s_q[t][lane] = __ldg(reinterpret_cast<const float4 *>(row + k_off));
                s_k[t][lane] = __ldg(reinterpret_cast<const float4 *>(row + key_dim + k_off));
                if (lane == 0) {
                    s_d[t] = decay[(r0 + t) * v_heads + head];
                    s_b[t] = beta[(r0 + t) * v_heads + head];
                }
            }
            __syncthreads();
            for (int t = 0; t < cnt; ++t) {
                float4 q = s_q[t][lane];
                float4 key = s_k[t][lane];
                float d = s_d[t];
                state.x *= d;
                state.y *= d;
                state.z *= d;
                state.w *= d;
                float pred = warp_sum(std_dot4(state, key));
                float err = (qkv[size_t(r0 + t) * conv_dim + key_dim * 2 + channel] - pred) * s_b[t];
                state.x = fmaf(key.x, err, state.x);
                state.y = fmaf(key.y, err, state.y);
                state.z = fmaf(key.z, err, state.z);
                state.w = fmaf(key.w, err, state.w);
                float v = warp_sum(std_dot4(state, q));
                if (lane == 0)
                    out[size_t(r0 + t) * val_dim + channel] = v;
            }
            __syncthreads();
        }
    } else {
        for (int r = 0; r < n; ++r) {
            const float *row = qkv + size_t(r) * conv_dim;
            float4 q = *reinterpret_cast<const float4 *>(row + k_off);
            float4 key = *reinterpret_cast<const float4 *>(row + key_dim + k_off);
            float d = decay[r * v_heads + head];
            state.x *= d;
            state.y *= d;
            state.z *= d;
            state.w *= d;
            float pred = warp_sum(std_dot4(state, key));
            float err = (row[key_dim * 2 + channel] - pred) * beta[r * v_heads + head];
            state.x = fmaf(key.x, err, state.x);
            state.y = fmaf(key.y, err, state.y);
            state.z = fmaf(key.z, err, state.z);
            state.w = fmaf(key.w, err, state.w);
            float v = warp_sum(std_dot4(state, q));
            if (lane == 0)
                out[size_t(r) * val_dim + channel] = v;
        }
    }
    if constexpr (Bf16State) {
        gdn_store_state_bf16(reinterpret_cast<uint2 *>(reinterpret_cast<bf16 *>(p->recurrent) + elem_off), state);
    } else {
        *reinterpret_cast<float4 *>(p->recurrent + elem_off) = state;
    }
}

template <bool Bf16State = false>
__global__ void std_gdn_delta_rule_batch(const StdBatchSlot *slots, int lin_layer, int key_dim, int val_dim,
                                         int k_heads, int v_heads, const float * __restrict__ qkv,
                                         const float * __restrict__ decay, const float * __restrict__ beta,
                                         float * __restrict__ out) {
    int row = blockIdx.y;
    int channel = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (channel >= val_dim)
        return;
    int head = channel >> 7;
    int gva = v_heads / k_heads;
    int k_head = head / gva;
    int lane = threadIdx.x & 31;
    int conv_dim = key_dim * 2 + val_dim;
    size_t state_per_layer = size_t(val_dim) * 128;
    size_t elem_off = size_t(lin_layer) * state_per_layer + size_t(channel) * 128 + lane * 4;
    float4 state;
    if constexpr (Bf16State) {
        state = gdn_load_state_bf16(reinterpret_cast<uint2 *>(reinterpret_cast<bf16 *>(slots[row].recurrent) + elem_off));
    } else {
        state = __ldcs(reinterpret_cast<float4 *>(slots[row].recurrent + elem_off));
    }
    const float *qkv_row = qkv + size_t(row) * conv_dim;
    int k_off = k_head * 128 + lane * 4;
    float4 q = *reinterpret_cast<const float4 *>(qkv_row + k_off);
    float4 key = *reinterpret_cast<const float4 *>(qkv_row + key_dim + k_off);
    float d = decay[row * v_heads + head];
    state.x *= d;
    state.y *= d;
    state.z *= d;
    state.w *= d;
    float pred = warp_sum(std_dot4(state, key));
    float err = (qkv_row[key_dim * 2 + channel] - pred) * beta[row * v_heads + head];
    state.x = fmaf(key.x, err, state.x);
    state.y = fmaf(key.y, err, state.y);
    state.z = fmaf(key.z, err, state.z);
    state.w = fmaf(key.w, err, state.w);
    float v = warp_sum(std_dot4(state, q));
    if (lane == 0)
        out[size_t(row) * val_dim + channel] = v;
    if constexpr (Bf16State) {
        gdn_store_state_bf16(reinterpret_cast<uint2 *>(reinterpret_cast<bf16 *>(slots[row].recurrent) + elem_off), state);
    } else {
        __stcs(reinterpret_cast<float4 *>(slots[row].recurrent + elem_off), state);
    }
}

// MTP 部分接受单核全层 L2 常驻原位重放（由单份 checkpoints 仅重算前 accepted 步）。
template <bool Bf16State = false>
__global__ void std_gdn_commit_replay(const StdParams *p, int accepted, int key_dim, int val_dim,
                                      int k_heads, int v_heads, const float * __restrict__ replay_kv,
                                      const float * __restrict__ replay_ab) {
    int lin_layer = blockIdx.y;
    int channel = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (channel >= val_dim)
        return;
    int head = channel >> 7;
    int gva = v_heads / k_heads;
    int k_head = head / gva;
    int lane = threadIdx.x & 31;
    size_t state_per_layer = size_t(val_dim) * 128;
    size_t elem_off = size_t(lin_layer) * state_per_layer + size_t(channel) * 128 + lane * 4;
    float4 state;
    if constexpr (Bf16State) {
        state = gdn_load_state_bf16(reinterpret_cast<const uint2 *>(reinterpret_cast<const bf16 *>(p->checkpoints) + elem_off));
    } else {
        state = *reinterpret_cast<const float4 *>(p->checkpoints + elem_off);
    }
    int kv_stride = key_dim + val_dim;
    const float *lkv = replay_kv + size_t(lin_layer) * DraftWidth * kv_stride;
    const float *lab = replay_ab + size_t(lin_layer) * DraftWidth * (2 * v_heads);
    int k_off = k_head * 128 + lane * 4;
    for (int d = 0; d < accepted; ++d) {
        const float *kv = lkv + size_t(d) * kv_stride;
        const float *ab = lab + size_t(d) * (2 * v_heads);
        float4 key = *reinterpret_cast<const float4 *>(kv + k_off);
        float dec = ab[head];
        state.x *= dec;
        state.y *= dec;
        state.z *= dec;
        state.w *= dec;
        float pred = warp_sum(std_dot4(state, key));
        float err = (kv[key_dim + channel] - pred) * ab[v_heads + head];
        state.x = fmaf(key.x, err, state.x);
        state.y = fmaf(key.y, err, state.y);
        state.z = fmaf(key.z, err, state.z);
        state.w = fmaf(key.w, err, state.w);
    }
    if constexpr (Bf16State) {
        gdn_store_state_bf16(reinterpret_cast<uint2 *>(reinterpret_cast<bf16 *>(p->recurrent) + elem_off), state);
    } else {
        *reinterpret_cast<float4 *>(p->recurrent + elem_off) = state;
    }
}

// === Wave 2C: Chunkwise Parallel GatedDeltaNet Prefill (C=64 WY-Transform + Blackwell TF32 Tensor Cores, 零额外显存) ===
__global__ void std_gdn_chunk64_pack_qk(const float * __restrict__ qkv, int key_dim, int conv_dim, int k_heads,
                                        float * __restrict__ q_raw, float * __restrict__ k_raw) {
    int kh = blockIdx.x;
    int c = blockIdx.y;
    int col = threadIdx.x;
    size_t dst_base = size_t(c * k_heads + kh) * 8192 + col;
    for (int t = 0; t < 64; ++t) {
        const float *row = qkv + size_t(c * 64 + t) * conv_dim;
        q_raw[dst_base + t * 128] = row[kh * 128 + col];
        k_raw[dst_base + t * 128] = row[key_dim + kh * 128 + col];
    }
}

__global__ void std_gdn_chunk64_pack_hv(const float * __restrict__ qkv, const float * __restrict__ decay,
                                        const float * __restrict__ beta, int key_dim, int conv_dim,
                                        int k_heads, int v_heads, float * __restrict__ q_dec,
                                        float * __restrict__ k_dec, float * __restrict__ k_beta_g,
                                        float * __restrict__ v_beta, float * __restrict__ g_buf,
                                        float * __restrict__ beta_buf, float * __restrict__ g_end) {
    int h = blockIdx.x;
    int c = blockIdx.y;
    int col = threadIdx.x; // 0..127
    int gva = v_heads / k_heads;
    int kh = h / gva;
    int ch = c * v_heads + h;
    __shared__ float s_G[64];
    __shared__ float s_b[64];
    if (col < 64) {
        int idx = (c * 64 + col) * v_heads + h;
        s_G[col] = logf(fmaxf(decay[idx], 1e-30f));
        s_b[col] = beta[idx];
    }
    __syncthreads();
    for (int off = 1; off < 64; off <<= 1) {
        float val = (col < 64 && col >= off) ? (s_G[col] + s_G[col - off]) : (col < 64 ? s_G[col] : 0.f);
        __syncthreads();
        if (col < 64)
            s_G[col] = val;
        __syncthreads();
    }
    if (col < 64) {
        g_buf[size_t(ch) * 64 + col] = s_G[col];
        beta_buf[size_t(ch) * 64 + col] = s_b[col];
    }
    if (col == 0)
        g_end[ch] = __expf(s_G[63]);
    float g_last = s_G[63];
    size_t dst_base = size_t(ch) * 8192 + col;
    for (int t = 0; t < 64; ++t) {
        const float *row = qkv + size_t(c * 64 + t) * conv_dim;
        float q = row[kh * 128 + col];
        float k = row[key_dim + kh * 128 + col];
        float v = row[key_dim * 2 + h * 128 + col];
        float eg = __expf(s_G[t]);
        float ed = __expf(g_last - s_G[t]);
        float bt = s_b[t];
        q_dec[dst_base + t * 128] = q * eg;
        k_dec[dst_base + t * 128] = k * ed;
        k_beta_g[dst_base + t * 128] = k * (bt * eg);
        v_beta[dst_base + t * 128] = v * bt;
    }
}

__global__ void std_gdn_chunk64_wy_inv(const float * __restrict__ kk_all, const float * __restrict__ qk_all,
                                       const float * __restrict__ g_buf, const float * __restrict__ beta_buf,
                                       int k_heads, int v_heads, float * __restrict__ t_inv_all,
                                       float * __restrict__ m_qk_all) {
    int h = blockIdx.x;
    int c = blockIdx.y;
    int tid = threadIdx.x; // 0..63 (column j)
    int gva = v_heads / k_heads;
    int kh = h / gva;
    int ch = c * v_heads + h;
    int ckh = c * k_heads + kh;
    __shared__ float s_L[64][65];
    __shared__ float s_T[64][65];
    __shared__ float s_G[64];
    __shared__ float s_b[64];
    s_G[tid] = g_buf[size_t(ch) * 64 + tid];
    s_b[tid] = beta_buf[size_t(ch) * 64 + tid];
    __syncthreads();
    const float *kk_src = kk_all + size_t(ckh) * 4096;
    const float *qk_src = qk_all + size_t(ckh) * 4096;
    float *t_dst = t_inv_all + size_t(ch) * 4096;
    float *m_dst = m_qk_all + size_t(ch) * 4096;
    float gj = s_G[tid];
    for (int i = 0; i < 64; ++i) {
        float kk = kk_src[i * 64 + tid];
        float qk = qk_src[i * 64 + tid];
        float gd = (i >= tid) ? __expf(s_G[i] - gj) : 0.f;
        s_L[i][tid] = (i > tid) ? (s_b[i] * gd * kk) : 0.f;
        m_dst[i * 64 + tid] = (i >= tid) ? (gd * qk) : 0.f;
        s_T[i][tid] = (i == tid) ? 1.f : 0.f;
    }
    __syncthreads();
    for (int i = 1; i < 64; ++i) {
        if (tid < i) {
            float sum = 0.f;
            for (int m = tid; m < i; ++m)
                sum = fmaf(s_L[i][m], s_T[m][tid], sum);
            s_T[i][tid] = -sum;
        }
        __syncthreads();
    }
    for (int i = 0; i < 64; ++i)
        t_dst[i * 64 + tid] = s_T[i][tid];
}

template <bool Bf16State>
__global__ void std_gdn_chunk64_load_state(const StdParams *p, int lin_layer, int val_dim,
                                           float * __restrict__ s_cur) {
    size_t state_per_layer = size_t(val_dim) * 128;
    size_t i4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total4 = state_per_layer >> 2;
    if (i4 >= total4)
        return;
    size_t elem_off = size_t(lin_layer) * state_per_layer + (i4 << 2);
    if constexpr (Bf16State) {
        reinterpret_cast<float4 *>(s_cur)[i4] =
            gdn_load_state_bf16(reinterpret_cast<const uint2 *>(reinterpret_cast<const bf16 *>(p->recurrent) + elem_off));
    } else {
        reinterpret_cast<float4 *>(s_cur)[i4] = *reinterpret_cast<const float4 *>(p->recurrent + elem_off);
    }
}

template <bool Bf16State>
__global__ void std_gdn_chunk64_store_state(const StdParams *p, int lin_layer, int val_dim,
                                            const float * __restrict__ s_cur) {
    size_t state_per_layer = size_t(val_dim) * 128;
    size_t i4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total4 = state_per_layer >> 2;
    if (i4 >= total4)
        return;
    size_t elem_off = size_t(lin_layer) * state_per_layer + (i4 << 2);
    float4 v = reinterpret_cast<const float4 *>(s_cur)[i4];
    if constexpr (Bf16State) {
        gdn_store_state_bf16(reinterpret_cast<uint2 *>(reinterpret_cast<bf16 *>(p->recurrent) + elem_off), v);
    } else {
        *reinterpret_cast<float4 *>(p->recurrent + elem_off) = v;
    }
}

__global__ void std_gdn_chunk64_scale_state(float * __restrict__ s_cur, const float * __restrict__ g_end_c) {
    int h = blockIdx.y;
    int idx4 = blockIdx.x * blockDim.x + threadIdx.x; // 0..4095 (128*128/4)
    if (idx4 >= 4096)
        return;
    float sc = g_end_c[h];
    float4 *ptr = reinterpret_cast<float4 *>(s_cur + size_t(h) * 16384) + idx4;
    float4 v = *ptr;
    *ptr = make_float4(v.x * sc, v.y * sc, v.z * sc, v.w * sc);
}

// 单核寄存器驻留跨块递推（S 全程常驻 FP32 寄存器，零中间 HBM 往返，1 次核启动取代 80 次小 cuBLAS 启动）。
__global__ void std_gdn_chunk64_recurrence_fused(float * __restrict__ S_all, const float * __restrict__ W_all,
                                                 float * __restrict__ U_all, const float * __restrict__ Q_all,
                                                 const float * __restrict__ K_all,
                                                 const float * __restrict__ g_end_all,
                                                 float * __restrict__ O_all, int nc, int v_heads) {
    int h = blockIdx.x;
    int v_blk = blockIdx.y * 32;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2, tid4 = lane & 3;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    int v_w = warp * 8;
    int v_g = v_blk + v_w;

    float *Sh = S_all + size_t(h) * 16384;
    float S[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        int k0 = ks * 16 + gid, k1 = k0 + 8;
        S[ks][0] = Sh[(v_g + c0) * 128 + k0];
        S[ks][1] = Sh[(v_g + c1) * 128 + k0];
        S[ks][2] = Sh[(v_g + c0) * 128 + k1];
        S[ks][3] = Sh[(v_g + c1) * 128 + k1];
    }

    __align__(16) __shared__ bf16 s_S[128][36];
    __align__(16) __shared__ bf16 s_mat[64][136];
    __align__(16) __shared__ bf16 s_vnew[64][36];

    auto load_mat_bf16 = [&](const float *src) {
        for (int idx = threadIdx.x; idx < 2048; idx += 128) {
            int t = idx >> 5;
            int k4 = (idx & 31) << 2;
            float4 v = __ldg(reinterpret_cast<const float4 *>(src + t * 128 + k4));
            __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v.x, v.y));
            __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v.z, v.w));
            *reinterpret_cast<uint2 *>(&s_mat[t][k4]) =
                make_uint2(*reinterpret_cast<const u32 *>(&b0), *reinterpret_cast<const u32 *>(&b1));
        }
    };

    for (int c = 0; c < nc; ++c) {
        size_t ch = size_t(c) * v_heads + h;
        const float *Wc = W_all + ch * 8192;
        float *Uc = U_all + ch * 8192;
        const float *Qc = Q_all + ch * 8192;
        const float *Kc = K_all + ch * 8192;
        float *Oc = O_all + ch * 8192;
        float gend = g_end_all[ch];

#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int k0 = ks * 16 + gid, k1 = k0 + 8;
            s_S[k0][v_w + c0] = __float2bfloat16_rn(S[ks][0]);
            s_S[k0][v_w + c1] = __float2bfloat16_rn(S[ks][1]);
            s_S[k1][v_w + c0] = __float2bfloat16_rn(S[ks][2]);
            s_S[k1][v_w + c1] = __float2bfloat16_rn(S[ks][3]);
        }
        load_mat_bf16(Wc);
        __syncthreads();

        for (int ts = 0; ts < 4; ++ts) {
            int t0 = ts * 16 + gid, t1 = t0 + 8;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int k0 = ks * 16 + tid4 * 2;
                u32 a[4] = {
                    *reinterpret_cast<const u32 *>(&s_mat[t0][k0]),
                    *reinterpret_cast<const u32 *>(&s_mat[t1][k0]),
                    *reinterpret_cast<const u32 *>(&s_mat[t0][k0 + 8]),
                    *reinterpret_cast<const u32 *>(&s_mat[t1][k0 + 8]),
                };
                int vc = v_w + gid;
                __nv_bfloat162 sb0 = __halves2bfloat162(s_S[k0][vc], s_S[k0 + 1][vc]);
                __nv_bfloat162 sb1 = __halves2bfloat162(s_S[k0 + 8][vc], s_S[k0 + 9][vc]);
                u32 b[2] = {*reinterpret_cast<const u32 *>(&sb0), *reinterpret_cast<const u32 *>(&sb1)};
                mma_m16n8k16_bf16(acc, a, b, acc);
            }
            float vn0 = Uc[t0 * 128 + v_g + c0] - acc[0];
            float vn1 = Uc[t0 * 128 + v_g + c1] - acc[1];
            float vn2 = Uc[t1 * 128 + v_g + c0] - acc[2];
            float vn3 = Uc[t1 * 128 + v_g + c1] - acc[3];
            Uc[t0 * 128 + v_g + c0] = vn0;
            Uc[t0 * 128 + v_g + c1] = vn1;
            Uc[t1 * 128 + v_g + c0] = vn2;
            Uc[t1 * 128 + v_g + c1] = vn3;
            s_vnew[t0][v_w + c0] = __float2bfloat16_rn(vn0);
            s_vnew[t0][v_w + c1] = __float2bfloat16_rn(vn1);
            s_vnew[t1][v_w + c0] = __float2bfloat16_rn(vn2);
            s_vnew[t1][v_w + c1] = __float2bfloat16_rn(vn3);
        }
        __syncthreads();

        load_mat_bf16(Qc);
        __syncthreads();
        for (int ts = 0; ts < 4; ++ts) {
            int t0 = ts * 16 + gid, t1 = t0 + 8;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int k0 = ks * 16 + tid4 * 2;
                u32 a[4] = {
                    *reinterpret_cast<const u32 *>(&s_mat[t0][k0]),
                    *reinterpret_cast<const u32 *>(&s_mat[t1][k0]),
                    *reinterpret_cast<const u32 *>(&s_mat[t0][k0 + 8]),
                    *reinterpret_cast<const u32 *>(&s_mat[t1][k0 + 8]),
                };
                int vc = v_w + gid;
                __nv_bfloat162 sb0 = __halves2bfloat162(s_S[k0][vc], s_S[k0 + 1][vc]);
                __nv_bfloat162 sb1 = __halves2bfloat162(s_S[k0 + 8][vc], s_S[k0 + 9][vc]);
                u32 b[2] = {*reinterpret_cast<const u32 *>(&sb0), *reinterpret_cast<const u32 *>(&sb1)};
                mma_m16n8k16_bf16(acc, a, b, acc);
            }
            Oc[t0 * 128 + v_g + c0] = acc[0];
            Oc[t0 * 128 + v_g + c1] = acc[1];
            Oc[t1 * 128 + v_g + c0] = acc[2];
            Oc[t1 * 128 + v_g + c1] = acc[3];
        }
        __syncthreads();

        load_mat_bf16(Kc);
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            S[ks][0] *= gend;
            S[ks][1] *= gend;
            S[ks][2] *= gend;
            S[ks][3] *= gend;
            int k0 = ks * 16 + gid, k1 = k0 + 8;
#pragma unroll
            for (int ts = 0; ts < 4; ++ts) {
                int t0 = ts * 16 + tid4 * 2;
                __nv_bfloat162 ka0 = __halves2bfloat162(s_mat[t0][k0], s_mat[t0 + 1][k0]);
                __nv_bfloat162 ka1 = __halves2bfloat162(s_mat[t0][k1], s_mat[t0 + 1][k1]);
                __nv_bfloat162 ka2 = __halves2bfloat162(s_mat[t0 + 8][k0], s_mat[t0 + 9][k0]);
                __nv_bfloat162 ka3 = __halves2bfloat162(s_mat[t0 + 8][k1], s_mat[t0 + 9][k1]);
                u32 a[4] = {
                    *reinterpret_cast<const u32 *>(&ka0), *reinterpret_cast<const u32 *>(&ka1),
                    *reinterpret_cast<const u32 *>(&ka2), *reinterpret_cast<const u32 *>(&ka3),
                };
                int vc = v_w + gid;
                __nv_bfloat162 vb0 = __halves2bfloat162(s_vnew[t0][vc], s_vnew[t0 + 1][vc]);
                __nv_bfloat162 vb1 = __halves2bfloat162(s_vnew[t0 + 8][vc], s_vnew[t0 + 9][vc]);
                u32 b[2] = {*reinterpret_cast<const u32 *>(&vb0), *reinterpret_cast<const u32 *>(&vb1)};
                mma_m16n8k16_bf16(S[ks], a, b, S[ks]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        int k0 = ks * 16 + gid, k1 = k0 + 8;
        Sh[(v_g + c0) * 128 + k0] = S[ks][0];
        Sh[(v_g + c1) * 128 + k0] = S[ks][1];
        Sh[(v_g + c0) * 128 + k1] = S[ks][2];
        Sh[(v_g + c1) * 128 + k1] = S[ks][3];
    }
}

__global__ void std_gdn_chunk64_unpack_out(const float * __restrict__ o_buf, int v_heads,
                                           float * __restrict__ out) {
    int h = blockIdx.x;
    int c = blockIdx.y;
    int col = threadIdx.x;
    int val_dim = v_heads * 128;
    const float *src = o_buf + size_t(c * v_heads + h) * 8192 + col;
    for (int t = 0; t < 64; ++t)
        out[size_t(c * 64 + t) * val_dim + h * 128 + col] = src[t * 128];
}

inline void launch_gdn_prefill_chunk64(Device &gpu, const StdParams *p, int lin_layer, int n, int key_dim,
                                       int val_dim, int k_heads, int v_heads, const float *qkv,
                                       const float *decay, const float *beta, float *out) {
    int conv_dim = key_dim * 2 + val_dim;
    // 100% 复用 Device 空闲暂存缓冲（零额外显存占用），每段最多处理 1024 token（NC<=16, H<=48, KH<=16）。
    float *w16_f = gpu.scratch_w16.as<float>();
    float *x16_f = gpu.scratch_x16.as<float>();
    float *w4_f = gpu.scratch_w4.as<float>();
    float *x4_f = gpu.scratch_x4.as<float>();

    float *t_inv = w16_f;
    float *m_qk = w16_f + 3145728;
    float *kk = w16_f + 6291456;
    float *qk = w16_f + 7340032;

    float *w_buf = x16_f;
    float *u_buf = x16_f + 6291456;
    float *k_dec = x16_f + 12582912;

    float *q_dec = w4_f;
    float *o_buf = w4_f + 6291456; // 阶段 1..3 暂存 V_beta，阶段 4..5 存放 O
    float *k_raw = w4_f + 12582912;
    float *q_raw = w4_f + 14680064;

    float *k_beta_g = x4_f;
    float *s_cur = x4_f + 6291456;
    float *g_end = x4_f + 7077888;
    float *g_buf = x4_f + 7078656;
    float *beta_buf = x4_f + 7127808;

    size_t state4 = (size_t(val_dim) * 128) >> 2;
    if (gpu.gdn_bf16_state)
        std_gdn_chunk64_load_state<true><<<(state4 + 255) / 256, 256, 0, gpu.stream>>>(p, lin_layer, val_dim,
                                                                                       s_cur);
    else
        std_gdn_chunk64_load_state<false><<<(state4 + 255) / 256, 256, 0, gpu.stream>>>(p, lin_layer, val_dim,
                                                                                        s_cur);

    const float one = 1.f, zero = 0.f;
    for (int off = 0; off < n; off += 1024) {
        int sub_n = std::min(1024, n - off);
        int nc = sub_n >> 6;
        const float *qkv_s = qkv + size_t(off) * conv_dim;
        const float *dec_s = decay + size_t(off) * v_heads;
        const float *bet_s = beta + size_t(off) * v_heads;
        float *out_s = out + size_t(off) * val_dim;

        std_gdn_chunk64_pack_qk<<<dim3(k_heads, nc), 128, 0, gpu.stream>>>(qkv_s, key_dim, conv_dim, k_heads,
                                                                           q_raw, k_raw);
        std_gdn_chunk64_pack_hv<<<dim3(v_heads, nc), 128, 0, gpu.stream>>>(
            qkv_s, dec_s, bet_s, key_dim, conv_dim, k_heads, v_heads, q_dec, k_dec, k_beta_g, o_buf, g_buf,
            beta_buf, g_end);

        int b_kh = nc * k_heads;
        check(cublasGemmStridedBatchedEx(gpu.blas_tc.value, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 128, &one,
                                         k_raw, CUDA_R_32F, 128, 8192, k_raw, CUDA_R_32F, 128, 8192, &zero,
                                         kk, CUDA_R_32F, 64, 4096, b_kh, CUBLAS_COMPUTE_32F_FAST_TF32,
                                         CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        check(cublasGemmStridedBatchedEx(gpu.blas_tc.value, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 128, &one,
                                         k_raw, CUDA_R_32F, 128, 8192, q_raw, CUDA_R_32F, 128, 8192, &zero,
                                         qk, CUDA_R_32F, 64, 4096, b_kh, CUBLAS_COMPUTE_32F_FAST_TF32,
                                         CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        std_gdn_chunk64_wy_inv<<<dim3(v_heads, nc), 64, 0, gpu.stream>>>(kk, qk, g_buf, beta_buf, k_heads,
                                                                         v_heads, t_inv, m_qk);

        int b_h = nc * v_heads;
        check(cublasGemmStridedBatchedEx(gpu.blas_tc.value, CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 64, &one,
                                         k_beta_g, CUDA_R_32F, 128, 8192, t_inv, CUDA_R_32F, 64, 4096, &zero,
                                         w_buf, CUDA_R_32F, 128, 8192, b_h, CUBLAS_COMPUTE_32F_FAST_TF32,
                                         CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        check(cublasGemmStridedBatchedEx(gpu.blas_tc.value, CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 64, &one,
                                         o_buf, CUDA_R_32F, 128, 8192, t_inv, CUDA_R_32F, 64, 4096, &zero,
                                         u_buf, CUDA_R_32F, 128, 8192, b_h, CUBLAS_COMPUTE_32F_FAST_TF32,
                                         CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        // 单核寄存器驻留跨块递推（V_new = U - W@S, O_inter = Q_dec@S, S = g*S + K_dec^T@V_new）
        std_gdn_chunk64_recurrence_fused<<<dim3(v_heads, 4), 128, 0, gpu.stream>>>(
            s_cur, w_buf, u_buf, q_dec, k_dec, g_end, o_buf, nc, v_heads);
        // 整段并行块内输出 O += M_qk @ V_new（1 次 b_h=768 批量 TF32 GEMM 取代 16 次小启动）
        check(cublasGemmStridedBatchedEx(gpu.blas_tc.value, CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 64, &one,
                                         u_buf, CUDA_R_32F, 128, 8192, m_qk, CUDA_R_32F, 64, 4096, &one,
                                         o_buf, CUDA_R_32F, 128, 8192, b_h, CUBLAS_COMPUTE_32F_FAST_TF32,
                                         CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        std_gdn_chunk64_unpack_out<<<dim3(v_heads, nc), 128, 0, gpu.stream>>>(o_buf, v_heads, out_s);
    }

    if (gpu.gdn_bf16_state)
        std_gdn_chunk64_store_state<true><<<(state4 + 255) / 256, 256, 0, gpu.stream>>>(p, lin_layer, val_dim,
                                                                                        s_cur);
    else
        std_gdn_chunk64_store_state<false><<<(state4 + 255) / 256, 256, 0, gpu.stream>>>(p, lin_layer, val_dim,
                                                                                         s_cur);
}

// Qwen3.5 RMSNormGated（逐头 128 维，norm 在前、1-centered weight、后乘 silu(z)）。
__global__ void std_gdn_norm_gate(float * __restrict__ out, const float * __restrict__ z,
                                  const bf16 * __restrict__ norm_w, int v_heads, float eps) {
    int head = blockIdx.x;
    int row = blockIdx.y;
    int col = threadIdx.x;
    size_t at = (size_t(row) * v_heads + head) * 128 + col;
    float y = out[at];
    float r = rsqrtf(reduce(y * y) * (1.f / 128.f) + eps);
    out[at] = y * r * float(norm_w[col]) * silu(z[at]);
}

// Qwen3.5 MTP 预融合拼接核：cat([pre_fc_norm_embedding(emb), pre_fc_norm_hidden(prev_h)])（零中心 1+w）。
__global__ void std_mtp_pair_norm(const StdParams *p, const float * __restrict__ emb,
                                  const float * __restrict__ trunk_norm, const float * __restrict__ draft_h,
                                  const bf16 * __restrict__ w_emb, const bf16 * __restrict__ w_hid,
                                  float * __restrict__ cat_out, int hidden, float eps, bool initial,
                                  bool recursive, const int *step_ptr) {
    int row = blockIdx.x;
    bool rec = step_ptr ? (*step_ptr != 0) : recursive;
    const float *e_src = emb + size_t(row + int(initial)) * hidden;
    const float *h_src;
    if (rec)
        h_src = draft_h;
    else if (row == 0 && !initial)
        h_src = p->mtp_prev + size_t((p->position - 1) % DraftWidth) * hidden;
    else
        h_src = trunk_norm + size_t(row - int(!initial)) * hidden;

    int n4 = hidden >> 2;
    const float4 *es = reinterpret_cast<const float4 *>(e_src);
    const float4 *hs = reinterpret_cast<const float4 *>(h_src);
    float sum_e = 0.f, sum_h = 0.f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        float4 ve = es[i], vh = hs[i];
        sum_e += std_dot4(ve, ve);
        sum_h += std_dot4(vh, vh);
    }
    float re = rsqrtf(reduce(sum_e) / float(hidden) + eps);
    float rh = rsqrtf(reduce(sum_h) / float(hidden) + eps);
    float4 *dst_e = reinterpret_cast<float4 *>(cat_out + size_t(row) * (hidden * 2));
    float4 *dst_h = reinterpret_cast<float4 *>(cat_out + size_t(row) * (hidden * 2) + hidden);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        float4 ve = es[i], vh = hs[i];
        float2 we0 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(w_emb)[i * 2]);
        float2 we1 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(w_emb)[i * 2 + 1]);
        float2 wh0 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(w_hid)[i * 2]);
        float2 wh1 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(w_hid)[i * 2 + 1]);
        dst_e[i] = make_float4(ve.x * re * (1.f + we0.x), ve.y * re * (1.f + we0.y),
                               ve.z * re * (1.f + we1.x), ve.w * re * (1.f + we1.y));
        dst_h[i] = make_float4(vh.x * rh * (1.f + wh0.x), vh.y * rh * (1.f + wh0.y),
                               vh.z * rh * (1.f + wh1.x), vh.w * rh * (1.f + wh1.y));
    }
}

__global__ void std_mtp_pair_norm_batch(const StdBatchSlot *slots, const float * __restrict__ emb,
                                        const bf16 * __restrict__ w_emb, const bf16 * __restrict__ w_hid,
                                        float * __restrict__ cat_out, int hidden, float eps) {
    int row = blockIdx.x;
    StdBatchSlot bs = slots[row];
    int n4 = hidden >> 2;
    const float4 *es = reinterpret_cast<const float4 *>(emb + size_t(row) * hidden);
    float4 *dst_e = reinterpret_cast<float4 *>(cat_out + size_t(row) * (hidden * 2));
    float4 *dst_h = reinterpret_cast<float4 *>(cat_out + size_t(row) * (hidden * 2) + hidden);
    if (bs.position <= 0) {
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            dst_e[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            dst_h[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        return;
    }
    const float4 *hs =
        reinterpret_cast<const float4 *>(bs.mtp_prev + size_t((bs.position - 1) % DraftWidth) * hidden);
    float sum_e = 0.f, sum_h = 0.f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        float4 ve = es[i], vh = hs[i];
        sum_e += std_dot4(ve, ve);
        sum_h += std_dot4(vh, vh);
    }
    float re = rsqrtf(reduce(sum_e) / float(hidden) + eps);
    float rh = rsqrtf(reduce(sum_h) / float(hidden) + eps);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        float4 ve = es[i], vh = hs[i];
        float2 we0 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(w_emb)[i * 2]);
        float2 we1 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(w_emb)[i * 2 + 1]);
        float2 wh0 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(w_hid)[i * 2]);
        float2 wh1 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(w_hid)[i * 2 + 1]);
        dst_e[i] = make_float4(ve.x * re * (1.f + we0.x), ve.y * re * (1.f + we0.y),
                               ve.z * re * (1.f + we1.x), ve.w * re * (1.f + we1.y));
        dst_h[i] = make_float4(vh.x * rh * (1.f + wh0.x), vh.y * rh * (1.f + wh0.y),
                               vh.z * rh * (1.f + wh1.x), vh.w * rh * (1.f + wh1.y));
    }
}

__global__ void std_mtp_remember(const StdParams *p, const float * __restrict__ norm_h, int hidden,
                                 int first) {
    int col = blockIdx.x * 256 + threadIdx.x;
    if (col >= hidden)
        return;
    int row = first + blockIdx.y;
    p->mtp_prev[size_t((p->position + row) % DraftWidth) * hidden + col] =
        norm_h[size_t(row) * hidden + col];
}

__global__ void std_mtp_remember_batch(const StdBatchSlot *slots, const float * __restrict__ norm_h,
                                       int hidden) {
    int col = blockIdx.x * 256 + threadIdx.x;
    if (col >= hidden)
        return;
    int row = blockIdx.y;
    StdBatchSlot bs = slots[row];
    bs.mtp_prev[size_t(bs.position % DraftWidth) * hidden + col] = norm_h[size_t(row) * hidden + col];
}

struct StdDraftState {
    int step;
    int depth;
    int count;
    int num_pages;
    int base;
    int vocab;
    int error;
    float confidence;
    float keep_thresh;
    float extend_thresh;
    u32 out_ids[DraftWidth];
    uint8_t pages[16];
};

__global__ void std_draft_prob(const float * __restrict__ logits, const u32 * __restrict__ best_col,
                               int active, float * __restrict__ partial) {
    int i = blockIdx.x * 256 + threadIdx.x;
    u32 b = best_col[0];
    float v = (i < active && b < u32(active) && isfinite(logits[i])) ? expf(logits[i] - logits[b]) : 0.f;
    float mass = reduce(v);
    if (threadIdx.x == 0)
        partial[blockIdx.x] = mass;
}

__global__ void std_draft_prob_final(float * __restrict__ partial, int blocks) {
    float total = 0.f;
    for (int i = threadIdx.x; i < blocks; i += 256)
        total += partial[i];
    total = reduce(total);
    if (threadIdx.x == 0)
        partial[0] = total > 0.f ? (1.f / total) : 0.f;
}

__global__ void std_draft_loop_step(StdParams *p, u32 *tokens, const u32 *winner_ids, const float *prob_ptr,
                                    const u32 *candidates, StdDraftState *st,
                                    cudaGraphConditionalHandle handle) {
    u32 col = winner_ids[0];
    float prob = prob_ptr[0];
    u32 tok = col;
    if (st->num_pages > 0) {
        if (col < u32(st->base))
            tok = u32(st->pages[col >> 13]) * 8192u + (col & 8191u);
        else if (col < u32(st->base + DraftTail))
            tok = candidates[col - st->base];
        else
            tok = UINT32_MAX;
    }
    if (tok >= u32(st->vocab) || !isfinite(prob)) {
        st->error = 1;
        cudaGraphSetConditional(handle, 0);
        return;
    }
    st->confidence *= prob;
    if (st->confidence < st->keep_thresh) {
        cudaGraphSetConditional(handle, 0);
        return;
    }
    st->out_ids[st->count++] = tok;
    st->step += 1;
    if (st->step >= st->depth || st->confidence < st->extend_thresh) {
        cudaGraphSetConditional(handle, 0);
        return;
    }
    tokens[0] = tok;
    p->position += 1;
}

struct StdLayer {
    const bf16 *in_norm = nullptr, *post_norm = nullptr;
    const bf16 *q_norm = nullptr, *k_norm = nullptr;
    const bf16 *q_bias = nullptr, *k_bias = nullptr, *v_bias = nullptr;
    Matrix q{}, k{}, v{}, o{};
    bool is_linear = false;
    int lin_idx = -1, full_idx = -1;
    Matrix lin_qkv{}, lin_z{}, lin_a{}, lin_b{}, lin_out{};
    const bf16 *lin_conv = nullptr, *lin_a_log = nullptr, *lin_dt_bias = nullptr, *lin_norm = nullptr;
    bool is_moe = false;
    Matrix gate{}, up{}, down{};
    Matrix router{};

    StdLayer(Weights &w, const StdConfig &c, const string &prefix, bool linear_layer, bool moe_layer,
             int linear_slot, int full_slot)
        : is_linear(linear_layer), lin_idx(linear_slot), full_idx(full_slot), is_moe(moe_layer) {
        string ml = prefix + ".mlp";
        in_norm = w.param_bf16(prefix + ".input_layernorm.weight", c.hidden);
        post_norm = w.param_bf16(prefix + ".post_attention_layernorm.weight", c.hidden);
        auto mat = [&](const string &stem, int rows, int cols) {
            return w.std_matrix(stem, rows, cols, c.quant_kind, c.quant_group, c.quant_sym != 0,
                                c.quant_auto_round != 0, c.fp8_block_n, c.fp8_block_k);
        };
        if (is_linear) {
            string la = prefix + ".linear_attn";
            lin_qkv = mat(la + ".in_proj_qkv", c.lin_conv_dim(), c.hidden);
            lin_z = mat(la + ".in_proj_z", c.lin_val_dim(), c.hidden);
            lin_a = mat(la + ".in_proj_a", c.lin_v_heads, c.hidden);
            lin_b = mat(la + ".in_proj_b", c.lin_v_heads, c.hidden);
            lin_out = mat(la + ".out_proj", c.hidden, c.lin_val_dim());
            lin_conv = w.param_bf16(la + ".conv1d.weight", size_t(c.lin_conv_dim()) * c.lin_conv_kernel);
            lin_a_log = w.param_bf16(la + ".A_log", c.lin_v_heads);
            lin_dt_bias = w.param_bf16(la + ".dt_bias", c.lin_v_heads);
            lin_norm = w.param_bf16(la + ".norm.weight", c.lin_head_dim);
        } else {
            string sa = prefix + ".self_attn";
            int q_rows = c.attn_output_gate ? (c.q_width() * 2) : c.q_width();
            q = mat(sa + ".q_proj", q_rows, c.hidden);
            k = mat(sa + ".k_proj", c.kv_width(), c.hidden);
            v = mat(sa + ".v_proj", c.kv_width(), c.hidden);
            o = mat(sa + ".o_proj", c.hidden, c.q_width());
            if (c.has_qk_norm) {
                q_norm = w.param_bf16(sa + ".q_norm.weight", c.head_dim);
                k_norm = w.param_bf16(sa + ".k_norm.weight", c.head_dim);
            }
            if (c.has_qkv_bias) {
                if (w.has(sa + ".q_proj.bias"))
                    q_bias = w.param_bf16(sa + ".q_proj.bias", q_rows);
                if (w.has(sa + ".k_proj.bias"))
                    k_bias = w.param_bf16(sa + ".k_proj.bias", c.kv_width());
                if (w.has(sa + ".v_proj.bias"))
                    v_bias = w.param_bf16(sa + ".v_proj.bias", c.kv_width());
            }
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

struct StdMtp {
    const bf16 *pre_norm_emb, *pre_norm_hidden, *final_norm;
    Matrix fc;
    StdLayer layer;

    StdMtp(Weights &w, const StdConfig &c)
        : pre_norm_emb(w.param_bf16("mtp.pre_fc_norm_embedding.weight", c.hidden)),
          pre_norm_hidden(w.param_bf16("mtp.pre_fc_norm_hidden.weight", c.hidden)),
          final_norm(w.param_bf16("mtp.norm.weight", c.hidden)),
          fc(w.std_matrix("mtp.fc", c.hidden, c.hidden * 2, c.quant_kind, c.quant_group, c.quant_sym != 0,
                          c.quant_auto_round != 0, c.fp8_block_n, c.fp8_block_k)),
          layer(w, c, "mtp.layers.0", false, false, -1, c.num_full_layers) {}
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
    float *hidden, *norm, *q, *q_raw, *attn_gate, *k, *v, *attn_out, *delta;
    float *mlp_gate, *mlp_up, *logits, *partial;
    float *lin_qkv, *lin_qkv_conv, *lin_z, *lin_a, *lin_b, *lin_out;
    float *mtp_emb, *mtp_cat, *mtp_hidden, *verify_norm, *draft_prob;
    float *gdn_replay_kv, *gdn_replay_ab;
    u32 *verify_tokens, *draft_candidates;
    StdDraftState *draft_state;
    float *router_logits, *probs, *moe_inner, *moe_routed;
    u32 *expert_ids;
    uint4 *xp;
    float4 *gsum;
    Winner *winners, *top_a, *top_b;
    Groups groups{};

    StdWork(const StdConfig &c, int batch)
        : strip(std::min(BatchHeadStrip, batch)), vocab_blocks((c.vocab + 255) / 256),
          top_tiles((c.vocab + TopTile - 1) / TopTile) {
        int q_proj_rows = c.attn_output_gate ? (c.q_width() * 2) : c.q_width();
        int max_dim = std::max({c.hidden, q_proj_rows, c.intermediate, c.moe_intermediate, c.lin_conv_dim(),
                                c.has_mtp ? (c.hidden * 2) : 0});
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
        if (c.attn_output_gate) {
            q_raw = alloc(size_t(batch) * q_proj_rows);
            attn_gate = alloc(size_t(batch) * c.q_width());
        } else {
            q_raw = q;
            attn_gate = nullptr;
        }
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

        if (c.num_linear_layers > 0) {
            lin_qkv = alloc(size_t(batch) * c.lin_conv_dim());
            lin_qkv_conv = alloc(size_t(batch) * c.lin_conv_dim());
            lin_z = alloc(size_t(batch) * c.lin_val_dim());
            lin_a = alloc(size_t(batch) * c.lin_v_heads);
            lin_b = alloc(size_t(batch) * c.lin_v_heads);
            lin_out = alloc(size_t(batch) * c.lin_val_dim());
        } else {
            lin_qkv = lin_qkv_conv = lin_z = lin_a = lin_b = lin_out = nullptr;
        }

        if (c.has_mtp) {
            mtp_emb = alloc(size_t(batch) * c.hidden);
            mtp_cat = alloc(size_t(batch) * c.hidden * 2);
            mtp_hidden = alloc(size_t(batch) * c.hidden);
            verify_norm = alloc(size_t(DraftWidth) * c.hidden);
            verify_tokens = alloc<u32>(DraftWidth);
            draft_candidates = alloc<u32>(DraftTail);
            draft_state = alloc<StdDraftState>(1);
            draft_prob = alloc(vocab_blocks);
            if (c.num_linear_layers > 0) {
                gdn_replay_kv = alloc(size_t(c.num_linear_layers) * DraftWidth *
                                      size_t(c.lin_key_dim() + c.lin_val_dim()));
                gdn_replay_ab = alloc(size_t(c.num_linear_layers) * DraftWidth * size_t(2 * c.lin_v_heads));
            } else {
                gdn_replay_kv = gdn_replay_ab = nullptr;
            }
        } else {
            mtp_emb = mtp_cat = mtp_hidden = verify_norm = draft_prob = nullptr;
            gdn_replay_kv = gdn_replay_ab = nullptr;
            verify_tokens = draft_candidates = nullptr;
            draft_state = nullptr;
        }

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
    u32 candidates[DraftTail];
    Winner winners[MaxBatch * MaxTop];
    StdDraftState draft_state;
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
    std::unique_ptr<StdMtp> mtp;
    std::unordered_map<u32, std::unique_ptr<Graph>> batch_graphs;
    static constexpr int SparseBuckets = 4;
    static constexpr int BucketPages[SparseBuckets] = {0, 4, 6, 8};
    DraftLoopGraph draft_loop[SparseBuckets];
    Graph verify_graphs[DraftWidth + 1][3];
    std::vector<u32> seen_stamp;
    u32 stamp = 0;

    StdEngine(const StdConfig &c, size_t limit, size_t chunk)
        : cfg(c), context(int(limit)), batch(std::max(int(chunk), MaxBatch)), work(c, batch),
          seen_stamp(c.vocab, 0) {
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
        int lin_idx = 0, full_idx = 0;
        for (int i = 0; i < cfg.layers; ++i) {
            bool is_lin = cfg.layer_is_linear[i] != 0;
            layers.emplace_back(weights, cfg, "model.layers." + std::to_string(i), is_lin,
                                cfg.layer_is_moe[i] != 0, is_lin ? lin_idx++ : -1,
                                is_lin ? -1 : full_idx++);
        }
        if (cfg.has_mtp)
            mtp = std::make_unique<StdMtp>(weights, cfg);
        check(cudaStreamSynchronize(nullptr));
        weights.release_packed();
    }

    void launch_rms(const float *x, const bf16 *w, float *out, int n) {
        if (cfg.zero_centered_rms)
            std_rms<true><<<n, 256, 0, gpu.stream>>>(x, w, out, cfg.hidden, cfg.rms_eps);
        else
            std_rms<false><<<n, 256, 0, gpu.stream>>>(x, w, out, cfg.hidden, cfg.rms_eps);
    }

    void launch_add_rms(float *res, const float *del, const bf16 *w, float *out, int n) {
        if (cfg.zero_centered_rms)
            std_add_rms<true><<<n, 256, 0, gpu.stream>>>(res, del, w, out, cfg.hidden, cfg.rms_eps);
        else
            std_add_rms<false><<<n, 256, 0, gpu.stream>>>(res, del, w, out, cfg.hidden, cfg.rms_eps);
    }

    template <bool BatchMode>
    void run_full_attn(const StdLayer &l, int kv_layer, int pos_offset, const float *norm_in,
                       float *delta_out, int n) {
        Matrix qkv_m[3] = {l.q, l.k, l.v};
        float *qkv_o[3] = {work.q_raw, work.k, work.v};
        if (!(n == 1 && linear_multi_n1(gpu, qkv_m, qkv_o, 3, norm_in))) {
            bool share_x = (l.q.pw != nullptr || l.q.lt_w != nullptr);
            bool q_lt = linear_uses_fp4_lt(gpu, l.q, n);
            bool q_lt8 = linear_uses_fp8_lt(gpu, l.q, n);
            bool q_cb = linear_uses_cublas(gpu, l.q, n);
            linear(gpu, l.q, norm_in, work.q_raw, n, work.xp, work.gsum, false);
            linear(gpu, l.k, norm_in, work.k, n, work.xp, work.gsum,
                   share_x && (l.k.pw != nullptr || l.k.lt_w != nullptr) && l.k.bits == l.q.bits &&
                       linear_uses_fp4_lt(gpu, l.k, n) == q_lt &&
                       linear_uses_fp8_lt(gpu, l.k, n) == q_lt8 &&
                       linear_uses_cublas(gpu, l.k, n) == q_cb);
            linear(gpu, l.v, norm_in, work.v, n, work.xp, work.gsum,
                   share_x && (l.v.pw != nullptr || l.v.lt_w != nullptr) && l.v.bits == l.q.bits &&
                       linear_uses_fp4_lt(gpu, l.v, n) == q_lt &&
                       linear_uses_fp8_lt(gpu, l.v, n) == q_lt8 &&
                       linear_uses_cublas(gpu, l.v, n) == q_cb);
        }
        dim3 qkv_grid(cfg.q_heads + cfg.kv_heads, n);
        auto prep_and_attn = [&](auto fp8_tag) {
            constexpr bool Fp8Kv = decltype(fp8_tag)::value;
            if (cfg.zero_centered_rms && cfg.attn_output_gate) {
                std_prepare_qkv<BatchMode, Fp8Kv, true, true><<<qkv_grid, cfg.head_dim, 0, gpu.stream>>>(
                    work.params, kv_layer, pos_offset, cfg.q_heads, cfg.kv_heads, cfg.head_dim,
                    cfg.rotary_dim, cfg.rms_eps, cfg.rope_theta, cfg.rope_factor, cfg.rope_low_freq,
                    cfg.rope_high_freq, cfg.rope_orig_max, work.q_raw, work.q, work.attn_gate, work.k,
                    work.v, l.q_bias, l.k_bias, l.v_bias, l.q_norm, l.k_norm);
            } else if (cfg.zero_centered_rms) {
                std_prepare_qkv<BatchMode, Fp8Kv, true, false><<<qkv_grid, cfg.head_dim, 0, gpu.stream>>>(
                    work.params, kv_layer, pos_offset, cfg.q_heads, cfg.kv_heads, cfg.head_dim,
                    cfg.rotary_dim, cfg.rms_eps, cfg.rope_theta, cfg.rope_factor, cfg.rope_low_freq,
                    cfg.rope_high_freq, cfg.rope_orig_max, work.q_raw, work.q, work.attn_gate, work.k,
                    work.v, l.q_bias, l.k_bias, l.v_bias, l.q_norm, l.k_norm);
            } else if (cfg.attn_output_gate) {
                std_prepare_qkv<BatchMode, Fp8Kv, false, true><<<qkv_grid, cfg.head_dim, 0, gpu.stream>>>(
                    work.params, kv_layer, pos_offset, cfg.q_heads, cfg.kv_heads, cfg.head_dim,
                    cfg.rotary_dim, cfg.rms_eps, cfg.rope_theta, cfg.rope_factor, cfg.rope_low_freq,
                    cfg.rope_high_freq, cfg.rope_orig_max, work.q_raw, work.q, work.attn_gate, work.k,
                    work.v, l.q_bias, l.k_bias, l.v_bias, l.q_norm, l.k_norm);
            } else {
                std_prepare_qkv<BatchMode, Fp8Kv, false, false><<<qkv_grid, cfg.head_dim, 0, gpu.stream>>>(
                    work.params, kv_layer, pos_offset, cfg.q_heads, cfg.kv_heads, cfg.head_dim,
                    cfg.rotary_dim, cfg.rms_eps, cfg.rope_theta, cfg.rope_factor, cfg.rope_low_freq,
                    cfg.rope_high_freq, cfg.rope_orig_max, work.q_raw, work.q, work.attn_gate, work.k,
                    work.v, l.q_bias, l.k_bias, l.v_bias, l.q_norm, l.k_norm);
            }
            if (cfg.head_dim == 64) {
                launch_std_attn_dim<BatchMode, 64, Fp8Kv>(gpu, work.params, kv_layer, pos_offset,
                                                          cfg.q_heads, cfg.kv_heads, n, work.q,
                                                          work.partial, work.attn_out, work.partial_cap);
            } else if (cfg.head_dim == 128) {
                launch_std_attn_dim<BatchMode, 128, Fp8Kv>(gpu, work.params, kv_layer, pos_offset,
                                                           cfg.q_heads, cfg.kv_heads, n, work.q,
                                                           work.partial, work.attn_out, work.partial_cap);
            } else {
                launch_std_attn_dim<BatchMode, 256, Fp8Kv>(gpu, work.params, kv_layer, pos_offset,
                                                           cfg.q_heads, cfg.kv_heads, n, work.q,
                                                           work.partial, work.attn_out, work.partial_cap);
            }
        };
        if (cfg.fp8_kv)
            prep_and_attn(std::true_type{});
        else
            prep_and_attn(std::false_type{});
        if (cfg.attn_output_gate) {
            size_t tot4 = (size_t(n) * cfg.q_width()) >> 2;
            std_mul_sigmoid<<<(tot4 + 255) / 256, 256, 0, gpu.stream>>>(work.attn_out, work.attn_gate, tot4);
        }
        linear(gpu, l.o, work.attn_out, delta_out, n, work.xp, work.gsum);
    }

    template <bool BatchMode>
    void run_linear_attn(const StdLayer &l, const float *norm_in, float *delta_out, int n,
                         bool record_replay) {
        Matrix qkvz_m[2] = {l.lin_qkv, l.lin_z};
        float *qkvz_o[2] = {work.lin_qkv, work.lin_z};
        if (!(n == 1 && linear_multi_n1(gpu, qkvz_m, qkvz_o, 2, norm_in))) {
            bool share_x = (l.lin_qkv.pw != nullptr || l.lin_qkv.lt_w != nullptr);
            bool q_lt = linear_uses_fp4_lt(gpu, l.lin_qkv, n);
            bool q_lt8 = linear_uses_fp8_lt(gpu, l.lin_qkv, n);
            bool q_cb = linear_uses_cublas(gpu, l.lin_qkv, n);
            linear(gpu, l.lin_qkv, norm_in, work.lin_qkv, n, work.xp, work.gsum, false);
            linear(gpu, l.lin_z, norm_in, work.lin_z, n, work.xp, work.gsum,
                   share_x && (l.lin_z.pw != nullptr || l.lin_z.lt_w != nullptr) &&
                       l.lin_z.bits == l.lin_qkv.bits &&
                       linear_uses_fp4_lt(gpu, l.lin_z, n) == q_lt &&
                       linear_uses_fp8_lt(gpu, l.lin_z, n) == q_lt8 &&
                       linear_uses_cublas(gpu, l.lin_z, n) == q_cb);
        }
        if (n <= DraftWidth && l.lin_a.bits == 16 && l.lin_b.bits == 16 && !l.lin_a.dense && !l.lin_b.dense &&
            (cfg.hidden & 7) == 0) {
            std_gdn_ab_bf16_small<8><<<cfg.lin_v_heads * 2, 256, 0, gpu.stream>>>(
                reinterpret_cast<const bf16 *>(l.lin_a.packed),
                reinterpret_cast<const bf16 *>(l.lin_b.packed), norm_in, work.lin_a, work.lin_b,
                cfg.lin_v_heads, cfg.hidden, n);
        } else {
            linear(gpu, l.lin_a, norm_in, work.lin_a, n, work.xp, work.gsum, false);
            linear(gpu, l.lin_b, norm_in, work.lin_b, n, work.xp, work.gsum, false);
        }

        int conv_dim = cfg.lin_conv_dim();
        std_gdn_conv_prepare<BatchMode><<<dim3(conv_dim / 128, n), 128, 0, gpu.stream>>>(
            work.params, l.lin_idx, cfg.lin_key_dim(), cfg.lin_val_dim(), cfg.lin_k_heads, cfg.lin_v_heads,
            work.lin_qkv, l.lin_conv, work.lin_qkv_conv, work.lin_a, work.lin_b, l.lin_a_log, l.lin_dt_bias,
            record_replay ? work.gdn_replay_kv : nullptr, record_replay ? work.gdn_replay_ab : nullptr);
        if constexpr (!BatchMode) {
            int keep = std::min(n, StdConvHist);
            std_gdn_save_conv<<<dim3((conv_dim + 255) / 256, keep), 256, 0, gpu.stream>>>(
                work.params, l.lin_idx, conv_dim, work.lin_qkv, n - keep);
            if (!record_replay && n >= 128 && (n & 63) == 0 && cfg.lin_head_dim == 128 &&
                cfg.lin_v_heads <= 48 && cfg.lin_k_heads <= 16) {
                launch_gdn_prefill_chunk64(gpu, work.params, l.lin_idx, n, cfg.lin_key_dim(),
                                           cfg.lin_val_dim(), cfg.lin_k_heads, cfg.lin_v_heads,
                                           work.lin_qkv_conv, work.lin_a, work.lin_b, work.lin_out);
            } else if (gpu.gdn_bf16_state) {
                std_gdn_delta_rule<true><<<cfg.lin_val_dim() / 4, 128, 0, gpu.stream>>>(
                    work.params, l.lin_idx, n, cfg.lin_key_dim(), cfg.lin_val_dim(), cfg.lin_k_heads,
                    cfg.lin_v_heads, work.lin_qkv_conv, work.lin_a, work.lin_b, work.lin_out);
            } else {
                std_gdn_delta_rule<false><<<cfg.lin_val_dim() / 4, 128, 0, gpu.stream>>>(
                    work.params, l.lin_idx, n, cfg.lin_key_dim(), cfg.lin_val_dim(), cfg.lin_k_heads,
                    cfg.lin_v_heads, work.lin_qkv_conv, work.lin_a, work.lin_b, work.lin_out);
            }
        } else {
            if (gpu.gdn_bf16_state) {
                std_gdn_delta_rule_batch<true><<<dim3(cfg.lin_val_dim() / 4, n), 128, 0, gpu.stream>>>(
                    work.batch_slots, l.lin_idx, cfg.lin_key_dim(), cfg.lin_val_dim(), cfg.lin_k_heads,
                    cfg.lin_v_heads, work.lin_qkv_conv, work.lin_a, work.lin_b, work.lin_out);
            } else {
                std_gdn_delta_rule_batch<false><<<dim3(cfg.lin_val_dim() / 4, n), 128, 0, gpu.stream>>>(
                    work.batch_slots, l.lin_idx, cfg.lin_key_dim(), cfg.lin_val_dim(), cfg.lin_k_heads,
                    cfg.lin_v_heads, work.lin_qkv_conv, work.lin_a, work.lin_b, work.lin_out);
            }
        }
        std_gdn_norm_gate<<<dim3(cfg.lin_v_heads, n), 128, 0, gpu.stream>>>(
            work.lin_out, work.lin_z, l.lin_norm, cfg.lin_v_heads, cfg.rms_eps);
        linear(gpu, l.lin_out, work.lin_out, delta_out, n, work.xp, work.gsum);
    }

    void run_mlp_dense(const StdLayer &l, const float *norm_in, float *delta_out, int n) {
        if (linear_gate_up_swiglu_small(gpu, l.gate, l.up, norm_in, work.mlp_gate, n, work.xp, work.gsum)) {
            linear(gpu, l.down, work.mlp_gate, delta_out, n, work.xp, work.gsum);
            return;
        }
        bool share_m = (l.gate.pw != nullptr || l.gate.lt_w != nullptr);
        bool g_lt = linear_uses_fp4_lt(gpu, l.gate, n);
        bool g_lt8 = linear_uses_fp8_lt(gpu, l.gate, n);
        bool g_cb = linear_uses_cublas(gpu, l.gate, n);
        linear(gpu, l.gate, norm_in, work.mlp_gate, n, work.xp, work.gsum, false);
        linear(gpu, l.up, norm_in, work.mlp_up, n, work.xp, work.gsum,
               share_m && (l.up.pw != nullptr || l.up.lt_w != nullptr) && l.up.bits == l.gate.bits &&
                   linear_uses_fp4_lt(gpu, l.up, n) == g_lt &&
                   linear_uses_fp8_lt(gpu, l.up, n) == g_lt8 &&
                   linear_uses_cublas(gpu, l.up, n) == g_cb);
        size_t total = size_t(n) * cfg.intermediate;
        std_swiglu<<<((total >> 2) + 255) / 256, 256, 0, gpu.stream>>>(work.mlp_gate, work.mlp_up, total);
        linear(gpu, l.down, work.mlp_gate, delta_out, n, work.xp, work.gsum);
    }

    template <bool BatchMode> void run_trunk(int n, bool record_replay = false) {
        std_embedding<<<dim3((cfg.hidden + 255) / 256, n), 256, 0, gpu.stream>>>(words, work.tokens,
                                                                                 work.hidden, cfg.hidden);
        launch_rms(work.hidden, layers[0].in_norm, work.norm, n);
        for (int i = 0; i < cfg.layers; ++i) {
            auto &l = layers[i];
            if (l.is_linear)
                run_linear_attn<BatchMode>(l, work.norm, work.delta, n, record_replay);
            else
                run_full_attn<BatchMode>(l, l.full_idx, 0, work.norm, work.delta, n);

            launch_add_rms(work.hidden, work.delta, l.post_norm, work.norm, n);
            const bf16 *next_norm = (i + 1 < cfg.layers) ? layers[i + 1].in_norm : final_norm;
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
                launch_rms(work.hidden, next_norm, work.norm, n);
            } else {
                run_mlp_dense(l, work.norm, work.delta, n);
                // 跨层融合 residual add + 下层 input_layernorm（末层融合 final_norm），省 64 次核启动与隐态往返。
                launch_add_rms(work.hidden, work.delta, next_norm, work.norm, n);
            }
        }
    }

    // MTP 轻量 KV 刷新（仅计算 k_proj / v_proj + RoPE + KV 写入，跳过 q/attn/o/mlp，耗时 < 0.04 ms）。
    void mtp_extend(const u32 *tok_dev, const float *trunk_norm_dev, int n, bool initial) {
        int rows = n - int(initial);
        if (rows > 0) {
            std_embedding<<<dim3((cfg.hidden + 255) / 256, n), 256, 0, gpu.stream>>>(words, tok_dev,
                                                                                     work.mtp_emb, cfg.hidden);
            std_mtp_pair_norm<<<rows, 256, 0, gpu.stream>>>(
                work.params, work.mtp_emb, trunk_norm_dev, work.mtp_hidden, mtp->pre_norm_emb,
                mtp->pre_norm_hidden, work.mtp_cat, cfg.hidden, cfg.rms_eps, initial, false, nullptr);
            linear(gpu, mtp->fc, work.mtp_cat, work.mtp_hidden, rows, work.xp, work.gsum);
            launch_rms(work.mtp_hidden, mtp->layer.in_norm, work.delta, rows);
            bool share_x = mtp->layer.k.pw != nullptr;
            bool k_lt = linear_uses_fp4_lt(gpu, mtp->layer.k, rows);
            bool k_lt8 = linear_uses_fp8_lt(gpu, mtp->layer.k, rows);
            bool k_cb = linear_uses_cublas(gpu, mtp->layer.k, rows);
            linear(gpu, mtp->layer.k, work.delta, work.k, rows, work.xp, work.gsum, false);
            linear(gpu, mtp->layer.v, work.delta, work.v, rows, work.xp, work.gsum,
                   share_x && mtp->layer.v.pw != nullptr && mtp->layer.v.bits == mtp->layer.k.bits &&
                       linear_uses_fp4_lt(gpu, mtp->layer.v, rows) == k_lt &&
                       linear_uses_fp8_lt(gpu, mtp->layer.v, rows) == k_lt8 &&
                       linear_uses_cublas(gpu, mtp->layer.v, rows) == k_cb);
            int pos_off = initial ? 0 : -1;
            if (cfg.fp8_kv) {
                std_prepare_kv_only<true, true><<<dim3(cfg.kv_heads, rows), cfg.head_dim, 0, gpu.stream>>>(
                    work.params, mtp->layer.full_idx, pos_off, cfg.kv_heads, cfg.head_dim, cfg.rotary_dim,
                    cfg.rms_eps, cfg.rope_theta, cfg.rope_factor, cfg.rope_low_freq, cfg.rope_high_freq,
                    cfg.rope_orig_max, work.k, work.v, mtp->layer.k_norm);
            } else {
                std_prepare_kv_only<false, true><<<dim3(cfg.kv_heads, rows), cfg.head_dim, 0, gpu.stream>>>(
                    work.params, mtp->layer.full_idx, pos_off, cfg.kv_heads, cfg.head_dim, cfg.rotary_dim,
                    cfg.rms_eps, cfg.rope_theta, cfg.rope_factor, cfg.rope_low_freq, cfg.rope_high_freq,
                    cfg.rope_orig_max, work.k, work.v, mtp->layer.k_norm);
            }
        }
        int keep = std::min(n, DraftWidth);
        std_mtp_remember<<<dim3((cfg.hidden + 255) / 256, keep), 256, 0, gpu.stream>>>(
            work.params, trunk_norm_dev, cfg.hidden, n - keep);
    }

    // 单步 MTP 前向预测（供 CUDA Graph WHILE 贪心循环与非贪心 Top-K 草拟共用）。
    void mtp_predict_step(const int *step_ptr, bool recursive, int num_pages) {
        std_embedding<<<dim3((cfg.hidden + 255) / 256, 1), 256, 0, gpu.stream>>>(words, work.tokens,
                                                                                 work.mtp_emb, cfg.hidden);
        std_mtp_pair_norm<<<1, 256, 0, gpu.stream>>>(
            work.params, work.mtp_emb, nullptr, work.norm, mtp->pre_norm_emb, mtp->pre_norm_hidden,
            work.mtp_cat, cfg.hidden, cfg.rms_eps, false, recursive, step_ptr);
        linear(gpu, mtp->fc, work.mtp_cat, work.mtp_hidden, 1, work.xp, work.gsum);
        launch_rms(work.mtp_hidden, mtp->layer.in_norm, work.norm, 1);
        run_full_attn<false>(mtp->layer, mtp->layer.full_idx, -1, work.norm, work.delta, 1);
        launch_add_rms(work.mtp_hidden, work.delta, mtp->layer.post_norm, work.norm, 1);
        run_mlp_dense(mtp->layer, work.norm, work.delta, 1);
        launch_add_rms(work.mtp_hidden, work.delta, mtp->final_norm, work.norm, 1);
        if (num_pages > 0 &&
            linear_head_pages_n1(gpu, head, work.norm, work.params->draft_pages, num_pages,
                                 work.draft_candidates, DraftTail, work.logits)) {
            return;
        }
        linear(gpu, head, work.norm, work.logits, 1, work.xp, work.gsum, false, true);
    }

    int select_sparse_pages(int pos, const u32 *history, u32 anchor, uint8_t pg_list[16]) {
        if (!(head.bits == 16 && !head.dense && (head.cols & 7) == 0) &&
            !((head.pw || head.lt_w) && (head.bits == 5 || head.bits == 10)))
            return 0;
        int full_8k = cfg.vocab / 8192;
        if (full_8k <= 8 || full_8k > 64)
            return 0;
        int span = std::min(pos, 192);
        int hist[64] = {};
        for (int j = pos - span; j < pos; ++j) {
            int pg = int(history[j] / 8192);
            if (pg < full_8k)
                ++hist[pg];
        }
        if (int(anchor / 8192) < full_8k)
            hist[anchor / 8192] += 2;
        hist[0] += 1;
        int order[64];
        for (int i = 0; i < full_8k; ++i)
            order[i] = i;
        std::sort(order, order + full_8k, [&](int a, int b) {
            return hist[a] != hist[b] ? hist[a] > hist[b] : a < b;
        });
        int total_h = span + 3;
        auto cov = [&](int cnt) {
            int s = 0;
            for (int i = 0; i < cnt; ++i)
                s += hist[order[i]];
            return s;
        };
        int bucket = 3;
        if (cov(4) * 100 >= total_h * 90)
            bucket = 1;
        else if (cov(6) * 100 >= total_h * 84)
            bucket = 2;
        int num_pages = BucketPages[bucket];
        uint8_t selected[64] = {};
        for (int i = 0; i < num_pages; ++i)
            pg_list[i] = uint8_t(order[i]);
        std::sort(pg_list, pg_list + num_pages);
        for (int i = 0; i < num_pages; ++i)
            selected[pg_list[i]] = 1;
        std::fill_n(pin->candidates, DraftTail, UINT32_MAX);
        if (++stamp == 0) {
            std::fill(seen_stamp.begin(), seen_stamp.end(), 0);
            stamp = 1;
        }
        int tail_n = 0;
        for (int j = pos; j >= std::max(0, pos - HistoryTokens + 1) && tail_n < DraftTail; --j) {
            u32 tok = j == pos ? anchor : history[j];
            int pg = int(tok / 8192);
            if ((pg >= full_8k || !selected[pg]) && seen_stamp[tok] != stamp) {
                seen_stamp[tok] = stamp;
                pin->candidates[tail_n++] = tok;
            }
        }
        return bucket;
    }

    double forward(StdSession &s, int pos, const u32 *tokens, int n, int rows, float *out_logits,
                   u32 *out_greedy, u32 mask0, u32 mask1, Winner *out_ranked, int k, bool verify = false) {
        require(n > 0 && n <= batch && rows <= n, "Standard CUDA 批次超过工作区");
        if (verify) {
            require(cfg.has_mtp && n <= DraftWidth && s.pending_len == 0, "Standard MTP 验证参数或状态有误");
            if (cfg.num_linear_layers > 0 && !s.checkpoints)
                s.checkpoints = std::make_unique<Buffer>(cfg.lin_recurrent_bytes(gpu.gdn_bf16_state));
        }
        s.prepare(gpu, size_t(pos), size_t(n));
        pin->params = StdParams{s.table.as<bf16 *>(),
                                s.recurrent.as<float>(),
                                s.conv.as<bf16>(),
                                s.mtp_prev.as<float>(),
                                (verify && s.checkpoints) ? s.checkpoints->as<float>() : nullptr,
                                pos,
                                0,
                                work.batch_slots,
                                {}};
        int mode = out_greedy ? -1 : (k > 0 ? k : 0);
        if (rows > 0 && mode != 0) {
            require(rows <= MaxBatch, "Standard CUDA 批量 Greedy/TopK 行数超出上限");
            for (int r = 0; r < rows; ++r)
                pin->slots[r] = StdBatchSlot{s.table.as<bf16 *>(),
                                             s.recurrent.as<float>(),
                                             s.conv.as<bf16>(),
                                             s.mtp_prev.as<float>(),
                                             pos + (n - rows) + r,
                                             mask0,
                                             mask1,
                                             mode};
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

        auto run_head_rows = [&](int start_row, int cnt, int off) {
            linear(gpu, head, work.norm + size_t(start_row + off) * cfg.hidden, work.logits, cnt, work.xp,
                   work.gsum, false, true);
            if (mode > 0) {
                std_topk_tiles_batch<<<dim3((work.top_tiles + 3) / 4, cnt), 128, 0, gpu.stream>>>(
                    work.batch_slots, off, work.logits, work.top_a, cfg.vocab, work.top_tiles);
                std_topk_merge_batch<<<cnt, 512, 0, gpu.stream>>>(work.batch_slots, off, work.top_a,
                                                                  work.top_b, work.top_tiles);
            } else if (mode == -1) {
                std_local_best_batch<<<dim3(work.vocab_blocks, cnt), 256, 0, gpu.stream>>>(
                    work.batch_slots, off, work.logits, work.winners, cfg.vocab, work.vocab_blocks);
                std_global_best_batch<<<cnt, 256, 0, gpu.stream>>>(work.batch_slots, off, work.winners,
                                                                   work.winner_ids, work.vocab_blocks);
            } else if (out_logits) {
                gpu.read(out_logits + size_t(off) * cfg.vocab, work.logits,
                         size_t(cnt) * cfg.vocab * sizeof(float));
            }
        };

        if (verify) {
            int m_idx = mode == -1 ? 1 : (mode > 0 ? 2 : 0);
            auto exec_verify = [&] {
                run_trunk<false>(n, true);
                check(cudaMemcpyAsync(work.verify_norm, work.norm, size_t(n) * cfg.hidden * sizeof(float),
                                      cudaMemcpyDeviceToDevice, gpu.stream));
                check(cudaMemcpyAsync(work.verify_tokens, work.tokens, size_t(n) * sizeof(u32),
                                      cudaMemcpyDeviceToDevice, gpu.stream));
                run_head_rows(0, n, 0);
            };
            if (m_idx != 0)
                verify_graphs[n][m_idx].submit(gpu, exec_verify);
            else
                exec_verify();
            s.pending_pos = pos;
            s.pending_len = n;
        } else if (n == 1 && rows == 1 && mode != 0 && (!cfg.has_mtp || pos > 0)) {
            u32 key = (1u << 3) | (u32(mode > 0) << 1) | u32(mode == -1);
            auto it = batch_graphs.find(key);
            if (it == batch_graphs.end() && batch_graphs.size() < 64)
                it = batch_graphs.emplace(key, std::make_unique<Graph>()).first;
            auto exec_fn = [&] {
                run_trunk<false>(1, false);
                run_head_rows(0, 1, 0);
                if (cfg.has_mtp)
                    mtp_extend(work.tokens, work.norm, 1, false);
            };
            if (it != batch_graphs.end())
                it->second->submit(gpu, exec_fn);
            else
                exec_fn();
        } else {
            run_trunk<false>(n, false);
            if (rows > 0) {
                int start_row = n - rows;
                for (int off = 0; off < rows; off += work.strip) {
                    int cnt = std::min(work.strip, rows - off);
                    run_head_rows(start_row, cnt, off);
                }
            }
            if (cfg.has_mtp)
                mtp_extend(work.tokens, work.norm, n, pos == 0);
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

    double commit(StdSession &s, int accepted) {
        require(cfg.has_mtp && s.pending_len > 0 && accepted >= 1 && accepted <= s.pending_len,
                "Standard MTP 提交参数有误");
        int pos = s.pending_pos;
        int pend = s.pending_len;
        s.pending_len = 0;
        pin->params = StdParams{s.table.as<bf16 *>(),
                                s.recurrent.as<float>(),
                                s.conv.as<bf16>(),
                                s.mtp_prev.as<float>(),
                                s.checkpoints ? s.checkpoints->as<float>() : nullptr,
                                pos,
                                0,
                                work.batch_slots,
                                {}};
        gpu.start();
        gpu.upload(work.params, &pin->params, sizeof(StdParams));
        if (accepted < pend && cfg.num_linear_layers > 0) {
            if (gpu.gdn_bf16_state) {
                std_gdn_commit_replay<true><<<dim3(cfg.lin_val_dim() / 4, cfg.num_linear_layers), 128, 0,
                                              gpu.stream>>>(
                    work.params, accepted, cfg.lin_key_dim(), cfg.lin_val_dim(), cfg.lin_k_heads,
                    cfg.lin_v_heads, work.gdn_replay_kv, work.gdn_replay_ab);
            } else {
                std_gdn_commit_replay<false><<<dim3(cfg.lin_val_dim() / 4, cfg.num_linear_layers), 128, 0,
                                               gpu.stream>>>(
                    work.params, accepted, cfg.lin_key_dim(), cfg.lin_val_dim(), cfg.lin_k_heads,
                    cfg.lin_v_heads, work.gdn_replay_kv, work.gdn_replay_ab);
            }
        }
        mtp_extend(work.verify_tokens, work.verify_norm, accepted, pos == 0);
        return gpu.finish();
    }

    double propose(StdSession &s, int pos, const u32 *history, u32 anchor, int depth, bool high,
                   float temperature, float top_p, int k, const float *uniforms, Winner *candidates,
                   u32 *ids, uint8_t *out_parents, size_t *count) {
        require(cfg.has_mtp && mtp && depth > 0 && depth < DraftWidth && pos > 0 && s.pending_len == 0,
                "Standard MTP 草拟参数有误");
        s.prepare(gpu, size_t(pos), size_t(depth));
        uint8_t pg_list[16] = {};
        int bucket = select_sparse_pages(pos, history, anchor, pg_list);
        int num_pages = BucketPages[bucket];
        int base = num_pages * 8192;
        int active = num_pages > 0 ? (base + DraftTail) : cfg.vocab;
        int active_blocks = (active + 255) / 256;

        pin->params = StdParams{s.table.as<bf16 *>(),
                                s.recurrent.as<float>(),
                                s.conv.as<bf16>(),
                                s.mtp_prev.as<float>(),
                                nullptr,
                                pos,
                                0,
                                work.batch_slots,
                                {}};
        std::copy_n(pg_list, 16, pin->params.draft_pages);
        pin->slots[0] = StdBatchSlot{s.table.as<bf16 *>(),
                                     s.recurrent.as<float>(),
                                     s.conv.as<bf16>(),
                                     s.mtp_prev.as<float>(),
                                     pos,
                                     UINT32_MAX,
                                     UINT32_MAX,
                                     k > 0 ? k : -1};
        pin->tokens[0] = anchor;

        if (k == 0) {
            pin->draft_state = StdDraftState{};
            pin->draft_state.step = 0;
            pin->draft_state.depth = depth;
            pin->draft_state.count = 0;
            pin->draft_state.num_pages = num_pages;
            pin->draft_state.base = base;
            pin->draft_state.vocab = cfg.vocab;
            pin->draft_state.error = 0;
            pin->draft_state.confidence = 1.f;
            pin->draft_state.keep_thresh = high ? 0.3f : 0.55f;
            pin->draft_state.extend_thresh = high ? 0.65f : 0.99f;
            std::copy_n(pg_list, 16, pin->draft_state.pages);

            gpu.start();
            gpu.upload(work.params, &pin->params, sizeof(StdParams));
            gpu.upload(work.batch_slots, pin->slots, sizeof(StdBatchSlot));
            gpu.upload(work.tokens, pin->tokens, sizeof(u32));
            if (num_pages > 0)
                gpu.upload(work.draft_candidates, pin->candidates, DraftTail * sizeof(u32));
            gpu.upload(work.draft_state, &pin->draft_state, sizeof(StdDraftState));

            draft_loop[bucket].submit(gpu, [&](cudaGraphConditionalHandle handle) {
                mtp_predict_step(&work.draft_state->step, false, num_pages);
                std_local_best_batch<<<dim3(active_blocks, 1), 256, 0, gpu.stream>>>(
                    work.batch_slots, 0, work.logits, work.winners, active, active_blocks);
                std_global_best_batch<<<1, 256, 0, gpu.stream>>>(work.batch_slots, 0, work.winners,
                                                                 work.winner_ids, active_blocks);
                std_draft_prob<<<active_blocks, 256, 0, gpu.stream>>>(work.logits, work.winner_ids, active,
                                                                      work.draft_prob);
                std_draft_prob_final<<<1, 256, 0, gpu.stream>>>(work.draft_prob, active_blocks);
                std_draft_loop_step<<<1, 1, 0, gpu.stream>>>(work.params, work.tokens, work.winner_ids,
                                                             work.draft_prob, work.draft_candidates,
                                                             work.draft_state, handle);
            });
            gpu.read(&pin->draft_state, work.draft_state, sizeof(StdDraftState));
            double elapsed = gpu.finish();
            require(!pin->draft_state.error, "Standard MTP 贪心草拟输出无效");
            *count = size_t(pin->draft_state.count);
            for (int i = 0; i < pin->draft_state.count; ++i) {
                ids[i] = pin->draft_state.out_ids[i];
                if (out_parents)
                    out_parents[i] = uint8_t(i);
            }
            return elapsed;
        }

        // 非贪心 Top-K 线性草拟链（无损配合 flux-runtime 拒绝采样）。
        int active_tiles = (active + TopTile - 1) / TopTile;
        double total_elapsed = 0.0;
        int out_n = 0;
        u32 cur_tok = anchor;
        for (int step = 0; step < depth; ++step) {
            pin->params.position = pos + step;
            pin->tokens[0] = cur_tok;
            gpu.start();
            gpu.upload(work.params, &pin->params, sizeof(StdParams));
            if (step == 0) {
                gpu.upload(work.batch_slots, pin->slots, sizeof(StdBatchSlot));
                if (num_pages > 0)
                    gpu.upload(work.draft_candidates, pin->candidates, DraftTail * sizeof(u32));
            }
            gpu.upload(work.tokens, pin->tokens, sizeof(u32));
            mtp_predict_step(nullptr, step > 0, num_pages);
            std_topk_tiles_batch<<<dim3((active_tiles + 3) / 4, 1), 128, 0, gpu.stream>>>(
                work.batch_slots, 0, work.logits, work.top_a, active, active_tiles);
            std_topk_merge_batch<<<1, 512, 0, gpu.stream>>>(work.batch_slots, 0, work.top_a, work.top_b,
                                                            active_tiles);
            gpu.read(pin->winners, work.top_b, size_t(k) * sizeof(Winner));
            total_elapsed += gpu.finish();

            double max_s = double(pin->winners[0].score);
            if (!std::isfinite(max_s))
                break;
            double weights_buf[MaxTop];
            u32 tok_buf[MaxTop];
            int valid = 0;
            double sum = 0.0;
            for (int j = 0; j < k; ++j) {
                if (!std::isfinite(pin->winners[j].score) || pin->winners[j].token == UINT32_MAX)
                    break;
                u32 col = pin->winners[j].token;
                u32 tok = num_pages > 0
                              ? (col < u32(base) ? (u32(pg_list[col >> 13]) * 8192u + (col & 8191u))
                                                 : pin->candidates[col - u32(base)])
                              : col;
                if (tok >= u32(cfg.vocab))
                    continue;
                double wv = std::exp((double(pin->winners[j].score) - max_s) / double(temperature));
                tok_buf[valid] = tok;
                weights_buf[valid] = wv;
                sum += wv;
                ++valid;
            }
            if (valid == 0 || sum <= 0.0)
                break;
            double kept_sum = 0.0;
            int kept = 0;
            do {
                kept_sum += weights_buf[kept++];
            } while (kept < valid && kept_sum < double(top_p) * sum);
            double r = double(uniforms[step]) * kept_sum;
            double acc = 0.0;
            int picked = kept - 1;
            for (int j = 0; j < kept; ++j) {
                acc += weights_buf[j];
                if (acc >= r) {
                    picked = j;
                    break;
                }
            }
            Winner *dst = candidates + size_t(out_n) * k;
            for (int j = 0; j < k; ++j)
                dst[j] = j < kept ? Winner{float(weights_buf[j] / kept_sum), tok_buf[j]} : Winner{0.f, 0u};
            cur_tok = tok_buf[picked];
            ids[out_n] = cur_tok;
            if (out_parents)
                out_parents[out_n] = uint8_t(out_n);
            ++out_n;
        }
        *count = size_t(out_n);
        return total_elapsed;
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
            pin->slots[r] = StdBatchSlot{sessions[r]->table.as<bf16 *>(),
                                         sessions[r]->recurrent.as<float>(),
                                         sessions[r]->conv.as<bf16>(),
                                         sessions[r]->mtp_prev.as<float>(),
                                         int(positions[r]),
                                         mask0[r],
                                         mask1[r],
                                         k};
        }
        std::copy_n(tokens, b, pin->tokens);
        pin->params = StdParams{nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, work.batch_slots, {}};

        gpu.start();
        gpu.upload(work.params, &pin->params, sizeof(StdParams));
        gpu.upload(work.batch_slots, pin->slots, size_t(b) * sizeof(StdBatchSlot));
        gpu.upload(work.tokens, pin->tokens, size_t(b) * sizeof(u32));

        auto run_compute = [&] {
            run_trunk<true>(b, false);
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
            if (cfg.has_mtp) {
                std_embedding<<<dim3((cfg.hidden + 255) / 256, b), 256, 0, gpu.stream>>>(
                    words, work.tokens, work.mtp_emb, cfg.hidden);
                std_mtp_pair_norm_batch<<<b, 256, 0, gpu.stream>>>(work.batch_slots, work.mtp_emb,
                                                                   mtp->pre_norm_emb, mtp->pre_norm_hidden,
                                                                   work.mtp_cat, cfg.hidden, cfg.rms_eps);
                linear(gpu, mtp->fc, work.mtp_cat, work.mtp_hidden, b, work.xp, work.gsum);
                launch_rms(work.mtp_hidden, mtp->layer.in_norm, work.delta, b);
                linear(gpu, mtp->layer.k, work.delta, work.k, b, work.xp, work.gsum);
                linear(gpu, mtp->layer.v, work.delta, work.v, b, work.xp, work.gsum);
                if (cfg.fp8_kv) {
                    std_prepare_qkv<true, true, true, false><<<dim3(cfg.kv_heads, b), cfg.head_dim, 0,
                                                               gpu.stream>>>(
                        work.params, mtp->layer.full_idx, -1, 0, cfg.kv_heads, cfg.head_dim, cfg.rotary_dim,
                        cfg.rms_eps, cfg.rope_theta, cfg.rope_factor, cfg.rope_low_freq, cfg.rope_high_freq,
                        cfg.rope_orig_max, work.q, work.q, nullptr, work.k, work.v, nullptr, nullptr, nullptr,
                        nullptr, mtp->layer.k_norm);
                } else {
                    std_prepare_qkv<true, false, true, false><<<dim3(cfg.kv_heads, b), cfg.head_dim, 0,
                                                                gpu.stream>>>(
                        work.params, mtp->layer.full_idx, -1, 0, cfg.kv_heads, cfg.head_dim, cfg.rotary_dim,
                        cfg.rms_eps, cfg.rope_theta, cfg.rope_factor, cfg.rope_low_freq, cfg.rope_high_freq,
                        cfg.rope_orig_max, work.q, work.q, nullptr, work.k, work.v, nullptr, nullptr, nullptr,
                        nullptr, mtp->layer.k_norm);
                }
                std_mtp_remember_batch<<<dim3((cfg.hidden + 255) / 256, b), 256, 0, gpu.stream>>>(
                    work.batch_slots, work.norm, cfg.hidden);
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
