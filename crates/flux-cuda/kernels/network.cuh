#pragma once
#include "attention.cuh"
#include "moe.cuh"
#include "recurrent.cuh"

namespace flux {
constexpr int VocabPage = 32768;
constexpr int HistoryTokens = 4096;
constexpr int DraftTail = 512;
constexpr int VocabPages = (Vocab + VocabPage - 1) / VocabPage;
constexpr int BatchHeadStrip = 256;

__global__ void replace_visual(const bf16 *features, float *embedding, float *streams) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float value = float(features[i]);
    embedding[i] = value;
#pragma unroll
    for (int b = 0; b < 4; b++)
        streams[(i / Hidden) * Width + b * Hidden + i % Hidden] = value;
}

struct DraftState {
    int step;
    int depth;
    int count;
    int base;
    int error;
    float confidence;
    float keep_thresh;
    float extend_thresh;
    u32 out_ids[DraftWidth];
};

struct Work {
    std::vector<std::unique_ptr<Buffer>> buffers;
    template <typename T = float> T *alloc(size_t count) {
        buffers.push_back(std::make_unique<Buffer>(count * sizeof(T)));
        return buffers.back()->as<T>();
    }

    static size_t xp_blocks(int n) {
        return std::max<size_t>(size_t((n + 7) / 8) * (Width / 64),
                                size_t((n * 4 + 7) / 8) * (Hidden / 64));
    }

    int batch_strip;
    Params *params;
    BatchSlot *batch_slots;
    DraftState *draft_state;
    u32 *tokens, *indices, *selected, *winner_ids, *batch_winner_ids, *trace, *candidates;
    uint8_t *ple;
    float *streams, *embedding, *norm, *low, *gates, *mixed, *gain, *block;
    float *raw, *extra, *inner, *key, *value, *qk, *scores, *routed, *probs;
    float *draft, *logits, *mass, *partial, *split_part;
    uint4 *xp, *xp_alt;
    float4 *gsum, *gsum_alt;
    Winner *winners, *batch_winners;
    Winner *top_a, *top_b, *batch_top_a, *batch_top_b;
    bf16 *tree_kv_k, *tree_kv_v, *tree_kv_compact;
    float *tree_kv_raw, *tree_conv, *tree_streams, *tree_emb, *tree_gdn_kv, *tree_gdn_ab;
    bf16 *mtp_kv_k, *mtp_kv_v, *mtp_kv_compact;
    float *mtp_kv_raw, *mtp_hidden;
    Groups groups;

    Work(int n, int limit)
        : batch_strip(std::min(BatchHeadStrip, n)), params(alloc<Params>(1)),
          batch_slots(alloc<BatchSlot>(MaxBatch)), draft_state(alloc<DraftState>(1)),
          tokens(alloc<u32>(n)), indices(alloc<u32>(n * 8)), selected(alloc<u32>(n * MaxGroups)),
          winner_ids(alloc<u32>(n)), batch_winner_ids(alloc<u32>(MaxBatch)),
          trace(alloc<u32>(Layers * n * 8)), candidates(alloc<u32>(HistoryTokens)),
          ple(alloc<uint8_t>(n * 1280)), streams(alloc(n * Width)), embedding(alloc(n * Hidden)),
          norm(alloc(n * Width)), low(alloc(n * 256)), gates(alloc(n * Width)), mixed(alloc(n * Hidden)),
          gain(alloc(n * 4)), block(alloc(n * Hidden)), raw(alloc(n * Width)), extra(alloc(n * Width)),
          inner(alloc(n * 4096)), key(alloc(n * 512)), value(alloc(n * 512)), qk(alloc(n * 640)),
          scores(alloc(size_t(n) * ((limit + 3) / 4))), routed(alloc(n * 8 * Hidden)),
          probs(alloc(n * 8)), draft(alloc(n * Width)), logits(alloc(size_t(n) * Vocab)),
          mass(alloc(VocabBlocks)), partial(alloc(DraftWidth * 16 * Parts * PartSize)),
          split_part(alloc(16 * DraftWidth * Hidden)), xp(alloc<uint4>(xp_blocks(n) * 128)),
          xp_alt(alloc<uint4>((256 / 64) * 4 * 32)), gsum(alloc<float4>(xp_blocks(n) * 8)),
          gsum_alt(alloc<float4>((256 / 64) * DraftWidth)), winners(alloc<Winner>(n * VocabBlocks)),
          batch_winners(alloc<Winner>(size_t(batch_strip) * VocabBlocks)),
          top_a(alloc<Winner>(DraftWidth * ((Vocab + TopTile - 1) / TopTile) * MaxTop)),
          top_b(alloc<Winner>(DraftWidth * MaxTop)),
          batch_top_a(alloc<Winner>(size_t(batch_strip) * ((Vocab + TopTile - 1) / TopTile) * MaxTop)),
          batch_top_b(alloc<Winner>(MaxBatch * MaxTop)),
          tree_kv_k(alloc<bf16>(10 * DraftWidth * 512)), tree_kv_v(alloc<bf16>(10 * DraftWidth * 512)),
          tree_kv_compact(alloc<bf16>(10 * DraftWidth * 2 * 128)),
          tree_kv_raw(alloc(10 * DraftWidth * 128)),
          tree_conv(alloc((LinearLayers + 1) * DraftWidth * Width)),
          tree_streams(alloc(DraftWidth * Width)), tree_emb(alloc(DraftWidth * Hidden)),
          tree_gdn_kv(alloc(LinearLayers * DraftWidth * 6144)),
          tree_gdn_ab(alloc(LinearLayers * DraftWidth * 64)),
          mtp_kv_k(alloc<bf16>(DraftWidth * 512)), mtp_kv_v(alloc<bf16>(DraftWidth * 512)),
          mtp_kv_compact(alloc<bf16>(DraftWidth * 2 * 128)), mtp_kv_raw(alloc(DraftWidth * 128)),
          mtp_hidden(alloc(DraftWidth * Width)),
          groups{alloc<u32>(256), alloc<u32>(256 * n), alloc<ExpertTile>(n + 256), alloc<u32>(1)} {}

    bool mix(Device &gpu, const Mixer &mixer, const float *input, int n, bool residual = true,
             bool write_mixed = false) const {
        return mixer.mix(gpu, input, n, norm, low, gates, mixed, residual ? gain : nullptr, split_part, xp,
                         gsum, xp_alt, gsum_alt, write_mixed);
    }
    bool merge_mix(Device &gpu, const Mixer &mixer, float *x, int n, bool has_gain = true,
                   bool write_mixed = false) const {
        return mixer.merge_experts_and_mix(gpu, x, block, routed, probs, qk, n, norm, mixed, gain,
                                           split_part, xp, gsum, xp_alt, gsum_alt, has_gain, write_mixed);
    }
    bool attn(Device &gpu, const Attention &attn, int i, int shift, int n, int end, bool kv_only = false,
              bool x_ready = false, bool allow_split8 = false, bool tree = false) const {
        return attn.run(gpu, params, i, shift, n, end, mixed, kv_only ? nullptr : block, raw, key, value,
                        qk, inner, scores, selected, partial, split_part, xp, gsum, x_ready, allow_split8,
                        tree);
    }
    void add(Device &gpu, float *x, int n) const {
        inject<<<dim3((Hidden / 4) / 128, n * 4), 128, 0, gpu.stream>>>(x, block, gain);
    }
    void inject_experts(Device &gpu, float *x, int n, const Mixer &mixer, const Moe &moe,
                        bool split8_block = false, bool defer_merge = false) const {
        bool need_mixed = !(moe.router.pw && moe.shared_gate.pw && moe.router.bits == 8 &&
                            moe.shared_gate.bits == 8);
        bool x_ready = mixer.inject_and_mix(gpu, x, block, n, norm, low, gates, mixed, gain, split_part, xp,
                                            gsum, xp_alt, gsum_alt, split8_block, need_mixed);
        moe.run(gpu, n, mixed, block, low, indices, probs, inner, routed, key, value, qk, groups, x, gain,
                split_part, xp, gsum, x_ready, defer_merge);
    }
    void greedy(Device &gpu, int rows, u32 a = UINT32_MAX, u32 b = UINT32_MAX,
                int blocks = VocabBlocks) const {
        local_best<<<dim3(blocks, rows), 256, 0, gpu.stream>>>(logits, winners, a, b);
        global_best<<<rows, 256, 0, gpu.stream>>>(winners, winner_ids, blocks);
    }
    void greedy_params(Device &gpu, int rows) const {
        launch_pdl(dim3(VocabBlocks, rows), 256, gpu.stream, local_best_params, (const Params *)params,
                   (const float *)logits, winners);
        launch_pdl(rows, 256, gpu.stream, global_best, (const Winner *)winners, winner_ids, VocabBlocks);
    }
    void topk_params(Device &gpu, int rows, int cols) const {
        int tiles = (cols + TopTile - 1) / TopTile;
        require(rows <= DraftWidth && tiles > 0 && tiles <= 512, "CUDA Top-K 缓冲区范围有误");
        launch_pdl(dim3((tiles + 3) / 4, rows), 128, gpu.stream, topk_tiles_params, (const Params *)params,
                   (const float *)logits, top_a, cols, tiles);
        launch_pdl(rows, 512, gpu.stream, topk_merge_params, (const Params *)params, (const Winner *)top_a,
                   top_b, tiles);
    }
};

struct Layer {
    Mixer before, after;
    Moe moe;
    std::unique_ptr<Gdn> linear_attn;
    std::unique_ptr<Attention> full_attn;

    Layer(Weights &w, const string &s, bool full)
        : before(w, s + ".attn_hyper_connection"), after(w, s + ".mlp_hyper_connection"),
          moe(w, s + ".mlp") {
        if (full)
            full_attn = std::make_unique<Attention>(w, s + ".self_attn");
        else
            linear_attn = std::make_unique<Gdn>(w, s + ".linear_attn");
    }
};

__global__ void mtp_prior(const Params *p, const float *streams, const float *draft, float *out,
                          const bf16 *weight, bool initial, bool recursive, const int *step_ptr) {
    int row = blockIdx.x;
    bool rec = step_ptr ? (*step_ptr != 0) : recursive;
    const float *previous;
    if (rec)
        previous = draft;
    else if (row == 0 && !initial)
        previous = p->state->previous[(p->position - 1) % DraftWidth];
    else
        previous = streams + (row - int(!initial)) * Width;
    float sum = 0;
    float4 regs[Width / 1024];
#pragma unroll
    for (int j = 0; j < Width / 1024; ++j) {
        regs[j] = reinterpret_cast<const float4 *>(previous)[j * 256 + threadIdx.x];
        sum += dot4(regs[j], regs[j]);
    }
    float r = rsqrtf(reduce(sum) / Width + 1e-6f);
#pragma unroll
    for (int j = 0; j < Width / 1024; ++j) {
        int at = j * 256 + threadIdx.x;
        auto a = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(weight)[at * 2]);
        auto b = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(weight)[at * 2 + 1]);
        float4 v = regs[j];
        reinterpret_cast<float4 *>(out + row * Width)[at] = make_float4(
            v.x * r * (1 + a.x), v.y * r * (1 + a.y), v.z * r * (1 + b.x), v.w * r * (1 + b.y));
    }
}

// 融合单步 MTP 8192 维 RMSNorm 与 4 分支双段 FP16 打包，免去 prepare_x_k16 启动。
__global__ void mtp_prior_pack(const Params *p, const float *streams, const float *draft,
                               const bf16 *weight, bool recursive, const int *step_ptr, uint4 *xp,
                               float4 *gsum) {
    bool rec = step_ptr ? (*step_ptr != 0) : recursive;
    const float *previous = rec ? draft : p->state->previous[(p->position - 1) % DraftWidth];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int u_par = lane >> 4;
    int s = (lane >> 2) & 3;
    int tid4 = lane & 3;
    float2 v0[8], v1[8];
    float sq = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int g = warp * 4 + iter * 2 + u_par;
            int k0 = g * 64 + s * 16 + tid4 * 2;
            int k1 = k0 + 8;
            const float *src = previous + b * Hidden;
            int idx = b * 2 + iter;
            v0[idx] = *reinterpret_cast<const float2 *>(src + k0);
            v1[idx] = *reinterpret_cast<const float2 *>(src + k1);
            sq += (v0[idx].x * v0[idx].x + v0[idx].y * v0[idx].y) +
                  (v1[idx].x * v1[idx].x + v1[idx].y * v1[idx].y);
        }
    }
    float r = rsqrtf(reduce(sq) / Width + 1e-6f);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const bf16 *gamma = weight + b * Hidden;
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int g = warp * 4 + iter * 2 + u_par;
            int k0 = g * 64 + s * 16 + tid4 * 2;
            int k1 = k0 + 8;
            int idx = b * 2 + iter;
            float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(gamma + k0));
            float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(gamma + k1));
            float2 n0 = make_float2(v0[idx].x * r * (1.f + w0.x), v0[idx].y * r * (1.f + w0.y));
            float2 n1 = make_float2(v1[idx].x * r * (1.f + w1.x), v1[idx].y * r * (1.f + w1.y));
            xp[(g * 4 + s) * 32 + b * 4 + tid4] = split_f16_pair(n0, n1);
            float ls = (n0.x + n0.y) + (n1.x + n1.y);
            ls += __shfl_xor_sync(0xffffffff, ls, 1);
            ls += __shfl_xor_sync(0xffffffff, ls, 2);
            if (tid4 == 0)
                reinterpret_cast<float *>(gsum + g * 8 + b)[s] = ls;
        }
    }
}

__global__ void mtp_add(float *draft, const float *base) {
    int i = blockIdx.x * 256 + threadIdx.x;
    draft[i] += base[i / Width * Hidden + i % Hidden];
}

__global__ void remember(const Params *p, const float *streams, int first) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int row = first + blockIdx.y;
    p->state->previous[(p->position + row) % DraftWidth][i] = streams[row * Width + i];
}

__global__ void mtp_prior_batch(const BatchSlot *slots, const float *streams, float *out, const bf16 *weight,
                                bool pair_mode) {
    int row = blockIdx.x;
    BatchSlot bs = slots[row];
    if (bs.position <= 0) {
#pragma unroll
        for (int j = 0; j < Width / 1024; ++j)
            reinterpret_cast<float4 *>(out + size_t(row) * Width)[j * 256 + threadIdx.x] =
                make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }
    const float *previous = (pair_mode && (row & 1)) ? (streams + size_t(row - 1) * Width)
                                                     : bs.state->previous[(bs.position - 1) % DraftWidth];
    float sum = 0.f;
    float4 regs[Width / 1024];
#pragma unroll
    for (int j = 0; j < Width / 1024; ++j) {
        regs[j] = reinterpret_cast<const float4 *>(previous)[j * 256 + threadIdx.x];
        sum += dot4(regs[j], regs[j]);
    }
    float r = rsqrtf(reduce(sum) / Width + 1e-6f);
#pragma unroll
    for (int j = 0; j < Width / 1024; ++j) {
        int at = j * 256 + threadIdx.x;
        auto a = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(weight)[at * 2]);
        auto b = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(weight)[at * 2 + 1]);
        float4 v = regs[j];
        reinterpret_cast<float4 *>(out + size_t(row) * Width)[at] = make_float4(
            v.x * r * (1.f + a.x), v.y * r * (1.f + a.y), v.z * r * (1.f + b.x), v.w * r * (1.f + b.y));
    }
}

__global__ void remember_batch(const BatchSlot *slots, const float *streams) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int row = blockIdx.y;
    BatchSlot bs = slots[row];
    bs.state->previous[bs.position % DraftWidth][i] = streams[size_t(row) * Width + i];
}

__global__ void probability(const float *logits, const u32 *token, float *partial) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float mass = reduce(token[0] < Vocab ? expf(logits[i] - logits[token[0]]) : 0.f);
    if (!threadIdx.x)
        partial[blockIdx.x] = mass;
}

__global__ void final_probability(float *partial, int blocks) {
    float total = 0;
    for (int i = threadIdx.x; i < blocks; i += 256)
        total += partial[i];
    total = reduce(total);
    if (!threadIdx.x)
        partial[0] = 1.f / total;
}

// 仅为 MTP 提议候选尾部（范围外近期词元）。连续基段由 m16n8k16 合并读入计算。
__global__ void draft_tail_projection(Matrix head, const float *x, const u32 *candidates, int base,
                                      int out_stride, float *logits) {
    int j = blockIdx.x * 8 + threadIdx.x / 32;
    int row = blockIdx.y;
    u32 id = candidates[j];
    float score = id < Vocab ? dot<4>(head, id, x + row * Hidden) : -INFINITY;
    if (!(threadIdx.x & 31))
        logits[size_t(row) * out_stride + base + j] = score;
}

__global__ void draft_projection(Matrix head, const float *x, const u32 *candidates, int base,
                                 float *logits) {
    int i = blockIdx.x * 8 + threadIdx.x / 32;
    int row = blockIdx.y;
    u32 id = i < base ? u32(i) : candidates[i - base];
    float score = id < Vocab ? dot<4>(head, id, x + row * Hidden) : -INFINITY;
    if (!(threadIdx.x & 31))
        logits[size_t(row) * (base + HistoryTokens) + i] = score;
}

__global__ void mtp_prior_tree(const Params *p, const float *mtp_hidden, float *out, const bf16 *weight) {
    int row = blockIdx.x;
    int u = p->tree.slot[row];
    int par = p->tree.parent[u];
    const float *previous =
        par < 0 ? p->state->previous[p->position % DraftWidth] : (mtp_hidden + par * Width);
    float sum = 0;
    float4 regs[Width / 1024];
#pragma unroll
    for (int j = 0; j < Width / 1024; ++j) {
        regs[j] = reinterpret_cast<const float4 *>(previous)[j * 256 + threadIdx.x];
        sum += dot4(regs[j], regs[j]);
    }
    float r = rsqrtf(reduce(sum) / Width + 1e-6f);
#pragma unroll
    for (int j = 0; j < Width / 1024; ++j) {
        int at = j * 256 + threadIdx.x;
        auto a = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(weight)[at * 2]);
        auto b = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(weight)[at * 2 + 1]);
        float4 v = regs[j];
        reinterpret_cast<float4 *>(out + row * Width)[at] = make_float4(
            v.x * r * (1 + a.x), v.y * r * (1 + a.y), v.z * r * (1 + b.x), v.w * r * (1 + b.y));
    }
}

__global__ void save_mtp_hidden(const Params *p, const float *draft, float *mtp_hidden) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int row = blockIdx.y;
    int u = p->tree.slot[row];
    mtp_hidden[u * Width + col] = draft[row * Width + col];
}

__global__ void gather_tree_mtp(const Params *p, float *streams, float *embedding) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int d = blockIdx.y;
    int u = p->commit_path.nodes[d];
    streams[d * Width + col] = p->tree.streams[u * Width + col];
    if (col < Hidden)
        embedding[d * Hidden + col] = p->tree.emb[u * Hidden + col];
}

struct Mtp {
    const bf16 *norm_emb, *norm_hidden;
    Matrix fc_emb, fc_hidden;
    Layer layer;
    Mixer mixer;

    explicit Mtp(Weights &w)
        : norm_emb(w.param("mtp.pre_fc_norm_embedding.weight", {Hidden})),
          norm_hidden(w.param("mtp.pre_fc_norm_hidden.weight", {Width})),
          fc_emb(w.matrix("mtp.fc_embedding", Hidden, Hidden)),
          fc_hidden(w.matrix("mtp.fc_hidden", Hidden, Hidden)), layer(w, "mtp.layers.0", true),
          mixer(w, "mtp.hyper_connection_mixer", false) {}

    void pair(Device &gpu, const Work &work, int n, bool initial, bool recursive,
              const int *step_ptr = nullptr) const {
        if (n == 1 && !initial && fc_emb.pw && fc_hidden.pw) {
            rms_hidden_pack<<<1, 256, 0, gpu.stream>>>(work.embedding, norm_emb, work.xp, work.gsum);
            linear(gpu, fc_emb, work.mixed, work.block, 1, work.xp, work.gsum, true);
            mtp_prior_pack<<<1, 256, 0, gpu.stream>>>(work.params, work.streams, work.draft, norm_hidden,
                                                      recursive, step_ptr, work.xp, work.gsum);
            linear(gpu, fc_hidden, work.norm, work.draft, 4, work.xp, work.gsum, true);
            mtp_add<<<Width / 256, 256, 0, gpu.stream>>>(work.draft, work.block);
            return;
        }
        rms<<<n, 256, 0, gpu.stream>>>(work.embedding + initial * Hidden, norm_emb, work.mixed, Hidden,
                                       1);
        mtp_prior<<<n, 256, 0, gpu.stream>>>(work.params, work.streams, work.draft, work.norm, norm_hidden,
                                             initial, recursive, step_ptr);
        linear(gpu, fc_emb, work.mixed, work.block, n, work.xp, work.gsum);
        if (n <= DraftWidth && fc_hidden.pw) {
            for (int off = 0; off < n; off += 2) {
                int chunk = std::min(2, n - off);
                linear(gpu, fc_hidden, work.norm + off * Width, work.draft + off * Width, chunk * 4,
                       work.xp, work.gsum);
            }
        } else {
            linear(gpu, fc_hidden, work.norm, work.draft, n * 4, work.xp, work.gsum);
        }
        mtp_add<<<n * Width / 256, 256, 0, gpu.stream>>>(work.draft, work.block);
    }

    void extend(Device &gpu, const Work &work, int n, int end) const {
        bool initial = n == end;
        int rows = n - int(initial);
        if (rows) {
            pair(gpu, work, rows, initial, false);
            bool x_ready = work.mix(gpu, layer.before, work.draft, rows, false);
            work.attn(gpu, *layer.full_attn, 10, initial ? 0 : -1, rows, end - 1, true, x_ready);
        }
        int keep = std::min(n, DraftWidth);
        remember<<<dim3(Width / 256, keep), 256, 0, gpu.stream>>>(work.params, work.streams, n - keep);
    }

    // 并发异构批次 MTP 状态续写：保持每个会话的 layer 10 KV 与 previous 实时同步，降并发时无缝切回单流 MTP。
    void extend_batch(Device &gpu, const Work &work, int n, int max_end, bool pair_mode = false) const {
        rms<<<n, 256, 0, gpu.stream>>>(work.embedding, norm_emb, work.mixed, Hidden, 1);
        mtp_prior_batch<<<n, 256, 0, gpu.stream>>>(work.batch_slots, work.streams, work.norm, norm_hidden,
                                                   pair_mode);
        linear(gpu, fc_emb, work.mixed, work.block, n, work.xp, work.gsum);
        if (n <= DraftWidth && fc_hidden.pw) {
            for (int off = 0; off < n; off += 2) {
                int chunk = std::min(2, n - off);
                linear(gpu, fc_hidden, work.norm + off * Width, work.draft + off * Width, chunk * 4,
                       work.xp, work.gsum);
            }
        } else {
            linear(gpu, fc_hidden, work.norm, work.draft, n * 4, work.xp, work.gsum);
        }
        mtp_add<<<n * Width / 256, 256, 0, gpu.stream>>>(work.draft, work.block);
        bool need_mixed = !(layer.full_attn->q.pw && layer.full_attn->k.pw && layer.full_attn->v.pw &&
                            layer.full_attn->index.pw);
        bool x_ready = work.mix(gpu, layer.before, work.draft, n, false, need_mixed);
        layer.full_attn->run_batch(gpu, work.params, work.batch_slots, 10, -1, n, max_end, work.mixed,
                                   nullptr, work.raw, work.key, work.value, work.qk, work.inner,
                                   work.scores, work.selected, work.partial, work.xp, work.gsum, x_ready);
        remember_batch<<<dim3(Width / 256, n), 256, 0, gpu.stream>>>(work.batch_slots, work.streams);
    }

    // 并发中小批次（B = 2..16）单步并行 MTP 草拟：一次推进所有活跃会话的下一词候选。
    bool predict_batch_trunk(Device &gpu, const Work &work, Matrix words, int b, int max_end) const {
        embedding<<<dim3(Hidden / 256, b), 256, 0, gpu.stream>>>(words, work.tokens, work.embedding,
                                                                 nullptr);
        rms<<<b, 256, 0, gpu.stream>>>(work.embedding, norm_emb, work.mixed, Hidden, 1);
        mtp_prior_batch<<<b, 256, 0, gpu.stream>>>(work.batch_slots, nullptr, work.norm, norm_hidden, false);
        linear(gpu, fc_emb, work.mixed, work.block, b, work.xp, work.gsum);
        if (b <= DraftWidth && fc_hidden.pw) {
            for (int off = 0; off < b; off += 2) {
                int chunk = std::min(2, b - off);
                linear(gpu, fc_hidden, work.norm + off * Width, work.draft + off * Width, chunk * 4,
                       work.xp, work.gsum);
            }
        } else {
            linear(gpu, fc_hidden, work.norm, work.draft, b * 4, work.xp, work.gsum);
        }
        mtp_add<<<b * Width / 256, 256, 0, gpu.stream>>>(work.draft, work.block);
        bool need_mixed = !(layer.full_attn->q.pw && layer.full_attn->k.pw && layer.full_attn->v.pw &&
                            layer.full_attn->index.pw);
        bool x_ready = work.mix(gpu, layer.before, work.draft, b, true, need_mixed);
        layer.full_attn->run_batch(gpu, work.params, work.batch_slots, 10, -1, b, max_end, work.mixed,
                                   work.block, work.raw, work.key, work.value, work.qk, work.inner,
                                   work.scores, work.selected, work.partial, work.xp, work.gsum, x_ready);
        work.inject_experts(gpu, work.draft, b, layer.after, layer.moe, false, false);
        return work.mix(gpu, mixer, work.draft, b, false, b > work.batch_strip);
    }

    void predict(Device &gpu, const Work &work, Matrix words, Matrix head, int end, bool recursive,
                 int base, bool sampled, const int *step_ptr = nullptr) const {
        embedding<<<dim3(Hidden / 256, 1), 256, 0, gpu.stream>>>(words, work.tokens, work.embedding,
                                                                 nullptr);
        bool x_ready = false;
        if (fc_emb.pw && fc_hidden.pw && layer.before.fast_ready(true)) {
            rms_hidden_pack<<<1, 256, 0, gpu.stream>>>(work.embedding, norm_emb, work.xp, work.gsum);
            linear(gpu, fc_emb, work.mixed, work.block, 1, work.xp, work.gsum, true);
            mtp_prior_pack<<<1, 256, 0, gpu.stream>>>(work.params, work.streams, work.draft, norm_hidden,
                                                      recursive, step_ptr, work.xp, work.gsum);
            linear(gpu, fc_hidden, work.norm, work.draft, 4, work.xp, work.gsum, true);
            x_ready = layer.before.mtp_add_and_mix(gpu, work.draft, work.block, work.norm, work.mixed,
                                                   work.gain, work.split_part, work.xp, work.gsum,
                                                   work.xp_alt, work.gsum_alt);
        } else {
            pair(gpu, work, 1, false, recursive, step_ptr);
            x_ready = work.mix(gpu, layer.before, work.draft, 1);
        }
        bool split8 = work.attn(gpu, *layer.full_attn, 10, -1, 1, end, false, x_ready,
                                layer.after.fast_ready(true));
        bool defer_final = mixer.fast_ready(false);
        work.inject_experts(gpu, work.draft, 1, layer.after, layer.moe, split8, defer_final);
        bool need_mixed = base != 0;
        bool head_ready = defer_final
                              ? work.merge_mix(gpu, mixer, work.draft, 1, false, need_mixed)
                              : work.mix(gpu, mixer, work.draft, 1, false, need_mixed);
        int blocks = base ? (base + HistoryTokens) / 256 : VocabBlocks;
        if (base) {
            if (head.pw && head.bits == 4) {
                if (!head_ready) {
                    prepare_x_k16<<<Hidden / 64, 128, 0, gpu.stream>>>(work.mixed, work.xp, work.gsum,
                                                                       Hidden, 1);
                }
                launch_pdl(base / 16, 128, gpu.stream, gemv_k16<4, 4, false>, head,
                           (const uint4 *)work.xp, (const float4 *)work.gsum, work.logits, 1, base);
                draft_tail_projection<<<HistoryTokens / 8, 256, 0, gpu.stream>>>(
                    head, work.mixed, work.candidates, base, base + HistoryTokens, work.logits);
            } else {
                draft_projection<<<(base + HistoryTokens) / 8, 256, 0, gpu.stream>>>(
                    head, work.mixed, work.candidates, base, work.logits);
            }
        } else {
            linear(gpu, head, work.mixed, work.logits, 1, work.xp, work.gsum, head_ready, true);
        }
        if (sampled)
            return;
        launch_pdl(blocks, 256, gpu.stream, local_best_mass, (const float *)work.logits, work.winners,
                   work.mass);
        launch_pdl(1, 256, gpu.stream, global_best_mass, (const Winner *)work.winners,
                   (const float *)work.mass, work.winner_ids, work.mass, blocks);
    }

    // 批量树草拟：支持非连续 8K 稀疏词表页（num_pages > 0）并行推进 n 个同层候选节点并直接在图内输出 Top-K。
    void predict_tree(Device &gpu, const Work &work, Matrix words, Matrix head, int n, int end,
                      int num_pages) const {
        embedding<<<dim3(Hidden / 256, n), 256, 0, gpu.stream>>>(words, work.tokens, work.embedding,
                                                                 nullptr);
        bool x_ready = false;
        if (fc_emb.pw && fc_hidden.pw && layer.before.fast_ready(true)) {
            rms_hidden_pack<<<n, 256, 0, gpu.stream>>>(work.embedding, norm_emb, work.xp, work.gsum);
            linear(gpu, fc_emb, work.mixed, work.block, n, work.xp, work.gsum, true);
            mtp_prior_tree<<<n, 256, 0, gpu.stream>>>(work.params, work.mtp_hidden, work.norm, norm_hidden);
            for (int off = 0; off < n; off += 2) {
                int rows = std::min(2, n - off);
                linear(gpu, fc_hidden, work.norm + off * Width, work.draft + off * Width, rows * 4, work.xp,
                       work.gsum);
            }
            x_ready = layer.before.mtp_add_and_mix(gpu, work.draft, work.block, work.norm, work.mixed,
                                                   work.gain, work.split_part, work.xp, work.gsum,
                                                   work.xp_alt, work.gsum_alt, n);
        } else {
            rms<<<n, 256, 0, gpu.stream>>>(work.embedding, norm_emb, work.mixed, Hidden, 1);
            mtp_prior_tree<<<n, 256, 0, gpu.stream>>>(work.params, work.mtp_hidden, work.norm, norm_hidden);
            linear(gpu, fc_emb, work.mixed, work.block, n, work.xp, work.gsum);
            for (int off = 0; off < n; off += 2) {
                int rows = std::min(2, n - off);
                linear(gpu, fc_hidden, work.norm + off * Width, work.draft + off * Width, rows * 4, work.xp,
                       work.gsum);
            }
            mtp_add<<<n * Width / 256, 256, 0, gpu.stream>>>(work.draft, work.block);
            x_ready = work.mix(gpu, layer.before, work.draft, n);
        }
        bool split8 = work.attn(gpu, *layer.full_attn, 10, 0, n, end, false, x_ready,
                                layer.after.fast_ready(true), true);
        bool defer_final = mixer.fast_ready(false);
        work.inject_experts(gpu, work.draft, n, layer.after, layer.moe, split8, defer_final);
        bool need_mixed = num_pages > 0;
        bool head_ready = defer_final
                              ? work.merge_mix(gpu, mixer, work.draft, n, false, need_mixed)
                              : work.mix(gpu, mixer, work.draft, n, false, need_mixed);
        int base = num_pages * 8192;
        int active = base ? base + DraftTail : Vocab;
        if (base && head.pw && head.bits == 4) {
            if (!head_ready) {
                prepare_x_k16<<<Hidden / 64, 128, 0, gpu.stream>>>(work.mixed, work.xp, work.gsum, Hidden,
                                                                   n);
            }
            launch_pdl(base / 16, 128, gpu.stream, gemv_k16_pages<4, 4, true>, (const Params *)work.params,
                       head, (const uint4 *)work.xp, (const float4 *)work.gsum, work.logits, n, base,
                       active);
            draft_tail_projection<<<dim3(DraftTail / 8, n), 256, 0, gpu.stream>>>(
                head, work.mixed, work.candidates, base, active, work.logits);
        } else {
            active = Vocab;
            linear(gpu, head, work.mixed, work.logits, n, work.xp, work.gsum, head_ready, true);
        }
        work.topk_params(gpu, n, active);
        save_mtp_hidden<<<dim3(Width / 256, n), 256, 0, gpu.stream>>>(work.params, work.draft,
                                                                      work.mtp_hidden);
    }
};

struct Network {
    Matrix words, head;
    Ple ple;
    Mixer mixer;
    std::vector<Layer> layers;
    std::unique_ptr<Mtp> mtp;
    Buffer full_ik;

    Network(Weights &w, bool use_mtp)
        : words(w.matrix("model.language_model.embed_tokens", Vocab, Hidden, 1, false, false)),
          head(w.matrix("lm_head", Vocab, Hidden, 1, false, true, true)),
          ple(w, "model.language_model.layers.1.ple"),
          mixer(w, "model.language_model.hyper_connection_mixer", false),
          full_ik(10 * sizeof(const bf16 *)) {
        const bf16 *iks[10] = {};
        int full = 0;
        for (int i = 0; i < Layers; i++) {
            layers.emplace_back(w, "model.language_model.layers." + std::to_string(i), i % 4 == 3);
            if (layers.back().full_attn)
                iks[full++] = layers.back().full_attn->ik;
        }
        check(cudaMemcpy(full_ik.ptr, iks, sizeof(iks), cudaMemcpyHostToDevice));
        if (use_mtp)
            mtp = std::make_unique<Mtp>(w);
        check(cudaStreamSynchronize(nullptr));
        w.release_packed();
    }

    void forward(Device &gpu, const Work &w, int n, int end, int rows, bool trace,
                 const std::vector<VisualRange> &images, bool tree = false) const {
        embedding<<<dim3(Hidden / 256, n), 256, 0, gpu.stream>>>(words, w.tokens, w.embedding, w.streams);
        for (auto &image : images) {
            int first = std::max(end - n, image.start);
            int last = std::min(end, image.start + int(image.features->bytes / (sizeof(bf16) * Hidden)));
            if (first >= last)
                continue;
            int row = first - (end - n);
            auto *data = image.features->as<bf16>() + (first - image.start) * Hidden;
            replace_visual<<<(last - first) * Hidden / 256, 256, 0, gpu.stream>>>(
                data, w.embedding + row * Hidden, w.streams + row * Width);
        }
        if (tree) {
            check(cudaMemcpyAsync(w.tree_emb, w.embedding, size_t(n) * Hidden * sizeof(float),
                                  cudaMemcpyDeviceToDevice, gpu.stream));
        }
        int full = 0, gdn = 0;
        bool deferred_merge = false;
        for (int i = 0; i < Layers; i++) {
            auto &l = layers[i];
            if (i == 1) {
                ple.apply(gpu, w.params, w.ple, n, w.streams, w.mixed, w.raw, w.norm, w.block, w.extra,
                          w.xp, w.gsum, tree);
            }
            bool x_ready = deferred_merge ? w.merge_mix(gpu, l.before, w.streams, n)
                                          : w.mix(gpu, l.before, w.streams, n);
            bool split8 = false;
            if (l.linear_attn) {
                split8 = l.linear_attn->run(gpu, w.params, gdn++, n, w.mixed, w.block, w.raw, w.extra,
                                            w.inner, w.key, w.value, w.split_part, w.xp, w.gsum, x_ready,
                                            l.after.fast_ready(true), tree);
            } else {
                split8 = w.attn(gpu, *l.full_attn, full++, 0, n, end, false, x_ready,
                                l.after.fast_ready(true), tree);
            }
            bool next_defer =
                (i >= 1 && n <= DraftWidth &&
                 ((i + 1 < Layers && layers[i + 1].before.fast_ready(true)) ||
                  (i + 1 == Layers && !mtp && !tree && rows == n && mixer.fast_ready(false))));
            w.inject_experts(gpu, w.streams, n, l.after, l.moe, split8, next_defer);
            deferred_merge = next_defer;
            if (trace)
                check(cudaMemcpyAsync(w.trace + i * n * 8, w.indices, n * 8 * sizeof(u32),
                                      cudaMemcpyDeviceToDevice, gpu.stream));
        }
        if (tree) {
            check(cudaMemcpyAsync(w.tree_streams, w.streams, size_t(n) * Width * sizeof(float),
                                  cudaMemcpyDeviceToDevice, gpu.stream));
        } else if (mtp) {
            mtp->extend(gpu, w, n, end);
        }
        if (rows) {
            bool head_ready = deferred_merge
                                  ? w.merge_mix(gpu, mixer, w.streams, rows, false, false)
                                  : w.mix(gpu, mixer, w.streams + (n - rows) * Width, rows, false, false);
            linear(gpu, head, w.mixed, w.logits, rows, w.xp, w.gsum, head_ready, true);
        }
    }

    // 并发异构批次主干前向（40 层 + MTP 同步 + 最终 Mixer），由调用方按 L2 热条带完成 lm_head 与提取。
    bool forward_batch_trunk(Device &gpu, const Work &w, int b, int max_end) const {
        embedding<<<dim3(Hidden / 256, b), 256, 0, gpu.stream>>>(words, w.tokens, w.embedding, w.streams);
        int full = 0, gdn = 0;
        bool deferred_merge = false;
        for (int i = 0; i < Layers; ++i) {
            auto &l = layers[i];
            if (i == 1) {
                ple.apply_batch(gpu, w.batch_slots, w.ple, b, w.streams, w.mixed, w.raw, w.norm, w.block,
                                w.extra, w.xp, w.gsum);
            }
            bool need_mixed = l.linear_attn
                                  ? !(l.linear_attn->qkv.pw && l.linear_attn->z.pw &&
                                      l.linear_attn->a.pw && l.linear_attn->b.pw)
                                  : !(l.full_attn->q.pw && l.full_attn->k.pw && l.full_attn->v.pw &&
                                      l.full_attn->index.pw);
            bool x_ready = deferred_merge ? w.merge_mix(gpu, l.before, w.streams, b, true, need_mixed)
                                          : w.mix(gpu, l.before, w.streams, b, true, need_mixed);
            if (l.linear_attn) {
                l.linear_attn->run_batch(gpu, w.batch_slots, gdn++, b, w.mixed, w.block, w.raw, w.extra,
                                         w.inner, w.key, w.value, w.xp, w.gsum, x_ready);
            } else {
                l.full_attn->run_batch(gpu, w.params, w.batch_slots, full++, 0, b, max_end, w.mixed,
                                       w.block, w.raw, w.key, w.value, w.qk, w.inner, w.scores, w.selected,
                                       w.partial, w.xp, w.gsum, x_ready);
            }
            bool next_defer =
                (i >= 1 && b <= DraftWidth && i + 1 < Layers && layers[i + 1].before.fast_ready(true));
            w.inject_experts(gpu, w.streams, b, l.after, l.moe, false, next_defer);
            deferred_merge = next_defer;
        }
        if (mtp)
            mtp->extend_batch(gpu, w, b, max_end);
        return w.mix(gpu, mixer, w.streams, b, false, b > w.batch_strip || !head.pw);
    }

    // 并发中小批次（B = 2..16）批内 1 步投机验证主干（2*b 行 [anchor, draft]），同时保留接受 anchor 后的 GDN 中间态快照。
    bool forward_batch_pair_trunk(Device &gpu, const Work &w, int b, int max_end,
                                  float *backup_after0) const {
        int n = b * 2;
        embedding<<<dim3(Hidden / 256, n), 256, 0, gpu.stream>>>(words, w.tokens, w.embedding, w.streams);
        int full = 0, gdn = 0;
        bool deferred_merge = false;
        for (int i = 0; i < Layers; ++i) {
            auto &l = layers[i];
            if (i == 1) {
                ple.apply_batch(gpu, w.batch_slots, w.ple, n, w.streams, w.mixed, w.raw, w.norm, w.block,
                                w.extra, w.xp, w.gsum);
            }
            bool need_mixed = l.linear_attn
                                  ? !(l.linear_attn->qkv.pw && l.linear_attn->z.pw &&
                                      l.linear_attn->a.pw && l.linear_attn->b.pw)
                                  : !(l.full_attn->q.pw && l.full_attn->k.pw && l.full_attn->v.pw &&
                                      l.full_attn->index.pw);
            bool x_ready = deferred_merge ? w.merge_mix(gpu, l.before, w.streams, n, true, need_mixed)
                                          : w.mix(gpu, l.before, w.streams, n, true, need_mixed);
            if (l.linear_attn) {
                l.linear_attn->run_batch_pair(gpu, w.batch_slots, gdn++, b, w.mixed, w.block, w.raw, w.extra,
                                              w.inner, w.key, w.value, backup_after0, w.xp, w.gsum, x_ready);
            } else {
                l.full_attn->run_batch(gpu, w.params, w.batch_slots, full++, 0, n, max_end, w.mixed,
                                       w.block, w.raw, w.key, w.value, w.qk, w.inner, w.scores, w.selected,
                                       w.partial, w.xp, w.gsum, x_ready);
            }
            bool next_defer =
                (i >= 1 && n <= DraftWidth && i + 1 < Layers && layers[i + 1].before.fast_ready(true));
            w.inject_experts(gpu, w.streams, n, l.after, l.moe, false, next_defer);
            deferred_merge = next_defer;
        }
        if (mtp)
            mtp->extend_batch(gpu, w, n, max_end, true);
        return w.mix(gpu, mixer, w.streams, n, false, n > w.batch_strip || !head.pw);
    }

    // 双流并行入图树提交：aux 流执行 KV/压缩/卷积/30 层 L2 Delta 重放，主流并行执行 MTP 缓存续写。
    void commit_tree(Device &gpu, const Work &w, int len, int end_cap) const {
        check(cudaEventRecord(gpu.ev1.value, gpu.stream));
        check(cudaStreamWaitEvent(gpu.aux, gpu.ev1.value, 0));
        commit_tree_kv<<<dim3(len, 10), 256, 0, gpu.aux>>>(w.params);
        commit_tree_compress_all<<<dim3(len, 10), 128, 0, gpu.aux>>>(w.params,
                                                                     full_ik.as<const bf16 *>());
        commit_tree_conv<<<dim3(Width / 256, (LinearLayers + 1) * len), 256, 0, gpu.aux>>>(w.params, len);
        commit_delta_replay<<<dim3(1024, LinearLayers), 128, 0, gpu.aux>>>(w.params, len);
        if (mtp) {
            gather_tree_mtp<<<dim3(Width / 256, len), 256, 0, gpu.stream>>>(w.params, w.streams,
                                                                            w.embedding);
            mtp->extend(gpu, w, len, end_cap);
        }
        check(cudaEventRecord(gpu.ev2.value, gpu.aux));
        check(cudaStreamWaitEvent(gpu.stream, gpu.ev2.value, 0));
    }
};
}
