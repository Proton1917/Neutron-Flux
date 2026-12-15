#pragma once
#include "attention.cuh"
#include "moe.cuh"
#include "recurrent.cuh"

namespace flux {
constexpr int VocabPage = 32768;
constexpr int HistoryTokens = 4096;
constexpr int VocabPages = (Vocab + VocabPage - 1) / VocabPage;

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

    Params *params;
    DraftState *draft_state;
    u32 *tokens, *indices, *selected, *winner_ids, *trace, *candidates;
    uint8_t *ple;
    float *streams, *embedding, *norm, *low, *gates, *mixed, *gain, *block;
    float *raw, *extra, *inner, *key, *value, *qk, *scores, *routed, *probs;
    float *draft, *logits, *mass, *partial, *split_part;
    uint4 *xp, *xp_alt;
    float4 *gsum, *gsum_alt;
    Winner *winners;
    Winner *top_a, *top_b;
    Groups groups;

    Work(int n, int limit)
        : params(alloc<Params>(1)), draft_state(alloc<DraftState>(1)), tokens(alloc<u32>(n)),
          indices(alloc<u32>(n * 8)), selected(alloc<u32>(n * MaxGroups)), winner_ids(alloc<u32>(n)),
          trace(alloc<u32>(Layers * n * 8)), candidates(alloc<u32>(HistoryTokens)),
          ple(alloc<uint8_t>(n * 1280)), streams(alloc(n * Width)), embedding(alloc(n * Hidden)),
          norm(alloc(n * Width)), low(alloc(n * 256)), gates(alloc(n * Width)), mixed(alloc(n * Hidden)),
          gain(alloc(n * 4)), block(alloc(n * Hidden)), raw(alloc(n * Width)), extra(alloc(n * Width)),
          inner(alloc(n * 4096)), key(alloc(n * 512)), value(alloc(n * 512)), qk(alloc(n * 640)),
          scores(alloc(size_t(n) * ((limit + 3) / 4))), routed(alloc(n * 8 * Hidden)),
          probs(alloc(n * 8)), draft(alloc(n * Width)), logits(alloc(size_t(n) * Vocab)),
          mass(alloc(VocabBlocks)), partial(alloc(DraftWidth * 16 * Parts * PartSize)),
          split_part(alloc(16 * DraftWidth * Hidden)), xp(alloc<uint4>((Width / 64) * 4 * 32)),
          xp_alt(alloc<uint4>((256 / 64) * 4 * 32)), gsum(alloc<float4>((Width / 64) * DraftWidth)),
          gsum_alt(alloc<float4>((256 / 64) * DraftWidth)), winners(alloc<Winner>(n * VocabBlocks)),
          top_a(alloc<Winner>(DraftWidth * ((Vocab + TopTile - 1) / TopTile) * MaxTop)),
          top_b(alloc<Winner>(DraftWidth * ((Vocab + TopTile - 1) / TopTile) * MaxTop)),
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
              bool x_ready = false, bool allow_split8 = false) const {
        return attn.run(gpu, params, i, shift, n, end, mixed, kv_only ? nullptr : block, raw, key, value,
                        qk, inner, scores, selected, partial, split_part, xp, gsum, x_ready, allow_split8);
    }
    void add(Device &gpu, float *x, int n) const {
        inject<<<dim3(Hidden / 256, n * 4), 256, 0, gpu.stream>>>(x, block, gain);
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
    void topk(Device &gpu, int rows, int cols, int k, Winner *host, u32 a = UINT32_MAX,
              u32 b = UINT32_MAX) const {
        require(rows <= DraftWidth && k > 0 && k <= MaxTop, "CUDA Top-K 缓冲区范围有误");
        Winner *input = nullptr;
        for (;;) {
            int blocks = (cols + TopTile - 1) / TopTile;
            Winner *output = input == top_a ? top_b : top_a;
            top_candidates<<<dim3(blocks, rows), 256, 0, gpu.stream>>>(logits, input, cols, k, a, b,
                                                                       output);
            if (blocks == 1) {
                gpu.read(host, output, rows * k * sizeof(Winner));
                return;
            }
            cols = blocks * k;
            input = output;
        }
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
                                      float *logits) {
    int j = blockIdx.x * 8 + threadIdx.x / 32;
    u32 id = candidates[j];
    float score = id < Vocab ? dot<4>(head, id, x) : -INFINITY;
    if (!(threadIdx.x & 31))
        logits[base + j] = score;
}

__global__ void draft_projection(Matrix head, const float *x, const u32 *candidates, int base,
                                 float *logits) {
    int i = blockIdx.x * 8 + threadIdx.x / 32;
    u32 id = i < base ? u32(i) : candidates[i - base];
    float score = id < Vocab ? dot<4>(head, id, x) : -INFINITY;
    if (!(threadIdx.x & 31))
        logits[i] = score;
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
        linear(gpu, fc_hidden, work.norm, work.draft, n * 4, work.xp, work.gsum);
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
                    head, work.mixed, work.candidates, base, work.logits);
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
};

struct Network {
    Matrix words, head;
    Ple ple;
    Mixer mixer;
    std::vector<Layer> layers;
    std::unique_ptr<Mtp> mtp;

    Network(Weights &w, bool use_mtp)
        : words(w.matrix("model.language_model.embed_tokens", Vocab, Hidden, 1, false, false)),
          head(w.matrix("lm_head", Vocab, Hidden, 1, false, true, true)),
          ple(w, "model.language_model.layers.1.ple"),
          mixer(w, "model.language_model.hyper_connection_mixer", false) {
        for (int i = 0; i < Layers; i++) {
            layers.emplace_back(w, "model.language_model.layers." + std::to_string(i), i % 4 == 3);
        }
        if (use_mtp)
            mtp = std::make_unique<Mtp>(w);
        check(cudaStreamSynchronize(nullptr));
        w.release_packed();
    }

    void forward(Device &gpu, const Work &w, int n, int end, int rows, bool trace,
                 const std::vector<VisualRange> &images) const {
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
        int full = 0, gdn = 0;
        bool deferred_merge = false;
        for (int i = 0; i < Layers; i++) {
            auto &l = layers[i];
            if (i == 1) {
                ple.apply(gpu, w.params, w.ple, n, w.streams, w.mixed, w.raw, w.norm, w.block, w.extra,
                          w.xp, w.gsum);
            }
            bool x_ready = deferred_merge ? w.merge_mix(gpu, l.before, w.streams, n)
                                          : w.mix(gpu, l.before, w.streams, n);
            bool split8 = false;
            if (l.linear_attn) {
                split8 = l.linear_attn->run(gpu, w.params, gdn++, n, w.mixed, w.block, w.raw, w.extra,
                                            w.inner, w.key, w.value, w.split_part, w.xp, w.gsum, x_ready,
                                            l.after.fast_ready(true));
            } else {
                split8 = w.attn(gpu, *l.full_attn, full++, 0, n, end, false, x_ready,
                                l.after.fast_ready(true));
            }
            bool next_defer =
                (i >= 1 && n <= DraftWidth &&
                 ((i + 1 < Layers && layers[i + 1].before.fast_ready(true)) ||
                  (i + 1 == Layers && !mtp && rows == n && mixer.fast_ready(false))));
            w.inject_experts(gpu, w.streams, n, l.after, l.moe, split8, next_defer);
            deferred_merge = next_defer;
            if (trace)
                check(cudaMemcpyAsync(w.trace + i * n * 8, w.indices, n * 8 * sizeof(u32),
                                      cudaMemcpyDeviceToDevice, gpu.stream));
        }
        if (mtp)
            mtp->extend(gpu, w, n, end);
        if (rows) {
            bool head_ready = deferred_merge
                                  ? w.merge_mix(gpu, mixer, w.streams, rows, false, false)
                                  : w.mix(gpu, mixer, w.streams + (n - rows) * Width, rows, false, false);
            linear(gpu, head, w.mixed, w.logits, rows, w.xp, w.gsum, head_ready, true);
        }
    }
};
}
