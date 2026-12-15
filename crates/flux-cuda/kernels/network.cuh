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

struct Work {
    std::vector<std::unique_ptr<Buffer>> buffers;
    template <typename T = float> T *alloc(size_t count) {
        buffers.push_back(std::make_unique<Buffer>(count * sizeof(T)));
        return buffers.back()->as<T>();
    }

    Params *params;
    u32 *tokens, *indices, *selected, *winner_ids, *trace, *candidates;
    uint8_t *ple;
    float *streams, *embedding, *norm, *low, *gates, *mixed, *gain, *block;
    float *raw, *extra, *inner, *key, *value, *qk, *scores, *routed, *probs;
    float *draft, *logits, *mass, *partial;
    Winner *winners;
    Winner *top_a, *top_b;
    Groups groups;

    Work(int n, int limit)
        : params(alloc<Params>(1)), tokens(alloc<u32>(n)), indices(alloc<u32>(n * 8)),
          selected(alloc<u32>(n * MaxGroups)), winner_ids(alloc<u32>(n)),
          trace(alloc<u32>(Layers * n * 8)), candidates(alloc<u32>(HistoryTokens)),
          ple(alloc<uint8_t>(n * 1280)), streams(alloc(n * Width)), embedding(alloc(n * Hidden)),
          norm(alloc(n * Width)), low(alloc(n * 256)), gates(alloc(n * Width)), mixed(alloc(n * Hidden)),
          gain(alloc(n * 4)), block(alloc(n * Hidden)), raw(alloc(n * Width)), extra(alloc(n * Width)),
          inner(alloc(n * 4096)), key(alloc(n * 512)), value(alloc(n * 512)), qk(alloc(n * 640)),
          scores(alloc(size_t(n) * ((limit + 3) / 4))), routed(alloc(n * 8 * Hidden)),
          probs(alloc(n * 8)), draft(alloc(n * Width)), logits(alloc(size_t(n) * Vocab)),
          mass(alloc(VocabBlocks)), partial(alloc(DraftWidth * 16 * Parts * PartSize)),
          winners(alloc<Winner>(n * VocabBlocks)),
          top_a(alloc<Winner>(DraftWidth * ((Vocab + TopTile - 1) / TopTile) * MaxTop)),
          top_b(alloc<Winner>(DraftWidth * ((Vocab + TopTile - 1) / TopTile) * MaxTop)),
          groups{alloc<u32>(256), alloc<u32>(256 * n), alloc<ExpertTile>(n + 256), alloc<u32>(1)} {}

    void mix(Device &gpu, const Mixer &mixer, const float *input, int n, bool residual = true) const {
        mixer.mix(gpu, input, n, norm, low, gates, mixed, residual ? gain : nullptr);
    }
    void attn(Device &gpu, const Attention &attn, int i, int shift, int n, int end,
              bool kv_only = false) const {
        attn.run(gpu, params, i, shift, n, end, mixed, kv_only ? nullptr : block, raw, key, value, qk,
                 inner, scores, selected, partial);
    }
    void add(Device &gpu, float *x, int n) const {
        inject<<<dim3(Hidden / 256, n * 4), 256, 0, gpu.stream>>>(x, block, gain);
    }
    void experts(Device &gpu, float *x, int n, const Mixer &mixer, const Moe &moe) const {
        mix(gpu, mixer, x, n);
        moe.run(gpu, n, mixed, block, low, indices, probs, inner, routed, key, value, qk, groups, x,
                gain);
    }
    void greedy(Device &gpu, int rows, u32 a = UINT32_MAX, u32 b = UINT32_MAX,
                int blocks = VocabBlocks) const {
        local_best<<<dim3(blocks, rows), 256, 0, gpu.stream>>>(logits, winners, a, b);
        global_best<<<rows, 256, 0, gpu.stream>>>(winners, winner_ids, blocks);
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

__global__ void mtp_prior(const Params *p, const float *x, float *out, const bf16 *weight, bool initial,
                          bool recursive) {
    int row = blockIdx.x;
    const float *previous;
    if (recursive)
        previous = x;
    else if (row == 0 && !initial)
        previous = p->state->previous[(p->position - 1) % DraftWidth];
    else
        previous = x + (row - int(!initial)) * Width;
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

// 仅为 MTP 提议候选。主模型的输出层、采样和验证始终遍历完整词表。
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

    void pair(Device &gpu, const Work &work, int n, bool initial, bool recursive) const {
        rms<<<n, 256, 0, gpu.stream>>>(work.embedding + initial * Hidden, norm_emb, work.mixed, Hidden,
                                       1);
        mtp_prior<<<n, 256, 0, gpu.stream>>>(work.params, recursive ? work.draft : work.streams,
                                             work.norm, norm_hidden, initial, recursive);
        linear(gpu, fc_emb, work.mixed, work.block, n);
        linear(gpu, fc_hidden, work.norm, work.draft, n * 4);
        mtp_add<<<n * Width / 256, 256, 0, gpu.stream>>>(work.draft, work.block);
    }

    void extend(Device &gpu, const Work &work, int n, int end) const {
        bool initial = n == end;
        int rows = n - int(initial);
        if (rows) {
            pair(gpu, work, rows, initial, false);
            work.mix(gpu, layer.before, work.draft, rows, false);
            work.attn(gpu, *layer.full_attn, 10, initial ? 0 : -1, rows, end - 1, true);
        }
        int keep = std::min(n, DraftWidth);
        remember<<<dim3(Width / 256, keep), 256, 0, gpu.stream>>>(work.params, work.streams, n - keep);
    }

    void predict(Device &gpu, const Work &work, Matrix words, Matrix head, int end, bool recursive,
                 int base, bool sampled) const {
        embedding<<<dim3(Hidden / 256, 1), 256, 0, gpu.stream>>>(words, work.tokens, work.embedding,
                                                                 nullptr);
        pair(gpu, work, 1, false, recursive);
        work.mix(gpu, layer.before, work.draft, 1);
        work.attn(gpu, *layer.full_attn, 10, -1, 1, end);
        work.add(gpu, work.draft, 1);
        work.experts(gpu, work.draft, 1, layer.after, layer.moe);
        work.mix(gpu, mixer, work.draft, 1, false);
        int blocks = base ? (base + HistoryTokens) / 256 : VocabBlocks;
        if (base) {
            draft_projection<<<(base + HistoryTokens) / 8, 256, 0, gpu.stream>>>(
                head, work.mixed, work.candidates, base, work.logits);
        } else {
            linear(gpu, head, work.mixed, work.logits, 1);
        }
        if (sampled)
            return;
        work.greedy(gpu, 1, UINT32_MAX, UINT32_MAX, blocks);
        probability<<<blocks, 256, 0, gpu.stream>>>(work.logits, work.winner_ids, work.mass);
        final_probability<<<1, 256, 0, gpu.stream>>>(work.mass, blocks);
    }
};

struct Network {
    Matrix words, head;
    Ple ple;
    Mixer mixer;
    std::vector<Layer> layers;
    std::unique_ptr<Mtp> mtp;

    Network(Weights &w, bool use_mtp)
        : words(w.matrix("model.language_model.embed_tokens", Vocab, Hidden, 1, false)),
          head(w.matrix("lm_head", Vocab, Hidden, 1, false)), ple(w, "model.language_model.layers.1.ple"),
          mixer(w, "model.language_model.hyper_connection_mixer", false) {
        for (int i = 0; i < Layers; i++) {
            layers.emplace_back(w, "model.language_model.layers." + std::to_string(i), i % 4 == 3);
        }
        if (use_mtp)
            mtp = std::make_unique<Mtp>(w);
        check(cudaStreamSynchronize(nullptr));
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
        for (int i = 0; i < Layers; i++) {
            auto &l = layers[i];
            if (i == 1) {
                ple.apply(gpu, w.params, w.ple, n, w.streams, w.mixed, w.raw, w.norm, w.block, w.extra);
            }
            w.mix(gpu, l.before, w.streams, n);
            if (l.linear_attn) {
                l.linear_attn->run(gpu, w.params, gdn++, n, w.mixed, w.block, w.raw, w.extra, w.inner,
                                   w.key, w.value);
            } else {
                w.attn(gpu, *l.full_attn, full++, 0, n, end);
            }
            w.add(gpu, w.streams, n);
            w.experts(gpu, w.streams, n, l.after, l.moe);
            if (trace)
                check(cudaMemcpyAsync(w.trace + i * n * 8, w.indices, n * 8 * sizeof(u32),
                                      cudaMemcpyDeviceToDevice, gpu.stream));
        }
        if (mtp)
            mtp->extend(gpu, w, n, end);
        if (rows) {
            w.mix(gpu, mixer, w.streams + (n - rows) * Width, rows, false);
            linear(gpu, head, w.mixed, w.logits, rows);
        }
    }
};
}
