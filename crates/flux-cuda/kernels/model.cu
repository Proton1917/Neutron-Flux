#include "network.cuh"
#include "vision.cuh"
#include <array>
#include <bitset>

namespace flux {
// CUDA Graph 只捕获固定尺寸的计算。会话地址、位置和页表在每次提交前更新。
struct Graph {
    cudaGraphExec_t exec = nullptr;
    ~Graph() {
        if (exec)
            cudaGraphExecDestroy(exec);
    }

    template <typename Run> void submit(Device &gpu, Run run) {
        if (!exec) {
            cudaGraph_t graph = nullptr;
            check(cudaStreamBeginCapture(gpu.stream, cudaStreamCaptureModeThreadLocal));
            try {
                run();
                check(cudaGetLastError());
            } catch (...) {
                cudaStreamEndCapture(gpu.stream, &graph);
                if (graph)
                    cudaGraphDestroy(graph);
                throw;
            }
            check(cudaStreamEndCapture(gpu.stream, &graph));
            auto status = cudaGraphInstantiate(&exec, graph, 0);
            cudaGraphDestroy(graph);
            check(status);
        }
        check(cudaGraphLaunch(exec, gpu.stream));
    }
};

struct Engine {
    int context, batch, full;
    Device gpu;
    Weights weights;
    Work work;
    std::unique_ptr<Network> net;
    std::unique_ptr<Vision> vision;
    Graph target[2][DraftWidth + 1], draft[2][2][VocabPages][2];

    Engine(size_t limit, size_t chunk, bool mtp)
        : context(int(limit)), batch(std::max(int(chunk), DraftWidth)), full(mtp ? 11 : 10),
          work(batch, context) {}

    void prepare(Session &s, int pos, int n, bool verify) {
        require(context == s.context && full == s.full, "CUDA 会话与模型状态有差异");
        s.prepare(gpu, pos, n);
        if (verify && !s.checkpoints) {
            s.checkpoints = std::make_unique<Buffer>(sizeof(State::recurrent) * (DraftWidth - 1));
        }
        Params args{s.state.as<State>(),
                    s.table.as<KvPage *>(),
                    verify ? s.checkpoints->as<float>() : nullptr,
                    pos,
                    s.coordinates ? s.coordinates->as<u32>() : nullptr,
                    s.grid_end,
                    s.delta};
        gpu.upload(work.params, &args, sizeof(args));
    }

    double forward(Session &state, int pos, const u32 *tokens, const uint8_t *ple, int n, int rows,
                   float *logits, u32 *greedy, u32 mask0, u32 mask1, Winner *selected, int k, bool verify,
                   u32 *routes) {
        require(n > 0 && n <= batch && rows <= n && (!verify || n <= DraftWidth), "CUDA 批次超过工作区");
        prepare(state, pos, n, verify);
        gpu.start();
        gpu.upload(work.tokens, tokens, n * sizeof(u32));
        gpu.upload(work.ple, ple, n * 1280);
        int end = pos + n;
        bool sparse = end > PageTokens;
        if (pos && n <= DraftWidth && rows == n && !routes && state.images.empty()) {
            // 长上下文图按容量分配分数行跨度，实际组数在设备端随当前位置变化。
            target[sparse][n].submit(gpu, [&] {
                net->forward(gpu, work, n, sparse ? context : PageTokens, rows, false, state.images);
            });
        } else {
            net->forward(gpu, work, n, end, rows, routes != nullptr, state.images);
        }
        if (greedy) {
            work.greedy(gpu, rows, mask0, mask1);
            gpu.read(greedy, work.winner_ids, rows * sizeof(u32));
        } else if (k) {
            work.topk(gpu, rows, Vocab, k, selected, mask0, mask1);
        } else if (logits) {
            gpu.read(logits, work.logits, size_t(rows) * Vocab * sizeof(float));
        }
        if (routes)
            gpu.read(routes, work.trace, Layers * n * 8 * sizeof(u32));
        double elapsed = gpu.finish();
        if (end >= state.grid_end)
            state.images.clear();
        if (greedy) {
            for (int i = 0; i < rows; i++)
                require(greedy[i] < Vocab, "CUDA 输出缺少有限的 logits");
        }
        return elapsed;
    }

    double propose(Session &state, int pos, const u32 *history, u32 anchor, int depth, bool high,
                   float temperature, float top_p, int k, const float *uniforms, Winner *candidates,
                   u32 *ids, size_t *count) {
        require(net->mtp && depth > 0 && depth < DraftWidth && pos > 0, "MTP 预测长度有误");
        prepare(state, pos, depth, false);
        // 以最近 64 个词元的分布选择连续的 BPE 词表范围，再补上近期出现的范围外词元。
        int span = std::min(pos, 64), pages = 0;
        if (net->head.bits == 4) {
            int histogram[VocabPages] = {};
            for (int j = pos - span; j < pos; ++j)
                ++histogram[history[j] / VocabPage];
            for (int i = 0, covered = 0; i < VocabPages - 1; ++i) {
                covered += histogram[i];
                if ((i == 0 && covered * 4 >= span * 3) || covered * 10 >= span * 9) {
                    pages = i + 1;
                    break;
                }
            }
        }
        u32 base = pages * VocabPage;
        int active = base ? base + HistoryTokens : Vocab;
        std::array<u32, HistoryTokens> tail;
        if (base) {
            tail.fill(UINT32_MAX);
            std::bitset<Vocab> seen;
            int n = 0;
            for (int j = pos; j >= std::max(0, pos - HistoryTokens + 1); --j) {
                u32 token = j == pos ? anchor : history[j];
                if (token >= base && !seen[token]) {
                    seen[token] = true;
                    tail[n++] = token;
                }
            }
            gpu.upload(work.candidates, tail.data(), sizeof(tail));
        }
        double seconds = 0;
        float confidence = 1;
        *count = 0;
        for (int i = 0; i < depth; i++) {
            gpu.start();
            int at = pos + i;
            gpu.upload(work.tokens, &anchor, sizeof(anchor));
            if (i)
                gpu.upload(&work.params->position, &at, sizeof(at));
            bool sparse = at > PageTokens;
            draft[sparse][i != 0][pages][k > 0].submit(gpu, [&] {
                net->mtp->predict(gpu, work, net->words, net->head, sparse ? context : PageTokens, i != 0,
                                  base, k > 0);
            });
            if (k) {
                Winner *row = candidates + i * k;
                work.topk(gpu, 1, active, k, row);
                seconds += gpu.finish();
                double weights[MaxTop], sum = 0;
                require(std::isfinite(row[0].score), "MTP 缺少有效候选");
                for (int j = 0; j < k; j++) {
                    weights[j] = std::exp((double(row[j].score) - row[0].score) / temperature);
                    sum += weights[j];
                    if (base && row[j].token >= base && row[j].token < base + HistoryTokens)
                        row[j].token = tail[row[j].token - base];
                }
                int kept = 0;
                double mass = 0;
                do {
                    mass += weights[kept++];
                } while (kept < k && mass < top_p * sum);
                // Rust 的均匀随机数有 24 个有效位，返回每个区间的实际概率供拒绝采样修正。
                double cdf = 0;
                float previous = 0;
                for (int j = 0; j < k; j++) {
                    if (j < kept)
                        cdf += weights[j];
                    float edge =
                        j + 1 >= kept ? 1.f : float(std::round(cdf / mass * 16777216.0) / 16777216.0);
                    row[j].score = edge - previous;
                    if (previous <= uniforms[i] && uniforms[i] < edge)
                        anchor = row[j].token;
                    previous = edge;
                }
                require(anchor < Vocab, "MTP 候选词元超出词表范围");
                ids[(*count)++] = anchor;
                confidence *= row[0].score;
                // 先将本次抽样交给主模型验证，再按分布集中程度决定是否继续预测。
                if (confidence < (high ? 0.80f : 0.96f))
                    break;
                continue;
            }
            float probability;
            gpu.read(&anchor, work.winner_ids, sizeof(anchor));
            gpu.read(&probability, work.mass, sizeof(probability));
            seconds += gpu.finish();
            if (base && anchor >= base && anchor < base + HistoryTokens)
                anchor = tail[anchor - base];
            require(anchor < Vocab && std::isfinite(probability), "MTP 候选值有误");
            confidence *= probability;
            if (confidence < (high ? 0.3f : 0.55f))
                break;
            ids[(*count)++] = anchor;
            if (confidence < (high ? 0.65f : 0.99f))
                break;
        }
        return seconds;
    }
};

template <typename F> const char *protect(F op) noexcept {
    static thread_local string error;
    try {
        op();
        return nullptr;
    } catch (const std::exception &failure) {
        error = failure.what();
        return error.c_str();
    }
}
}

using namespace flux;
extern "C" {
const char *nf_memory(size_t *free, size_t *total) {
    return protect([&] { check(cudaMemGetInfo(free, total)); });
}
const char *nf_device(char *name, size_t size) {
    return protect([&] {
        int id;
        cudaDeviceProp prop;
        check(cudaGetDevice(&id));
        check(cudaGetDeviceProperties(&prop, id));
        require(prop.major >= 8, "CUDA 后端需要计算能力 8.0 或更高的 GPU");
        std::snprintf(name, size, "%s", prop.name);
    });
}
const char *nf_create(Engine **out, size_t context, size_t chunk, bool mtp) {
    return protect([&] { *out = new Engine(context, chunk, mtp); });
}
const char *nf_weight(Engine *e, const char *key, const uint8_t *data, size_t bytes, size_t element,
                      const size_t *dims, size_t rank) {
    return protect([&] { e->weights.add(key, data, bytes, element, dims, rank); });
}
const char *nf_build(Engine *e) {
    return protect([&] { e->net = std::make_unique<Network>(e->weights, e->full > 10); });
}
const char *nf_vision_load(Engine *e) {
    return protect([&] { e->vision = std::make_unique<Vision>(e->weights); });
}
const char *nf_vision_start(Engine *e, const uint8_t *rgb, int width, int height, const float *mean,
                            const float *stdev, float theta, VisionTask **out) {
    return protect([&] {
        require(e->vision && width > 0 && height > 0 && width % 32 == 0 && height % 32 == 0 &&
                    size_t(width) * height <= 16777216,
                "CUDA 视觉输入尺寸有误");
        Pixels info{{mean[0], mean[1], mean[2]}, {stdev[0], stdev[1], stdev[2]}, theta, width, height};
        *out = new VisionTask(e->gpu, *e->vision, rgb, info);
    });
}
const char *nf_vision_step(Engine *e, VisionTask *task, size_t layer) {
    return protect([&] { task->step(e->gpu, e->vision->blocks.at(layer)); });
}
const char *nf_vision_finish(Engine *e, VisionTask *task, Features **out) {
    return protect([&] { *out = new Features(task->finish(e->gpu, *e->vision)); });
}
const char *nf_vision_read(Features *features, uint16_t *values, size_t count) {
    return protect([&] {
        require(count * sizeof(bf16) == (*features)->bytes, "CUDA 图像向量长度有误");
        check(cudaMemcpy(values, (*features)->ptr, (*features)->bytes, cudaMemcpyDeviceToHost));
    });
}
void nf_vision_free_task(VisionTask *task) {
    delete task;
}
void nf_vision_free_features(Features *features) {
    delete features;
}
const char *nf_positions(Session *s, const u32 *triples, size_t end, size_t delta) {
    return protect([&] {
        require(end > 0 && end <= s->context && delta <= end, "图像位置超出上下文");
        auto table = std::make_shared<Buffer>(end * 3 * sizeof(u32));
        check(cudaMemcpy(table->ptr, triples, table->bytes, cudaMemcpyHostToDevice));
        s->coordinates = table;
        s->grid_end = int(end);
        s->delta = int(delta);
        s->images.clear();
    });
}
const char *nf_attach(Session *s, size_t start, Features *features) {
    return protect([&] {
        size_t n = (*features)->bytes / (Hidden * sizeof(bf16));
        require(start + n <= s->grid_end, "图像向量位置超出网格");
        s->images.push_back({int(start), *features});
    });
}
const char *nf_session(Engine *e, const Session *source, Session **out) {
    return protect([&] { *out = new Session(e->context, e->full, source); });
}
const char *nf_forward(Engine *e, Session *s, size_t pos, const u32 *tokens, const uint8_t *ple, size_t n,
                       size_t rows, float *logits, u32 *greedy, u32 mask0, u32 mask1, Winner *selected,
                       size_t k, bool verify, u32 *routes, double *seconds) {
    return protect([&] {
        *seconds = e->forward(*s, pos, tokens, ple, n, rows, logits, greedy, mask0, mask1, selected, k,
                              verify, routes);
    });
}
const char *nf_propose(Engine *e, Session *s, size_t pos, const u32 *history, u32 anchor, size_t depth,
                       bool high, float temperature, float top_p, size_t k, const float *uniforms,
                       Winner *candidates, u32 *ids, size_t *count, double *seconds) {
    return protect([&] {
        *seconds = e->propose(*s, pos, history, anchor, depth, high, temperature, top_p, k, uniforms,
                              candidates, ids, count);
    });
}
const char *nf_commit(Engine *e, Session *s, size_t accepted, double *seconds) {
    return protect([&] {
        e->gpu.start();
        auto *source = s->checkpoints->as<float>() + (accepted - 1) * LinearLayers * StateSize;
        check(cudaMemcpyAsync(s->state.as<State>()->recurrent, source, sizeof(State::recurrent),
                              cudaMemcpyDeviceToDevice, e->gpu.stream));
        *seconds = e->gpu.finish();
    });
}
void nf_free_model(Engine *e) {
    delete e;
}
void nf_free_session(Session *s) {
    delete s;
}
size_t nf_allocated_bytes() {
    return allocated.load();
}
size_t nf_page_tokens() {
    return PageTokens;
}
size_t nf_page_bytes(Engine *e) {
    return sizeof(KvPage) * e->full;
}
size_t nf_private_bytes(Session *s) {
    return s->state.bytes + s->table.bytes;
}
}
