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

// 设备端贪心 MTP 步进判定：消除每步草稿间的主机同步与 PCIe 往返。
__global__ void draft_loop_step(Params *p, u32 *tokens, const u32 *winner_ids, const float *prob_ptr,
                                const u32 *candidates, DraftState *st,
                                cudaGraphConditionalHandle handle) {
    u32 tok = winner_ids[0];
    float prob = prob_ptr[0];
    if (st->base && tok >= u32(st->base) && tok < u32(st->base + HistoryTokens))
        tok = candidates[tok - st->base];
    if (tok >= Vocab || !isfinite(prob)) {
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

struct DraftLoopGraph {
    cudaGraphExec_t exec = nullptr;
    ~DraftLoopGraph() {
        if (exec)
            cudaGraphExecDestroy(exec);
    }

    template <typename RunBody> void submit(Device &gpu, RunBody run_body) {
        if (!exec) {
            cudaGraph_t outer = nullptr;
            check(cudaGraphCreate(&outer, 0));
            cudaGraphConditionalHandle handle{};
            try {
                check(cudaGraphConditionalHandleCreate(&handle, outer, 1, cudaGraphCondAssignDefault));
                cudaGraphNodeParams np{};
                np.type = cudaGraphNodeTypeConditional;
                np.conditional.handle = handle;
                np.conditional.type = cudaGraphCondTypeWhile;
                np.conditional.size = 1;
                cudaGraphNode_t cnode = nullptr;
                check(cudaGraphAddNode(&cnode, outer, nullptr, nullptr, 0, &np));
                cudaGraph_t body = np.conditional.phGraph_out[0];
                check(cudaStreamBeginCaptureToGraph(gpu.stream, body, nullptr, nullptr, 0,
                                                    cudaStreamCaptureModeThreadLocal));
                try {
                    run_body(handle);
                    check(cudaGetLastError());
                } catch (...) {
                    cudaGraph_t unused = nullptr;
                    cudaStreamEndCapture(gpu.stream, &unused);
                    throw;
                }
                cudaGraph_t unused = nullptr;
                check(cudaStreamEndCapture(gpu.stream, &unused));
                check(cudaGraphInstantiate(&exec, outer, 0));
                cudaGraphDestroy(outer);
            } catch (...) {
                if (outer)
                    cudaGraphDestroy(outer);
                throw;
            }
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
    Graph target[2][DraftWidth + 1][2], draft[2][2][VocabPages][2];
    DraftLoopGraph draft_loop[2][VocabPages];
    std::vector<u32> seen_stamp;
    u32 stamp = 0;

    Engine(size_t limit, size_t chunk, bool mtp)
        : context(int(limit)), batch(std::max(int(chunk), DraftWidth)), full(mtp ? 11 : 10),
          work(batch, context), seen_stamp(Vocab, 0) {}

    void prepare(Session &s, int pos, int n, bool verify, u32 mask0 = UINT32_MAX,
                 u32 mask1 = UINT32_MAX) {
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
                    s.delta,
                    mask0,
                    mask1};
        gpu.upload(work.params, &args, sizeof(args));
    }

    double forward(Session &state, int pos, const u32 *tokens, const uint8_t *ple, int n, int rows,
                   float *logits, u32 *greedy, u32 mask0, u32 mask1, Winner *selected, int k, bool verify,
                   u32 *routes) {
        require(n > 0 && n <= batch && rows <= n && (!verify || n <= DraftWidth), "CUDA 批次超过工作区");
        prepare(state, pos, n, verify, mask0, mask1);
        gpu.start();
        gpu.upload(work.tokens, tokens, n * sizeof(u32));
        gpu.upload(work.ple, ple, n * 1280);
        int end = pos + n;
        bool sparse = end > PageTokens;
        bool in_graph = pos && n <= DraftWidth && rows == n && !routes && state.images.empty();
        if (in_graph) {
            bool fuse_greedy = greedy != nullptr;
            // 长上下文图按容量分配分数行跨度，贪心归约直接并入图内减少尾部启动间隙。
            target[sparse][n][fuse_greedy].submit(gpu, [&] {
                net->forward(gpu, work, n, sparse ? context : PageTokens, rows, false, state.images);
                if (fuse_greedy)
                    work.greedy_params(gpu, rows);
            });
            if (fuse_greedy)
                gpu.read(greedy, work.winner_ids, rows * sizeof(u32));
        } else {
            net->forward(gpu, work, n, end, rows, routes != nullptr, state.images);
            if (greedy) {
                work.greedy(gpu, rows, mask0, mask1);
                gpu.read(greedy, work.winner_ids, rows * sizeof(u32));
            }
        }
        if (!greedy) {
            if (k) {
                work.topk(gpu, rows, Vocab, k, selected, mask0, mask1);
            } else if (logits) {
                gpu.read(logits, work.logits, size_t(rows) * Vocab * sizeof(float));
            }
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
            if (++stamp == 0) {
                std::fill(seen_stamp.begin(), seen_stamp.end(), 0);
                stamp = 1;
            }
            int n = 0;
            for (int j = pos; j >= std::max(0, pos - HistoryTokens + 1); --j) {
                u32 token = j == pos ? anchor : history[j];
                if (token >= base && seen_stamp[token] != stamp) {
                    seen_stamp[token] = stamp;
                    tail[n++] = token;
                }
            }
            gpu.upload(work.candidates, tail.data(), sizeof(tail));
        }
        if (!k) {
            DraftState state{};
            state.step = 0;
            state.depth = depth;
            state.count = 0;
            state.base = int(base);
            state.error = 0;
            state.confidence = 1.f;
            state.keep_thresh = high ? 0.3f : 0.55f;
            state.extend_thresh = high ? 0.65f : 0.99f;
            gpu.start();
            gpu.upload(work.tokens, &anchor, sizeof(anchor));
            gpu.upload(work.draft_state, &state, sizeof(state));
            bool sparse = (pos + depth) > PageTokens;
            draft_loop[sparse][pages].submit(gpu, [&](cudaGraphConditionalHandle handle) {
                net->mtp->predict(gpu, work, net->words, net->head, sparse ? context : PageTokens, false,
                                  base, false, &work.draft_state->step);
                draft_loop_step<<<1, 1, 0, gpu.stream>>>(work.params, work.tokens, work.winner_ids,
                                                         work.mass, work.candidates, work.draft_state,
                                                         handle);
            });
            gpu.read(&state, work.draft_state, sizeof(state));
            double elapsed = gpu.finish();
            require(!state.error, "MTP 候选值有误");
            *count = size_t(state.count);
            for (int i = 0; i < state.count; ++i)
                ids[i] = state.out_ids[i];
            return elapsed;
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
            draft[sparse][i != 0][pages][1].submit(gpu, [&] {
                net->mtp->predict(gpu, work, net->words, net->head, sparse ? context : PageTokens, i != 0,
                                  base, true);
            });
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
