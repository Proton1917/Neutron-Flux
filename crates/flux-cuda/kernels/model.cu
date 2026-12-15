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

struct PinnedStaging {
    Params params;
    u32 tokens[DraftWidth];
    u32 greedy[DraftWidth];
    u32 candidates[HistoryTokens];
    uint8_t ple[DraftWidth * 1280];
    Winner winners[DraftWidth * MaxTop];
    DraftState draft_state;
};

struct Engine {
    int context, batch, full;
    Device gpu;
    Weights weights;
    Work work;
    PinnedStaging *pin = nullptr;
    std::unique_ptr<Network> net;
    std::unique_ptr<Vision> vision;
    Graph target[2][DraftWidth + 1][3], target_tree[2][DraftWidth + 1][3];
    Graph commit_graph[DraftWidth + 1];
    // 稀疏 8K 页桶：0=全词表, 1=4页(32K), 2=6页(48K), 3=8页(64K)
    static constexpr int SparseBuckets = 4;
    static constexpr int BucketPages[SparseBuckets] = {0, 4, 6, 8};
    Graph draft_tree[2][3][SparseBuckets];
    DraftLoopGraph draft_loop[2][VocabPages];
    std::vector<u32> seen_stamp;
    u32 stamp = 0;

    Engine(size_t limit, size_t chunk, bool mtp)
        : context(int(limit)), batch(std::max(int(chunk), DraftWidth)), full(mtp ? 11 : 10),
          work(batch, context), seen_stamp(Vocab, 0) {
        check(cudaHostAlloc(&pin, sizeof(PinnedStaging), cudaHostAllocDefault));
    }
    ~Engine() {
        if (pin)
            cudaFreeHost(pin);
    }

    static int build_tree_info(TreeInfo &tree, const Work &work, int n, const uint8_t *parents,
                               bool is_mtp) {
        require(n > 0 && n <= DraftWidth && parents[0] == 0, "无效的草稿树父指针");
        tree = TreeInfo{};
        tree.active = 1;
        tree.parent[0] = -1;
        tree.depth[0] = 0;
        tree.slot[0] = 0;
        tree.anc[0][0] = 0;
        int max_depth = 0;
        for (int u = 1; u < n; ++u) {
            int par = int(parents[u]);
            require(par >= 0 && par < u, "草稿树父下标非拓扑有序");
            int d = int(tree.depth[par]) + 1;
            require(d < DraftWidth, "草稿树深度超过上限");
            tree.parent[u] = int8_t(par);
            tree.depth[u] = int8_t(d);
            tree.slot[u] = int8_t(u);
            for (int j = 0; j < d; ++j)
                tree.anc[u][j] = tree.anc[par][j];
            tree.anc[u][d] = int8_t(u);
            if (d > max_depth)
                max_depth = d;
        }
        if (is_mtp) {
            tree.kv_k = work.mtp_kv_k;
            tree.kv_v = work.mtp_kv_v;
            tree.kv_raw = work.mtp_kv_raw;
            tree.kv_compact = work.mtp_kv_compact;
        } else {
            tree.kv_k = work.tree_kv_k;
            tree.kv_v = work.tree_kv_v;
            tree.kv_raw = work.tree_kv_raw;
            tree.kv_compact = work.tree_kv_compact;
            tree.conv = work.tree_conv;
            tree.streams = work.tree_streams;
            tree.emb = work.tree_emb;
            tree.gdn_kv = work.tree_gdn_kv;
            tree.gdn_ab = work.tree_gdn_ab;
        }
        return max_depth;
    }

    void prepare(Session &s, int pos, int n, bool verify, u32 mask0 = UINT32_MAX,
                 u32 mask1 = UINT32_MAX, int topk_k = 0) {
        require(context == s.context && full == s.full, "CUDA 会话与模型状态有差异");
        s.prepare(gpu, pos, n);
        if (verify && !s.checkpoints) {
            // 仅保留 1 份初态备份（63 MiB，省 7x 显存与带宽），整块接受时提交零开销。
            s.checkpoints = std::make_unique<Buffer>(sizeof(State::recurrent));
        }
        TreeInfo tree{};
        if (verify) {
            tree.gdn_kv = work.tree_gdn_kv;
            tree.gdn_ab = work.tree_gdn_ab;
        }
        pin->params = Params{s.state.as<State>(),
                             s.table.as<KvPage *>(),
                             verify ? s.checkpoints->as<float>() : nullptr,
                             pos,
                             s.coordinates ? s.coordinates->as<u32>() : nullptr,
                             s.grid_end,
                             s.delta,
                             mask0,
                             mask1,
                             topk_k,
                             CommitPath{},
                             {},
                             tree};
        gpu.upload(work.params, &pin->params, sizeof(Params));
    }

    double forward(Session &state, int pos, const u32 *tokens, const uint8_t *ple, int n, int rows,
                   float *logits, u32 *greedy, u32 mask0, u32 mask1, Winner *selected, int k, bool verify,
                   u32 *routes) {
        require(n > 0 && n <= batch && rows <= n && (!verify || n <= DraftWidth), "CUDA 批次超过工作区");
        prepare(state, pos, n, verify, mask0, mask1, k);
        gpu.start();
        if (n <= DraftWidth) {
            std::copy_n(tokens, n, pin->tokens);
            std::copy_n(ple, n * 1280, pin->ple);
            gpu.upload(work.tokens, pin->tokens, n * sizeof(u32));
            gpu.upload(work.ple, pin->ple, n * 1280);
        } else {
            gpu.upload(work.tokens, tokens, n * sizeof(u32));
            gpu.upload(work.ple, ple, n * 1280);
        }
        int end = pos + n;
        bool sparse = end > PageTokens;
        int mode = greedy ? 1 : (k ? 2 : 0);
        bool in_graph = pos && n <= DraftWidth && rows == n && !routes && state.images.empty();
        if (in_graph) {
            // 长上下文图按容量分配分数行跨度，贪心与 Top-K 归约均直接并入图内减少尾部启动间隙。
            target[sparse][n][mode].submit(gpu, [&] {
                net->forward(gpu, work, n, sparse ? context : PageTokens, rows, false, state.images, false);
                if (mode == 1)
                    work.greedy_params(gpu, rows);
                else if (mode == 2)
                    work.topk_params(gpu, rows, Vocab);
            });
        } else {
            net->forward(gpu, work, n, end, rows, routes != nullptr, state.images, false);
            if (mode == 1)
                work.greedy(gpu, rows, mask0, mask1);
            else if (mode == 2)
                work.topk_params(gpu, rows, Vocab);
        }
        if (mode == 1)
            gpu.read(pin->greedy, work.winner_ids, rows * sizeof(u32));
        else if (mode == 2)
            gpu.read(pin->winners, work.top_b, rows * k * sizeof(Winner));
        else if (logits)
            gpu.read(logits, work.logits, size_t(rows) * Vocab * sizeof(float));
        if (routes)
            gpu.read(routes, work.trace, Layers * n * 8 * sizeof(u32));
        double elapsed = gpu.finish();
        if (mode == 1)
            std::copy_n(pin->greedy, rows, greedy);
        else if (mode == 2)
            std::copy_n(pin->winners, rows * k, selected);
        if (end >= state.grid_end)
            state.images.clear();
        if (greedy) {
            for (int i = 0; i < rows; i++)
                require(greedy[i] < Vocab, "CUDA 输出缺少有限的 logits");
        }
        return elapsed;
    }

    double forward_tree(Session &state, int pos, const u32 *tokens, const uint8_t *parents,
                        const uint8_t *ple, int n, float *logits, u32 *greedy, u32 mask0, u32 mask1,
                        Winner *selected, int k) {
        require(n > 0 && n <= DraftWidth, "CUDA 树验证批次超过草稿宽度");
        require(context == state.context && full == state.full, "CUDA 会话与模型状态有差异");
        TreeInfo tree{};
        int max_depth = build_tree_info(tree, work, n, parents, false);
        require(pos + max_depth + 1 <= context, "CUDA 树验证超出上下文长度");
        pin->params = Params{state.state.as<State>(),
                             state.table.as<KvPage *>(),
                             nullptr,
                             pos,
                             state.coordinates ? state.coordinates->as<u32>() : nullptr,
                             state.grid_end,
                             state.delta,
                             mask0,
                             mask1,
                             k,
                             CommitPath{},
                             {},
                             tree};
        std::copy_n(tokens, n, pin->tokens);
        std::copy_n(ple, n * 1280, pin->ple);
        gpu.start();
        gpu.upload(work.params, &pin->params, sizeof(Params));
        gpu.upload(work.tokens, pin->tokens, n * sizeof(u32));
        gpu.upload(work.ple, pin->ple, n * 1280);
        int end = pos + max_depth + 1;
        bool sparse = end > PageTokens;
        int mode = greedy ? 1 : (k ? 2 : 0);
        bool in_graph = pos > 0 && state.images.empty();
        if (in_graph) {
            target_tree[sparse][n][mode].submit(gpu, [&] {
                net->forward(gpu, work, n, sparse ? context : PageTokens, n, false, state.images, true);
                if (mode == 1)
                    work.greedy_params(gpu, n);
                else if (mode == 2)
                    work.topk_params(gpu, n, Vocab);
            });
        } else {
            net->forward(gpu, work, n, end, n, false, state.images, true);
            if (mode == 1)
                work.greedy(gpu, n, mask0, mask1);
            else if (mode == 2)
                work.topk_params(gpu, n, Vocab);
        }
        if (mode == 1)
            gpu.read(pin->greedy, work.winner_ids, n * sizeof(u32));
        else if (mode == 2)
            gpu.read(pin->winners, work.top_b, n * k * sizeof(Winner));
        else if (logits)
            gpu.read(logits, work.logits, size_t(n) * Vocab * sizeof(float));
        double elapsed = gpu.finish();
        if (mode == 1)
            std::copy_n(pin->greedy, n, greedy);
        else if (mode == 2)
            std::copy_n(pin->winners, n * k, selected);
        if (greedy) {
            for (int i = 0; i < n; ++i)
                require(greedy[i] < Vocab, "CUDA 树输出缺少有限的 logits");
        }
        return elapsed;
    }

    double commit_linear(Session &state, int accepted) {
        require(accepted > 0 && accepted <= DraftWidth && state.checkpoints != nullptr, "无效的线性提交长度");
        CommitPath path{};
        for (int d = 0; d < accepted; ++d)
            path.nodes[d] = int8_t(d);
        TreeInfo tree{};
        tree.gdn_kv = work.tree_gdn_kv;
        tree.gdn_ab = work.tree_gdn_ab;
        pin->params = Params{state.state.as<State>(),
                             state.table.as<KvPage *>(),
                             state.checkpoints->as<float>(),
                             0,
                             nullptr,
                             0,
                             0,
                             UINT32_MAX,
                             UINT32_MAX,
                             0,
                             path,
                             {},
                             tree};
        gpu.start();
        gpu.upload(work.params, &pin->params, sizeof(Params));
        commit_delta_replay<<<dim3(1024, LinearLayers), 128, 0, gpu.stream>>>(work.params, accepted);
        return gpu.finish();
    }

    double commit_tree(Session &state, int pos, const uint8_t *accepted_nodes, int len) {
        require(len > 0 && len <= DraftWidth && accepted_nodes[0] == 0, "无效的树提交路径");
        require(context == state.context && full == state.full, "CUDA 会话与模型状态有差异");
        state.prepare(gpu, pos, len);
        CommitPath path{};
        for (int d = 0; d < len; ++d) {
            require(accepted_nodes[d] < DraftWidth, "树提交节点下标越界");
            path.nodes[d] = int8_t(accepted_nodes[d]);
        }
        TreeInfo tree{};
        tree.kv_k = work.tree_kv_k;
        tree.kv_v = work.tree_kv_v;
        tree.kv_raw = work.tree_kv_raw;
        tree.kv_compact = work.tree_kv_compact;
        tree.conv = work.tree_conv;
        tree.streams = work.tree_streams;
        tree.emb = work.tree_emb;
        tree.gdn_kv = work.tree_gdn_kv;
        tree.gdn_ab = work.tree_gdn_ab;
        pin->params = Params{state.state.as<State>(),
                             state.table.as<KvPage *>(),
                             nullptr,
                             pos,
                             state.coordinates ? state.coordinates->as<u32>() : nullptr,
                             state.grid_end,
                             state.delta,
                             UINT32_MAX,
                             UINT32_MAX,
                             0,
                             path,
                             {},
                             tree};
        gpu.start();
        gpu.upload(work.params, &pin->params, sizeof(Params));
        if (pos > 0) {
            commit_graph[len].submit(gpu, [&] { net->commit_tree(gpu, work, len, context); });
        } else {
            net->commit_tree(gpu, work, len, len);
        }
        double elapsed = gpu.finish();
        if (pos + len >= state.grid_end)
            state.images.clear();
        return elapsed;
    }

    double propose(Session &state, int pos, const u32 *history, u32 anchor, int depth, bool high,
                   float temperature, float top_p, int k, const float *uniforms, Winner *candidates,
                   u32 *ids, uint8_t *out_parents, size_t *count) {
        require(net->mtp && depth > 0 && depth < DraftWidth && pos > 0, "MTP 预测长度有误");
        prepare(state, pos, depth, false, UINT32_MAX, UINT32_MAX, k);
        if (!k) {
            // 贪心路径维持原有连续 BPE 页 + CUDA Graph WHILE 循环（零回归）。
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
            if (base) {
                std::fill_n(pin->candidates, HistoryTokens, UINT32_MAX);
                if (++stamp == 0) {
                    std::fill(seen_stamp.begin(), seen_stamp.end(), 0);
                    stamp = 1;
                }
                int n = 0;
                for (int j = pos; j >= std::max(0, pos - HistoryTokens + 1); --j) {
                    u32 token = j == pos ? anchor : history[j];
                    if (token >= base && seen_stamp[token] != stamp) {
                        seen_stamp[token] = stamp;
                        pin->candidates[n++] = token;
                    }
                }
                gpu.upload(work.candidates, pin->candidates, HistoryTokens * sizeof(u32));
            }
            pin->draft_state = DraftState{};
            pin->draft_state.step = 0;
            pin->draft_state.depth = depth;
            pin->draft_state.count = 0;
            pin->draft_state.base = int(base);
            pin->draft_state.error = 0;
            pin->draft_state.confidence = 1.f;
            pin->draft_state.keep_thresh = high ? 0.3f : 0.55f;
            pin->draft_state.extend_thresh = high ? 0.65f : 0.99f;
            pin->tokens[0] = anchor;
            gpu.start();
            gpu.upload(work.tokens, pin->tokens, sizeof(u32));
            gpu.upload(work.draft_state, &pin->draft_state, sizeof(DraftState));
            bool sparse = (pos + depth) > PageTokens;
            draft_loop[sparse][pages].submit(gpu, [&](cudaGraphConditionalHandle handle) {
                net->mtp->predict(gpu, work, net->words, net->head, sparse ? context : PageTokens, false,
                                  base, false, &work.draft_state->step);
                draft_loop_step<<<1, 1, 0, gpu.stream>>>(work.params, work.tokens, work.winner_ids,
                                                         work.mass, work.candidates, work.draft_state,
                                                         handle);
            });
            gpu.read(&pin->draft_state, work.draft_state, sizeof(DraftState));
            double elapsed = gpu.finish();
            require(!pin->draft_state.error, "MTP 候选值有误");
            *count = size_t(pin->draft_state.count);
            for (int i = 0; i < pin->draft_state.count; ++i) {
                ids[i] = pin->draft_state.out_ids[i];
                if (out_parents)
                    out_parents[i] = uint8_t(i);
            }
            return elapsed;
        }

        // 非连续 8K 稀疏词表页自动选择：英语/代码自动落到 4 页（32K+512），中文自动落到 6 页（48K+512，覆盖 95%+）。
        constexpr int Full8kPages = Vocab / 8192; // 30
        int bucket = 0;
        uint8_t pg_list[16] = {};
        uint8_t pg_selected[32] = {};
        if (net->head.pw && net->head.bits == 4) {
            int span = std::min(pos, 192);
            int hist[Full8kPages] = {};
            for (int j = pos - span; j < pos; ++j) {
                int pg = int(history[j] / 8192);
                if (pg < Full8kPages)
                    ++hist[pg];
            }
            if (int(anchor / 8192) < Full8kPages)
                hist[anchor / 8192] += 2;
            hist[0] += 1;
            int order[Full8kPages];
            for (int i = 0; i < Full8kPages; ++i)
                order[i] = i;
            std::sort(order, order + Full8kPages, [&](int a, int b) {
                return hist[a] != hist[b] ? hist[a] > hist[b] : a < b;
            });
            int total_h = span + 3;
            auto cov = [&](int p_cnt) {
                int s = 0;
                for (int i = 0; i < p_cnt; ++i)
                    s += hist[order[i]];
                return s;
            };
            if (cov(4) * 100 >= total_h * 90)
                bucket = 1;
            else if (cov(6) * 100 >= total_h * 84)
                bucket = 2;
            else
                bucket = 3;
            int num_pages = BucketPages[bucket];
            if (num_pages > 0) {
                for (int i = 0; i < num_pages; ++i)
                    pg_list[i] = uint8_t(order[i]);
                std::sort(pg_list, pg_list + num_pages);
                for (int i = 0; i < num_pages; ++i)
                    pg_selected[pg_list[i]] = 1;
                std::fill_n(pin->candidates, DraftTail, UINT32_MAX);
                if (++stamp == 0) {
                    std::fill(seen_stamp.begin(), seen_stamp.end(), 0);
                    stamp = 1;
                }
                int n = 0;
                for (int j = pos; j >= std::max(0, pos - HistoryTokens + 1) && n < DraftTail; --j) {
                    u32 token = j == pos ? anchor : history[j];
                    int pg = int(token / 8192);
                    if ((pg >= Full8kPages || !pg_selected[pg]) && seen_stamp[token] != stamp) {
                        seen_stamp[token] = stamp;
                        pin->candidates[n++] = token;
                    }
                }
                gpu.upload(work.candidates, pin->candidates, DraftTail * sizeof(u32));
            }
        }
        int num_pages = BucketPages[bucket];
        int base = num_pages * 8192;
        int active = base ? base + DraftTail : Vocab;

        // 锁页 DMA 普通图自适应无损草拟：高置信段走 4 深线性链（整块零拷贝提交），中高熵走 2 波混合树（点质量+剩余随机）。
        const float draft_temp = temperature * 0.85f;
        const int budget = std::min(depth, 5);
        const int max_deep = std::min(depth, 4);
        constexpr float HighConf = 0.85f;
        constexpr float DeepKeep = 0.45f;
        constexpr float DeepExt = 0.70f;

        TreeInfo tree{};
        tree.active = 1;
        tree.parent[0] = -1;
        tree.depth[0] = 0;
        tree.slot[0] = 0;
        tree.anc[0][0] = 0;
        tree.kv_k = work.mtp_kv_k;
        tree.kv_v = work.mtp_kv_v;
        tree.kv_raw = work.mtp_kv_raw;
        tree.kv_compact = work.mtp_kv_compact;

        struct PoolItem {
            u32 token;
            double w;
            double tw;
        };
        std::vector<PoolItem> pool;
        pool.reserve(MaxTop);
        auto build_pool = [&](const Winner *raw, double &base_mass, float &top1_tp) {
            pool.clear();
            require(std::isfinite(raw[0].score) && raw[0].token < u32(active), "MTP 缺少有效候选");
            double max_s = double(raw[0].score);
            double sum = 0.0, tsum = 0.0;
            std::array<PoolItem, MaxTop> tmp;
            int valid = 0;
            for (int j = 0; j < k; ++j) {
                if (!std::isfinite(raw[j].score) || raw[j].token == UINT32_MAX)
                    break;
                u32 col = raw[j].token;
                u32 tok = base ? (col < u32(base) ? (u32(pg_list[col >> 13]) * 8192u + (col & 8191u))
                                                  : pin->candidates[col - u32(base)])
                               : col;
                if (tok >= Vocab)
                    continue;
                double wi = std::exp((double(raw[j].score) - max_s) / double(draft_temp));
                double ti = std::exp((double(raw[j].score) - max_s) / double(temperature));
                tmp[valid++] = {tok, wi, ti};
                sum += wi;
                tsum += ti;
            }
            require(valid > 0 && sum > 0.0, "MTP 缺少有效候选分布");
            int kept = 0;
            double mass = 0.0;
            do {
                mass += tmp[kept].w;
                pool.push_back(tmp[kept]);
                ++kept;
            } while (kept < valid && mass < double(top_p) * sum);
            base_mass = mass;
            top1_tp = float(pool[0].tw / tsum);
        };
        auto take_point = [&](Winner *out_row) -> u32 {
            u32 tok = pool[0].token;
            out_row[0] = {1.f, tok};
            for (int j = 1; j < k; ++j)
                out_row[j] = {0.f, UINT32_MAX};
            pool.erase(pool.begin());
            return tok;
        };
        auto sample_one = [&](float u, Winner *out_row) -> u32 {
            double mass = 0.0;
            for (auto &it : pool)
                mass += it.w;
            require(!pool.empty() && mass > 0.0, "无放回抽样分布为空");
            int m = int(pool.size());
            double cdf = 0.0;
            float prev = 0.f;
            int chosen = -1;
            for (int j = 0; j < k; ++j) {
                if (j < m) {
                    cdf += pool[j].w;
                    float edge =
                        j + 1 >= m ? 1.f : float(std::round(cdf / mass * 16777216.0) / 16777216.0);
                    out_row[j] = {edge - prev, pool[j].token};
                    if (chosen < 0 && prev <= u && u < edge)
                        chosen = j;
                    prev = edge;
                } else {
                    out_row[j] = {0.f, UINT32_MAX};
                }
            }
            if (chosen < 0) {
                for (int j = 0; j < m; ++j) {
                    if (out_row[j].score > 0.f) {
                        chosen = j;
                        break;
                    }
                }
            }
            require(chosen >= 0, "MTP 抽样未命中有效候选");
            u32 tok = pool[chosen].token;
            pool.erase(pool.begin() + chosen);
            return tok;
        };

        auto run_wave = [&](int wn, const u32 *wtoks, int max_d) -> double {
            pin->params = Params{state.state.as<State>(),
                                 state.table.as<KvPage *>(),
                                 nullptr,
                                 pos - 1,
                                 state.coordinates ? state.coordinates->as<u32>() : nullptr,
                                 state.grid_end,
                                 state.delta,
                                 UINT32_MAX,
                                 UINT32_MAX,
                                 k,
                                 CommitPath{},
                                 {},
                                 tree};
            for (int i = 0; i < num_pages; ++i)
                pin->params.draft_pages[i] = pg_list[i];
            std::copy_n(wtoks, wn, pin->tokens);
            bool sparse = (pos + max_d) > PageTokens;
            gpu.start();
            gpu.upload(work.params, &pin->params, sizeof(Params));
            gpu.upload(work.tokens, pin->tokens, size_t(wn) * sizeof(u32));
            draft_tree[sparse][wn][bucket].submit(gpu, [&] {
                net->mtp->predict_tree(gpu, work, net->words, net->head, wn,
                                       sparse ? context : PageTokens, num_pages);
            });
            gpu.read(pin->winners, work.top_b, size_t(wn) * k * sizeof(Winner));
            return gpu.finish();
        };

        *count = 0;
        double seconds = run_wave(1, &anchor, 0);
        double base_mass = 0.0;
        float top1_tp = 0.f;
        build_pool(pin->winners, base_mass, top1_tp);

        // 路径 A：高置信度直接冲 4 深线性链（命中整块零拷贝提交）。
        if (budget == 1 || top1_tp >= HighConf || int(pool.size()) < 2) {
            u32 cur_tok = sample_one(uniforms[0], candidates);
            ids[0] = cur_tok;
            if (out_parents)
                out_parents[0] = 0;
            *count = 1;
            int total_nodes = 2;
            float cum_conf = top1_tp;
            tree.parent[1] = 0;
            tree.depth[1] = 1;
            tree.anc[1][0] = 0;
            tree.anc[1][1] = 1;
            for (int step = 1; step < max_deep && cum_conf >= DeepExt; ++step) {
                int par = total_nodes - 1;
                tree.slot[0] = int8_t(par);
                seconds += run_wave(1, &cur_tok, step);
                build_pool(pin->winners, base_mass, top1_tp);
                cum_conf *= top1_tp;
                if (cum_conf < DeepKeep)
                    break;
                int idx = int(*count);
                cur_tok = sample_one(uniforms[idx], candidates + size_t(idx) * k);
                int node = total_nodes++;
                int d = step + 1;
                tree.parent[node] = int8_t(par);
                tree.depth[node] = int8_t(d);
                for (int j = 0; j < d; ++j)
                    tree.anc[node][j] = tree.anc[par][j];
                tree.anc[node][d] = int8_t(node);
                ids[idx] = cur_tok;
                if (out_parents)
                    out_parents[idx] = uint8_t(par);
                ++(*count);
            }
            return seconds;
        }

        // 路径 B：中高熵走 2 波批量无损混合树（首支确定性 top1 点质量 + 尾支剩余分布随机，Wave 1 并行扩展）。
        int want = std::min(2, std::min(budget, int(pool.size())));
        int planned = 0;
        double rem_w = base_mass;
        for (int c = 0; c < want; ++c) {
            if (c > 0 && rem_w < 0.04 * base_mass)
                break;
            ++planned;
            rem_w -= pool[c].w;
        }
        planned = std::max(1, planned);
        u32 w1_toks[2];
        int actual = 0;
        for (int c = 0; c < planned && !pool.empty(); ++c) {
            u32 tok = c + 1 < planned ? take_point(candidates + size_t(c) * k)
                                      : sample_one(uniforms[c], candidates + size_t(c) * k);
            int node = c + 1;
            ids[c] = tok;
            if (out_parents)
                out_parents[c] = 0;
            tree.parent[node] = 0;
            tree.depth[node] = 1;
            tree.anc[node][0] = 0;
            tree.anc[node][1] = int8_t(node);
            tree.slot[c] = int8_t(node);
            w1_toks[c] = tok;
            ++actual;
        }
        *count = size_t(actual);
        if (actual >= 1 && int(*count) < budget) {
            seconds += run_wave(actual, w1_toks, 1);
            std::array<Winner, 2 * MaxTop> w1_win;
            std::copy_n(pin->winners, actual * k, w1_win.data());
            for (int b = 0; b < actual && int(*count) < budget; ++b) {
                build_pool(w1_win.data() + size_t(b) * k, base_mass, top1_tp);
                int avail = budget - int(*count);
                int siblings_left = actual - 1 - b;
                int want2 = (b == 0 && avail - siblings_left >= 2 && int(pool.size()) >= 2 &&
                             top1_tp < 0.72f)
                                ? 2
                                : 1;
                want2 = std::min(want2, std::min(avail, int(pool.size())));
                int p2 = 0;
                double rw2 = base_mass;
                for (int c = 0; c < want2; ++c) {
                    if (c > 0 && rw2 < 0.04 * base_mass)
                        break;
                    ++p2;
                    rw2 -= pool[c].w;
                }
                p2 = std::max(1, p2);
                int par = b + 1;
                for (int c = 0; c < p2 && !pool.empty() && int(*count) < budget; ++c) {
                    int idx = int(*count);
                    u32 tok = c + 1 < p2 ? take_point(candidates + size_t(idx) * k)
                                         : sample_one(uniforms[idx], candidates + size_t(idx) * k);
                    ids[idx] = tok;
                    if (out_parents)
                        out_parents[idx] = uint8_t(par);
                    ++(*count);
                }
            }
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
                       Winner *candidates, u32 *ids, uint8_t *parents, size_t *count, double *seconds) {
    return protect([&] {
        *seconds = e->propose(*s, pos, history, anchor, depth, high, temperature, top_p, k, uniforms,
                              candidates, ids, parents, count);
    });
}
const char *nf_forward_tree(Engine *e, Session *s, size_t pos, const u32 *tokens, const uint8_t *parents,
                            const uint8_t *ple, size_t n, float *logits, u32 *greedy, u32 mask0, u32 mask1,
                            Winner *selected, size_t k, double *seconds) {
    return protect([&] {
        *seconds = e->forward_tree(*s, pos, tokens, parents, ple, n, logits, greedy, mask0, mask1,
                                   selected, k);
    });
}
const char *nf_commit_tree(Engine *e, Session *s, size_t pos, const uint8_t *accepted_nodes, size_t len,
                           double *seconds) {
    return protect([&] { *seconds = e->commit_tree(*s, pos, accepted_nodes, len); });
}
const char *nf_commit(Engine *e, Session *s, size_t accepted, double *seconds) {
    return protect([&] { *seconds = e->commit_linear(*s, int(accepted)); });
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
