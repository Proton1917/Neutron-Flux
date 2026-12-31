// Standalone Qwen4 G64 comparison. Fixed seeds or real layer-zero inputs from q4_trace.py.
// q4_reference [--hot-only] [--gemv=warp4|warp8|linear|split8|partials]
// [all|moe_up|moe_down|gemv|project_four] [module.ptx[:entry]|-] [n] [shared]
//              [candidate_threads] [gemv_rows] [gemv_cols]
#include "moe.cuh"
#include <array>
#include <cstring>
#include <cuda.h>
#include <iostream>
#include <random>
#include <type_traits>

using namespace flux;
using std::vector;

static bool trace = false;

template <class T> static void read_trace(vector<T> &data) {
    require(bool(std::cin.read(reinterpret_cast<char *>(data.data()), data.size() * sizeof(T))),
            "truncated Qwen4 trace");
}

static void driver(CUresult status) {
    if (status == CUDA_SUCCESS)
        return;
    const char *message = nullptr;
    cuGetErrorString(status, &message);
    throw std::runtime_error(message ? message : "CUDA driver error");
}

struct Module {
    CUmodule mod = nullptr;
    CUfunction kernel = nullptr;
    string entry;
    explicit Module(const string &path, const string &name) {
        if (path == "-")
            return;
        auto pos = path.rfind(':');
        entry = pos == string::npos ? name : path.substr(pos + 1);
        driver(cuModuleLoad(&mod, path.substr(0, pos).c_str()));
        driver(cuModuleGetFunction(&kernel, mod, entry.c_str()));
        int regs, smem, local;
        driver(cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, kernel));
        driver(cuFuncGetAttribute(&smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, kernel));
        driver(cuFuncGetAttribute(&local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel));
        std::printf("candidate=%s regs=%d static_smem=%d local=%d\n", entry.c_str(), regs, smem, local);
    }
    ~Module() {
        if (mod)
            cuModuleUnload(mod);
    }
    template <class... T> void launch(cudaStream_t stream, dim3 grid, int threads, T... args) const {
        void *params[] = {&args...};
        driver(cuLaunchKernel(kernel, grid.x, grid.y, grid.z, threads, 1, 1, 0, stream, params, nullptr));
    }
};

static size_t bytes_per_matrix(int rows, int cols) {
    return size_t(rows) * cols / 2 + size_t(rows) * (cols / 64) * 4;
}

// Host rows stay in the checkpoint layout for a dot product independent of the CUDA packing.
struct Affine {
    int rows, cols;
    vector<u32> weights;
    vector<bf16> scales, biases;
    Buffer pw, psb;

    Affine(int rows, int cols, int experts, int copies, unsigned seed)
        : rows(rows), cols(cols), weights(size_t(rows) * experts * cols / 8), scales(weights.size() / 8),
          biases(scales.size()), pw(weights.size() * sizeof(u32) * copies), psb(scales.size() * 4 * copies) {
        if (trace) {
            read_trace(weights);
            read_trace(scales);
            read_trace(biases);
        } else {
            std::mt19937 random(seed);
            for (auto &w : weights)
                w = random();
            for (size_t i = 0; i < scales.size(); ++i) {
                float s = (0.125f + (random() % 257) / 2048.f) / std::sqrt(float(cols));
                scales[i] = bf16(s);
                biases[i] = bf16(-s * (7.f + (random() % 257) / 256.f));
            }
        }
        Buffer w(pw.bytes / copies), s(scales.size() * sizeof(bf16)), b(s.bytes);
        check(cudaMemcpy(w.ptr, weights.data(), w.bytes, cudaMemcpyHostToDevice));
        check(cudaMemcpy(s.ptr, scales.data(), s.bytes, cudaMemcpyHostToDevice));
        check(cudaMemcpy(b.ptr, biases.data(), b.bytes, cudaMemcpyHostToDevice));
        pack_tile_4bit_k16<<<dim3(rows * experts / 16, cols / 64), 32>>>(
            w.as<u32>(), s.ptr, b.ptr, pw.as<uint4>(), psb.as<uint2>(), rows * experts, cols, 64, 2);
        check(cudaGetLastError());
        for (int bank = 1; bank < copies; ++bank) {
            for (Buffer *p : {&pw, &psb}) {
                size_t bytes = p->bytes / copies;
                check(cudaMemcpy(p->as<char>() + bytes * bank, p->ptr, bytes, cudaMemcpyDeviceToDevice));
            }
        }
    }

    Matrix at(int bank) const {
        Matrix m{};
        m.rows = rows;
        m.cols = cols;
        m.bits = 4;
        m.group = 64;
        m.pw = pw.as<uint4>() + bank * (weights.size() / 4);
        m.psb = psb.as<uint2>() + bank * (scales.size() / 2);
        return m;
    }

    double dot(int expert, int row, const float *x) const {
        double sum = 0.;
        size_t offset = size_t(expert * rows + row) * cols;
        for (int g = 0; g < cols; g += 64) {
            size_t group = (offset + g) / 64;
            double scale = float(scales[group]), bias = float(biases[group]);
            for (int i = 0; i < 64; i += 8) {
                u32 w = weights[(offset + g + i) / 8];
                for (int j = 0; j < 8; ++j) {
                    sum += (scale * (w & 15u) + bias) * x[g + i + j];
                    w >>= 4;
                }
            }
        }
        return sum;
    }
};

struct Activation {
    vector<float> host;
    Buffer x, packed, sums;
    const uint4 *xp;
    const float4 *gsum;
    Activation(int n, int cols)
        : host(n * cols), x(host.size() * sizeof(float)), packed(cols / 64 * 128 * sizeof(uint4)),
          sums(cols / 64 * 8 * sizeof(float4)), xp(packed.as<uint4>()), gsum(sums.as<float4>()) {
        if (trace)
            read_trace(host);
        else {
            std::mt19937 random(751);
            for (float &v : host)
                v = float(int(random() % 200001) - 100000) / 60000.f;
        }
        check(cudaMemcpy(x.ptr, host.data(), x.bytes, cudaMemcpyHostToDevice));
        prepare_x_k16<<<cols / 64, 128>>>(x.as<float>(), packed.as<uint4>(), sums.as<float4>(), cols, n);
        check(cudaGetLastError());
    }
};

static vector<float> read_output(const Buffer &out) {
    vector<float> host(out.bytes / sizeof(float));
    check(cudaMemcpy(host.data(), out.ptr, out.bytes, cudaMemcpyDeviceToHost));
    return host;
}

static u32 bits_of(float value) {
    u32 bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

template <class T>
static void diagnose(const char *label, const vector<float> &actual, const vector<T> &ref,
                     bool invalid_only) {
    size_t unwritten = 0, nonfinite = 0, invalid_ref = 0, failed = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const u32 bits = bits_of(actual[i]);
        unwritten += bits == 0xffffffffu;
        nonfinite += bits != 0xffffffffu && !std::isfinite(actual[i]);
        invalid_ref += !std::isfinite(ref[i]);
        const bool invalid = !std::isfinite(actual[i]) || !std::isfinite(ref[i]);
        if (!invalid && (invalid_only || bits == bits_of(float(ref[i]))))
            continue;
        if (failed++ < 3)
            std::fprintf(stderr,
                         "%s index=%zu actual=%g bits=0x%08x expected=%.10g expected_f32_bits=0x%08x\n",
                         label, i, actual[i], bits, double(ref[i]), bits_of(float(ref[i])));
    }
    std::fprintf(stderr,
                 "%s failed=%zu/%zu unwritten_ffffffff=%zu other_nonfinite=%zu nonfinite_total=%zu "
                 "invalid_reference=%zu\n",
                 label, failed, ref.size(), unwritten, nonfinite, unwritten + nonfinite, invalid_ref);
}

template <class T> static bool compare(const char *label, const vector<float> &actual, const vector<T> &ref) {
    double err = 0, norm = 0, peak = 0;
    size_t changed = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(ref[i])) {
            diagnose(label, actual, ref, true);
            throw std::runtime_error("nonfinite or unwritten output");
        }
        double diff = actual[i] - double(ref[i]);
        if constexpr (std::is_same_v<T, float>)
            changed += std::memcmp(&actual[i], &ref[i], sizeof(float)) != 0;
        else
            changed += diff != 0;
        err += diff * diff;
        norm += double(ref[i]) * ref[i];
        peak = std::max(peak, std::abs(diff));
    }
    double relative = std::sqrt(err / std::max(norm, 1e-30));
    std::printf(" %s[max_abs=%.7g rel_l2=%.7g changed=%zu/%zu]", label, peak, relative, changed, ref.size());
    if (relative > 1e-5)
        diagnose(label, actual, ref, false);
    return relative <= 1e-5;
}

// Use the same split-major order as rms_pack_short<8>, without any model-specific
// residual, gate or normalization work. One element is independent of all other rows.
__global__ void sum_partials(const float *partial, float *out, size_t elements) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    pdl_wait();
    if (i < elements) {
        float sum = 0.f;
#pragma unroll
        for (int split = 0; split < 8; ++split)
            sum = __fadd_rn(sum, partial[split * elements + i]);
        out[i] = sum;
    }
    pdl_signal();
}

// Inspect the actual captured CUDA functions, including packing and reduction nodes.
static void report_dispatch(cudaGraph_t graph, int loops) {
    size_t count = 0;
    check(cudaGraphGetNodes(graph, nullptr, &count));
    vector<cudaGraphNode_t> nodes(count);
    check(cudaGraphGetNodes(graph, nodes.data(), &count));
    std::vector<void *> seen;
    for (auto node : nodes) {
        cudaKernelNodeParams p{};
        check(cudaGraphKernelNodeGetParams(node, &p));
        if (std::find(seen.begin(), seen.end(), p.func) != seen.end())
            continue;
        seen.push_back(p.func);
        const char *name = nullptr;
        if (p.func == (void *)prepare_x_k16)
            name = "prepare_x_k16";
        if (p.func == (void *)gemv_k16<4, 4, false>)
            name = "gemv_k16<4,4,false>";
        if (p.func == (void *)gemv_k16<8, 4, false>)
            name = "gemv_k16<8,4,false>";
        if (p.func == (void *)gemv_k16_splitk<8, 4, 4, true>)
            name = "gemv_k16_splitk<8,4,4,true>";
        if (p.func == (void *)sum_partials)
            name = "sum_partials";
        if (p.func == (void *)rms_pack_short<8>)
            name = "rms_pack_short<8>";
        require(name != nullptr, "unexpected GEMV graph node");
        std::printf("dispatch=%s grid=%ux%u threads=%u nodes_per_step=%zu\n", name, p.gridDim.x, p.gridDim.y,
                    p.blockDim.x, count / loops);
    }
}

struct Bench {
    Stream stream{false};
    size_t l2;
    std::unique_ptr<Device> gpu;
    bool hot_only = false;
    explicit Bench(size_t l2) : l2(l2) {}
    int banks(size_t bytes) const { return hot_only ? 1 : int(2 * l2 / bytes) + 1; }

    template <class Fn>
    void run(const string &name, size_t bytes, Buffer &out, const vector<double> &ref, bool candidate,
             Fn launch, const Buffer *scratch = nullptr) {
        int variants = candidate ? 2 : 1;
        cudaStream_t st = gpu ? gpu->stream.value : stream.value;
        check(cudaDeviceSynchronize());
        std::printf("%s", name.c_str());
        auto poison = [&] {
            check(cudaMemsetAsync(out.ptr, 0xff, out.bytes, st));
            if (scratch)
                check(cudaMemsetAsync(scratch->ptr, 0xff, scratch->bytes, st));
        };
        vector<float> result[2];
        bool ok = true;
        for (int v = 0; v < variants; ++v) {
            poison();
            launch(v, 0, st);
            check(cudaGetLastError());
            check(cudaStreamSynchronize(st));
            result[v] = read_output(out);
            ok &= compare(v ? "candidate_cpu" : "cpp_cpu", result[v], ref);
            if (v)
                ok &= compare("candidate_cpp", result[v], result[0]);
        }
        std::puts("");
        require(ok, "relative L2 error above 1e-5");
        for (int pass = 0; pass < (banks(bytes) > 1 ? 2 : 1); ++pass) {
            const int count = pass == 0 ? 1 : banks(bytes);
            const int loops = ((64 + count - 1) / count) * count;
            Graph graphs[2];
            for (int v = 0; v < variants; ++v) {
                cudaGraph_t graph{};
                check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                for (int i = 0; i < loops; ++i)
                    launch(v, i % count, st);
                check(cudaStreamEndCapture(st, &graph));
                if (gpu && v == 0 && count == 1)
                    report_dispatch(graph, loops);
                check(cudaGraphInstantiate(&graphs[v].exec, graph, 0));
                check(cudaGraphDestroy(graph));
                poison();
                for (int i = 0; i < 4; ++i)
                    check(cudaGraphLaunch(graphs[v].exec, st));
                check(cudaStreamSynchronize(st));
                auto replay = read_output(out);
                if (std::memcmp(replay.data(), result[v].data(), out.bytes) != 0) {
                    diagnose(v ? "candidate_graph" : "cpp_graph", replay, result[v], false);
                    throw std::runtime_error("graph replay differs from direct launch");
                }
            }
            Event start, end;
            vector<float> times[2];
            for (int round = 0; round < 11; ++round) {
                for (int j = 0; j < variants; ++j) {
                    int v = (j + round) % variants;
                    check(cudaEventRecord(start.value, st));
                    check(cudaGraphLaunch(graphs[v].exec, st));
                    check(cudaEventRecord(end.value, st));
                    check(cudaEventSynchronize(end.value));
                    float ms;
                    check(cudaEventElapsedTime(&ms, start.value, end.value));
                    times[v].push_back(ms * 1000.f / loops);
                }
            }
            std::printf("%s banks=%d weight_bytes=%zu graph_steps=%d", name.c_str(), count, bytes * count,
                        loops);
            for (int v = 0; v < variants; ++v) {
                auto &t = times[v];
                std::sort(t.begin(), t.end());
                std::printf(" %s_us=%.4f[p10=%.4f p90=%.4f]", v ? "candidate" : "cpp", t[5], t[1], t[9]);
            }
            if (candidate)
                std::printf(" speedup=%.4f", times[0][5] / times[1][5]);
            std::puts("");
        }
    }
};

static void experts(Bench &bench, const string &op, const string &ptx, int n, bool shared, int threads) {
    const int slots = n * 8;
    vector<u32> route(slots);
    if (trace)
        read_trace(route);
    else
        for (int i = 0; i < slots; ++i)
            route[i] = (i % 8 * 5 + i / 8 * 3 + 1) % 16;
    const int expert_count = trace ? 1 + int(*std::max_element(route.begin(), route.end())) : 16;
    require(expert_count >= 8 && expert_count <= 256, "invalid expert count");
    Buffer ids(slots * sizeof(u32)), indices(slots * DraftWidth * sizeof(u32));
    Buffer tiles(slots * sizeof(ExpertTile)), length(sizeof(u32));
    check(cudaMemcpy(ids.ptr, route.data(), ids.bytes, cudaMemcpyHostToDevice));
    Groups groups{nullptr, indices.as<u32>(), tiles.as<ExpertTile>(), length.as<u32>()};
    group_small_experts<<<1, 256>>>(ids.as<u32>(), n, groups);
    check(cudaGetLastError());
    u32 used;
    check(cudaMemcpy(&used, length.ptr, sizeof(used), cudaMemcpyDeviceToHost));
    require(used >= 8 && used <= std::min(slots, expert_count), "invalid grouped route length");
    if (trace)
        require(used == expert_count, "expected compact expert ids");
    const size_t bytes = bytes_per_matrix(512, Hidden) * (used + shared);
    const int banks = bench.banks(2 * bytes), down_banks = bench.banks(bytes);
    Activation x(n, Hidden);
    Affine gate(512, Hidden, expert_count, banks, 2), up(512, Hidden, expert_count, banks, 3);
    std::unique_ptr<Affine> gate_s, up_s;
    if (shared) {
        gate_s = std::make_unique<Affine>(512, Hidden, 1, banks, 4);
        up_s = std::make_unique<Affine>(512, Hidden, 1, banks, 5);
    }
    const int total = slots + (shared ? n : 0);
    Buffer inner(total * 512 * sizeof(float));
    float *mid = inner.as<float>(), *ms = shared ? mid + slots * 512 : nullptr;
    const bool grouped = n > 1 || shared;
    const dim3 up_grid(32, slots + shared), down_grid(128, slots + shared);
    const string suffix = grouped ? "_grouped_rust" : "_rust";
    auto launch_up = [&](const Module *m, int bank, cudaStream_t st) {
        Matrix g = gate.at(bank), u = up.at(bank), gs = shared ? gate_s->at(bank) : Matrix{},
               us = shared ? up_s->at(bank) : Matrix{};
        if (m) {
            int nt = threads ? threads : 256;
            if (m->entry == "expert_up_pair")
                m->launch(st, up_grid, nt, g.pw, g.psb, u.pw, u.psb, x.xp, x.gsum, ids.ptr, mid, groups.slots,
                          groups.tiles, groups.length, gs.pw, gs.psb, us.pw, us.psb, ms, n, int(shared),
                          g.rows, g.cols, slots / n);
            else if (grouped)
                m->launch(st, up_grid, nt, g.pw, g.psb, u.pw, u.psb, x.xp, x.gsum, ids.ptr, mid, groups.slots,
                          groups.tiles, groups.length, gs.pw, gs.psb, us.pw, us.psb, ms, n, int(shared));
            else
                m->launch(st, up_grid, nt, g.pw, g.psb, u.pw, u.psb, x.xp, x.gsum, ids.ptr, mid);
        } else if (shared) {
            moe_up_k16<8, true>
                <<<up_grid, 256, 0, st>>>(g, u, gs, us, x.xp, x.gsum, ids.as<u32>(), groups, mid, ms, n);
        } else {
            moe_up_k16<8, false>
                <<<up_grid, 256, 0, st>>>(g, u, gs, us, x.xp, x.gsum, ids.as<u32>(), groups, mid, ms, n);
        }
    };
    if (op != "moe_down") {
        vector<double> ref(total * 512);
        for (int i = 0; i < total; ++i) {
            bool s = i >= slots;
            int e = s ? 0 : route[i];
            const float *input = x.host.data() + (s ? i - slots : i / 8) * Hidden;
            for (int r = 0; r < 512; ++r) {
                double a = (s ? *gate_s : gate).dot(e, r, input);
                double b = (s ? *up_s : up).dot(e, r, input);
                ref[i * 512 + r] = a / (1. + std::exp(-a)) * b;
            }
        }
        Module m(ptx, "moe_up" + suffix);
        bench.run("moe_up", 2 * bytes, inner, ref, m.kernel != nullptr,
                  [&](bool alt, int bank, cudaStream_t st) { launch_up(alt ? &m : nullptr, bank, st); });
    }
    if (op == "moe_up")
        return;
    launch_up(nullptr, 0, nullptr);
    check(cudaGetLastError());
    auto inputs = read_output(inner);
    Affine down(Hidden, 512, expert_count, down_banks, 6);
    std::unique_ptr<Affine> down_s;
    if (shared)
        down_s = std::make_unique<Affine>(Hidden, 512, 1, down_banks, 7);
    Buffer out(total * Hidden * sizeof(float));
    float *routed = out.as<float>(), *y = shared ? routed + slots * Hidden : nullptr;
    vector<double> ref(total * Hidden);
    for (int i = 0; i < total; ++i) {
        bool s = i >= slots;
        for (int r = 0; r < Hidden; ++r)
            ref[i * Hidden + r] = (s ? *down_s : down).dot(s ? 0 : route[i], r, inputs.data() + i * 512);
    }
    Module m(ptx, "moe_down" + suffix);
    // The reuse variant packs every active row inside the measured stream.
    const bool reuse = m.entry == "moe_down_reuse";
    const int stride = down.cols + (down.cols / 64) * 2;
    Buffer packed(reuse ? size_t(total) * stride * sizeof(u32) : 0);
    Module prepare(reuse ? ptx.substr(0, ptx.rfind(':')) : "-", "prepare_down");
    bench.run(
        "moe_down", bytes, out, ref, m.kernel != nullptr,
        [&](bool alt, int bank, cudaStream_t st) {
            Matrix d = down.at(bank), ds = shared ? down_s->at(bank) : Matrix{};
            if (alt) {
                int nt = threads ? threads : 128;
                if (m.entry == "expert_down_direct") {
                    m.launch(st, down_grid, nt, d.pw, d.psb, mid, ids.ptr, routed, groups.slots, groups.tiles,
                             groups.length, ds.pw, ds.psb, ms, y, n, int(shared), d.rows, d.cols, slots / n);
                } else if (reuse) {
                    auto data = packed.as<u32>();
                    prepare.launch(st, total, 32, mid, data);
                    m.launch(st, down_grid, nt, d.pw, d.psb, data, ids.ptr, routed, groups.slots,
                             groups.tiles, groups.length, ds.pw, ds.psb,
                             shared ? data + slots * stride : nullptr, y, n, int(shared));
                } else if (grouped)
                    m.launch(st, down_grid, nt, d.pw, d.psb, mid, ids.ptr, routed, groups.slots, groups.tiles,
                             groups.length, ds.pw, ds.psb, ms, y, n, int(shared));
                else
                    m.launch(st, down_grid, nt, d.pw, d.psb, mid, ids.ptr, routed);
            } else if (shared) {
                moe_down_k16<4, true>
                    <<<down_grid, 128, 0, st>>>(d, ds, mid, ms, ids.as<u32>(), groups, routed, y, n);
            } else {
                moe_down_k16<4, false>
                    <<<down_grid, 128, 0, st>>>(d, ds, mid, ms, ids.as<u32>(), groups, routed, y, n);
            }
        },
        packed.bytes ? &packed : nullptr);
}

// Compare the complete projection + residual injection + packed RMS operation. Keep
// the incoming residual immutable so every graph replay sees identical layer inputs.
struct Inject {
    Buffer streams, gain, gamma, partial, packed, sums;

    Inject(int n, vector<double> &reference)
        : streams(n * Width * sizeof(float)), gain(4 * n * sizeof(float)), gamma(Width * sizeof(bf16)),
          partial(8 * n * Hidden * sizeof(float)), packed(Width / 64 * 128 * sizeof(uint4)),
          sums(Width / 64 * 8 * sizeof(float4)) {
        vector<float> residual(n * Width), logits(n * 4);
        vector<bf16> weight(Width);
        read_trace(residual);
        read_trace(logits);
        read_trace(weight);
        check(cudaMemcpy(streams.ptr, residual.data(), streams.bytes, cudaMemcpyHostToDevice));
        check(cudaMemcpy(gain.ptr, logits.data(), gain.bytes, cudaMemcpyHostToDevice));
        check(cudaMemcpy(gamma.ptr, weight.data(), gamma.bytes, cudaMemcpyHostToDevice));
        auto block = std::move(reference);
        reference.resize(n * Width * 2);
        for (int br = 0; br < 4 * n; ++br) {
            double scale = 2. / (1. + std::exp(-logits[br] / 4.));
            double sq = 0.;
            for (int k = 0; k < Hidden; ++k) {
                int i = br * Hidden + k;
                double v = residual[i] + scale * block[br / 4 * Hidden + k];
                reference[i] = v;
                sq += v * v;
            }
            double inv = 1. / std::sqrt(sq / Hidden + 1e-6);
            for (int k = 0; k < Hidden; ++k) {
                int i = br * Hidden + k;
                reference[n * Width + i] = reference[i] * inv * (1. + float(weight[i % Width]));
            }
        }
    }
    template <int Splits> void finish(Device &gpu, float *out, int n) {
        launch_pdl(n * 4, 512, gpu.stream, rms_pack_short<Splits>, streams.as<const float>(), out,
                   partial.as<const float>(), gain.as<const float>(), gamma.as<const bf16>(), out + n * Width,
                   packed.as<uint4>(), sums.as<float4>(), n);
    }
};

static void projections_test(Bench &bench, const string &op, const string &ptx, int n, int threads, int rows,
                             int cols, const string &mode) {
    bool four = op == "project_four";
    const int parts[] = {Width, 4096, 32, 32};
    if (four) {
        rows = Width + 4096 + 64;
        cols = Hidden;
    }
    size_t bytes = bytes_per_matrix(rows, cols);

    vector<double> ref(rows * n);
    Activation x(n, cols);
    std::array<std::unique_ptr<Affine>, 4> matrices;
    int end[4]{};
    int count = four ? 4 : 1;
    for (int j = 0, offset = 0; j < count; ++j) {
        int height = four ? parts[j] : rows;
        matrices[j] = std::make_unique<Affine>(height, cols, 1, bench.banks(bytes), 19 + j);
        for (int t = 0; t < n; ++t)
            for (int r = 0; r < height; ++r)
                ref[offset * n + t * height + r] = matrices[j]->dot(0, r, x.host.data() + t * cols);
        offset += height;
        end[j] = offset / 16;
    }
    Buffer partials(mode == "partials" ? 8 * ref.size() * sizeof(float) : 0);
    std::unique_ptr<Inject> inject;
    if (mode == "split8")
        inject = std::make_unique<Inject>(n, ref);
    Buffer out(ref.size() * sizeof(float));
    Module m(ptx, op + "_rust");
    int nt = threads ? threads : 128;
    bench.run(
        op, bytes, out, ref, m.kernel != nullptr,
        [&](bool alt, int bank, cudaStream_t st) {
            Projection p[4]{};
            for (int j = 0; j < count; ++j)
                p[j] = {matrices[j]->at(bank), out.as<float>() + (j ? end[j - 1] * 16 * n : 0)};
            if (four) {
                if (alt)
                    m.launch(st, end[3], nt, x.xp, x.gsum, p[0].w.pw, p[0].w.psb, p[0].out, p[1].w.pw,
                             p[1].w.psb, p[1].out, p[2].w.pw, p[2].w.psb, p[2].out, p[3].w.pw, p[3].w.psb,
                             p[3].out, end[0], end[1], end[2], end[3], n, cols);
                else
                    project_four_k16<4, 4, true><<<end[3], 128, 0, st>>>(x.xp, x.gsum, p[0], p[1], p[2], p[3],
                                                                         end[0], end[1], end[2], n);
            } else if (alt) {
                if (mode == "linear")
                    prepare_x_k16<<<cols / 64, 128, 0, st>>>(x.x.as<float>(), x.packed.as<uint4>(),
                                                             x.sums.as<float4>(), cols, n);
                m.launch(st, end[0], nt, p[0].w.pw, p[0].w.psb, x.xp, x.gsum,
                         inject ? inject->partial.as<float>() : p[0].out, rows, cols, n);
                if (inject)
                    inject->finish<1>(*bench.gpu, p[0].out, n);
            } else if (partials.bytes) {
                linear_out_split8(*bench.gpu, p[0].w, x.x.as<float>(), partials.as<float>(),
                                  x.packed.as<uint4>(), x.sums.as<float4>(), n, true);
                launch_pdl((ref.size() + 255) / 256, 256, bench.gpu->stream, sum_partials,
                           partials.as<const float>(), p[0].out, ref.size());
            } else if (inject) {
                linear_out_split8(*bench.gpu, p[0].w, x.x.as<float>(), inject->partial.as<float>(),
                                  x.packed.as<uint4>(), x.sums.as<float4>(), n, true);
                inject->finish<8>(*bench.gpu, p[0].out, n);
            } else if (mode == "linear") {
                linear(*bench.gpu, p[0].w, x.x.as<float>(), p[0].out, n, x.packed.as<uint4>(),
                       x.sums.as<float4>());
            } else if (mode == "warp8") {
                gemv_k16<8, 4, false><<<end[0], 256, 0, st>>>(p[0].w, x.xp, x.gsum, p[0].out, n, rows);
            } else {
                gemv_k16<4, 4, false><<<end[0], 128, 0, st>>>(p[0].w, x.xp, x.gsum, p[0].out, n, rows);
            }
        },
        inject ? &inject->partial : (partials.bytes ? &partials : nullptr));
}

int main(int argc, char **argv) try {
    if (argc > 1 && string(argv[1]) == "--trace") {
        trace = true;
        --argc;
        ++argv;
    }
    bool hot_only = argc > 1 && string(argv[1]) == "--hot-only";
    if (hot_only) {
        --argc;
        ++argv;
    }
    string mode = "warp4";
    if (argc > 1 && string(argv[1]).rfind("--gemv=", 0) == 0) {
        mode = string(argv[1]).substr(7);
        --argc;
        ++argv;
    }
    string op = argc > 1 ? argv[1] : "all";
    string ptx = argc > 2 ? argv[2] : "-";
    int n = argc > 3 ? std::stoi(argv[3]) : 1;
    int shared = argc > 4 ? std::stoi(argv[4]) : 0;
    int threads = argc > 5 ? std::stoi(argv[5]) : 0;
    int rows = argc > 6 ? std::stoi(argv[6]) : 2048;
    int cols = argc > 7 ? std::stoi(argv[7]) : 4096;
    require(op == "all" || op == "moe_up" || op == "moe_down" || op == "gemv" || op == "project_four",
            "unknown kernel");
    require(n >= 1 && n <= DraftWidth && (shared == 0 || shared == 1), "invalid n or shared");
    require(rows > 0 && rows % 16 == 0 && cols > 0 && cols % 64 == 0,
            "expected rows divisible by 16 and cols by 64");
    require(mode != "partials" || cols % (8 * 64) == 0, "eight G64 splits require a multiple of 512 columns");
    int device;
    cudaDeviceProp prop;
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&prop, device));
    check(cudaFree(nullptr));
    Bench bench(prop.l2CacheSize);
    bench.hot_only = hot_only;
    if (mode != "warp4") {
        require(op == "gemv" &&
                    (mode == "warp8" || mode == "linear" || mode == "split8" || mode == "partials"),
                "invalid GEMV mode");
        require(mode != "split8" || (trace && rows == Hidden && cols == 4096),
                "split8 requires a layer-zero trace");
        const char *env = std::getenv("NFLUX_CUDA_DISPATCH");
        bool baseline = env && string(env) == "baseline";
        require(!env || baseline || string(env) == "auto", "unexpected NFLUX_CUDA_DISPATCH");
        bench.gpu = std::make_unique<Device>(
            DeviceCaps{prop.major, prop.multiProcessorCount, prop.l2CacheSize, int(baseline)});
        std::printf("mode=%s SMs=%d pair_ctas=%d split2_ctas=%d baseline=%d\n", mode.c_str(),
                    prop.multiProcessorCount, bench.gpu->dispatch.pair_ctas, bench.gpu->dispatch.split2_ctas,
                    int(baseline));
    }
    std::printf("%s G64 INT4 %s L2=%d n=%d shared=%d gemv=%dx%d\n", trace ? "layer0" : "synthetic", prop.name,
                prop.l2CacheSize, n, shared, rows, cols);
    if (op == "moe_up" || op == "moe_down" || op == "all")
        experts(bench, op, ptx, n, shared, threads);
    for (string target : {"gemv", "project_four"})
        if (op == target || op == "all")
            projections_test(bench, target, ptx, n, threads, rows, cols, mode);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
