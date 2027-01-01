// nvcc -std=c++17 -O3 -arch=native -Icrates/flux-cuda/kernels validation/cuda-rust/q38_reference.cu -lcuda -lcublas -lcublasLt -o .work/q38_reference
// --op fp4_n1,fp4_mma,gate_fp4,fp8_mma,multi_fp8,gdn_i8 --n 1,2,4,8
// --ptx FILE adds a Driver API comparison with q38_<op> or --entry SYMBOL.
// --grid X --grid-y Y --threads T --smem BYTES affect only the PTX launch.
// --rows M --cols K set matrix size. Set --rows1 and --rows2 for multi_fp8.
// --cpp-threads 128|256 selects MMA variants. --row1 1 selects one row per warp for FP4 n=1.
// --mx 1 selects MXFP4. --blockwise 1 selects block FP8. --k-heads / --v-heads configure GDN.
// --graph 1 --chain 8 times eight nodes per replay. --repeat 0 checks only.
// --banks 1 reuses weights. --banks auto rotates independent copies covering >=2x L2.
// --banks N selects an explicit count. Graphs round the node count up to whole cycles.
// Only weights and scales rotate. Inputs and outputs are reused. Payload is logical
// traffic, not an HBM counter. --trace 1 consumes one projection from q38_trace.py.
// PTX comparisons are bitwise unless --atol and/or --rtol are supplied.
// Synthetic layout checks and isolated timing. Packing, graph setup and host copies are outside the events.
#include <cuda.h>
#include "network.cuh"
#include "standard.cuh"
#include <array>
#include <climits>
#include <functional>
#include <random>
#include <sstream>
#include <map>

using namespace flux;
using std::vector;
using Action = std::function<void()>;

static void driver(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char *err = nullptr;
        cuGetErrorString(status, &err);
        throw std::runtime_error(err ? err : "CUDA Driver API failure");
    }
}

struct Config {
    string op, entry, file;
    int rows = 0, rows1 = 1024, rows2 = 1024, cols = 0;
    int threads = 0, grid = 0, grid_y = 0, smem = 0, cpp_threads = 0;
    int repeat = 50, trials = 5, chain = 1, k_heads = 16, v_heads = 48;
    bool mx = false, blockwise = false, pdl = false, graph = true, row1 = false;
    float atol = 0, rtol = 0;
    int banks = 1;
    size_t l2 = 0;
    bool trace = false;
    CUfunction function = nullptr;
};

static vector<string> split(const string &text) {
    std::istringstream in(text);
    vector<string> result;
    for (string s; std::getline(in, s, ',');) result.push_back(s);
    require(!result.empty(), "Empty list");
    return result;
}

struct Grid {
    int x, y, threads;
    Grid candidate(const Config &c) const {
        return {c.grid ? c.grid : x, c.grid_y ? c.grid_y : y, c.threads ? c.threads : threads};
    }

    template <class... Args>
    void launch(const Config &c, Stream &stream, Args... args) const {
        void *params[] = {&args...};
        if (!stream.pdl) {
            driver(cuLaunchKernel(c.function, x, y, 1, threads, 1, 1, c.smem, stream.value, params, nullptr));
        } else {
            CUlaunchAttribute attr{};
            attr.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
            attr.value.programmaticStreamSerializationAllowed = 1;
            CUlaunchConfig config{};
            config.gridDimX = x; config.gridDimY = y; config.gridDimZ = 1;
            config.blockDimX = threads; config.blockDimY = 1; config.blockDimZ = 1;
            config.hStream = stream.value;
            config.sharedMemBytes = c.smem;
            config.attrs = &attr; config.numAttrs = 1;
            driver(cuLaunchKernelEx(&config, c.function, params, nullptr));
        }
    }
};

struct Runner {
    Action kernel;
    Stream &stream;
    Graph captured;
    bool graph;
    Runner(Action fn, Stream &s, bool use_graph, int nodes = 1) : kernel(fn), stream(s), graph(use_graph) {
        if (!graph) return;
        cudaGraph_t g{};
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < nodes; ++i) kernel();
        check(cudaGetLastError());
        check(cudaStreamEndCapture(stream, &g));
        auto status = cudaGraphInstantiate(&captured.exec, g, 0);
        cudaGraphDestroy(g);
        check(status);
    }
    void run() {
        if (graph) check(cudaGraphLaunch(captured.exec, stream));
        else kernel();
    }
};

struct Output {
    static constexpr int guard = 32;
    size_t count;
    Buffer storage;
    explicit Output(size_t elems) : count(elems), storage((elems + 2 * guard) * sizeof(float)) {}
    float *ptr() { return storage.as<float>() + guard; }
    void clear(Stream &s) { check(cudaMemsetAsync(storage.ptr, 0xff, storage.bytes, s)); }
    vector<float> read() {
        vector<float> data(count + 2 * guard);
        check(cudaMemcpy(data.data(), storage.ptr, storage.bytes, cudaMemcpyDeviceToHost));
        for (int i = 0; i < guard; ++i) {
            u32 left, right;
            std::memcpy(&left, &data[i], 4);
            std::memcpy(&right, &data[count + guard + i], 4);
            require(left == ~0u && right == ~0u, "output guard modified");
        }
        for (size_t i = guard; i < guard + count; ++i)
            if (!std::isfinite(data[i])) throw std::runtime_error("nonfinite output at " + std::to_string(i - guard));
        return vector<float>(data.begin() + guard, data.end() - guard);
    }
};

static void compare(const Config &c, const vector<float> &a, const vector<float> &b) {
    size_t different = 0, bad = 0, worst = 0;
    float err = 0, rel = 0;
    require(a.size() == b.size(), "output length");
    for (size_t i = 0; i < a.size(); ++i) {
        different += std::memcmp(&a[i], &b[i], 4) != 0;
        float diff = std::abs(a[i] - b[i]);
        rel = std::max(rel, diff / std::max(1e-30f, std::abs(a[i])));
        if (diff > err) { err = diff; worst = i; }
        bad += diff > c.atol + c.rtol * std::abs(a[i]);
    }
    std::printf(" bitdiff=%zu/%zu max_abs=%.9g max_rel=%.9g worst=%zu cpp=%.9g ptx=%.9g", different, a.size(), err, rel,
                worst, a[worst], b[worst]);
    require(!bad && (c.atol || c.rtol || !different), "PTX output mismatch");
}

static void exercise(const Config &c, Stream &s, Grid g, Action cpp, Action ptx, Action reset,
                     std::function<vector<float>(bool)> read, size_t payload) {
    Runner a(cpp, s, c.graph);
    std::unique_ptr<Runner> b;
    if (c.function) b = std::make_unique<Runner>(ptx, s, c.graph);
    Grid p = g.candidate(c);
    std::printf(" cpp=%dx%d/%d kernel_pdl=%d", g.x, g.y, g.threads, s.pdl);
    if (b) std::printf(" ptx=%dx%d/%d dyn_smem=%d", p.x, p.y, p.threads, c.smem);
    auto verify = [&](Runner &r, bool original) {
        reset();
        r.run();
        check(cudaGetLastError());
        check(cudaStreamSynchronize(s));
        return read(original);
    };
    auto ref = verify(a, true);
    if (b) compare(c, ref, verify(*b, false));
    if (c.banks > 1 && c.op != "gdn_i8") {
        // Check the last copy separately. Capturing only the first pointer
        // cannot validate the replica offset and the swizzled scale pointer.
        reset();
        for (int i = 0; i < c.banks; ++i) cpp();
        check(cudaStreamSynchronize(s));
        auto tail = read(false);
        require(!std::memcmp(ref.data(), tail.data(), ref.size() * sizeof(float)), "bank rotation mismatch");
        if (b) {
            reset();
            for (int i = 0; i < c.banks; ++i) ptx();
            check(cudaStreamSynchronize(s));
            std::printf(" tail_bank");
            compare(c, ref, read(false));
        }
    }
    if (c.repeat == 0) { std::puts(""); return; }
    std::unique_ptr<Runner> group_a, group_b;
    if (c.chain > 1) {
        group_a = std::make_unique<Runner>(cpp, s, true, c.chain);
        if (b) group_b = std::make_unique<Runner>(ptx, s, true, c.chain);
    }
    Runner *ta_run = group_a ? group_a.get() : &a;
    Runner *tb_run = group_b ? group_b.get() : b.get();
    Event begin, end;
    auto elapsed = [&](Runner &r) {
        reset();
        check(cudaEventRecord(begin.value, s));
        for (int i = 0; i < c.repeat; ++i) r.run();
        check(cudaEventRecord(end.value, s));
        check(cudaEventSynchronize(end.value));
        float ms;
        check(cudaEventElapsedTime(&ms, begin.value, end.value));
        return 1000.f * ms / c.repeat / c.chain;
    };
    for (auto r : {ta_run, tb_run}) if (r) {
        reset();
        for (int i = 0; i < 8; ++i) r->run();
        check(cudaStreamSynchronize(s));
    }
    vector<float> ta, tb;
    for (int i = 0; i < c.trials; ++i) {
        if (b && (i & 1)) tb.push_back(elapsed(*tb_run));
        ta.push_back(elapsed(*ta_run));
        if (b && !(i & 1)) tb.push_back(elapsed(*tb_run));
    }
    auto median = [](vector<float> &v) {
        std::sort(v.begin(), v.end());
        return (v[v.size() / 2] + v[(v.size() - 1) / 2]) * .5;
    };
    double t = median(ta);
    std::printf(" cpp_us=%.4f payload_GBs=%.2f", t, payload / (1000. * t));
    if (b) {
        double u = median(tb);
        std::printf(" ptx_us=%.4f ratio=%.4f", u, t / u);
    }
    std::puts("");
}

static void receive(void *dst, size_t count) {
    require(std::fread(dst, 1, count, stdin) == count, "truncated Q38 tensor stream");
}

static float fp8(uint8_t x) {
    auto h = __nv_cvt_fp8_to_halfraw(x, __NV_E4M3);
    return __half2float(__half(h));
}

struct Weight {
    Matrix w{};
    bool fp4, mx, block;
    Buffer weights, scales;
    vector<uint8_t> bytes, sf;
    vector<float> blocks;
    std::unique_ptr<Buffer> copies;
    size_t weight_stride = 0, scale_stride = 0;
    bool raw_scales = false;

    void replicate(int count) {
        if (count == 1) return;
        weight_stride = (weights.bytes + 255) & ~size_t(255);
        scale_stride = (scales.bytes + 255) & ~size_t(255);
        size_t stride = weight_stride + scale_stride;
        size_t free_bytes, total;
        check(cudaMemGetInfo(&free_bytes, &total));
        require(size_t(count - 1) <= free_bytes / stride, "weight banks exceed available device memory");
        copies = std::make_unique<Buffer>(stride * (count - 1));
        auto dst = copies->as<uint8_t>();
        check(cudaMemcpy(dst, weights.ptr, weights.bytes, cudaMemcpyDeviceToDevice));
        if (scales.bytes)
            check(cudaMemcpy(dst + weight_stride, scales.ptr, scales.bytes, cudaMemcpyDeviceToDevice));
        for (size_t done = stride; done < copies->bytes; done *= 2)
            check(cudaMemcpy(dst + done, dst, std::min(done, copies->bytes - done), cudaMemcpyDeviceToDevice));
    }

    Matrix at(int bank) const {
        if (!bank) return w;
        Matrix m = w;
        m.lt_w = copies->as<uint8_t>() + size_t(bank - 1) * (weight_stride + scale_stride);
        if (mx) m.raw_s = m.lt_w + weight_stride;
        else if (fp4) m.lt_sw = m.lt_w + weight_stride;
        else if (block) m.fp8_blk_s = reinterpret_cast<const float *>(m.lt_w + weight_stride);
        return m;
    }

    Weight(const Config &c, int rows, int cols, bool is4, int id)
        : fp4(is4), mx(fp4 && c.mx), block(!fp4 && c.blockwise),
          weights(size_t(rows) * cols / (fp4 ? 2 : 1)),
          scales(mx ? size_t(rows) * cols / 32 :
                    fp4 ? size_t((rows + 127) / 128) * 128 * cols / 16 :
                    block ? size_t((rows + 127) / 128) * (cols / 128) * 4 : 0),
          bytes(weights.bytes), sf(fp4 ? scales.bytes : 0), blocks(block ? scales.bytes / 4 : 0) {
        w.rows = rows; w.cols = cols; w.bits = mx ? 10 : fp4 ? 5 : 9;
        w.lt_w = weights.as<uint8_t>();
        w.global_scale = mx ? 1.f : (id ? 0.043f : 0.062f);
        w.fp8_w_scale = 0.035f + 0.01f * id;
        w.fp8_blk_s = block ? scales.as<float>() : nullptr;
        w.fp8_s_cols = cols / 128;
        w.fp8_per_tensor = !fp4 && !block;
        if (mx) w.raw_s = scales.as<uint8_t>();
        else if (fp4) w.lt_sw = scales.as<uint8_t>();
        if (c.trace) {
            u32 shape[3];
            float scale;
            receive(shape, sizeof(shape));
            receive(&scale, sizeof(scale));
            require(shape[0] == rows && shape[1] == cols && shape[2] == (fp4 ? 4 : 8) &&
                    std::isfinite(scale) && scale > 0, "invalid projection metadata");
            receive(bytes.data(), bytes.size());
            check(cudaMemcpy(weights.ptr, bytes.data(), weights.bytes, cudaMemcpyHostToDevice));
            if (fp4) {
                require((rows % 128) == 0 && (cols % 128) == 0, "NVFP4 trace alignment");
                w.global_scale = scale;
                receive(sf.data(), sf.size());
                raw_scales = true;
                Buffer raw(sf.size());
                check(cudaMemcpy(raw.ptr, sf.data(), sf.size(), cudaMemcpyHostToDevice));
                swizzle_nvfp4_scales<<<dim3(rows, (cols / 64 + 127) / 128), 128>>>(
                    raw.as<uint8_t>(), scales.as<uint8_t>(), rows, cols);
                check(cudaGetLastError());
                check(cudaStreamSynchronize(nullptr));
            } else {
                w.fp8_w_scale = scale;
            }
            return;
        }
        std::mt19937 rng(5381 + id);
        for (auto &v : bytes) {
            unsigned t = rng();
            v = fp4 ? uint8_t(t) : uint8_t((t & 128) | (t % 72));
        }
        for (auto &v : sf) v = mx ? 120 + rng() % 3 : 24 + rng() % 32;
        for (auto &v : blocks) v = (16 + rng() % 31) * (1.f / 1024.f);
        check(cudaMemcpy(weights.ptr, bytes.data(), weights.bytes, cudaMemcpyHostToDevice));
        if (scales.bytes)
            check(cudaMemcpy(scales.ptr, fp4 ? (void *)sf.data() : (void *)blocks.data(),
                             scales.bytes, cudaMemcpyHostToDevice));
    }

    double dot(int row, const float *x, bool single) const {
        auto half = [](float a) { return __half2float(__float2half_rn(a)); };
        auto packed = [&](float a) { return .25f * half(std::clamp(a * 4.f, -65504.f, 65504.f)); };
        static constexpr float mag[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
        auto e2m1 = [&](int k) {
            int v = bytes[(size_t(row) * w.cols + k) / 2] >> ((k & 1) * 4);
            return (v & 8 ? -1 : 1) * mag[v & 7];
        };
        double sum = 0;
        if (!fp4) {
            for (int k = 0; k < w.cols; ++k) {
                float scale = block ? blocks[(row / 128) * (w.cols / 128) + k / 128] : w.fp8_w_scale;
                sum += double(fp8(bytes[size_t(row) * w.cols + k])) * packed(x[k]) * scale;
            }
            return sum;
        }
        int group = mx ? 32 : 16;
        for (int k = 0; k < w.cols; k += group) {
            size_t tile = size_t(row / 128) * (w.cols / 64) + k / 64;
            size_t offset = tile * 512 + (row % 32) * 16 + (row % 128 / 32) * 4 + (k / 16) % 4;
            if (raw_scales) offset = size_t(row) * (w.cols / 16) + k / 16;
            float scale = mx ? std::ldexp(1.f, int(sf[size_t(row) * (w.cols / 32) + k / 32]) - 127)
                             : fp8(sf[offset]) * w.global_scale;
            double q = 0;
            if (single) {
                for (int i = 0; i < group; i += 8) {
                    for (int b = 0; b < 2; ++b) {
                        float a = 0;
                        for (int j = k + i + b; j < k + i + 8; j += 2)
                            a = half(std::fma(e2m1(j), half(x[j] * .25f), a));
                        q += a * 4.f;
                    }
                }
            } else {
                for (int i = k; i < k + group; ++i) q += e2m1(i) * packed(x[i]);
            }
            sum += q * scale;
        }
        return sum;
    }
};

static void projection(Config c, const vector<int> &ns, Stream &s, const Dispatch &policy) {
    bool single = c.op == "fp4_n1", gate = c.op == "gate_fp4", multi = c.op == "multi_fp8";
    bool is4 = single || gate || c.op == "fp4_mma";
    require(is4 || multi || c.op == "fp8_mma", "unknown projection");
    int m = c.rows ? c.rows : (single || gate ? 17408 : multi ? 12288 : 5120);
    int k = c.cols ? c.cols : (c.op == "fp4_mma" ? 17408 : c.op == "fp8_mma" ? 6144 : 5120);
    int parts = multi ? (c.rows2 ? 3 : 2) : 1;
    require(!single || std::find(ns.begin(), ns.end(), 1) != ns.end(), "fp4_n1 requires n=1");
    require(m > 0 && k > 0 && k % (is4 ? 64 : 128) == 0, "bad weight shape");
    u32 activation = 0, available = 0;
    if (c.trace) {
        u32 header[4];
        receive(header, sizeof(header));
        activation = header[2];
        available = header[3];
        require(header[0] == 0x3833514e && header[1] == (gate ? 2 : parts) && activation <= 3 &&
                available <= 8 && (activation ? available >= *std::max_element(ns.begin(), ns.end()) : available == 0),
                "invalid Q38 trace header");
    }
    std::array<int, 3> rows{m, gate ? m : c.rows1, c.rows2};
    std::array<std::unique_ptr<Weight>, 3> matrices;
    MultiMat3 mm{};
    size_t payload = 0;
    mm.count = parts;
    for (int i = 0; i < (gate ? 2 : parts); ++i) {
        require(rows[i] > 0, "bad projection size");
        matrices[i] = std::make_unique<Weight>(c, rows[i], k, is4, i);
        auto &w = *matrices[i];
        mm.m[i] = w.w;
        mm.off[i + 1] = mm.off[i] + (rows[i] + 15) / 16;
        payload += w.weights.bytes + (is4 && !c.mx ? size_t(rows[i]) * (k / 16) : w.scales.bytes);
    }
    if (!c.banks) {
        require(c.l2 > 0, "unknown L2 capacity");
        c.banks = int(std::max(size_t(2), (2 * c.l2 + payload - 1) / payload));
    }
    if (c.graph) {
        size_t steps = (size_t(c.chain) + c.banks - 1) / c.banks * c.banks;
        require(steps <= size_t(INT_MAX), "graph too long");
        c.chain = int(steps);
    }
    for (int i = 0; i < (gate ? 2 : parts); ++i) matrices[i]->replicate(c.banks);
    check(cudaStreamSynchronize(nullptr));
    int tiles = mm.off[parts];
    bool wide = multi ? policy.wide_multi(tiles) : !gate && policy.narrow_gemv(m);
    int threads = single ? 64 : c.cpp_threads ? c.cpp_threads : (wide && k >= 2048 ? 256 : 128);
    require(single || threads == 128 || threads == 256, "C++ MMA needs 128 or 256 threads");
    int per_cta = c.row1 ? 2 : 4;
    Grid g{single ? (m + per_cta - 1) / per_cta : tiles, 1, threads};
    vector<float> x(size_t(8) * k);
    std::mt19937 rng(2026);
    for (auto &v : x) v = (int(rng() % 65536) - 32768) * (1.f / 131072);
    Buffer input(x.size() * 4), xp(size_t(k) * 32), sums(size_t(k) * 2);
    size_t active = size_t(available) * k;
    if (activation) receive(x.data(), active * sizeof(float));
    check(cudaMemcpy(input.ptr, x.data(), input.bytes, cudaMemcpyHostToDevice));
    if (activation == 2 || activation == 3) {
        vector<float> other(active);
        receive(other.data(), other.size() * sizeof(float));
        Buffer aux(other.size() * sizeof(float));
        check(cudaMemcpy(aux.ptr, other.data(), aux.bytes, cudaMemcpyHostToDevice));
        if (activation == 2)
            std_swiglu<<<(active + 1023) / 1024, 256, 0, s>>>(input.as<float>(), aux.as<float>(), active);
        else
            std_mul_sigmoid<<<(active + 1023) / 1024, 256, 0, s>>>(input.as<float>(), aux.as<float>(), active / 4);
        check(cudaStreamSynchronize(s));
        check(cudaMemcpy(x.data(), input.ptr, active * sizeof(float), cudaMemcpyDeviceToHost));
    }
    if (c.trace) require(std::fgetc(stdin) == EOF, "unexpected data after Q38 trace");
    const uint4 *packed = xp.as<uint4>();
    const __half2 *x2 = xp.as<__half2>();
    auto scale = [](Matrix w) { return w.raw_s ? w.raw_s : w.lt_sw; };
    for (int n : ns) {
        if (single && n != 1) continue;
        check(cudaMemsetAsync(xp.ptr, 0xff, xp.bytes, s));
        if (single)
            f32_to_h2_scaled4<<<(k + 1023) / 1024, 256, 0, s>>>(input.as<float>(), xp.as<__half2>(), k / 4);
        else
            prepare_x_k16<<<k / 64, 128, 0, s>>>(input.as<float>(), xp.as<uint4>(), sums.as<float4>(), k, n);
        check(cudaStreamSynchronize(s));
        std::array<std::unique_ptr<Output>, 3> result;
        for (int i = 0; i < parts; ++i) {
            result[i] = std::make_unique<Output>(size_t(n) * rows[i]);
            mm.out[i] = result[i]->ptr();
        }
        int cpp_idx = 0, ptx_idx = 0;
        auto next = [&](int &cursor) {
            for (int i = 0; i < (gate ? 2 : parts); ++i) mm.m[i] = matrices[i]->at(cursor);
            if (++cursor == c.banks) cursor = 0;
        };
        auto cpp = [&] {
            next(cpp_idx);
            Matrix a = mm.m[0], b = mm.m[1];
            auto dispatch = [&](auto warps, auto mode) {
                constexpr int W = decltype(warps)::value;
                constexpr bool M = decltype(mode)::value;
                if (single) {
                    auto fn = c.row1 ? gemv_fp4_rm_n1_l1_r1<M> : gemv_fp4_rm_n1_l1<M>;
                    launch_pdl(g.x, threads, s, fn, a, x2, mm.out[0]);
                } else if (gate)
                    launch_pdl(g.x, threads, s, gemv_gate_up_swiglu_fp4_rm_mma<W, M>, a, b, packed,
                               mm.out[0], n);
                else if (is4)
                    launch_pdl(g.x, threads, s, gemv_fp4_rm_mma<W, M>, a, packed, mm.out[0], n);
                else if (multi)
                    launch_pdl(g.x, threads, s, gemv_multi_fp8_rm_mma<W, M>, mm, packed, n);
                else
                    launch_pdl(g.x, threads, s, gemv_fp8_rm_mma<W, M>, a, packed, mm.out[0], n);
            };
            auto run = [&](auto warps) {
                if (is4 ? c.mx : c.blockwise) dispatch(warps, std::true_type{});
                else dispatch(warps, std::false_type{});
            };
            if (threads == 256) run(std::integral_constant<int, 8>{});
            else run(std::integral_constant<int, 4>{});
        };
        auto ptx = [&] {
            next(ptx_idx);
            Matrix a = mm.m[0], b = mm.m[1], d = mm.m[2];
            Grid p = g.candidate(c);
            if (gate)
                p.launch(c, s, a.lt_w, scale(a), b.lt_w, scale(b), packed, mm.out[0], m, k, n,
                         a.global_scale, b.global_scale, int(c.mx));
            else if (is4)
                p.launch(c, s, a.lt_w, scale(a), packed, mm.out[0], m, k, n, a.global_scale, int(c.mx));
            else if (multi)
                p.launch(c, s, a.lt_w, a.fp8_blk_s, b.lt_w, b.fp8_blk_s, d.lt_w, d.fp8_blk_s,
                         packed, mm.out[0], mm.out[1], mm.out[2], m, rows[1], rows[2], k, n,
                         a.fp8_w_scale, b.fp8_w_scale, d.fp8_w_scale, int(c.blockwise));
            else
                p.launch(c, s, a.lt_w, a.fp8_blk_s, packed, mm.out[0], m, k, n, a.fp8_w_scale, int(c.blockwise));
        };
        auto reset = [&] {
            cpp_idx = ptx_idx = 0;
            for (int i = 0; i < parts; ++i) result[i]->clear(s);
        };
        auto read = [&](bool original) {
            vector<float> all;
            double worst = 0;
            int samples = 0;
            for (int i = 0; i < parts; ++i) {
                auto y = result[i]->read();
                if (original) {
                    for (int t = 0; t < n; ++t) {
                        const float *xt = x.data() + t * k;
                        for (int r : {0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, rows[i] / 2, rows[i] - 1}) {
                            if (r >= rows[i]) continue;
                            double ref = matrices[i]->dot(r, xt, single);
                            if (gate) ref = (ref / (1 + std::exp(-ref))) * matrices[1]->dot(r, xt, false);
                            double err = std::abs(ref - y[t * rows[i] + r]);
                            worst = std::max(err, worst);
                            ++samples;
                            if (err > 2e-5 * (1 + std::abs(ref))) {
                                std::printf(" part=%d token=%d row=%d cpu=%.9g got=%.9g", i, t, r, ref,
                                            y[t * rows[i] + r]);
                                throw std::runtime_error("CPU projection sample mismatch");
                            }
                        }
                    }
                }
                all.insert(all.end(), y.begin(), y.end());
            }
            if (original) std::printf(" cpu_samples=%d cpu_max_abs=%.5g", samples, worst);
            return all;
        };
        std::printf("op=%s rows=%d+%d+%d cols=%d n=%d mode=%s", c.op.c_str(), m, parts > 1 ? rows[1] : 0,
                    parts > 2 ? rows[2] : 0, k, n, is4 ? c.mx ? "mx" : "nv" : c.blockwise ? "block" : "tensor");
        std::printf(" activation=%s banks=%d weight_set=%zu rotation_bytes=%zu nodes=%d",
                    activation == 0 ? "synthetic" : activation == 1 ? "direct" :
                    activation == 2 ? "gate-up" : "context-gate", c.banks, payload, payload * c.banks, c.chain);
        exercise(c, s, g, cpp, ptx, reset, read, payload);
    }
}

static void gdn(const Config &c, int n, Stream &s) {
    require(c.k_heads > 0 && c.v_heads > 0 && c.v_heads % c.k_heads == 0, "GDN head count");
    int k = c.k_heads * 128, v = c.v_heads * 128, width = 2 * k + v;
    size_t bytes = size_t(v) * 132, stride = bytes + 128;
    Buffer states(n * stride), original(states.bytes), pointers(n * sizeof(uint8_t *)),
           slots(n * sizeof(StdBatchSlot)), qkv(size_t(n) * width * 4), decay(n * c.v_heads * 4),
           beta(decay.bytes);
    Output out(size_t(n) * v);
    vector<StdBatchSlot> host_slots(n);
    vector<uint8_t *> ptrs(n);
    vector<uint8_t> initial(states.bytes, 0xa5);
    vector<float> x(n * width), d(n * c.v_heads), b(d.size());
    std::mt19937 rng(937);
    for (int r = 0; r < n; ++r) {
        size_t offset = (n - r - 1) * stride;
        ptrs[r] = states.as<uint8_t>() + offset;
        host_slots[r].recurrent = reinterpret_cast<float *>(ptrs[r]);
        uint8_t *row = initial.data() + offset;
        for (int ch = 0; ch < v; ++ch) {
            float sc = ch == 0 ? 0.f : float(1 + rng() % 4) / 4096.f;
            std::memcpy(row + v * 128 + ch * 4, &sc, 4);
            for (int j = 0; j < 128; ++j) row[ch * 128 + j] = ch == 0 ? 0 : uint8_t(int(rng() % 255) - 127);
        }
        for (int j = 0; j < width; ++j)
            x[r * width + j] = j == 2 * k ? 0.f : float(int(rng() % 31) - 15) / (j < 2 * k ? 128.f : 32.f);
    }
    for (size_t j = 0; j < d.size(); ++j) {
        d[j] = (12 + rng() % 4) / 16.f;
        b[j] = (1 + rng() % 3) / 4.f;
    }
    auto upload = [&](Buffer &dst, const auto &src) {
        check(cudaMemcpy(dst.ptr, src.data(), dst.bytes, cudaMemcpyHostToDevice));
    };
    upload(pointers, ptrs); upload(slots, host_slots); upload(original, initial);
    upload(qkv, x); upload(decay, d); upload(beta, b);
    Grid g{v / 8, n, 128};
    auto cpp = [&] {
        std_gdn_delta_rule_batch_i8<<<dim3(g.x, g.y), g.threads, 0, s>>>(
            slots.as<StdBatchSlot>(), 0, k, v, c.k_heads, c.v_heads,
            qkv.as<float>(), decay.as<float>(), beta.as<float>(), out.ptr());
    };
    auto ptx = [&] {
        g.candidate(c).launch(c, s, pointers.as<uint8_t *>(), qkv.as<float>(), decay.as<float>(),
                              beta.as<float>(), out.ptr(), c.k_heads, c.v_heads, n);
    };
    auto reset = [&] {
        check(cudaMemcpyAsync(states.ptr, original.ptr, states.bytes, cudaMemcpyDeviceToDevice, s));
        out.clear(s);
    };
    vector<uint8_t> reference(states.bytes);
    auto read = [&](bool cpp_run) {
        auto y = out.read();
        vector<uint8_t> got(states.bytes);
        check(cudaMemcpy(got.data(), states.ptr, states.bytes, cudaMemcpyDeviceToHost));
        if (!cpp_run) {
            size_t diff = 0;
            for (size_t i = 0; i < got.size(); ++i) diff += got[i] != reference[i];
            std::printf(" state_bytediff=%zu", diff);
            require(!diff, "GDN state mismatch");
            return y;
        }
        reference = got;
        double max_err = 0;
        for (int r = 0; r < n; ++r) {
            size_t offset = (n - 1 - r) * stride;
            const uint8_t *prior = initial.data() + offset, *after = got.data() + offset;
            require(!std::memcmp(prior + bytes, after + bytes, stride - bytes), "GDN state guard");
            for (int ch = 0; ch < v; ++ch) {
                int h = ch / 128, kh = h / (c.v_heads / c.k_heads);
                int idx = r * c.v_heads + h;
                const float *q = &x[r * width + kh * 128], *key = q + k;
                float sc, next, state[128], peak = 0;
                std::memcpy(&sc, prior + v * 128 + ch * 4, 4);
                std::memcpy(&next, after + v * 128 + ch * 4, 4);
                double pred = 0, value = 0;
                for (int j = 0; j < 128; ++j) {
                    state[j] = int8_t(prior[ch * 128 + j]) * sc * d[idx];
                    pred += double(state[j]) * key[j];
                }
                float err = (x[r * width + 2 * k + ch] - float(pred)) * b[idx];
                for (int j = 0; j < 128; ++j) {
                    state[j] = std::fma(key[j], err, state[j]);
                    peak = std::max(peak, std::abs(state[j]));
                    value += double(state[j]) * q[j];
                }
                max_err = std::max(max_err, std::abs(value - y[r * v + ch]));
                require(next == peak * (1.f / 127.f), "GDN scale mismatch");
                float inv = peak ? 127.f / peak : 0;
                for (int j = 0; j < 128; ++j) {
                    int target = std::clamp(int(std::nearbyint(state[j] * inv)), -127, 127);
                    if (int8_t(after[ch * 128 + j]) != target) throw std::runtime_error("GDN i8 mismatch");
                }
            }
        }
        std::printf(" cpu_samples=%zu cpu_max_abs=%.5g state=checked", y.size(), max_err);
        require(max_err < 2e-6, "GDN output mismatch");
        return y;
    };
    std::printf("op=gdn_i8 k_heads=%d v_heads=%d n=%d", c.k_heads, c.v_heads, n);
    exercise(c, s, g, cpp, ptx, reset, read, 2 * n * bytes);
}

int main(int argc, char **argv) try {
    Config c;
    string ops = "fp4_n1,fp4_mma,gate_fp4,fp8_mma,multi_fp8,gdn_i8", counts;
    std::map<string, int *> ints{{"--rows",&c.rows},{"--rows1",&c.rows1},{"--rows2",&c.rows2},
        {"--cols",&c.cols},{"--threads",&c.threads},{"--cpp-threads",&c.cpp_threads},
        {"--grid",&c.grid},{"--grid-y",&c.grid_y},{"--smem",&c.smem},{"--repeat",&c.repeat},
        {"--trials",&c.trials},{"--chain",&c.chain},{"--k-heads",&c.k_heads},{"--v-heads",&c.v_heads}};
    std::map<string, bool *> flags{{"--trace",&c.trace},{"--graph",&c.graph},{"--pdl",&c.pdl},{"--mx",&c.mx},
        {"--blockwise",&c.blockwise},{"--row1",&c.row1}};
    for (int i = 1; i < argc; ++i) {
        string opt = argv[i];
        require(++i < argc, "missing value for " + opt);
        string arg = argv[i];
        if (opt == "--ptx") c.file = arg;
        else if (opt == "--entry") c.entry = arg;
        else if (opt == "--banks") {
            if (arg == "auto") c.banks = 0;
            else {
                require(!arg.empty() && arg.find_first_not_of("0123456789") == string::npos,
                        "banks must be auto or a positive integer");
                c.banks = std::stoi(arg);
                require(c.banks > 0, "bank count must be positive");
            }
        }
        else if (opt == "--op") ops = arg;
        else if (opt == "--n") counts = arg;
        else if (opt == "--atol") c.atol = std::stof(arg);
        else if (opt == "--rtol") c.rtol = std::stof(arg);
        else if (ints.count(opt)) {
            *ints[opt] = std::stoi(arg);
            require(*ints[opt] >= 0, "negative " + opt);
        } else if (flags.count(opt)) {
            require(arg == "0" || arg == "1", "expected 0 or 1 for " + opt);
            *flags[opt] = arg == "1";
        } else throw std::runtime_error("unknown option " + opt);
    }
    if (c.trace) require(!c.mx && !c.blockwise && split(ops).size() == 1 && ops != "gdn_i8",
                         "one NVFP4 or per-tensor FP8 projection per trace");
    require(c.trials > 0 && c.atol >= 0 && c.rtol >= 0, "bad trial count or tolerance");
    require(c.chain > 0 && (c.chain == 1 || c.graph), "--chain > 1 requires graph replay");
    driver(cuInit(0));
    int id;
    cudaDeviceProp props{};
    check(cudaGetDevice(&id));
    check(cudaGetDeviceProperties(&props, id));
    check(cudaFree(nullptr));
    CUmodule module = nullptr;
    if (!c.file.empty()) driver(cuModuleLoad(&module, c.file.c_str()));
    Dispatch policy({props.major, props.multiProcessorCount, props.l2CacheSize, 0});
    c.l2 = props.l2CacheSize;
    std::printf("weights=%s l2=%zu device=%s toolkit=%d graph=%d pdl=%d chain=%d warmup=8 repeat=%d trials=%d atol=%g rtol=%g\n",
                c.trace ? "checkpoint" : "synthetic", c.l2, props.name, CUDART_VERSION, c.graph, c.pdl, c.chain, c.repeat, c.trials, c.atol, c.rtol);
    for (const string &op : split(ops)) {
        c.op = op;
        if (module) {
            auto entry = c.entry.empty() ? "q38_" + op : c.entry;
            driver(cuModuleGetFunction(&c.function, module, entry.c_str()));
            if (c.smem > 48 * 1024)
                driver(cuFuncSetAttribute(c.function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, c.smem));
        }
        vector<int> ns;
        for (auto &v : split(counts.empty() ? (op == "gdn_i8" || op == "fp4_n1" ? "1,2,4,8" : "2,4,8") : counts)) {
            int n = std::stoi(v);
            require(n > 0 && n <= (op == "gdn_i8" ? 256 : 8), "invalid batch");
            ns.push_back(n);
        }
        Stream s(c.pdl && props.major >= 9 && op != "gdn_i8");
        if (op == "gdn_i8") for (int n : ns) gdn(c, n, s);
        else projection(c, ns, s, policy);
        std::fflush(stdout);
    }
    if (module) driver(cuModuleUnload(module));
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "failure: %s\n", e.what());
    return 1;
}
