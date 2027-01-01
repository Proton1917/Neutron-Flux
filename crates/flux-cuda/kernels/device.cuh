#pragma once

#include "dispatch.h"
#include "graph_cache.h"
#include <bitset>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

// FP4 vector scaling requires both the conversion header and cuBLASLt 12.8.
#if __has_include(<cuda_fp4.h>) && (CUBLAS_VER_MAJOR > 12 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 8))
#define NFLUX_CUDA_HAS_FP4_LT 1
#else
#define NFLUX_CUDA_HAS_FP4_LT 0
#endif

namespace flux {
using bf16 = __nv_bfloat16;
using u32 = uint32_t;
using std::string;

constexpr int Hidden = 2048;
constexpr int Width = 4 * Hidden;
constexpr int Vocab = 248320;
constexpr int PageTokens = 2048;
constexpr int Layers = 40;
constexpr int LinearLayers = 30;
constexpr int StateSize = 32 * 128 * 128;
constexpr int History = 16;
constexpr int DraftWidth = 8;
constexpr int MaxGroups = 512;
constexpr int MaxBatch = 256;

inline void require(bool condition, const string &description) {
    if (!condition)
        throw std::runtime_error(description);
}

inline void check(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(result));
}

inline void check(cublasStatus_t result) {
    if (result != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(cublasGetStatusString(result));
}

inline std::atomic<size_t> allocated{0};

struct Buffer {
    void *ptr = nullptr;
    size_t bytes;

    explicit Buffer(size_t bytes) : bytes(bytes) {
        if (bytes)
            check(cudaMalloc(&ptr, bytes));
        allocated += bytes;
    }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() {
        if (ptr)
            cudaFree(ptr);
        allocated -= bytes;
    }
    template <typename T> T *as() const { return static_cast<T *>(ptr); }
};

struct Stream {
    cudaStream_t value;
    bool pdl;
    explicit Stream(bool pdl) : pdl(pdl) { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
    operator cudaStream_t() const { return value; }
};

struct Blas {
    cublasHandle_t value;
    Blas() { check(cublasCreate(&value)); }
    ~Blas() { cublasDestroy(value); }
};

struct BlasLt {
    cublasLtHandle_t value;
    BlasLt() { check(cublasLtCreate(&value)); }
    ~BlasLt() { cublasLtDestroy(value); }
};

struct Event {
    cudaEvent_t value;
    Event() { check(cudaEventCreate(&value)); }
    ~Event() { cudaEventDestroy(value); }
};

struct LtAlgoKey {
    int kind, m, n, k, ldc, out_bf16;
    bool operator==(const LtAlgoKey &o) const {
        return kind == o.kind && m == o.m && n == o.n && k == o.k && ldc == o.ldc &&
               out_bf16 == o.out_bf16;
    }
};
struct LtAlgoKeyHash {
    size_t operator()(const LtAlgoKey &x) const {
        size_t h = size_t(x.kind);
        h = h * 1315423911ull ^ size_t(x.m);
        h = h * 1315423911ull ^ size_t(x.n);
        h = h * 1315423911ull ^ size_t(x.k);
        h = h * 1315423911ull ^ size_t(x.ldc);
        h = h * 1315423911ull ^ size_t(x.out_bf16);
        return h;
    }
};

inline KernelLimits kernel_limits(int major) {
    int device, minor, optin_smem;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    check(cudaDeviceGetAttribute(&optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    return {major, minor, optin_smem};
}

struct Device {
    const Dispatch dispatch;
    const KernelLimits limits;
    const bool fp4_lt_available = NFLUX_CUDA_HAS_FP4_LT && limits.fp4_lt();
    std::unordered_map<LtAlgoKey, cublasLtMatmulAlgo_t, LtAlgoKeyHash> lt_algorithms;
    bool nvfp4_lt_tune = false;
    bool m37_smem_ready = false;
    bool fa2_smem_ready[2] = {};
    static constexpr size_t ScratchW16Elems = 16 * 1024 * 1024; // 32 MiB FP16 暂存区
    static constexpr size_t ScratchX16Elems = 72 * 1024 * 1024; // 144 MiB FP16/BF16，单遍覆盖 4096x17408 (Qwen3.8-27B) 预填充激活与全 BF16 Chunk64 缓冲
    static constexpr size_t ScratchW4Bytes = 64 * 1024 * 1024;  // 64 MiB L2 常驻 FP4/FP8 权重条带（单遍覆盖 17408x5120 FP4 与 12288x5120 FP8）
    static constexpr size_t ScratchSW4Bytes = 8 * 1024 * 1024;  // 8 MiB 128x4 块缩放条带
    static constexpr size_t ScratchX4Bytes = 72 * 1024 * 1024;  // 72 MiB FP4/FP8 激活（单遍覆盖 4096x17408 FP8）
    static constexpr size_t ScratchSX4Bytes = 8 * 1024 * 1024;  // 8 MiB 128x4 / 1x128 激活缩放
    Stream stream, aux;
    Blas blas, blas_tc;
    BlasLt blas_lt;
    Event begin, end, ev1, ev2;
    Buffer blas_ws, scratch_w16, scratch_x16;
    Buffer scratch_w4, scratch_sw4, scratch_x4, scratch_sx4, lt_scales;
    int cublas_min_count;
    int fp8_cublas_min_count;
    int fp4_lt_min_count;
    bool fast_moe_f16;
    int gdn_state_mode; // 0=FP32, 1=BF16, 2=INT8(默认，实测 1K/4K 128/128 逐 token 一致且省近半显存)
    bool fp8_blk_w8a8;
    // Standard-backend ablation only. 1 bypasses low-bit activation GEMMs,
    // 2 additionally replaces chunk64 by the sequential GDN recurrence.
    int attn_diagnostic = 0;
    bool lt_pad = false;
    std::bitset<128> lt_pad_reported;

    explicit Device(DeviceCaps caps)
        : dispatch(caps), limits(kernel_limits(caps.major)), stream(caps.major >= 9), aux(caps.major >= 9),
          blas_ws(64 * 1024 * 1024), scratch_w16(ScratchW16Elems * sizeof(uint16_t)),
          scratch_x16(ScratchX16Elems * sizeof(uint16_t)), scratch_w4(ScratchW4Bytes),
          scratch_sw4(fp4_lt_available ? ScratchSW4Bytes : 0),
          scratch_x4(ScratchX4Bytes), scratch_sx4(ScratchSX4Bytes),
          lt_scales(64), cublas_min_count(65), fp8_cublas_min_count(16), fp4_lt_min_count(16),
          fast_moe_f16(false), gdn_state_mode(2), fp8_blk_w8a8(true) {
        float init_lt[8] = {0.f, 0.f, 1.f, 0.f, 1.f, 1.f, 0.f, 0.f};
        check(cudaMemcpy(lt_scales.ptr, init_lt, sizeof(init_lt), cudaMemcpyHostToDevice));
        if (const char *env = std::getenv("NFLUX_CUBLAS_MIN_N")) {
            int v = std::atoi(env);
            if (v > DraftWidth)
                cublas_min_count = v;
        }
        if (const char *env = std::getenv("NFLUX_FP8_CUBLAS_MIN_N")) {
            int v = std::atoi(env);
            if (v >= 2)
                fp8_cublas_min_count = v;
        }
        if (const char *env = std::getenv("NFLUX_FP4_LT_MIN_N")) {
            fp4_lt_min_count = std::atoi(env);
        }
        if (const char *env = std::getenv("NFLUX_CUDA_LT_PAD")) {
            lt_pad = env[0] == '1' && env[1] == '\0';
        }
        if (const char *env = std::getenv("NFLUX_FAST_MOE_F16")) {
            fast_moe_f16 = std::atoi(env) != 0;
        }
        if (const char *env = std::getenv("NFLUX_GDN_BF16")) {
            gdn_state_mode = std::atoi(env) != 0 ? 1 : 0;
        }
        if (const char *env = std::getenv("NFLUX_GDN_INT8")) {
            if (std::atoi(env) != 0)
                gdn_state_mode = 2;
            else if (gdn_state_mode == 2)
                gdn_state_mode = 1;
        }
        if (const char *env = std::getenv("NFLUX_FP8_BLK_W8A8")) {
            fp8_blk_w8a8 = std::atoi(env) != 0;
        }
        check(cublasSetStream(blas.value, stream));
        check(cublasSetMathMode(blas.value, CUBLAS_PEDANTIC_MATH));
        check(cublasSetStream(blas_tc.value, stream));
        check(cublasSetWorkspace(blas_tc.value, blas_ws.ptr, blas_ws.bytes));
    }
    void start() { check(cudaEventRecord(begin.value, stream)); }
    double finish() {
        check(cudaGetLastError());
        check(cudaEventRecord(end.value, stream));
        check(cudaEventSynchronize(end.value));
        float ms;
        check(cudaEventElapsedTime(&ms, begin.value, end.value));
        return ms * 0.001;
    }
    void upload(void *gpu, const void *host, size_t n) {
        check(cudaMemcpyAsync(gpu, host, n, cudaMemcpyHostToDevice, stream));
    }
    void read(void *host, const void *gpu, size_t n) {
        check(cudaMemcpyAsync(host, gpu, n, cudaMemcpyDeviceToHost, stream));
    }
};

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
                // The root node has no incoming edges. Some headers require
                // an explicit dependency-data pointer before the edge count.
                auto add_root = [&](auto add_node) {
                    if constexpr (std::is_invocable_v<decltype(add_node), cudaGraphNode_t *, cudaGraph_t,
                                                      std::nullptr_t, size_t, cudaGraphNodeParams *>)
                        return add_node(&cnode, outer, nullptr, 0, &np);
                    else
                        return add_node(&cnode, outer, nullptr, nullptr, 0, &np);
                };
                check(add_root(cudaGraphAddNode));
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

// 每页覆盖同一段位置上的所有全注意力层。相邻四个原始索引键共用一个压缩键。
struct KvPage {
    bf16 k[PageTokens][512];
    bf16 v[PageTokens][512];
    float raw[PageTokens][128];
    bf16 compact[PageTokens / 4][128];
};

struct State {
    float recurrent[LinearLayers][StateSize];
    // 卷积最多回看 9 行，环长再容纳 7 个可以被拒绝的候选位置。
    float convolution[LinearLayers + 1][History][Width];
    float previous[DraftWidth][Width];
};

struct TreeInfo {
    int active;
    int8_t parent[DraftWidth];
    int8_t depth[DraftWidth];
    int8_t slot[DraftWidth];
    int8_t anc[DraftWidth][DraftWidth];
    bf16 *kv_k;
    bf16 *kv_v;
    float *kv_raw;
    bf16 *kv_compact;
    float *conv;
    float *streams;
    float *emb;
    float *gdn_kv;
    float *gdn_ab;
};

struct CommitPath {
    int8_t nodes[DraftWidth];
};

struct BatchSlot {
    State *state;
    KvPage **pages;
    const u32 *coordinates;
    int position;
    int grid_end;
    int delta;
    u32 mask0;
    u32 mask1;
    int topk_k; // 0 = dense, -1 = greedy, 1..64 = TopK
    int _pad;
    __device__ int rotary_position(int token, int col) const {
        return token < grid_end ? coordinates[token * 3 + (col & 31) % 3] : token - delta;
    }
    __device__ KvPage &page(int layer, int token) const { return pages[token / PageTokens][layer]; }
};

struct Params {
    State *state;
    KvPage **pages;
    float *checkpoints;
    int position;
    const u32 *coordinates;
    int grid_end, delta;
    u32 mask0, mask1;
    int topk_k;
    CommitPath commit_path;
    uint8_t draft_pages[16];
    TreeInfo tree;
    const BatchSlot *batch_slots;
    __device__ int rotary_position(int token, int col) const {
        return token < grid_end ? coordinates[token * 3 + (col & 31) % 3] : token - delta;
    }
    __device__ KvPage &page(int layer, int token) const { return pages[token / PageTokens][layer]; }
};

struct VisualRange {
    int start;
    std::shared_ptr<Buffer> features;
};

struct Session {
    size_t context;
    int full;
    Buffer state, table;
    std::vector<std::shared_ptr<Buffer>> pages;
    // 每轮验证只保存候选位置的递归状态，KV 和卷积由提交长度决定有效范围。
    std::unique_ptr<Buffer> checkpoints;
    std::shared_ptr<Buffer> coordinates;
    int grid_end = 0, delta = 0;
    std::vector<VisualRange> images;

    static size_t table_bytes(size_t limit) {
        return ((limit + PageTokens - 1) / PageTokens) * sizeof(KvPage *);
    }

    Session(size_t limit, int layers, const Session *source)
        : context(limit), full(layers), state(sizeof(State)),
          table(table_bytes(limit)) {
        if (source) {
            require(source->context == context && source->full == full, "CUDA 会话的上下文或层数有误");
            pages = source->pages;
            coordinates = source->coordinates;
            grid_end = source->grid_end;
            delta = source->delta;
            images = source->images;
            check(cudaMemcpy(state.ptr, source->state.ptr, state.bytes, cudaMemcpyDeviceToDevice));
            check(cudaMemcpy(table.ptr, source->table.ptr, pages.size() * sizeof(KvPage *),
                             cudaMemcpyDeviceToDevice));
        } else {
            check(cudaMemset(state.ptr, 0, state.bytes));
        }
        check(cudaStreamSynchronize(nullptr));
    }

    void prepare(Device &gpu, size_t pos, size_t count) {
        require(pos + count <= context && count > 0, "CUDA KV 的位置超出上限");
        // MTP 的首个写入位置可能在主干位置的前一页。
        size_t first = (pos - size_t(full > 10 && pos > 0)) / PageTokens;
        size_t end = (pos + count + PageTokens - 1) / PageTokens;
        require(first <= pages.size(), "CUDA KV 缺少历史页");
        for (size_t i = first; i < end; ++i) {
            if (i < pages.size() && pages[i].unique())
                continue;
            auto page = std::make_shared<Buffer>(sizeof(KvPage) * full);
            if (i < pages.size()) {
                if (i * PageTokens < pos) {
                    check(cudaMemcpyAsync(page->ptr, pages[i]->ptr, page->bytes, cudaMemcpyDeviceToDevice,
                                          gpu.stream));
                }
                pages[i] = page;
            } else {
                pages.push_back(page);
            }
            gpu.upload(table.as<KvPage *>() + i, &page->ptr, sizeof(void *));
        }
    }
};

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, i);
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1)
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, i));
    return x;
}

template <bool Max = false> __device__ __forceinline__ float reduce(float x) {
    __shared__ float sums[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    x = Max ? warp_max(x) : warp_sum(x);
    __syncthreads();
    if (!lane)
        sums[warp] = x;
    __syncthreads();
    x = lane < blockDim.x / 32 ? sums[lane] : (Max ? -INFINITY : 0.f);
    return Max ? warp_max(x) : warp_sum(x);
}

__device__ __forceinline__ float sigmoid(float v) {
    return 1.f / (1.f + expf(-v));
}
__device__ __forceinline__ float silu(float v) {
    return v / (1.f + expf(-v));
}
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}
__device__ __forceinline__ void pdl_signal() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename... Args>
inline void launch_pdl(dim3 grid, dim3 block, const Stream &stream, void (*fn)(Args...), Args... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    if (stream.pdl) {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
    }
    check(cudaLaunchKernelEx(&cfg, fn, args...));
}
}
