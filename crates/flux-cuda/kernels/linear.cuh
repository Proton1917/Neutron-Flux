#pragma once
#include "device.cuh"
#include <cub/block/block_radix_sort.cuh>

namespace flux {

struct Matrix {
    const u32 *packed;
    const bf16 *scale;
    const bf16 *bias;
    float *dense;
    int rows, cols, bits, group;

    __device__ float get(size_t i) const {
        if (bits == 16)
            return float(reinterpret_cast<const bf16 *>(packed)[i]);
        int count = 32 / bits;
        u32 v = (packed[i / count] >> (i % count * bits)) & ((1u << bits) - 1u);
        return float(v) * float(scale[i / group]) + float(bias[i / group]);
    }
};

__global__ void unpack(Matrix w) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size_t(w.rows) * w.cols)
        w.dense[i] = w.get(i);
}

struct Tensor {
    std::unique_ptr<Buffer> data;
    size_t element;
    std::vector<size_t> shape;
};

struct Weights {
    std::unordered_map<string, Tensor> tensors;
    std::vector<std::unique_ptr<Buffer>> expanded;

    Matrix expand_dense(Matrix m) {
        size_t elements = size_t(m.rows) * m.cols;
        expanded.push_back(std::make_unique<Buffer>(elements * sizeof(float)));
        m.dense = expanded.back()->as<float>();
        unpack<<<(elements + 255) / 256, 256>>>(m);
        check(cudaGetLastError());
        return m;
    }

    void add(const char *key, const uint8_t *data, size_t bytes, size_t element, const size_t *dims,
             size_t rank) {
        Tensor tensor{std::make_unique<Buffer>(bytes), element, {dims, dims + rank}};
        check(cudaMemcpy(tensor.data->ptr, data, bytes, cudaMemcpyHostToDevice));
        tensors.emplace(key, std::move(tensor));
    }

    const Tensor &find(const string &name) const {
        auto t = tensors.find(name);
        require(t != tensors.end(), "缺少 CUDA 权重 " + name);
        return t->second;
    }

    const bf16 *param(const string &name, const std::vector<size_t> &shape) const {
        auto &t = find(name);
        require(t.element == 2 && t.shape == shape, "BF16 权重形状有误 " + name);
        return t.data->as<bf16>();
    }

    Matrix matrix(const string &stem, int rows, int cols, int experts = 1, bool expand = true) {
        auto &w = find(stem + ".weight");
        auto shape = [=](int width) {
            std::vector<size_t> result{size_t(rows), size_t(width)};
            if (experts > 1)
                result.insert(result.begin(), size_t(experts));
            return result;
        };
        Matrix m{w.data->as<u32>(), nullptr, nullptr, nullptr, rows, cols, 16, 0};
        if (w.element == 2) {
            param(stem + ".weight", shape(cols));
        } else {
            auto &s = find(stem + ".scales");
            require(!w.shape.empty() && !s.shape.empty() && s.shape.back() > 0,
                    "量化矩阵维度有误 " + stem);
            m.bits = int(w.shape.back() * 32 / cols);
            m.group = cols / int(s.shape.back());
            require((m.bits == 4 || m.bits == 8) && (m.group == 64 || m.group == 128) &&
                        w.shape == shape(cols * m.bits / 32),
                    "CUDA affine 权重布局有误 " + stem);
            m.scale = param(stem + ".scales", shape(cols / m.group));
            m.bias = param(stem + ".biases", shape(cols / m.group));
        }
        // 密集投影的 FP32 副本供多行 SGEMM 使用。逐 token 和路由专家直接读取原始打包值。
        return expand && experts == 1 ? expand_dense(m) : m;
    }
};

// 一个 warp 计算一行。每个 lane 读取连续的 32 位量化字，并在寄存器中解包。
template <int Bits, bool Split = false>
__device__ __forceinline__ float dot(Matrix w, int row, const float *x) {
    constexpr int Values = 32 / Bits;
    const int lane = threadIdx.x & 31;
    float result = 0;
    int offset = row * w.cols;
    int step = Split ? blockDim.x : 32;
    for (int k = (Split ? threadIdx.x : lane) * Values; k < w.cols; k += step * Values) {
        int at = offset + k;
        if constexpr (Bits == 16) {
            auto a = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(w.packed)[at / 2]);
            result = fmaf(a.x, x[k], result);
            result = fmaf(a.y, x[k + 1], result);
        } else {
            u32 word = w.packed[at / Values];
            int group = at >> (w.group == 64 ? 6 : 7);
            float scale = float(w.scale[group]);
            float bias = float(w.bias[group]);
#pragma unroll
            for (int i = 0; i < Values; i += 4) {
                float4 input = *reinterpret_cast<const float4 *>(x + k + i);
                float values[4] = {input.x, input.y, input.z, input.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float a = float((word >> ((i + j) * Bits)) & ((1u << Bits) - 1u));
                    result = fmaf(fmaf(a, scale, bias), values[j], result);
                }
            }
        }
    }
    if constexpr (Split)
        return reduce(result);
    else
        return warp_sum(result);
}

template <int Bits> __global__ void gemv(Matrix w, const float *x, float *out) {
    int row = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (row >= w.rows)
        return;
    float value = dot<Bits>(w, row, x + blockIdx.x * w.cols);
    if (!(threadIdx.x & 31))
        out[blockIdx.x * w.rows + row] = value;
}

template <int Bits> __global__ void narrow(Matrix w, const float *x, float *out) {
    float value = dot<Bits, true>(w, blockIdx.y, x + blockIdx.x * w.cols);
    if (!threadIdx.x)
        out[blockIdx.x * w.rows + blockIdx.y] = value;
}

template <int Bits>
__global__ void mixer_input(Matrix low, Matrix gain, const float *x, float *out, float *gates) {
    int row = blockIdx.y;
    const float *input = x + blockIdx.x * Width;
    if (row < 256) {
        float value = dot<Bits, true>(low, row, input);
        if (!threadIdx.x)
            out[blockIdx.x * 256 + row] = silu(value * 0.25f);
    } else {
        float value = dot<Bits, true>(gain, row - 256, input);
        if (!threadIdx.x)
            gates[blockIdx.x * 4 + row - 256] = value;
    }
}

// 四个投影共享同一批输入。小矩阵按输出行使用整个线程块，大矩阵每行使用一个 warp。
struct Projection {
    Matrix w;
    float *out;
    int blocks() const { return w.rows <= 256 ? w.rows : w.rows / 8; }
};

template <int Bits>
__global__ void project_four(const float *x, Projection p0, Projection p1, Projection p2, Projection p3,
                             int end0, int end1, int end2) {
    int at = blockIdx.y;
    Projection op = at < end0 ? p0 : (at < end1 ? p1 : (at < end2 ? p2 : p3));
    int block = at - (at < end0 ? 0 : (at < end1 ? end0 : (at < end2 ? end1 : end2)));
    auto *input = x + blockIdx.x * Hidden;
    auto *out = op.out + blockIdx.x * op.w.rows;
    if (op.w.rows <= 256) {
        float y = dot<Bits, true>(op.w, block, input);
        if (threadIdx.x == 0)
            out[block] = y;
    } else {
        int r = block * 8 + threadIdx.x / 32;
        float y = dot<Bits>(op.w, r, input);
        if (!(threadIdx.x & 31))
            out[r] = y;
    }
}

inline void linear(Device &gpu, Matrix w, const float *x, float *out, int count) {
    // 验证块与单步解码共用相同的浮点归约顺序，包含最大宽度的八行。
    if (count > DraftWidth && w.dense) {
        const float alpha = 1, beta = 0;
        check(cublasSgemm(gpu.blas.value, CUBLAS_OP_T, CUBLAS_OP_N, w.rows, count, w.cols, &alpha,
                          w.dense, w.cols, x, w.cols, &beta, out, w.rows));
    } else {
        if (w.rows <= 256 && w.cols >= Hidden) {
            dim3 grid(count, w.rows);
            if (w.bits == 4)
                narrow<4><<<grid, 256, 0, gpu.stream>>>(w, x, out);
            else if (w.bits == 8)
                narrow<8><<<grid, 256, 0, gpu.stream>>>(w, x, out);
            else
                narrow<16><<<grid, 256, 0, gpu.stream>>>(w, x, out);
            return;
        }
        dim3 grid(count, (w.rows + 7) / 8);
        if (w.bits == 4)
            gemv<4><<<grid, 256, 0, gpu.stream>>>(w, x, out);
        else if (w.bits == 8)
            gemv<8><<<grid, 256, 0, gpu.stream>>>(w, x, out);
        else
            gemv<16><<<grid, 256, 0, gpu.stream>>>(w, x, out);
    }
}

inline void projections(Device &gpu, const float *x, int n, Projection a, Projection b, Projection c,
                        Projection d) {
    int bits = a.w.bits;
    if (n <= DraftWidth && bits != 16 && bits == b.w.bits && bits == c.w.bits && bits == d.w.bits) {
        int i = a.blocks(), j = i + b.blocks(), k = j + c.blocks();
        dim3 grid(n, k + d.blocks());
        if (bits == 4)
            project_four<4><<<grid, 256, 0, gpu.stream>>>(x, a, b, c, d, i, j, k);
        else
            project_four<8><<<grid, 256, 0, gpu.stream>>>(x, a, b, c, d, i, j, k);
    } else {
        for (auto &p : {a, b, c, d})
            linear(gpu, p.w, x, p.out, n);
    }
}

__global__ void embedding(Matrix weight, const u32 *ids, float *out, float *streams) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int row = blockIdx.y;
    float v = float(bf16(weight.get(size_t(ids[row]) * Hidden + col)));
    out[row * Hidden + col] = v;
    if (streams) {
#pragma unroll
        for (int b = 0; b < 4; b++)
            streams[row * Width + b * Hidden + col] = v;
    }
}

__global__ void rms(const float *x, const bf16 *weight, float *out, int width, int groups) {
    int row = blockIdx.x;
    float sum = 0;
    if (width == Hidden) {
        float values[Hidden / 256];
#pragma unroll
        for (int j = 0; j < Hidden / 256; ++j) {
            values[j] = x[row * Hidden + j * 256 + threadIdx.x];
            sum = fmaf(values[j], values[j], sum);
        }
        float r = rsqrtf(reduce(sum) / Hidden + 1e-6f);
#pragma unroll
        for (int j = 0; j < Hidden / 256; ++j) {
            int i = j * 256 + threadIdx.x;
            out[row * Hidden + i] = values[j] * r * (1.f + float(weight[(row % groups) * Hidden + i]));
        }
        return;
    }
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float v = x[row * width + i];
        sum = fmaf(v, v, sum);
    }
    float r = rsqrtf(reduce(sum) / width + 1e-6f);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        out[row * width + i] = x[row * width + i] * r * (1.f + float(weight[row % groups * width + i]));
    }
}

// 短批次用连续 128 位读写。每个线程保留本分支的八个值直到归一化完成。
__global__ void rms_short(const float *x, const bf16 *weight, float *out, int groups) {
    int row = blockIdx.x;
    int t = threadIdx.x;
    const auto *input = reinterpret_cast<const float4 *>(x + row * Hidden) + t;
    const auto *gamma =
        reinterpret_cast<const __nv_bfloat162 *>(weight + (row % groups) * Hidden) + t * 2;
    float4 lo = input[0], hi = input[256];
    float2 g0 = __bfloat1622float2(gamma[0]), g1 = __bfloat1622float2(gamma[1]);
    float2 g2 = __bfloat1622float2(gamma[512]), g3 = __bfloat1622float2(gamma[513]);
    float a = (lo.x * lo.x + lo.y * lo.y) + (lo.z * lo.z + lo.w * lo.w);
    float b = (hi.x * hi.x + hi.y * hi.y) + (hi.z * hi.z + hi.w * hi.w);
    float r = rsqrtf(reduce(a + b) / Hidden + 1e-6f);
    auto *target = reinterpret_cast<float4 *>(out + row * Hidden) + t;
    target[0] = make_float4(lo.x * r * (1 + g0.x), lo.y * r * (1 + g0.y), lo.z * r * (1 + g1.x),
                            lo.w * r * (1 + g1.y));
    target[256] = make_float4(hi.x * r * (1 + g2.x), hi.y * r * (1 + g2.y), hi.z * r * (1 + g3.x),
                              hi.w * r * (1 + g3.y));
}

__global__ void activate_low(float *low) {
    int i = blockIdx.x * 256 + threadIdx.x;
    low[i] = silu(low[i] * 0.25f);
}

__global__ void combine(const float *x, const float *weights, float *mixed) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int start = blockIdx.y * Width + i;
    float y = 0;
#pragma unroll
    for (int b = 0; b < 4; b++)
        y = fmaf(x[start + b * Hidden], sigmoid(weights[start + b * Hidden]), y);
    mixed[blockIdx.y * Hidden + i] = 0.25f * y;
}

__global__ void inject(float *streams, const float *x, const float *gate) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int b = blockIdx.y;
    int index = b * Hidden + i;
    streams[index] += 2.f * sigmoid(gate[b] * 0.25f) * x[(b / 4) * Hidden + i];
}

struct Mixer {
    const bf16 *weight;
    Matrix down, up, gains;
    Mixer(Weights &w, const string &stem, bool inject = true)
        : weight(w.param(stem + ".hc_norm.weight", {Width})),
          down(w.matrix(stem + ".input_mix_weight_down", 256, Width)),
          up(w.matrix(stem + ".input_mix_weight_up", Width, 256)),
          gains(inject ? w.matrix(stem + ".block_inject_weight", 4, Width) : Matrix{}) {}

    void mix(Device &gpu, const float *input, int n, float *norm, float *low, float *gates, float *mixed,
             float *gain) const {
        if (n <= DraftWidth)
            rms_short<<<n * 4, 256, 0, gpu.stream>>>(input, weight, norm, 4);
        else
            rms<<<n * 4, 256, 0, gpu.stream>>>(input, weight, norm, Hidden, 4);
        if (n <= DraftWidth && (!gain || down.bits == gains.bits) && down.bits != 16) {
            dim3 grid(n, gain ? 260 : 256);
            if (down.bits == 4)
                mixer_input<4><<<grid, 256, 0, gpu.stream>>>(down, gains, norm, low, gain);
            else
                mixer_input<8><<<grid, 256, 0, gpu.stream>>>(down, gains, norm, low, gain);
        } else {
            linear(gpu, down, norm, low, n);
            if (gain)
                linear(gpu, gains, norm, gain, n);
            activate_low<<<n, 256, 0, gpu.stream>>>(low);
        }
        linear(gpu, up, low, gates, n);
        combine<<<dim3(Hidden / 256, n), 256, 0, gpu.stream>>>(norm, gates, mixed);
    }
};

struct Winner {
    float score;
    u32 token;
};

// 每块保留 K 个候选，再合并相邻块。稳定排序使相等分数按词表次序排列。
constexpr int TopTile = 1024;
constexpr int MaxTop = 64;
__global__ void top_candidates(const float *logits, const Winner *previous, int cols, int k, u32 mask0,
                               u32 mask1, Winner *output) {
    using Sort = cub::BlockRadixSort<float, 256, 4, u32>;
    __shared__ typename Sort::TempStorage scratch;
    float scores[4];
    u32 ids[4];
    int first = blockIdx.x * TopTile + threadIdx.x * 4;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int col = first + j;
        Winner entry{-INFINITY, UINT32_MAX};
        if (col < cols) {
            int at = blockIdx.y * cols + col;
            if (previous)
                entry = previous[at];
            else if (u32(col) != mask0 && u32(col) != mask1)
                entry = {logits[at], u32(col)};
        }
        scores[j] = entry.score;
        ids[j] = entry.token;
    }
    Sort(scratch).SortDescending(scores, ids);
    int base = (blockIdx.y * gridDim.x + blockIdx.x) * k;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int rank = threadIdx.x * 4 + j;
        if (rank < k)
            output[base + rank] = {scores[j], ids[j]};
    }
}

__device__ Winner best(Winner candidate) {
    __shared__ u32 ids[8];
    float value = reduce<true>(candidate.score);
    u32 id = candidate.score == value ? candidate.token : UINT32_MAX;
    id = __reduce_min_sync(0xffffffff, id);
    if (!(threadIdx.x & 31))
        ids[threadIdx.x / 32] = id;
    __syncthreads();
    int lane = threadIdx.x & 31;
    id = __reduce_min_sync(0xffffffff, lane < 8 ? ids[lane] : UINT32_MAX);
    return {value, id};
}

constexpr int VocabBlocks = Vocab / 256;
__global__ void local_best(const float *logits, Winner *winners, u32 a, u32 b) {
    u32 id = blockIdx.x * 256 + threadIdx.x;
    float x = logits[blockIdx.y * Vocab + id];
    auto winner = best({id == a || id == b || !isfinite(x) ? -INFINITY : x, id});
    if (threadIdx.x == 0)
        winners[blockIdx.y * VocabBlocks + blockIdx.x] = winner;
}

__global__ void global_best(const Winner *winners, u32 *ids, int blocks) {
    Winner value{-INFINITY, UINT32_MAX};
    for (int i = threadIdx.x; i < blocks; i += blockDim.x) {
        auto w = winners[blockIdx.x * blocks + i];
        if (w.score > value.score || (w.score == value.score && w.token < value.token))
            value = w;
    }
    auto winner = best(value);
    if (threadIdx.x == 0)
        ids[blockIdx.x] = isfinite(winner.score) ? winner.token : UINT32_MAX;
}
}
