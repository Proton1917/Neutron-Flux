#pragma once
#include "linear.cuh"

namespace flux {
constexpr int Channels = 1152;
constexpr int VisionHeads = 16;
constexpr int HeadSize = Channels / VisionHeads;
constexpr int Intermediate = 4304;
constexpr int MergeWidth = Channels * 4;

struct Pixels {
    float mean[3], stdev[3], theta;
    int width, height;
};

__device__ int2 coordinates(int patch, int columns) {
    int group = patch / 4;
    return make_int2((group % (columns / 2)) * 2 + patch % 2,
                     (group / (columns / 2)) * 2 + (patch / 2) % 2);
}

__global__ void patchify(const uint8_t *rgb, Pixels info, float *patches) {
    int p = blockIdx.x;
    int2 xy = coordinates(p, info.width / 16);
    for (int i = threadIdx.x; i < 768; i += 256) {
        int col = xy.x * 16 + (i / 3) % 16;
        int row = xy.y * 16 + i / 48;
        float v = (float(rgb[(row * info.width + col) * 3 + i % 3]) / 255.f - info.mean[i % 3]) /
                  info.stdev[i % 3];
        patches[p * 1536 + i] = v;
        patches[p * 1536 + i + 768] = v;
    }
}

__global__ void vision_positions(float *x, Pixels info, const bf16 *table, float2 *rope) {
    int p = blockIdx.x;
    int2 xy = coordinates(p, info.width / 16);
    float a = float(xy.x * 47) / (info.width / 16 - 1);
    float b = float(xy.y * 47) / (info.height / 16 - 1);
    int x0 = int(a), y0 = int(b);
    int x1 = min(x0 + 1, 47), y1 = min(y0 + 1, 47);
    float u = a - x0, v = b - y0;
    for (int i = threadIdx.x; i < Channels; i += 256) {
        float first = float(table[(y0 * 48 + x0) * Channels + i]) * (1 - u) +
                      float(table[(y0 * 48 + x1) * Channels + i]) * u;
        float last = float(table[(y1 * 48 + x0) * Channels + i]) * (1 - u) +
                     float(table[(y1 * 48 + x1) * Channels + i]) * u;
        x[p * Channels + i] += first * (1 - v) + last * v;
    }
    int d = threadIdx.x;
    if (d < HeadSize / 2) {
        int axis = HeadSize / 4;
        float angle = (d < axis ? xy.y : xy.x) * powf(info.theta, -float(d % axis) / axis);
        float2 sc;
        sincosf(angle, &sc.y, &sc.x);
        rope[p * (HeadSize / 2) + d] = sc;
    }
}

__global__ void layer_norm(const float *x, const bf16 *gamma, const bf16 *bias, float *out) {
    int row = blockIdx.x;
    float mean = 0;
    for (int j = threadIdx.x; j < Channels; j += 256)
        mean += x[row * Channels + j];
    mean = reduce(mean) / Channels;
    float squares = 0;
    for (int j = threadIdx.x; j < Channels; j += 256) {
        float v = x[row * Channels + j] - mean;
        squares = fmaf(v, v, squares);
    }
    float scale = rsqrtf(reduce(squares) / Channels + 1e-6f);
    for (int j = threadIdx.x; j < Channels; j += 256)
        out[row * Channels + j] =
            (x[row * Channels + j] - mean) * scale * float(gamma[j]) + float(bias[j]);
}

enum class Activation { Linear, Residual, TanhGelu, Gelu };

__global__ void bias_and_activate(float *x, const bf16 *bias, float *residual, int width, int count,
                                  Activation kind) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count)
        return;
    float v = x[i] + float(bias[i % width]);
    if (kind == Activation::Residual)
        residual[i] += v;
    else if (kind == Activation::TanhGelu)
        x[i] = v * 0.5f * (1.f + tanhf(0.7978845608f * v * (1.f + 0.044715f * v * v)));
    else if (kind == Activation::Gelu)
        x[i] = v * 0.5f * (1.f + erff(v * 0.70710678118f));
    else
        x[i] = v;
}

__global__ void vision_rotate(const float *packed, const float2 *rope, float *qkv, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n * Channels * 3)
        return;
    int col = i % (3 * Channels), d = col % HeadSize;
    int row = i / (3 * Channels);
    float v = packed[i];
    if (col < 2 * Channels) {
        int halfdim = HeadSize / 2;
        float other = d < halfdim ? -packed[i + halfdim] : packed[i - halfdim];
        float2 sc = rope[row * halfdim + (d % halfdim)];
        v = v * sc.x + other * sc.y;
    }
    qkv[(col / HeadSize * n + row) * HeadSize + d] = v;
}

__global__ void vision_softmax(float *scores, int n) {
    float *row = scores + size_t(blockIdx.x) * n;
    float peak = -INFINITY;
    for (int i = threadIdx.x; i < n; i += 256)
        peak = fmaxf(peak, row[i]);
    peak = reduce<true>(peak);
    float denom = 0;
    for (int i = threadIdx.x; i < n; i += 256) {
        row[i] = expf(row[i] - peak);
        denom += row[i];
    }
    denom = reduce(denom);
    for (int i = threadIdx.x; i < n; i += 256)
        row[i] /= denom;
}

__global__ void join_heads(const float *x, int n, float *out) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n * Channels)
        out[i] = x[((i % Channels) / HeadSize * n + i / Channels) * HeadSize + i % HeadSize];
}

__global__ void vision_output(const float *x, bf16 *out) {
    int i = blockIdx.x * 256 + threadIdx.x;
    out[i] = bf16(x[i]);
}

struct VisionNorm {
    const bf16 *weight, *bias;
    VisionNorm(Weights &w, const string &s)
        : weight(w.param(s + ".weight", {Channels})), bias(w.param(s + ".bias", {Channels})) {}
    void run(Device &gpu, int n, const float *x, float *out) const {
        layer_norm<<<n, 256, 0, gpu.stream>>>(x, weight, bias, out);
    }
};

struct VisionLinear {
    Matrix mat;
    const bf16 *bias;

    VisionLinear(Weights &w, const string &s, int out, int in, bool patch = false)
        : bias(w.param(s + ".bias", {size_t(out)})) {
        if (patch) {
            const bf16 *weights = w.param(s + ".weight", {Channels, 2, 16, 16, 3});
            mat = w.expand_dense(
                {reinterpret_cast<const u32 *>(weights), nullptr, nullptr, nullptr, out, in, 16, 0});
        } else {
            mat = w.matrix(s, out, in);
        }
    }
    void run(Device &gpu, int n, const float *x, float *out, Activation kind = Activation::Linear,
             float *residual = nullptr) const {
        linear(gpu, mat, x, out, n);
        int count = n * mat.rows;
        bias_and_activate<<<(count + 255) / 256, 256, 0, gpu.stream>>>(out, bias, residual, mat.rows,
                                                                       count, kind);
    }
};

struct VisionBlock {
    VisionNorm norm1, norm2;
    VisionLinear qkv, proj, up, down;
    VisionBlock(Weights &w, const string &s)
        : norm1(w, s + ".norm1"), norm2(w, s + ".norm2"), qkv(w, s + ".attn.qkv", Channels * 3, Channels),
          proj(w, s + ".attn.proj", Channels, Channels),
          up(w, s + ".mlp.linear_fc1", Intermediate, Channels),
          down(w, s + ".mlp.linear_fc2", Channels, Intermediate) {}
};

struct Vision {
    VisionLinear patch, up, down;
    VisionNorm norm;
    const bf16 *position;
    std::vector<VisionBlock> blocks;
    explicit Vision(Weights &w)
        : patch(w, "vision_tower.patch_embed.proj", Channels, 1536, true),
          up(w, "vision_tower.merger.linear_fc1", MergeWidth, MergeWidth),
          down(w, "vision_tower.merger.linear_fc2", Hidden, MergeWidth),
          norm(w, "vision_tower.merger.norm"),
          position(w.param("vision_tower.pos_embed.weight", {2304, Channels})) {
        for (int i = 0; i < 27; i++)
            blocks.emplace_back(w, "vision_tower.blocks." + std::to_string(i));
        check(cudaStreamSynchronize(nullptr));
    }
};

using Features = std::shared_ptr<Buffer>;

struct VisionTask {
    int n, chunk;
    Buffer state, norm, raw, ordered, rope, scores;

    VisionTask(Device &gpu, const Vision &model, const uint8_t *pixels, Pixels info)
        : n(info.width / 16 * (info.height / 16)), chunk(std::min(n, (1 << 25) / (n * VisionHeads))),
          state(n * Channels * sizeof(float)), norm(state.bytes), raw(n * Intermediate * sizeof(float)),
          ordered(3 * state.bytes), rope(n * (HeadSize / 2) * sizeof(float2)),
          scores(size_t(chunk) * n * VisionHeads * sizeof(float)) {
        Buffer rgb(size_t(info.width) * info.height * 3);
        gpu.upload(rgb.ptr, pixels, rgb.bytes);
        patchify<<<n, 256, 0, gpu.stream>>>(rgb.as<uint8_t>(), info, raw.as<float>());
        model.patch.run(gpu, n, raw.as<float>(), state.as<float>());
        vision_positions<<<n, 256, 0, gpu.stream>>>(state.as<float>(), info, model.position,
                                                    rope.as<float2>());
        check(cudaStreamSynchronize(gpu.stream));
    }

    void step(Device &gpu, const VisionBlock &b) {
        float *x = state.as<float>();
        float *y = norm.as<float>();
        float *work = raw.as<float>();
        float *q = ordered.as<float>();
        float *k = q + n * Channels;
        float *v = k + n * Channels;
        b.norm1.run(gpu, n, x, y);
        b.qkv.run(gpu, n, y, work);
        vision_rotate<<<(3 * n * Channels + 255) / 256, 256, 0, gpu.stream>>>(work, rope.as<float2>(), q,
                                                                              n);
        float scale = 1.f / std::sqrt(float(HeadSize)), zero = 0.f, one = 1.f;
        int step = n * HeadSize;
        // 查询分块将 FP32 分数缓存限制在 128 MiB 内，各块仍读取所有键值。
        for (int first = 0; first < n; first += chunk) {
            int rows = std::min(n - first, chunk);
            auto *s = scores.as<float>();
            check(cublasSgemmStridedBatched(gpu.blas.value, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, HeadSize,
                                            &scale, k, HeadSize, step, q + first * HeadSize, HeadSize,
                                            step, &zero, s, n, n * rows, VisionHeads));
            vision_softmax<<<rows * VisionHeads, 256, 0, gpu.stream>>>(s, n);
            check(cublasSgemmStridedBatched(gpu.blas.value, CUBLAS_OP_N, CUBLAS_OP_N, HeadSize, rows, n,
                                            &one, v, HeadSize, step, s, n, n * rows, &zero,
                                            work + first * HeadSize, HeadSize, step, VisionHeads));
        }
        join_heads<<<(n * Channels + 255) / 256, 256, 0, gpu.stream>>>(work, n, y);
        b.proj.run(gpu, n, y, work, Activation::Residual, x);
        b.norm2.run(gpu, n, x, y);
        b.up.run(gpu, n, y, work, Activation::TanhGelu);
        b.down.run(gpu, n, work, y, Activation::Residual, x);
        check(cudaStreamSynchronize(gpu.stream));
    }

    Features finish(Device &gpu, const Vision &model) {
        model.norm.run(gpu, n, state.as<float>(), norm.as<float>());
        int rows = n / 4;
        model.up.run(gpu, rows, norm.as<float>(), state.as<float>(), Activation::Gelu);
        model.down.run(gpu, rows, state.as<float>(), raw.as<float>());
        auto features = std::make_shared<Buffer>(rows * Hidden * sizeof(bf16));
        vision_output<<<rows * Hidden / 256, 256, 0, gpu.stream>>>(raw.as<float>(), features->as<bf16>());
        check(cudaStreamSynchronize(gpu.stream));
        return features;
    }
};
}
