#pragma once
#include "linear.cuh"

namespace flux {
// PLE 每个词含 16 行，行内先放 64 字节的 INT4，再放两组 BF16 比例与偏置。
__global__ void ple_unpack(const uint8_t *rows, float *embedding) {
    int i = blockIdx.x * 256 + threadIdx.x;
    const uint8_t *row = rows + (i / 128) * 80;
    const bf16 *sb = reinterpret_cast<const bf16 *>(row + 64);
    int col = i % 128;
    int value = (row[col / 2] >> ((col % 2) * 4)) & 15;
    embedding[i] = float(value) * float(sb[col / 64]) + float(sb[2 + col / 64]);
}

__global__ void ple_gate(const float *key, const float *query, const float *value, float *gated) {
    int b = blockIdx.x;
    float score = 0;
    for (int i = threadIdx.x; i < Hidden; i += 256) {
        score = fmaf(key[b * Hidden + i], query[b * Hidden + i], score);
    }
    score = reduce(score) * rsqrtf(float(Hidden));
    float s = score == 0 ? 0 : copysignf(sqrtf(fmaxf(fabsf(score), 1e-6f)), score);
    float gate = sigmoid(s);
    for (int i = threadIdx.x; i < Hidden; i += 256) {
        gated[b * Hidden + i] = gate * value[(b / 4) * Hidden + i];
    }
}

// 历史读取与写入分成两个核，长预填充分块可并行处理所有行。
template <int Dilation>
__global__ void causal_conv(const Params *p, int layer, const float *x, const bf16 *weight, float *out,
                            const float *gated) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int row = blockIdx.y;
    float sum = 0;
#pragma unroll
    for (int t = 0; t < 4; t++) {
        int j = row - (3 - t) * Dilation;
        float v = j >= 0 ? x[j * Width + col]
                         : p->state->convolution[layer][(p->position + j + History) % History][col];
        sum = fmaf(v, float(weight[col * 4 + t]), sum);
    }
    int at = row * Width + col;
    if constexpr (Dilation == 3)
        out[at] += gated[at] + silu(sum);
    else
        out[at] = silu(sum);
}

__global__ void save_history(const Params *p, int layer, const float *x, int first) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int row = first + blockIdx.y;
    p->state->convolution[layer][(p->position + row) % History][col] = x[row * Width + col];
}

template <int Dilation>
__global__ void causal_conv_tree(const Params *p, int layer, const float *x, const bf16 *weight, float *out,
                                 const float *gated) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int row = blockIdx.y;
    int d = p->tree.depth[row];
    float sum = 0;
#pragma unroll
    for (int t = 0; t < 4; t++) {
        int sd = d - (3 - t) * Dilation;
        float v = sd >= 0 ? x[p->tree.anc[row][sd] * Width + col]
                          : p->state->convolution[layer][(p->position + sd + History) % History][col];
        sum = fmaf(v, float(weight[col * 4 + t]), sum);
    }
    int at = row * Width + col;
    p->tree.conv[(layer * DraftWidth + row) * Width + col] = x[at];
    if constexpr (Dilation == 3)
        out[at] += gated[at] + silu(sum);
    else
        out[at] = silu(sum);
}

__global__ void commit_tree_conv(const Params *p, int len) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int layer = blockIdx.y / len;
    int d = blockIdx.y % len;
    int u = p->commit_path.nodes[d];
    p->state->convolution[layer][(p->position + d) % History][col] =
        p->tree.conv[(layer * DraftWidth + u) * Width + col];
}

template <int Dilation>
inline void convolve(Device &gpu, const Params *p, int layer, const float *x, const bf16 *weight, int n,
                     float *out, const float *gated = nullptr, bool tree = false) {
    if (tree) {
        causal_conv_tree<Dilation><<<dim3(Width / 256, n), 256, 0, gpu.stream>>>(p, layer, x, weight, out,
                                                                                 gated);
        return;
    }
    causal_conv<Dilation><<<dim3(Width / 256, n), 256, 0, gpu.stream>>>(p, layer, x, weight, out, gated);
    int keep = std::min(n, History);
    save_history<<<dim3(Width / 256, keep), 256, 0, gpu.stream>>>(p, layer, x, n - keep);
}

struct Ple {
    Matrix key, value;
    const bf16 *norm_k, *norm_q, *norm_conv, *conv;
    Ple(Weights &w, const string &stem)
        : key(w.matrix(stem + ".key_proj", Width, Hidden)),
          value(w.matrix(stem + ".value_proj", Hidden, Hidden)),
          norm_k(w.param(stem + ".norm_key.weight", {Width})),
          norm_q(w.param(stem + ".norm_query.weight", {Width})),
          norm_conv(w.param(stem + ".norm_conv.weight", {Width})),
          conv(w.param(stem + ".conv1d.weight", {Width, 4, 1})) {}

    void apply(Device &gpu, const Params *p, const uint8_t *rows, int n, float *streams, float *emb,
               float *keys, float *query, float *values, float *gated, uint4 *xp, float4 *gsum,
               bool tree = false) const {
        ple_unpack<<<n * Hidden / 256, 256, 0, gpu.stream>>>(rows, emb);
        linear(gpu, key, emb, keys, n, xp, gsum);
        linear(gpu, value, emb, values, n, xp, gsum, n <= DraftWidth && key.pw != nullptr);
        rms<<<n * 4, 256, 0, gpu.stream>>>(keys, norm_k, keys, Hidden, 4);
        rms<<<n * 4, 256, 0, gpu.stream>>>(streams, norm_q, query, Hidden, 4);
        ple_gate<<<n * 4, 256, 0, gpu.stream>>>(keys, query, values, gated);
        rms<<<n * 4, 256, 0, gpu.stream>>>(gated, norm_conv, query, Hidden, 4);
        convolve<3>(gpu, p, LinearLayers, query, conv, n, streams, gated, tree);
    }
};

__global__ void gdn_prepare(float *qkv, float *a, float *b, const bf16 *log_a, const bf16 *bias) {
    int head = blockIdx.x;
    int row = blockIdx.y;
    int i = row * Width + head * 128 + threadIdx.x;
    float x = qkv[i];
    float r = rsqrtf(reduce(x * x) + 1e-6f);
    qkv[i] = head < 16 ? x * r / sqrtf(128.f) : x * r;
    if (threadIdx.x == 0) {
        int j = row * 32 + head;
        float u = a[j] + float(bias[head]);
        float softplus = fmaxf(u, 0.f) + log1pf(expf(-fabsf(u)));
        a[j] = expf(-expf(float(log_a[head])) * softplus);
        b[j] = sigmoid(b[j]);
    }
}

__device__ __forceinline__ float dot4(float4 x, float4 y) {
    return (x.x * y.x + x.y * y.y) + (x.z * y.z + x.w * y.w);
}

// 每个 warp 持有一个值通道，按时间顺序更新 128 个键通道的 FP32 状态。
// 线性验证模式（p->checkpoints != nullptr）仅写回 1 份初态快照（63 MiB，省 7x 带宽），整块接受时提交零开销。
__global__ void delta_rule(const Params *p, int layer, int n, const float *qkv, const float *decay,
                           const float *beta, float *out) {
    int channel = blockIdx.x * 4 + threadIdx.x / 32;
    int head = channel / 128;
    int lane = threadIdx.x & 31;
    int offset = channel * 128 + lane * 4;
    float4 *cell = reinterpret_cast<float4 *>(&p->state->recurrent[layer][offset]);
    float4 state = *cell;
    if (p->checkpoints) {
        __stcs(reinterpret_cast<float4 *>(p->checkpoints + size_t(layer) * StateSize + offset), state);
    }
    pdl_wait();
    for (int r = 0; r < n; ++r) {
        const float *row = qkv + r * Width;
        int k = (head / 2) * 128 + lane * 4;
        float4 q = *reinterpret_cast<const float4 *>(row + k);
        float4 key = *reinterpret_cast<const float4 *>(row + Hidden + k);
        float d = decay[r * 32 + head];
        state.x *= d;
        state.y *= d;
        state.z *= d;
        state.w *= d;
        float prediction = warp_sum(dot4(state, key));
        float error = (row[4096 + channel] - prediction) * beta[r * 32 + head];
        state.x = fmaf(key.x, error, state.x);
        state.y = fmaf(key.y, error, state.y);
        state.z = fmaf(key.z, error, state.z);
        state.w = fmaf(key.w, error, state.w);
        float v = warp_sum(dot4(state, q));
        if (lane == 0)
            out[r * 4096 + channel] = v;
    }
    *cell = state;
    pdl_signal();
}

// 零 Checkpoint 树验证 GDN Delta Rule：16 KB 共享内存保存各节点父状态，省去数百 MiB HBM 快照写。
__global__ void delta_rule_tree(const Params *p, int layer, int n, const float *qkv, const float *decay,
                                const float *beta, float *out) {
    int warp = threadIdx.x >> 5;
    int channel = blockIdx.x * 4 + warp;
    int head = channel / 128;
    int lane = threadIdx.x & 31;
    int offset = channel * 128 + lane * 4;
    const float4 *cell = reinterpret_cast<const float4 *>(&p->state->recurrent[layer][offset]);
    float4 init_state = *cell;
    __shared__ float4 s_state[4][DraftWidth][32];
    pdl_wait();
    for (int r = 0; r < n; ++r) {
        int par = p->tree.parent[r];
        float4 state = par < 0 ? init_state : s_state[warp][par][lane];
        const float *row = qkv + r * Width;
        int k = (head / 2) * 128 + lane * 4;
        float4 q = *reinterpret_cast<const float4 *>(row + k);
        float4 key = *reinterpret_cast<const float4 *>(row + Hidden + k);
        float d = decay[r * 32 + head];
        state.x *= d;
        state.y *= d;
        state.z *= d;
        state.w *= d;
        float prediction = warp_sum(dot4(state, key));
        float error = (row[4096 + channel] - prediction) * beta[r * 32 + head];
        state.x = fmaf(key.x, error, state.x);
        state.y = fmaf(key.y, error, state.y);
        state.z = fmaf(key.z, error, state.z);
        state.w = fmaf(key.w, error, state.w);
        float v = warp_sum(dot4(state, q));
        if (lane == 0)
            out[r * 4096 + channel] = v;
        s_state[warp][r][lane] = state;
    }
    pdl_signal();
}

// 单核全 30 层 L2 常驻原位重放：树提交从 state->recurrent 起算，线性部分接受从单份初态备份起算。
__global__ void commit_delta_replay(const Params *p, int len) {
    int layer = blockIdx.y;
    int channel = blockIdx.x * 4 + (threadIdx.x >> 5);
    int head = channel / 128;
    int lane = threadIdx.x & 31;
    int offset = channel * 128 + lane * 4;
    float4 *cell = reinterpret_cast<float4 *>(&p->state->recurrent[layer][offset]);
    float4 state = p->checkpoints
                       ? *reinterpret_cast<const float4 *>(p->checkpoints + size_t(layer) * StateSize + offset)
                       : *cell;
    const float *layer_kv = p->tree.gdn_kv + size_t(layer) * DraftWidth * 6144;
    const float *layer_ab = p->tree.gdn_ab + size_t(layer) * DraftWidth * 64;
    for (int d = 0; d < len; ++d) {
        int r = p->commit_path.nodes[d];
        const float *kv = layer_kv + r * 6144;
        const float *ab = layer_ab + r * 64;
        int k = (head / 2) * 128 + lane * 4;
        float4 key = *reinterpret_cast<const float4 *>(kv + k);
        float dec = ab[head];
        state.x *= dec;
        state.y *= dec;
        state.z *= dec;
        state.w *= dec;
        float prediction = warp_sum(dot4(state, key));
        float error = (kv[2048 + channel] - prediction) * ab[32 + head];
        state.x = fmaf(key.x, error, state.x);
        state.y = fmaf(key.y, error, state.y);
        state.z = fmaf(key.z, error, state.z);
        state.w = fmaf(key.w, error, state.w);
    }
    *cell = state;
}

__global__ void gdn_gate(float *x, const float *z, const bf16 *norm) {
    int i = blockIdx.x * 128 + threadIdx.x;
    float v = x[i];
    x[i] = v * rsqrtf(reduce(v * v) / 128.f + 1e-6f) * float(norm[threadIdx.x]) * sigmoid(z[i]);
}

// 短批次融合 gdn_gate + 双段 FP16 打包，免去 4096 维 raw 写回与 prepare_x_k16 启动。
__global__ void gdn_gate_pack(const float * __restrict__ x, const float * __restrict__ z,
                              const bf16 * __restrict__ norm, uint4 * __restrict__ xp,
                              float4 * __restrict__ gsum) {
    pdl_wait();
    int head = blockIdx.x; // 0..31
    int row = blockIdx.y;  // 0..n-1
    int t = threadIdx.x;   // 0..127
    int idx = row * 4096 + head * 128 + t;
    float v = x[idx];
    float val = v * rsqrtf(reduce(v * v) / 128.f + 1e-6f) * float(norm[t]) * sigmoid(z[idx]);
    __shared__ float s_out[128];
    s_out[t] = val;
    __syncthreads();
    if (t < 32) {
        int g_local = t >> 4;
        int s = (t >> 2) & 3;
        int tid4 = t & 3;
        int k0 = g_local * 64 + s * 16 + tid4 * 2;
        float2 v0 = make_float2(s_out[k0], s_out[k0 + 1]);
        float2 v1 = make_float2(s_out[k0 + 8], s_out[k0 + 9]);
        int g = head * 2 + g_local;
        xp[(g * 4 + s) * 32 + row * 4 + tid4] = split_f16_pair(v0, v1);
        float ls = (v0.x + v0.y) + (v1.x + v1.y);
        ls += __shfl_xor_sync(0xffffffff, ls, 1);
        ls += __shfl_xor_sync(0xffffffff, ls, 2);
        if (tid4 == 0)
            reinterpret_cast<float *>(gsum + g * 8 + row)[s] = ls;
    }
    pdl_signal();
}

// 短批次融合 causal_conv<1> + save_history + gdn_prepare（History=16 > DraftWidth+3，读写环形区无冲突）。
__global__ void gdn_conv_prepare_short(const Params *p, int layer, const float *raw, const bf16 *conv,
                                       float *convolved, float *a, float *b, const bf16 *log_a,
                                       const bf16 *bias) {
    pdl_wait();
    int head = blockIdx.x; // 0..63 (0..31 为 Q/K，32..63 为 V)
    int row = blockIdx.y;
    int col = head * 128 + threadIdx.x;
    float sum = 0.f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        int j = row - (3 - t);
        float v = j >= 0 ? raw[j * Width + col]
                         : p->state->convolution[layer][(p->position + j + History) % History][col];
        sum = fmaf(v, float(conv[col * 4 + t]), sum);
    }
    p->state->convolution[layer][(p->position + row) % History][col] = raw[row * Width + col];
    float x = silu(sum);
    int at = row * Width + col;
    if (head < 32) {
        float r = rsqrtf(reduce(x * x) + 1e-6f);
        float xr = x * r;
        convolved[at] = head < 16 ? xr / sqrtf(128.f) : xr;
        if (p->tree.gdn_kv && head >= 16) {
            p->tree.gdn_kv[((layer * DraftWidth + row) * 48 + (head - 16)) * 128 + threadIdx.x] = xr;
        }
        if (threadIdx.x == 0) {
            int j = row * 32 + head;
            float u = a[j] + float(bias[head]);
            float softplus = fmaxf(u, 0.f) + log1pf(expf(-fabsf(u)));
            float dec = expf(-expf(float(log_a[head])) * softplus);
            float bet = sigmoid(b[j]);
            a[j] = dec;
            b[j] = bet;
            if (p->tree.gdn_ab) {
                p->tree.gdn_ab[(layer * DraftWidth + row) * 64 + head] = dec;
                p->tree.gdn_ab[(layer * DraftWidth + row) * 64 + 32 + head] = bet;
            }
        }
    } else {
        convolved[at] = x;
        if (p->tree.gdn_kv) {
            p->tree.gdn_kv[((layer * DraftWidth + row) * 48 + (head - 16)) * 128 + threadIdx.x] = x;
        }
    }
    pdl_signal();
}

// 树验证 GDN 卷积与门控准备：按祖先路径回读，原始输入暂存 tree.conv，k/v/a/b 暂存 L2 供提交原位重放。
__global__ void gdn_conv_prepare_tree(const Params *p, int layer, const float *raw, const bf16 *conv,
                                      float *convolved, float *a, float *b, const bf16 *log_a,
                                      const bf16 *bias) {
    pdl_wait();
    int head = blockIdx.x;
    int row = blockIdx.y;
    int col = head * 128 + threadIdx.x;
    int d = p->tree.depth[row];
    float sum = 0.f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        int sd = d - (3 - t);
        float v = sd >= 0 ? raw[p->tree.anc[row][sd] * Width + col]
                          : p->state->convolution[layer][(p->position + sd + History) % History][col];
        sum = fmaf(v, float(conv[col * 4 + t]), sum);
    }
    int at = row * Width + col;
    p->tree.conv[(layer * DraftWidth + row) * Width + col] = raw[at];
    float x = silu(sum);
    if (head < 32) {
        float r = rsqrtf(reduce(x * x) + 1e-6f);
        float xr = x * r;
        convolved[at] = head < 16 ? xr / sqrtf(128.f) : xr;
        if (head >= 16) {
            p->tree.gdn_kv[((layer * DraftWidth + row) * 48 + (head - 16)) * 128 + threadIdx.x] = xr;
        }
        if (threadIdx.x == 0) {
            int j = row * 32 + head;
            float u = a[j] + float(bias[head]);
            float softplus = fmaxf(u, 0.f) + log1pf(expf(-fabsf(u)));
            float dec = expf(-expf(float(log_a[head])) * softplus);
            float bet = sigmoid(b[j]);
            a[j] = dec;
            b[j] = bet;
            p->tree.gdn_ab[(layer * DraftWidth + row) * 64 + head] = dec;
            p->tree.gdn_ab[(layer * DraftWidth + row) * 64 + 32 + head] = bet;
        }
    } else {
        convolved[at] = x;
        p->tree.gdn_kv[((layer * DraftWidth + row) * 48 + (head - 16)) * 128 + threadIdx.x] = x;
    }
    pdl_signal();
}

struct Gdn {
    Matrix qkv, z, a, b, output;
    const bf16 *conv, *log_a, *bias, *norm;

    Gdn(Weights &w, const string &s)
        : qkv(w.matrix(s + ".in_proj_qkv", Width, Hidden)), z(w.matrix(s + ".in_proj_z", 4096, Hidden)),
          a(w.matrix(s + ".in_proj_a", 32, Hidden)), b(w.matrix(s + ".in_proj_b", 32, Hidden)),
          output(w.matrix(s + ".out_proj", Hidden, 4096)),
          conv(w.param(s + ".conv1d.weight", {Width, 4, 1})), log_a(w.param(s + ".A_log", {32})),
          bias(w.param(s + ".dt_bias", {32})), norm(w.param(s + ".norm.weight", {128})) {}

    bool run(Device &gpu, const Params *p, int layer, int n, const float *x, float *y, float *raw,
             float *convolved, float *gate, float *alpha, float *beta, float *split_part, uint4 *xp,
             float4 *gsum, bool x_ready = false, bool allow_split8 = false, bool tree = false) const {
        projections(gpu, x, n, xp, gsum, x_ready, {qkv, raw}, {z, gate}, {a, alpha}, {b, beta});
        if (tree) {
            launch_pdl(dim3(64, n), 128, gpu.stream, gdn_conv_prepare_tree, p, layer, (const float *)raw,
                       conv, convolved, alpha, beta, log_a, bias);
            launch_pdl(1024, 128, gpu.stream, delta_rule_tree, p, layer, n, (const float *)convolved,
                       (const float *)alpha, (const float *)beta, raw);
        } else {
            if (n <= DraftWidth) {
                launch_pdl(dim3(64, n), 128, gpu.stream, gdn_conv_prepare_short, p, layer,
                           (const float *)raw, conv, convolved, alpha, beta, log_a, bias);
            } else {
                convolve<1>(gpu, p, layer, raw, conv, n, convolved);
                gdn_prepare<<<dim3(32, n), 128, 0, gpu.stream>>>(convolved, alpha, beta, log_a, bias);
            }
            launch_pdl(1024, 128, gpu.stream, delta_rule, p, layer, n, (const float *)convolved,
                       (const float *)alpha, (const float *)beta, raw);
        }
        if (n <= DraftWidth && allow_split8 && output.pw) {
            launch_pdl(dim3(32, n), 128, gpu.stream, gdn_gate_pack, (const float *)raw,
                       (const float *)gate, norm, xp, gsum);
            linear_out_split8(gpu, output, raw, split_part, xp, gsum, n, true);
            return true;
        }
        gdn_gate<<<n * 32, 128, 0, gpu.stream>>>(raw, gate, norm);
        linear(gpu, output, raw, y, n, xp, gsum);
        return false;
    }
};
}
