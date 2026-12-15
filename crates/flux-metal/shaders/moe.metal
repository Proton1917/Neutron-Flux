#include <metal_stdlib>
using namespace metal;

static constant constexpr uint hidden = 2048;
static constant constexpr uint width = 512;
static constant constexpr uint experts = 256;
static constant constexpr uint topk = 8;
static constant constexpr uint slots = topk + 1;
static constant constexpr uint tile_rows = 16;

struct Projection {
    device const uint *words;
    device const uint *zeros;
    device const half *scales;
};
struct Expert {
    Projection gate;
    Projection up;
    Projection down;
};

inline float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float gated(float gate, float up) {
    return gate * sigmoid(gate) * up;
}

struct MoeDispatch {
    atomic_uint tile_count;
    uint pad0[3];
    atomic_uint gate_up[3];
    uint pad1;
    atomic_uint down[3];
    uint pad2;
};

kernel void moe_route(device const float *logits [[buffer(0)]],
                      device const uint *shared_gate [[buffer(1)]],
                      device const float4 *input [[buffer(2)]],
                      device uint *indices [[buffer(3)]],
                      device float *weights [[buffer(4)]],
                      device float *shared_weights [[buffer(5)]],
                      device MoeDispatch *dispatch [[buffer(6)]],
                      constant uint4 &cfg [[buffer(7)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    float4 dot4 = 0;
    input += row * (hidden / 4);
    if (cfg.x) {
        device const bfloat *scales = (device const bfloat *)(shared_gate + hidden / 4);
        device const bfloat *biases = scales + hidden / 64;
        for (uint k = lane; k < hidden / 4; k += 32) {
            float4 q = float4(as_type<uchar4>(shared_gate[k]));
            float4 w = fma(q, float(scales[k / 16]), float(biases[k / 16]));
            dot4 = fma(w, input[k], dot4);
        }
    } else {
        device const bfloat4 *w = (device const bfloat4 *)shared_gate;
        for (uint k = lane; k < hidden / 4; k += 32) {
            dot4 = fma(float4(w[k]), input[k], dot4);
        }
    }
    float shared_logit = simd_sum(dot(dot4, float4(1)));
    if (lane == 0) {
        shared_weights[row] = sigmoid(shared_logit);
        if (row == 0) {
            atomic_store_explicit(&dispatch->tile_count, 0u, memory_order_relaxed);
            atomic_store_explicit(&dispatch->gate_up[0], cfg.y, memory_order_relaxed);
            atomic_store_explicit(&dispatch->gate_up[1], cfg.w, memory_order_relaxed);
            atomic_store_explicit(&dispatch->gate_up[2], 1u, memory_order_relaxed);
            atomic_store_explicit(&dispatch->down[0], cfg.z, memory_order_relaxed);
            atomic_store_explicit(&dispatch->down[1], cfg.w, memory_order_relaxed);
            atomic_store_explicit(&dispatch->down[2], 1u, memory_order_relaxed);
        }
    }

    float values[experts / 32];
    #pragma unroll
    for (uint i = 0; i < experts / 32; ++i) {
        values[i] = logits[row * experts + i * 32 + lane];
    }
    // 对入选的 logit 计算 softmax，等价于全量 softmax 后按入选概率之和归一化。
    float first = 0, numerator = 0;
    uint selected = 0;
    for (uint rank = 0; rank < topk; ++rank) {
        uint best_id = lane;
        float best = values[0];
        #pragma unroll
        for (uint i = 1; i < experts / 32; ++i) {
            best_id = values[i] > best ? i * 32 + lane : best_id;
            best = max(best, values[i]);
        }
        float peak = simd_max(best);
        uint id = simd_min(best == peak ? best_id : experts);
        #pragma unroll
        for (uint i = 0; i < experts / 32; ++i) {
            if (id == i * 32 + lane) values[i] = -INFINITY;
        }
        if (rank == 0) first = peak;
        if (rank == lane) {
            selected = id;
            numerator = exp(peak - first);
        }
    }
    float total = simd_sum(numerator);
    if (lane < topk) {
        indices[row * topk + lane] = selected;
        weights[row * topk + lane] = numerator / total;
    }
}

template<uint K>
inline float bf16_dot(device const Projection &proj, device const float *input,
                      uint col, uint lane) {
    device const bfloat4 *w = (device const bfloat4 *)proj.words + col * (K / 4);
    device const float4 *x = (device const float4 *)input;
    float4 acc = 0;
    for (uint k = lane; k < K / 4; k += 32) {
        acc = fma(float4(w[k]), x[k], acc);
    }
    return simd_sum(dot(acc, float4(1)));
}

template<uint N>
inline float2 metadata(device const Projection &proj, uint g, uint col) {
    uint i = g * N + col;
    uint encoded = (proj.zeros[i / 8] >> (4 * (col % 8))) & 15u;
    return float2(float(proj.scales[i]), float(encoded + 1));
}

// 每个线程负责一个输出通道的连续输入段。相邻八个线程读取同一行的八个打包字。
template<uint K, uint N>
inline float int4_dot(device const Projection &proj, device const float *input,
                      uint col, uint part) {
    constexpr uint words = K / (32 * 8);
    uint start = part * words;
    float2 meta = metadata<N>(proj, start / 16, col);
    device const float4 *x = (device const float4 *)input + start * 2;
    float4 acc = 0;
    #pragma unroll
    for (uint i = 0; i < words; ++i) {
        uint word = proj.words[(start + i) * N + col];
        float4 lo = float4(as_type<uchar4>(word & 0x0f0f0f0fu)) - meta.y;
        float4 hi = float4(as_type<uchar4>((word >> 4) & 0x0f0f0f0fu)) - meta.y;
        float4 a = x[i * 2], b = x[i * 2 + 1];
        acc = fma(lo, float4(a.xz, b.xz), acc);
        acc = fma(hi, float4(a.yw, b.yw), acc);
    }
    return dot(acc, float4(meta.x));
}

template<bool Gate>
inline void project(device const Expert *table, device const uint *indices,
                    device const float *input, device float *out,
                    uint mtp, uint3 group, uint tid,
                    threadgroup float2 *partials) {
    constexpr uint K = Gate ? hidden : width;
    constexpr uint N = Gate ? width : hidden;
    uint slot = group.y;
    uint id = slot == topk ? experts : indices[group.z * topk + slot];
    device const Expert &expert = table[id];
    uint pos = group.z * slots + slot;
    input += (Gate ? group.z : pos) * K;
    out += pos * N + group.x * 8;
    uint lane = tid % 32;
    uint sg = tid / 32;
    if (mtp || id == experts) {
        uint col = group.x * 8 + sg;
        float value;
        if (Gate) {
            float gate = bf16_dot<K>(expert.gate, input, col, lane);
            float up = bf16_dot<K>(expert.up, input, col, lane);
            value = gated(gate, up);
        } else {
            value = bf16_dot<K>(expert.down, input, col, lane);
        }
        if (lane == 0) out[sg] = value;
        return;
    }
    uint col = group.x * 8 + tid % 8;
    uint part = tid / 8;
    float2 sum = 0;
    if (Gate) {
        sum.x = int4_dot<K, N>(expert.gate, input, col, part);
        sum.y = int4_dot<K, N>(expert.up, input, col, part);
    } else {
        sum.x = int4_dot<K, N>(expert.down, input, col, part);
    }
    sum += simd_shuffle_xor(sum, 16);
    sum += simd_shuffle_xor(sum, 8);
    if (lane < 8) partials[sg * 8 + lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8) {
        float2 total = 0;
        for (uint i = 0; i < 8; ++i) total += partials[i * 8 + tid];
        out[tid] = Gate ? gated(total.x, total.y) : total.x;
    }
}

kernel void moe_gate_up(device const Expert *table [[buffer(0)]],
                        device const uint *indices [[buffer(1)]],
                        device const float *input [[buffer(2)]],
                        device float *out [[buffer(3)]],
                        constant uint &mtp [[buffer(4)]],
                        uint3 group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float2 partials[64];
    project<true>(table, indices, input, out, mtp, group, tid, partials);
}

kernel void moe_down(device const Expert *table [[buffer(0)]],
                     device const uint *indices [[buffer(1)]],
                     device const float *input [[buffer(2)]],
                     device float *out [[buffer(3)]],
                     constant uint &mtp [[buffer(4)]],
                     uint3 group [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float2 partials[64];
    project<false>(table, indices, input, out, mtp, group, tid, partials);
}

struct Tile {
    uint id;
    uint count;
    uint positions[tile_rows];
};

struct AffineProjection {
    device const packed_uchar4 *words;
    device const packed_uchar2 *scales;
    device const packed_uchar2 *biases;
};

static_assert(alignof(packed_uchar4) == 1 && alignof(packed_uchar2) == 1, "MLX storage alignment");

inline float load_coefficient(device const packed_uchar2 *values, uint index) {
    return float(as_type<bfloat>(uchar2(values[index])));
}

struct AffineExpert {
    AffineProjection gate;
    AffineProjection up;
    AffineProjection down;
};

// 合并沿输入维的相邻通道访存（每条 lane 连续读 1 个打包字），同时累加 gate 和 up。
template<bool Gate, bool Wide>
inline float affine_mv(device const AffineExpert &expert, device const float *x,
                       uint col, uint lane) {
    constexpr uint K = Gate ? hidden : width;
    constexpr uint group_size = Wide ? 128 : 64;
    constexpr uint projections = Gate ? 2 : 1;
    constexpr uint pack = Wide ? 4 : 8;
    float acc[projections] = {};
    device const float4 *in4 = (device const float4 *)x;
    for (uint k_base = 0; k_base < K; k_base += 32 * pack) {
        uint k = k_base + lane * pack;
        float4 a = in4[k / 4];
        float4 b = Wide ? float4(0.0f) : in4[k / 4 + 1];
        float4 ev = Wide ? a : float4(a.xz, b.xz);
        float4 od = Wide ? float4(0.0f) : float4(a.yw, b.yw) * (1.0f / 16.0f);
        float total = dot(a + b, float4(1));
        #pragma unroll
        for (uint p = 0; p < projections; ++p) {
            device const auto &proj = Gate ? (p ? expert.up : expert.gate) : expert.down;
            uint idx = col * K + k;
            float s = load_coefficient(proj.scales, idx / group_size);
            float bias = load_coefficient(proj.biases, idx / group_size);
            uchar4 codes = uchar4(proj.words[idx / pack]);
            if (Wide) {
                acc[p] = fma(s, dot(float4(codes), ev), fma(bias, total, acc[p]));
            } else {
                uint word = as_type<uint>(codes);
                float4 lo = float4(as_type<uchar4>(word & 0x0f0f0f0fu));
                float4 hi = float4(as_type<uchar4>(word & 0xf0f0f0f0u));
                float d = dot(lo, ev) + dot(hi, od);
                acc[p] = fma(s, d, fma(bias, total, acc[p]));
            }
        }
    }
    float result = simd_sum(acc[0]);
    if (Gate) {
        float up = simd_sum(acc[1]);
        result = gated(result, up);
    }
    return result;
}

template<bool Gate>
inline void affine_direct(device const AffineExpert *table, device const uint *indices,
                          device const float *input, device float *out,
                          uint mtp, uint3 group, uint tid) {
    uint id = group.y == topk ? experts : indices[group.z * topk + group.y];
    uint slot = group.z * slots + group.y;
    uint col = group.x * 8 + tid / 32;
    uint lane = tid % 32;
    input += Gate ? group.z * hidden : slot * width;
    float result = mtp && id == experts ?
        affine_mv<Gate, true>(table[id], input, col, lane) :
        affine_mv<Gate, false>(table[id], input, col, lane);
    if (lane == 0) out[slot * (Gate ? width : hidden) + col] = result;
}

kernel void moe_affine_gate_up(device const AffineExpert *table [[buffer(0)]],
                               device const uint *indices [[buffer(1)]],
                               device const float *input [[buffer(2)]],
                               device float *out [[buffer(3)]],
                               constant uint &mtp [[buffer(4)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    affine_direct<true>(table, indices, input, out, mtp, group, tid);
}

kernel void moe_affine_down(device const AffineExpert *table [[buffer(0)]],
                            device const uint *indices [[buffer(1)]],
                            device const float *input [[buffer(2)]],
                            device float *out [[buffer(3)]],
                            constant uint &mtp [[buffer(4)]],
                            uint3 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    affine_direct<false>(table, indices, input, out, mtp, group, tid);
}

// 同一专家的路由位置按输入顺序排成块，保留原位置供下投影和最终加权使用。
kernel void moe_group(device const uint *indices [[buffer(0)]],
                      device MoeDispatch *dispatch [[buffer(1)]],
                      device Tile *tiles [[buffer(2)]],
                      constant uint &total [[buffer(3)]],
                      uint id [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint hits = 0;
    for (uint i = lane; i < total; i += 32) {
        hits += uint(indices[i] == id);
    }
    hits = simd_sum(hits);
    if (hits == 0) return;
    uint blocks = (hits + tile_rows - 1) / tile_rows;
    uint start = 0;
    if (lane == 0) {
        start = atomic_fetch_add_explicit(&dispatch->tile_count, blocks, memory_order_relaxed);
        atomic_fetch_add_explicit(&dispatch->gate_up[1], blocks, memory_order_relaxed);
        atomic_fetch_add_explicit(&dispatch->down[1], blocks, memory_order_relaxed);
    }
    start = simd_broadcast_first(start);
    tiles += start;
    for (uint i = lane; i < blocks; i += 32) {
        tiles[i].id = id;
        tiles[i].count = min(tile_rows, hits - i * tile_rows);
    }
    uint consumed = 0;
    for (uint base = 0; base < total; base += 32) {
        uint i = base + lane;
        uint match = uint(i < total && indices[i] == id);
        uint pos = consumed + simd_prefix_exclusive_sum(match);
        if (match) tiles[pos / tile_rows].positions[pos % tile_rows] = i / topk * slots + i % topk;
        consumed += simd_sum(match);
    }
}

// 短批次（1 至 8 行）按专家合并访存并复用权重，每行保持与单步完全一致的 K 维归约顺序。
template<bool Gate, uint Cols, uint BatchRows>
inline void affine_short_batch(device const AffineExpert &expert, uint count, thread const uint *pos,
                               device const float4 *input, device float *out,
                               uint col_base, uint lane) {
    constexpr uint K = Gate ? hidden : width;
    constexpr uint N = Gate ? width : hidden;
    constexpr uint Projs = Gate ? 2 : 1;
    float acc[BatchRows][Projs][Cols];
    #pragma unroll
    for (uint m = 0; m < BatchRows; ++m)
        for (uint p = 0; p < Projs; ++p)
            for (uint c = 0; c < Cols; ++c)
                acc[m][p][c] = 0.0f;

    for (uint k_base = 0; k_base < K; k_base += 256) {
        uint k = k_base + lane * 8;
        float4 ev[BatchRows], od[BatchRows];
        float sum[BatchRows];
        #pragma unroll
        for (uint m = 0; m < BatchRows; ++m) {
            uint src_row = Gate ? (pos[min(m, count - 1)] / slots) : pos[min(m, count - 1)];
            uint at = (src_row * K + k) / 4;
            float4 a = input[at], b = input[at + 1];
            ev[m] = float4(a.xz, b.xz);
            od[m] = float4(a.yw, b.yw) * (1.0f / 16.0f);
            sum[m] = dot(a + b, float4(1));
        }
        #pragma unroll
        for (uint p = 0; p < Projs; ++p) {
            device const auto &proj = Gate ? (p ? expert.up : expert.gate) : expert.down;
            #pragma unroll
            for (uint c = 0; c < Cols; ++c) {
                uint idx = (col_base + c) * K + k;
                uint word = as_type<uint>(uchar4(proj.words[idx / 8]));
                float s = load_coefficient(proj.scales, idx / 64);
                float b = load_coefficient(proj.biases, idx / 64);
                float4 lo = float4(as_type<uchar4>(word & 0x0f0f0f0fu));
                float4 hi = float4(as_type<uchar4>(word & 0xf0f0f0f0u));
                #pragma unroll
                for (uint m = 0; m < BatchRows; ++m) {
                    float d = dot(lo, ev[m]) + dot(hi, od[m]);
                    acc[m][p][c] = fma(s, d, fma(b, sum[m], acc[m][p][c]));
                }
            }
        }
    }
    #pragma unroll
    for (uint m = 0; m < BatchRows; ++m) {
        if (m < count) {
            #pragma unroll
            for (uint c = 0; c < Cols; ++c) {
                float y = simd_sum(acc[m][0][c]);
                if (Gate) {
                    float u = simd_sum(acc[m][1][c]);
                    y = gated(y, u);
                }
                if (lane == 0) out[pos[m] * N + col_base + c] = y;
            }
        }
    }
}

template<bool Gate, uint Cols>
kernel void affine_short_single(device const AffineExpert *table [[buffer(0)]],
                                device const uint *indices [[buffer(1)]],
                                device const float4 *input [[buffer(2)]],
                                device float *out [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint slot = group.y;
    uint id = slot == topk ? experts : indices[slot];
    uint col_base = (group.x * 4 + sg) * Cols;
    uint pos[1] = {slot};
    affine_short_batch<Gate, Cols, 1>(table[id], 1, pos, input, out, col_base, lane);
}

template<bool Gate, uint Cols>
kernel void affine_short_grouped(device const AffineExpert *table [[buffer(0)]],
                                 device const uint *tile_count [[buffer(1)]],
                                 device const Tile *tiles [[buffer(2)]],
                                 device const float4 *input [[buffer(3)]],
                                 device float *out [[buffer(4)]],
                                 constant uint &rows [[buffer(5)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    bool shared = group.y == 0;
    uint block = group.y - 1;
    if (!shared && block >= *tile_count) return;
    uint total = shared ? rows : tiles[block].count;
    uint id = shared ? experts : tiles[block].id;
    uint col_base = (group.x * 4 + sg) * Cols;
    for (uint off = 0; off < total; off += 4) {
        uint count = min(4u, total - off);
        uint pos[4];
        for (uint m = 0; m < count; ++m) {
            pos[m] = shared ? ((off + m) * slots + topk) : tiles[block].positions[off + m];
        }
        if (count == 1) affine_short_batch<Gate, Cols, 1>(table[id], 1, pos, input, out, col_base, lane);
        else if (count == 2) affine_short_batch<Gate, Cols, 2>(table[id], 2, pos, input, out, col_base, lane);
        else if (count == 3) affine_short_batch<Gate, Cols, 3>(table[id], 3, pos, input, out, col_base, lane);
        else affine_short_batch<Gate, Cols, 4>(table[id], 4, pos, input, out, col_base, lane);
    }
}

template [[host_name("moe_affine_single_gate_up")]] kernel void affine_short_single<true, 2>(
    device const AffineExpert *, device const uint *, device const float4 *, device float *, uint2, uint, uint);
template [[host_name("moe_affine_single_down")]] kernel void affine_short_single<false, 4>(
    device const AffineExpert *, device const uint *, device const float4 *, device float *, uint2, uint, uint);
template [[host_name("moe_affine_short_gate_up")]] kernel void affine_short_grouped<true, 2>(
    device const AffineExpert *, device const uint *, device const Tile *, device const float4 *, device float *, constant uint &, uint2, uint, uint);
template [[host_name("moe_affine_short_down")]] kernel void affine_short_grouped<false, 4>(
    device const AffineExpert *, device const uint *, device const Tile *, device const float4 *, device float *, constant uint &, uint2, uint, uint);

// Apple GPU 的 8×8 矩阵按硬件分片分配给 32 个线程，每个线程取相邻两列。
inline uint2 matrix_coordinates(uint lane) {
    uint row = ((lane & 16) >> 2) + ((lane & 4) >> 1) + ((lane & 2) >> 1);
    uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    return uint2(row, col);
}

template<bool Gate, bool Shared, uint M>
inline void project_tile(device const Expert *table, device const Tile *tiles, uint block, uint count,
                         device const float *input, device float *out, uint start, uint lane) {
    constexpr uint K = Gate ? hidden : width;
    constexpr uint N = Gate ? width : hidden;
    constexpr uint projections = Gate ? 2 : 1;
    constexpr uint columns = 4 / projections;
    device const Expert &expert = table[Shared ? experts : tiles[block].id];
    uint2 coord = matrix_coordinates(lane);
    uint row = coord.x, col = coord.y;
    uint pos[M];
    simdgroup_float8x8 acc[projections][M][columns];
    for (uint m = 0; m < M; ++m) {
        uint r = min(row + m * 8, count - 1);
        pos[m] = Shared ? (block * tile_rows + r) * slots + topk :
                          tiles[block].positions[r];
        for (uint p = 0; p < projections; ++p) {
            for (uint j = 0; j < columns; ++j) {
                acc[p][m][j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
            }
        }
    }
    for (uint group = 0; group < K / 128; ++group) {
        float2 scale[projections][columns], bias[projections][columns];
        if (!Shared) {
            for (uint p = 0; p < projections; ++p) {
                device const Projection &proj = Gate ? (p ? expert.up : expert.gate) : expert.down;
                for (uint j = 0; j < columns; ++j) {
                    uint i = group * N + start + j * 8 + col;
                    uint word = proj.zeros[i / 8] >> (col * 4);
                    scale[p][j] = float2(((device const half2 *)proj.scales)[i / 2]);
                    bias[p][j] = -scale[p][j] * float2((word & 15u) + 1, ((word >> 4) & 15u) + 1);
                }
            }
        }
        for (uint k = group * 128; k < (group + 1) * 128; k += 8) {
            simdgroup_float8x8 a[M];
            for (uint m = 0; m < M; ++m) {
                uint i = (Gate ? pos[m] / slots : pos[m]) * K + col + k;
                float2 x = *(device const float2 *)(input + i);
                a[m].thread_elements()[0] = x.x;
                a[m].thread_elements()[1] = x.y;
            }
            for (uint p = 0; p < projections; ++p) {
                device const uint *words = Gate ? (p ? expert.up.words : expert.gate.words) :
                                                  expert.down.words;
                for (uint j = 0; j < columns; ++j) {
                    if (Shared) {
                        device const bfloat *w = (device const bfloat *)words;
                        simdgroup_bfloat8x8 b;
                        simdgroup_load(b, w + (start + j * 8) * K + k, K, ulong2(0), true);
                        for (uint m = 0; m < M; ++m) {
                            simdgroup_multiply_accumulate(acc[p][m][j], a[m], b, acc[p][m][j]);
                        }
                    } else {
                        uint i = k / 8 * N + start + j * 8 + col;
                        uint2 q = ((device const uint2 *)words)[i / 2];
                        float2 w = fma(float2((q >> (row * 4)) & 15u), scale[p][j], bias[p][j]);
                        simdgroup_float8x8 b;
                        b.thread_elements()[0] = w.x;
                        b.thread_elements()[1] = w.y;
                        for (uint m = 0; m < M; ++m) {
                            simdgroup_multiply_accumulate(acc[p][m][j], a[m], b, acc[p][m][j]);
                        }
                    }
                }
            }
        }
    }
    for (uint m = 0; m < M; ++m) {
        if (row + m * 8 >= count) return;
        for (uint j = 0; j < columns; ++j) {
            float2 y;
            for (uint i = 0; i < 2; ++i) {
                float v = acc[0][m][j].thread_elements()[i];
                if (Gate) v = gated(v, acc[1][m][j].thread_elements()[i]);
                y[i] = v;
            }
            *(device float2 *)(out + pos[m] * N + start + j * 8 + col) = y;
        }
    }
}

template<bool Gate>
inline void grouped(device const Expert *table, device const uint *tile_count, device const Tile *tiles,
                    device const float *input, device float *out, uint rows, uint2 group, uint lane) {
    uint shared_tiles = (rows + tile_rows - 1) / tile_rows;
    uint start = group.x * (Gate ? 16 : 32);
    if (group.y < shared_tiles) {
        uint count = min(tile_rows, rows - group.y * tile_rows);
        if (count <= 8) {
            project_tile<Gate, true, 1>(table, tiles, group.y, count, input, out, start, lane);
        } else {
            project_tile<Gate, true, 2>(table, tiles, group.y, count, input, out, start, lane);
        }
    } else {
        uint block = group.y - shared_tiles;
        if (block >= *tile_count) return;
        uint count = tiles[block].count;
        if (count <= 8) {
            project_tile<Gate, false, 1>(table, tiles, block, count, input, out, start, lane);
        } else {
            project_tile<Gate, false, 2>(table, tiles, block, count, input, out, start, lane);
        }
    }
}

kernel void moe_group_gate_up(device const Expert *table [[buffer(0)]],
                              device const uint *tile_count [[buffer(1)]],
                              device const Tile *tiles [[buffer(2)]],
                              device const float *input [[buffer(3)]],
                              device float *out [[buffer(4)]],
                              constant uint &rows [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    grouped<true>(table, tile_count, tiles, input, out, rows, group, lane);
}

kernel void moe_group_down(device const Expert *table [[buffer(0)]],
                           device const uint *tile_count [[buffer(1)]],
                           device const Tile *tiles [[buffer(2)]],
                           device const float *input [[buffer(3)]],
                           device float *out [[buffer(4)]],
                           constant uint &rows [[buffer(5)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    grouped<false>(table, tile_count, tiles, input, out, rows, group, lane);
}

// W × Xᵀ。将同一组 64 个输入分两次送入 SIMD，每次处理 32 个。
// 一个线程按列读取一个打包字，按行读取四个激活。第 i 轮选这个字的
// 第 i 和 i+4 个四位数，输入通道的顺序同步变成 i, i+4, …, i+28。
template<bool Gate, uint Cols, uint Rows>
inline void affine_tile(device const AffineExpert &expert, device const Tile *tiles,
                        bool shared, uint block, uint count, device const float4 *input,
                        device float *out, uint start, uint lane) {
    constexpr uint K = Gate ? hidden : width;
    constexpr uint N = Gate ? width : hidden;
    constexpr uint projections = Gate ? 2 : 1;
    constexpr uint groups = K / 64;
    uint2 coord = matrix_coordinates(lane);
    uint first = start + coord.x;
    uint pos[Rows][2], source[Rows][2];
    simdgroup_float8x8 acc[projections][Cols][Rows];
    for (uint m = 0; m < Rows; ++m) {
        for (uint i = 0; i < 2; ++i) {
            uint r = min(m * 8 + coord.y + i, count - 1);
            pos[m][i] = shared ? (block * tile_rows + r) * slots + topk :
                                 tiles[block].positions[r];
            uint row = Gate ? pos[m][i] / slots : pos[m][i];
            source[m][i] = row * (K / 4) + coord.x;
        }
        for (uint p = 0; p < projections; ++p)
            for (uint j = 0; j < Cols; ++j)
                acc[p][j][m] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    }
    for (uint g = 0; g < groups; ++g) {
        float scale[projections][Cols], bias[projections][Cols];
        for (uint p = 0; p < projections; ++p) {
            device const auto &proj = Gate ? (p ? expert.up : expert.gate) : expert.down;
            for (uint j = 0; j < Cols; ++j) {
                uint id = (first + j * 8) * groups + g;
                scale[p][j] = load_coefficient(proj.scales, id);
                bias[p][j] = load_coefficient(proj.biases, id);
            }
        }
        #pragma unroll
        for (uint half_group = 0; half_group < 2; ++half_group) {
            uint words[projections][Cols];
            for (uint p = 0; p < projections; ++p) {
                device const auto &proj = Gate ? (p ? expert.up : expert.gate) : expert.down;
                for (uint j = 0; j < Cols; ++j) {
                    uint id = (first + j * 8) * groups + g;
                    uint index = id * 8 + half_group * 4 + coord.y / 2;
                    words[p][j] = as_type<uint>(uchar4(proj.words[index]));
                }
            }
            float4 x[Rows][2];
            for (uint m = 0; m < Rows; ++m)
                for (uint i = 0; i < 2; ++i)
                    x[m][i] = input[source[m][i] + g * 16 + half_group * 8];
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                simdgroup_float8x8 a[Rows];
                for (uint m = 0; m < Rows; ++m) {
                    a[m].thread_elements()[0] = x[m][0][i];
                    a[m].thread_elements()[1] = x[m][1][i];
                }
                for (uint p = 0; p < projections; ++p) {
                    for (uint j = 0; j < Cols; ++j) {
                        uint2 bits = uint2(words[p][j]) >> uint2(4 * i, 4 * (i + 4));
                        float2 values = fma(float2(bits & 15u), scale[p][j], bias[p][j]);
                        simdgroup_float8x8 w;
                        w.thread_elements()[0] = values.x;
                        w.thread_elements()[1] = values.y;
                        for (uint m = 0; m < Rows; ++m)
                            simdgroup_multiply_accumulate(acc[p][j][m], w, a[m], acc[p][j][m]);
                    }
                }
            }
        }
    }
    for (uint m = 0; m < Rows; ++m) {
        for (uint j = 0; j < Cols; ++j) {
            for (uint i = 0; i < 2; ++i) {
                if (m * 8 + coord.y + i >= count) continue;
                float y = acc[0][j][m].thread_elements()[i];
                if (Gate) y = gated(y, acc[1][j][m].thread_elements()[i]);
                out[pos[m][i] * N + first + j * 8] = y;
            }
        }
    }
}

template<bool Gate, uint Cols>
kernel void affine_experts(device const AffineExpert *table [[buffer(0)]],
                           device const uint *tile_count [[buffer(1)]],
                           device const Tile *tiles [[buffer(2)]],
                           device const float4 *input [[buffer(3)]],
                           device float *out [[buffer(4)]],
                           constant uint &rows [[buffer(5)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint shared_tiles = (rows + tile_rows - 1) / tile_rows;
    bool shared = group.y < shared_tiles;
    uint block = shared ? group.y : group.y - shared_tiles;
    if (!shared && block >= *tile_count) return;
    uint count = shared ? min(tile_rows, rows - block * tile_rows) : tiles[block].count;
    uint id = shared ? experts : tiles[block].id;
    uint start = group.x * Cols * 8;
    // 单次命中也使用矩阵分片，避免路由的批内命中数改变归约顺序。
    if (count <= 8) {
        affine_tile<Gate, Cols, 1>(table[id], tiles, shared, block, count, input, out, start, lane);
    } else {
        affine_tile<Gate, Cols, 2>(table[id], tiles, shared, block, count, input, out, start, lane);
    }
}

#define AFFINE_EXPERTS(NAME, GATE, COLS) \
    template [[host_name(NAME)]] kernel void affine_experts<GATE, COLS>( \
        device const AffineExpert *, device const uint *, device const Tile *, \
        device const float4 *, device float *, constant uint &, uint2, uint);
AFFINE_EXPERTS("moe_affine_group_gate_up", true, 2)
AFFINE_EXPERTS("moe_affine_group_down", false, 4)

kernel void moe_combine(device const float *weights [[buffer(0)]],
                        device const float *shared_weights [[buffer(1)]],
                        device const float4 *projected [[buffer(2)]],
                        device float4 *out [[buffer(3)]],
                        uint2 tid [[thread_position_in_grid]]) {
    uint offset = tid.y * slots * (hidden / 4) + tid.x;
    float4 sum = 0;
    for (uint rank = 0; rank < topk; ++rank) {
        sum = fma(projected[offset + rank * (hidden / 4)], weights[tid.y * topk + rank], sum);
    }
    out[tid.y * (hidden / 4) + tid.x] =
        fma(projected[offset + topk * (hidden / 4)], shared_weights[tid.y], sum);
}
