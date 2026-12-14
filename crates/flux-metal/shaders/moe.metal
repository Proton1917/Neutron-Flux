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

kernel void moe_route(device const float *logits [[buffer(0)]],
                      device const bfloat4 *shared_gate [[buffer(1)]],
                      device const float4 *input [[buffer(2)]],
                      device uint *indices [[buffer(3)]],
                      device float *weights [[buffer(4)]],
                      device float *shared_weights [[buffer(5)]],
                      device uint *tile_count [[buffer(6)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    float4 dot4 = 0;
    for (uint k = lane; k < hidden / 4; k += 32) {
        dot4 = fma(float4(shared_gate[k]), input[row * (hidden / 4) + k], dot4);
    }
    float shared_logit = simd_sum(dot(dot4, float4(1)));
    if (lane == 0) {
        shared_weights[row] = sigmoid(shared_logit);
        if (row == 0) *tile_count = 0;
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

// 同一专家的路由位置按输入顺序排成块，保留原位置供下投影和最终加权使用。
kernel void moe_group(device const uint *indices [[buffer(0)]],
                      device atomic_uint *tile_count [[buffer(1)]],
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
    if (lane == 0) start = atomic_fetch_add_explicit(tile_count, blocks, memory_order_relaxed);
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

// Apple GPU 的 8×8 矩阵按硬件分片分配给 32 个线程，每个线程取相邻两列。
template<bool Gate, bool Shared, uint M>
inline void project_tile(device const Expert *table, device const Tile *tiles, uint block, uint count,
                         device const float *input, device float *out, uint start, uint lane) {
    constexpr uint K = Gate ? hidden : width;
    constexpr uint N = Gate ? width : hidden;
    constexpr uint projections = Gate ? 2 : 1;
    constexpr uint columns = 4 / projections;
    device const Expert &expert = table[Shared ? experts : tiles[block].id];
    uint row = ((lane & 16) >> 2) + ((lane & 4) >> 1) + ((lane & 2) >> 1);
    uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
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
