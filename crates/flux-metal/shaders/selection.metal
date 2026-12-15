#include <metal_stdlib>
using namespace metal;

struct Best {
    float score;
    uint token;
};

inline Best higher(Best a, Best b) {
    return b.score > a.score || (b.score == a.score && b.token < a.token) ? b : a;
}

inline Best reduce_best(Best value) {
    float score = simd_max(value.score);
    uint token = simd_min(value.score == score ? value.token : UINT_MAX);
    return {score, token};
}

kernel void greedy_tiles(device const float *logits [[buffer(0)]],
                         device Best *tiles [[buffer(1)]],
                         constant uint4 &params [[buffer(2)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup Best partial[8];
    Best best = {-INFINITY, UINT_MAX};
    uint first = group.x * 2048;
    for (uint token = first + tid; token < min(first + 2048, params.x); token += 256) {
        if (token != params.z && token != params.w)
            best = higher(best, Best{logits[group.y * params.x + token], token});
    }
    best = reduce_best(best);
    if (lane == 0) partial[sg] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        best = reduce_best(lane < 8 ? partial[lane] : Best{-INFINITY, UINT_MAX});
        if (lane == 0) tiles[group.y * params.y + group.x] = best;
    }
}

kernel void greedy_tokens(device const Best *tiles [[buffer(0)]],
                          device uint *tokens [[buffer(1)]],
                          constant uint &count [[buffer(2)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    Best best = {-INFINITY, UINT_MAX};
    for (uint i = lane; i < count; i += 32)
        best = higher(best, tiles[row * count + i]);
    best = reduce_best(best);
    if (lane == 0) tokens[row] = isfinite(best.score) ? best.token : UINT_MAX;
}

struct BestMass {
    float score;
    uint token;
    float sum;
    uint pad;
};

// 单遍扫描 logits 同时完成 argmax 和相对块峰值的指数和，免去草稿阶段二次读回词表。
kernel void greedy_tiles_mass(device const float *logits [[buffer(0)]],
                              device BestMass *tiles [[buffer(1)]],
                              constant uint &vocab [[buffer(2)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup Best partial[8];
    threadgroup float sum_part[8];
    threadgroup float tile_peak;
    Best best = {-INFINITY, UINT_MAX};
    float vals[8];
    uint first = group * 2048;
    uint end = min(first + 2048, vocab);
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        uint token = first + j * 256 + tid;
        float v = token < end ? logits[token] : -INFINITY;
        vals[j] = v;
        if (token < end) best = higher(best, Best{v, token});
    }
    best = reduce_best(best);
    if (lane == 0) partial[sg] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        best = reduce_best(lane < 8 ? partial[lane] : Best{-INFINITY, UINT_MAX});
        if (lane == 0) {
            tile_peak = best.score;
            partial[0] = best;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float peak = tile_peak;
    float sum = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        uint token = first + j * 256 + tid;
        if (token < end) sum += exp(vals[j] - peak);
    }
    sum = simd_sum(sum);
    if (lane == 0) sum_part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float total = simd_sum(lane < 8 ? sum_part[lane] : 0.0f);
        if (lane == 0) {
            Best top = partial[0];
            tiles[group] = BestMass{top.score, top.token, total, 0u};
        }
    }
}

kernel void greedy_tokens_mass(device const BestMass *tiles [[buffer(0)]],
                               device uint *out [[buffer(1)]],
                               constant uint &count [[buffer(2)]],
                               uint lane [[thread_index_in_simdgroup]]) {
    Best best = {-INFINITY, UINT_MAX};
    for (uint i = lane; i < count; i += 32) {
        BestMass t = tiles[i];
        best = higher(best, Best{t.score, t.token});
    }
    best = reduce_best(best);
    float mass = 0.0f;
    if (isfinite(best.score)) {
        for (uint i = lane; i < count; i += 32) {
            BestMass t = tiles[i];
            if (isfinite(t.score)) mass += t.sum * exp(t.score - best.score);
        }
        mass = simd_sum(mass);
    }
    if (lane == 0) {
        out[0] = isfinite(best.score) ? best.token : UINT_MAX;
        out[1] = as_type<uint>(mass);
    }
}

struct TopKParams {
    uint vocab;
    uint blocks;
    uint k;
    uint mask0;
    uint mask1;
};

// 每组单个 SIMD 组（32 线程）覆盖 512 词表项，零同步屏障提取有序前 K 项，平分时取更小词表编号。
kernel void topk_tiles(device const float *logits [[buffer(0)]],
                       device Best *tiles [[buffer(1)]],
                       constant TopKParams &p [[buffer(2)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint row = group.y;
    uint first = group.x * 512;
    device const float *src = logits + row * p.vocab;
    float vals[16];
    uint ids[16];
    Best cur = {-INFINITY, UINT_MAX};
    uint cur_i = 0;
    #pragma unroll
    for (uint j = 0; j < 16; ++j) {
        uint tok = first + j * 32 + lane;
        bool valid = tok < p.vocab && tok != p.mask0 && tok != p.mask1;
        float v = valid ? src[tok] : -INFINITY;
        uint id = valid ? tok : UINT_MAX;
        vals[j] = v;
        ids[j] = id;
        if (v > cur.score || (v == cur.score && id < cur.token)) {
            cur = {v, id};
            cur_i = j;
        }
    }
    device Best *out = tiles + (row * p.blocks + group.x) * p.k;
    for (uint r = 0; r < p.k; ++r) {
        Best win = reduce_best(cur);
        if (lane == 0) out[r] = win;
        if (cur.token == win.token && win.token != UINT_MAX) {
            vals[cur_i] = -INFINITY;
            ids[cur_i] = UINT_MAX;
            cur = {-INFINITY, UINT_MAX};
            #pragma unroll
            for (uint j = 0; j < 16; ++j) {
                float v = vals[j];
                uint id = ids[j];
                if (v > cur.score || (v == cur.score && id < cur.token)) {
                    cur = {v, id};
                    cur_i = j;
                }
            }
        }
    }
}

// 单个线程组（256 线程）归并最多 1024 路已排序候选块（支持词表至 524,288）。
kernel void topk_merge(device const Best *tiles [[buffer(0)]],
                       device Best *out [[buffer(1)]],
                       constant TopKParams &p [[buffer(2)]],
                       uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    device const Best *row_tiles = tiles + row * p.blocks * p.k;
    uint idx[4] = {0, 0, 0, 0};
    Best cur[4];
    Best local_best = {-INFINITY, UINT_MAX};
    uint local_slot = 0;
    #pragma unroll
    for (uint s = 0; s < 4; ++s) {
        uint b = tid + s * 256;
        if (b < p.blocks) {
            cur[s] = row_tiles[b * p.k];
            if (cur[s].score > local_best.score
                || (cur[s].score == local_best.score && cur[s].token < local_best.token)) {
                local_best = cur[s];
                local_slot = s;
            }
        } else {
            cur[s] = {-INFINITY, UINT_MAX};
        }
    }
    threadgroup Best partial[8];
    threadgroup uint win_token;
    device Best *dst = out + row * p.k;
    for (uint r = 0; r < p.k; ++r) {
        Best sg_best = reduce_best(local_best);
        if (lane == 0) partial[sg] = sg_best;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            Best win = reduce_best(lane < 8 ? partial[lane] : Best{-INFINITY, UINT_MAX});
            if (lane == 0) {
                dst[r] = win;
                win_token = win.token;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint wt = win_token;
        if (local_best.token == wt && wt != UINT_MAX) {
            uint next_i = ++idx[local_slot];
            uint b = tid + local_slot * 256;
            cur[local_slot] = next_i < p.k ? row_tiles[b * p.k + next_i] : Best{-INFINITY, UINT_MAX};
            local_best = cur[0];
            local_slot = 0;
            #pragma unroll
            for (uint s = 1; s < 4; ++s) {
                if (cur[s].score > local_best.score
                    || (cur[s].score == local_best.score && cur[s].token < local_best.token)) {
                    local_best = cur[s];
                    local_slot = s;
                }
            }
        }
    }
}
