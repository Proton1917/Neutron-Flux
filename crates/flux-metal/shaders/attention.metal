#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

constant uint AttentionHeads = 16;
constant uint KvHeads = 2;
constant uint HeadDim = 256;
constant uint IndexHeads = 4;
constant uint IndexDim = 128;
constant uint GroupTokens = 4;
constant uint GroupBudget = 512;
constant uint PageTokens = 2048;
constant uint HistoryTokens = 12;
constant uint RotaryPairs = 32;
constant uint SimdWidth = 32;
constant uint SimdGroups = 8;
constant uint TileThreads = SimdWidth * SimdGroups;
constant uint PartialStride = 260;
constant float Log2E = 1.4426950408889634f;

using BFloat4 = vec<bfloat, 4>;

struct AppendParams {
    uint position;
    uint quantized;
    uint cache_only;
    uint grid_end;
    uint shift;
};

struct TailParams {
    uint first_row;
    uint position;
};

struct TileParams {
    uint position;
    uint first_row;
    uint score_stride;
    uint parts;
    uint part_size;
    uint quantized;
};

inline uint kv_row_size(bool quantized) {
    return quantized ? 2 * KvHeads * HeadDim + 2 * KvHeads * sizeof(float)
                     : 2 * KvHeads * HeadDim * sizeof(bfloat);
}

inline device uchar *kv_row(device const ulong *pages, uint position, bool quantized) {
    device uchar *page = reinterpret_cast<device uchar *>(pages[position / PageTokens]);
    return page + position % PageTokens * kv_row_size(quantized);
}

inline device bfloat *index_key(device const ulong *pages, uint group, bool quantized) {
    constexpr uint groups_per_page = PageTokens / GroupTokens;
    device uchar *page = reinterpret_cast<device uchar *>(pages[group / groups_per_page]);
    return reinterpret_cast<device bfloat *>(page + PageTokens * kv_row_size(quantized))
           + group % groups_per_page * IndexDim;
}

// 图像块的 T、H、W 三个坐标交错分配给 11、11、10 对旋转通道。
// 缓存地址始终使用实际 token 位置，最后一张图片之后只需保留固定偏移。
inline float2 rotary_pair(uint token, uint pair, device const uint *coordinates,
                          constant AppendParams &params) {
    uint position = token < params.grid_end ? coordinates[3 * token + pair % 3] : token - params.shift;
    float inverse_frequency = 1.0f / precise::pow(1.0e7f, float(pair) / RotaryPairs);
    float angle = float(position) * inverse_frequency;
    return float2(precise::cos(angle), precise::sin(angle));
}

inline float4 rotate_first64(float4 value, threadgroup const float2 *rope, uint lane) {
    float4 partner = simd_shuffle_xor(value, 8);
    if (lane < RotaryPairs / 2) {
        uint pair = lane * 4 % RotaryPairs;
        float2 cs0 = rope[pair];
        float2 cs1 = rope[pair + 1];
        float2 cs2 = rope[pair + 2];
        float2 cs3 = rope[pair + 3];
        float4 cosines = float4(cs0.x, cs1.x, cs2.x, cs3.x);
        float4 sines = float4(cs0.y, cs1.y, cs2.y, cs3.y);
        return value * cosines + (lane < RotaryPairs / 4 ? -partner : partner) * sines;
    }
    return value;
}

inline void normalize_attention_head(
    device const float4 *input, device const BFloat4 *weights, uint lane,
    thread float4 &first, thread float4 &second
) {
    first = input[lane];
    second = input[lane + SimdWidth];
    float square_sum = simd_sum(dot(first, first) + dot(second, second));
    float inverse_rms = rsqrt(square_sum / HeadDim + 1e-6f);
    first = first * inverse_rms * (1.0f + float4(weights[lane]));
    second = second * inverse_rms * (1.0f + float4(weights[lane + SimdWidth]));
}

inline float4 normalize_index_head(float4 value, device const BFloat4 *weights, uint lane) {
    float square_sum = simd_sum(dot(value, value));
    return value * rsqrt(square_sum / IndexDim + 1e-6f) * (1.0f + float4(weights[lane]));
}

inline float component_max(float4 value) {
    return max(max(value.x, value.y), max(value.z, value.w));
}

inline void store_kv_head(
    device uchar *row, uint head, bool quantized, uint lane, float4 first, float4 second
) {
    if (quantized) {
        float absolute_max = simd_max(component_max(max(abs(first), abs(second))));
        float scale = absolute_max / 127.0f;
        float quantizer = absolute_max > 0.0f ? 127.0f / absolute_max : 0.0f;
        device char4 *dest = reinterpret_cast<device char4 *>(row) + head * HeadDim / 4;
        dest[lane] = char4(rint(clamp(first * quantizer, -127.0f, 127.0f)));
        dest[lane + SimdWidth] = char4(rint(clamp(second * quantizer, -127.0f, 127.0f)));
        if (lane == 0) {
            device float *scales = reinterpret_cast<device float *>(row + 2 * KvHeads * HeadDim);
            scales[head] = scale;
        }
    } else {
        device BFloat4 *dest = reinterpret_cast<device BFloat4 *>(row) + head * HeadDim / 4;
        dest[lane] = BFloat4(first);
        dest[lane + SimdWidth] = BFloat4(second);
    }
}

kernel void attention_prepare(
    device const float4 *query [[buffer(0)]],
    device const float4 *key [[buffer(1)]],
    device const float4 *value [[buffer(2)]],
    device const float4 *index [[buffer(3)]],
    device const BFloat4 *query_norm [[buffer(4)]],
    device const BFloat4 *key_norm [[buffer(5)]],
    device const BFloat4 *index_query_norm [[buffer(6)]],
    device const ulong *pages [[buffer(7)]],
    device float4 *prepared_query [[buffer(8)]],
    device float4 *index_query [[buffer(9)]],
    device const uint *coordinates [[buffer(10)]],
    constant AppendParams &params [[buffer(11)]],
    uint row [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint position = params.position + row;
    threadgroup float2 rope[RotaryPairs];
    if (simd == 0) {
        rope[lane] = rotary_pair(position, lane, coordinates, params);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint head = simd; head < AttentionHeads && !params.cache_only; head += SimdGroups) {
        uint query_head = row * AttentionHeads + head;
        float4 first, second;
        normalize_attention_head(query + query_head * HeadDim / 2, query_norm, lane, first, second);
        device float4 *dest = prepared_query + query_head * HeadDim / 4;
        dest[lane] = rotate_first64(first, rope, lane);
        dest[lane + SimdWidth] = second;
    }

    if (simd < KvHeads) {
        uint source_head = row * KvHeads + simd;
        float4 first, second;
        normalize_attention_head(key + source_head * HeadDim / 4, key_norm, lane, first, second);
        device uchar *dest = kv_row(pages, position, params.quantized);
        store_kv_head(dest, simd, params.quantized, lane, rotate_first64(first, rope, lane), second);
        device const float4 *source_value = value + source_head * HeadDim / 4;
        store_kv_head(dest, KvHeads + simd, params.quantized, lane,
                      source_value[lane], source_value[lane + SimdWidth]);
    } else if (!params.cache_only && simd < KvHeads + IndexHeads && (position + 1) / GroupTokens > GroupBudget) {
        uint index_head = simd - KvHeads;
        float4 source = index[(row * (IndexHeads + 1) + index_head) * IndexDim / 4 + lane];
        float4 normalized = normalize_index_head(source, index_query_norm, lane);
        index_query[(row * IndexHeads + index_head) * IndexDim / 4 + lane] =
            rotate_first64(normalized, rope, lane);
    }
}

kernel void attention_compress(
    device const float4 *index [[buffer(0)]],
    device const float4 *history [[buffer(1)]],
    device const BFloat4 *index_key_norm [[buffer(2)]],
    device const ulong *pages [[buffer(3)]],
    device const uint *coordinates [[buffer(4)]],
    constant AppendParams &params [[buffer(5)]],
    uint group_offset [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint group = params.position / GroupTokens + group_offset;
    uint start = group * GroupTokens;
    float4 total = 0.0f;
    for (uint member = 0; member < GroupTokens; ++member) {
        uint position = start + member;
        if (position < params.position) {
            total += history[position % HistoryTokens * IndexDim / 4 + lane];
        } else {
            uint row = position - params.position;
            total += index[(row * (IndexHeads + 1) + IndexHeads) * IndexDim / 4 + lane];
        }
    }
    float4 normalized = normalize_index_head(total / GroupTokens, index_key_norm, lane);
    threadgroup float2 rope[RotaryPairs];
    rope[lane] = rotary_pair(start, lane, coordinates, params);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    reinterpret_cast<device BFloat4 *>(index_key(pages, group, params.quantized))[lane] =
        BFloat4(rotate_first64(normalized, rope, lane));
}

kernel void attention_index_tail(
    device const float4 *index [[buffer(0)]],
    device float4 *history [[buffer(1)]],
    constant TailParams &params [[buffer(2)]],
    uint row_offset [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = params.first_row + row_offset;
    uint slot = (params.position + row) % HistoryTokens;
    history[slot * IndexDim / 4 + lane] =
        index[(row * (IndexHeads + 1) + IndexHeads) * IndexDim / 4 + lane];
}

kernel void attention_index_score(
    device const float4 *query [[buffer(0)]],
    device const ulong *pages [[buffer(1)]],
    device uint *score_bits [[buffer(2)]],
    constant TileParams &params [[buffer(3)]],
    uint2 block [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = params.first_row + block.y;
    uint complete = (params.position + row + 1) / GroupTokens;
    uint group = block.x * SimdGroups + simd;
    if (complete <= GroupBudget || group >= complete) {
        return;
    }
    float4 key = float4(reinterpret_cast<device const BFloat4 *>(index_key(pages, group, params.quantized))[lane]);
    device const float4 *heads = query + row * IndexHeads * IndexDim / 4 + lane;
    float score = 0.0f;
    for (uint head = 0; head < IndexHeads; ++head) {
        score += max(0.0f, simd_sum(dot(heads[head * SimdWidth], key)));
    }
    if (lane == 0) {
        score_bits[block.y * params.score_stride + group] = as_type<uint>(score * 0.08838834764831845f);
    }
}

// 8×8 矩阵在每条 SIMD lane 上占两个相邻元素。
inline uint matrix_row(uint lane) {
    return ((lane & 16) >> 2) + ((lane & 4) >> 1) + ((lane & 2) >> 1);
}

inline uint matrix_col(uint lane) {
    return ((lane & 8) >> 1) + ((lane & 1) << 1);
}

// 四个 SIMD 组共享四行查询（16 个索引头）的组内存，各自计算 32 个压缩键的点积并做 ReLU 求和。
kernel void attention_index_qk(
    device const float *query [[buffer(0)]],
    device const ulong *pages [[buffer(1)]],
    device uint *score_bits [[buffer(2)]],
    constant TileParams &params [[buffer(3)]],
    uint2 block [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint row = params.first_row + block.x * 4;
    threadgroup float q_tg[4 * IndexHeads * IndexDim];
    device const float4 *q_src = reinterpret_cast<device const float4 *>(query + row * IndexHeads * IndexDim);
    for (uint i = tid; i < 4 * IndexHeads * (IndexDim / 4); i += 128) {
        reinterpret_cast<threadgroup float4 *>(q_tg)[i] = q_src[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint group = block.y * 128 + sg * 32;
    if (group >= params.score_stride) return;
    uint r = matrix_row(lane);
    uint c = matrix_col(lane);
    device const bfloat *keys = index_key(pages, group, params.quantized);
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint d = 0; d < IndexDim; d += 8) {
        simdgroup_float8x8 q0, q1;
        simdgroup_load(q0, q_tg + d, IndexDim);
        simdgroup_load(q1, q_tg + 8 * IndexDim + d, IndexDim);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_bfloat8x8 k;
            simdgroup_load(k, keys + j * 8 * IndexDim + d, IndexDim, ulong2(0), true);
            simdgroup_multiply_accumulate(acc[0][j], q0, k, acc[0][j]);
            simdgroup_multiply_accumulate(acc[1][j], q1, k, acc[1][j]);
        }
    }
    for (uint i = 0; i < 2; ++i) {
        uint target = block.x * 4 + 2 * i + r / 4;
        for (uint j = 0; j < 4; ++j) {
            float2 values = max(0.0f, float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]));
            values += simd_shuffle_xor(values, 2);
            values += simd_shuffle_xor(values, 4);
            uint offset = group + j * 8 + c;
            if (r % 4 == 0 && offset < params.score_stride) {
                uint2 bits = as_type<uint2>(values * 0.08838834764831845f);
                device uint *dest = score_bits + target * params.score_stride + offset;
                dest[0] = bits.x;
                if (offset + 1 < params.score_stride) dest[1] = bits.y;
            }
        }
    }
}

kernel void attention_index_topk(
    device const uint *scores [[buffer(0)]],
    device uint *selected [[buffer(1)]],
    constant TileParams &params [[buffer(2)]],
    uint row_offset [[threadgroup_position_in_grid]],
    uint thread_id [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint complete = (params.position + params.first_row + row_offset + 1) / GroupTokens;
    if (complete <= GroupBudget) {
        return;
    }
    device const uint *row = scores + row_offset * params.score_stride;
    threadgroup atomic_uint histogram[SimdGroups][TileThreads];
    threadgroup uint totals[SimdGroups];
    threadgroup uint threshold;
    threadgroup uint equal_needed;
    threadgroup uint include_all;
    if (thread_id == 0) {
        threshold = 0;
        equal_needed = GroupBudget;
        include_all = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 非负分数集中在相邻的几个指数上。首轮同时区分指数和五位尾数，
    // 只有入选边界位于两端的合并桶时，才从完整指数重新划分。
    constexpr uint base_digit = as_type<uint>(0.25f) >> 18;
    uint shift = 18;
    uint mask = 0;
    for (uint pass = 0; pass < 5; ++pass) {
        for (uint shard = 0; shard < SimdGroups; ++shard) {
            atomic_store_explicit(&histogram[shard][thread_id], 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint prefix = threshold;
        uint rank = equal_needed;
        for (uint group = thread_id; group < complete; group += TileThreads) {
            uint key = row[group];
            if ((key & mask) == prefix) {
                uint digit = pass == 0
                    ? clamp(key >> shift, base_digit, base_digit + 255) - base_digit
                    : (key >> shift) & 255;
                atomic_fetch_add_explicit(&histogram[simd][digit], 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint digit = 255 - thread_id;
        uint count = 0;
        for (uint shard = 0; shard < SimdGroups; ++shard) {
            count += atomic_load_explicit(&histogram[shard][digit], memory_order_relaxed);
        }
        uint above = simd_prefix_exclusive_sum(count);
        uint total = simd_sum(count);
        if (lane == 0) totals[simd] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < simd; ++i) above += totals[i];
        bool merged = pass == 0 && (digit == 0 || digit == 255);
        if (above < rank && above + count >= rank && !merged) {
            threshold = pass == 0 ? (base_digit + digit) << shift : prefix | (digit << shift);
            equal_needed = rank - above;
            include_all = uint(above + count == rank);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (include_all || shift == 0) break;
        if (pass == 0 && threshold == 0) {
            shift = 23;
        } else {
            mask |= (pass == 0 ? UINT_MAX : 255u) << shift;
            shift = shift > 8 ? shift - 8 : 0;
        }
    }

    // 各 SIMD 组按连续区间独立压缩。一次同步确定写入起点和同分配额，保留较早的组号。
    threadgroup uint2 counts[SimdGroups];
    uint stripe = (complete + TileThreads - 1) / TileThreads * SimdWidth;
    uint first = simd * stripe;
    uint end = min(first + stripe, complete);
    uint2 local = 0;
    for (uint base = first; base < end; base += 4 * SimdWidth) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uint at = base + lane + j * SimdWidth;
            uint key = at < end ? row[at] : 0;
            local += uint2(include_all ? at < end && key >= threshold : key > threshold,
                           !include_all && at < end && key == threshold);
        }
    }
    local = simd_sum(local);
    if (lane == 0) counts[simd] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 before = 0;
    for (uint i = 0; i < simd; ++i) before += counts[i];
    uint equal_left = equal_needed - min(equal_needed, before.y);
    uint written = before.x + min(equal_needed, before.y);
    // 每个线程用四位掩码保存相邻组。组号按原顺序写出，边界同分时取较早的位置。
    for (uint start = first; start < end; start += 4 * SimdWidth) {
        uint first_group = start + lane * 4;
        uint keep = 0, ties = 0;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uint group = first_group + j;
            if (group >= end) continue;
            uint key = row[group];
            keep |= uint(key > threshold || (include_all && key == threshold)) << j;
            ties |= uint(!include_all && key == threshold) << j;
        }
        if (!simd_any((keep | ties) != 0)) continue;
        if (!include_all) {
            uint count = popcount(ties);
            uint rank = simd_prefix_exclusive_sum(count);
            uint take = min(count, equal_left - min(equal_left, rank));
            for (uint i = 0; i < take; ++i) {
                keep |= ties & -ties;
                ties &= ties - 1;
            }
            equal_left -= min(equal_left, simd_sum(count));
        }
        uint size = popcount(keep);
        uint offset = simd_prefix_exclusive_sum(size);
        device uint *out = selected + (params.first_row + row_offset) * GroupBudget + written + offset;
        while (keep != 0) {
            *out++ = first_group + ctz(keep);
            keep &= keep - 1;
        }
        written += simd_sum(size);
    }
}

inline float4 gate_value(float4 value, float4 gate) {
    return value / (1.0f + exp(-gate));
}

inline uint sparse_position(uint entry, uint complete, device const uint *selected) {
    if (complete <= GroupBudget) return entry;
    uint group = entry < GroupBudget * GroupTokens ? selected[entry / GroupTokens] : complete;
    return group * GroupTokens + entry % GroupTokens;
}

template<bool Int8>
inline float head_scale(device const uchar *row, uint head) {
    if (!Int8) return 1.0f;
    return reinterpret_cast<device const float *>(row + 2 * KvHeads * HeadDim)[head];
}

template<bool Int8>
inline float2 value_pair(device const uchar *row, uint head, uint d, float scale) {
    uint at = (head * HeadDim + d) / 2;
    if (Int8) return float2(reinterpret_cast<device const char2 *>(row)[at]) * scale;
    return float2(reinterpret_cast<device const vec<bfloat,2> *>(row)[at]);
}

constant uint AttnPitch = GroupBudget * GroupTokens + 32;

// 一个 SIMD 组计算 8 个查询头与 32 个键的点积。两条路径共用相同的读法和累加顺序。
template<bool Int8, uint QueryPitch, typename Query, typename Output>
inline void score_block(
    Query q, device const ulong *pages, device const uint *groups,
    uint head, uint first, uint count, uint complete, uint lane, Output dest, uint pitch
) {
    uint r = matrix_row(lane);
    uint c = matrix_col(lane);
    simdgroup_float8x8 score[4];
    device const uchar *keys[4];
    float scales[4];
    for (uint i = 0; i < 4; ++i) {
        score[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        uint entry = min(first + 8 * i + r, count - 1);
        keys[i] = kv_row(pages, sparse_position(entry, complete, groups), Int8);
        scales[i] = head_scale<Int8>(keys[i], head);
    }
    #pragma unroll
    for (uint d = 0; d < HeadDim; d += 8) {
        simdgroup_float8x8 qt;
        simdgroup_load(qt, q + d, QueryPitch, ulong2(0), true);
        for (uint i = 0; i < 4; ++i) {
            float2 pair = value_pair<Int8>(keys[i], head, d + c, scales[i]);
            simdgroup_float8x8 k;
            k.thread_elements()[0] = pair.x;
            k.thread_elements()[1] = pair.y;
            simdgroup_multiply_accumulate(score[i], k, qt, score[i]);
        }
    }
    for (uint i = 0; i < 4; ++i)
        simdgroup_store(score[i], dest + i * 8, pitch, ulong2(0), true);
}

template<bool Int8>
kernel void sparse_score(
    device const float *query [[buffer(0)]],
    device const ulong *pages [[buffer(1)]],
    device const uint *selection [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant TileParams &p [[buffer(4)]],
    uint3 block [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = p.first_row + block.z;
    uint head = block.y;
    uint visible = p.position + row + 1;
    uint complete = visible / GroupTokens;
    uint count = min(complete, GroupBudget) * GroupTokens + visible % GroupTokens;
    uint first = block.x * 32;
    if (first >= count) return;
    device const float *q = query + (row * AttentionHeads + head * 8) * HeadDim;
    device float *dest = out + (block.z * AttentionHeads + head * 8) * AttnPitch + first;
    score_block<Int8, HeadDim>(q, pages, selection + row * GroupBudget, head, first, count, complete, lane, dest, AttnPitch);
}

kernel void sparse_softmax(
    device float *scores [[buffer(0)]],
    constant TileParams &p [[buffer(1)]],
    uint2 block [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint visible = p.position + p.first_row + block.y + 1;
    uint count = min(visible / GroupTokens, GroupBudget) * GroupTokens + visible % GroupTokens;
    device float *data = scores + (block.y * AttentionHeads + block.x) * AttnPitch;
    float m = -INFINITY;
    for (uint i = lane; i < count; i += 32) m = max(m, data[i]);
    m = simd_max(m);
    float total = 0.0f;
    for (uint i = lane; i < count; i += 32) total += exp2((data[i] - m) * (Log2E / 16.0f));
    total = simd_sum(total);
    for (uint i = lane; i < (count + 7) / 8 * 8; i += 32)
        data[i] = i < count ? exp2((data[i] - m) * (Log2E / 16.0f)) / total : 0.0f;
}

template<bool Int8>
kernel void sparse_value(
    device const float *scores [[buffer(0)]],
    device const ulong *pages [[buffer(1)]],
    device const uint *selection [[buffer(2)]],
    device const float2 *query_and_gate [[buffer(3)]],
    device float2 *output [[buffer(4)]],
    constant TileParams &p [[buffer(5)]],
    uint3 block [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = p.first_row + block.z;
    uint head = block.y;
    uint visible = p.position + row + 1;
    uint complete = visible / GroupTokens;
    uint count = min(complete, GroupBudget) * GroupTokens + visible % GroupTokens;
    uint r = matrix_row(lane);
    uint c = matrix_col(lane) + block.x * 64;
    device const uint *groups = selection + row * GroupBudget;
    device const float *weights = scores + (block.z * AttentionHeads + head * 8) * AttnPitch;
    simdgroup_float8x8 accum[8];
    for (uint i = 0; i < 8; ++i)
        accum[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint entry = 0; entry < count; entry += 8) {
        uint token = sparse_position(min(entry + r, count - 1), complete, groups);
        device const uchar *v = kv_row(pages, token, Int8);
        float scale = head_scale<Int8>(v, KvHeads + head);
        simdgroup_float8x8 a;
        simdgroup_load(a, weights + entry, AttnPitch);
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            float2 pair = value_pair<Int8>(v, KvHeads + head, i * 8 + c, scale);
            simdgroup_float8x8 b;
            b.thread_elements()[0] = pair.x;
            b.thread_elements()[1] = pair.y;
            simdgroup_multiply_accumulate(accum[i], a, b, accum[i]);
        }
    }
    uint at = row * AttentionHeads + head * 8 + r;
    for (uint i = 0; i < 8; ++i) {
        float2 a = float2(accum[i].thread_elements()[0],accum[i].thread_elements()[1]);
        float2 gate = query_and_gate[(2 * at + 1) * HeadDim / 2 + i * 4 + c / 2];
        output[at * HeadDim / 2 + i * 4 + c / 2] = a / (1.0f + exp(-gate));
    }
}

#define SPARSE_GQA(TYPE, INT8) \
    template [[host_name("sparse_score_" TYPE)]] kernel void sparse_score<INT8>( \
        device const float *, device const ulong *, device const uint *, device float *, \
        constant TileParams &, uint3, uint); \
    template [[host_name("sparse_value_" TYPE)]] kernel void sparse_value<INT8>( \
        device const float *, device const ulong *, device const uint *, device const float2 *, \
        device float2 *, constant TileParams &, uint3, uint);
SPARSE_GQA("bf16", false)
SPARSE_GQA("int8", true)

// 一个线程组负责一行的一个 KV 头。每个 SIMD 组先计算一段键的分数，
// 再按查询头接收分数，使相邻 32 个位置仍由同一个 SIMD 组归约。
template<bool Int8>
kernel void sparse_prefill(
    device const float *query [[buffer(0)]],
    device const ulong *pages [[buffer(1)]],
    device const uint *selection [[buffer(2)]],
    device const float2 *query_and_gate [[buffer(3)]],
    device float2 *output [[buffer(4)]],
    constant uint &position [[buffer(5)]],
    uint2 block [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint Span = TileThreads;
    // 错开相邻查询头在组内存中的起点，减少转置读取时的冲突。
    constexpr uint QueryPitch = HeadDim + 24;
    uint row = block.y;
    uint head = block.x;
    uint visible = position + row + 1;
    uint complete = visible / GroupTokens;
    uint count = min(complete, GroupBudget) * GroupTokens + visible % GroupTokens;
    device const uint *groups = selection + row * GroupBudget;
    device const float *q = query + (row * AttentionHeads + head * 8) * HeadDim;
    threadgroup float shared_q[8 * QueryPitch];
    for (uint i = sg * SimdWidth + lane; i < 8 * HeadDim / 4; i += TileThreads) {
        uint dst = i + (i / (HeadDim / 4)) * ((QueryPitch - HeadDim) / 4);
        reinterpret_cast<threadgroup float4 *>(shared_q)[dst] = reinterpret_cast<device const float4 *>(q)[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float tile[8 * Span];
    threadgroup float *line = tile + sg * Span;
    float scores[AttnPitch / 32];
    float peak = -INFINITY;
    for (uint base = 0; base < count; base += Span) {
        uint first = base + sg * 32;
        if (first < count)
            score_block<Int8, QueryPitch>(shared_q, pages, groups, head, first, count, complete,
                                          lane, tile + sg * 32, Span);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = lane; j < min(Span, count - base); j += 32) {
            float x = line[j];
            scores[(base + j) / 32] = x;
            peak = max(peak, x);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    peak = simd_max(peak);
    // 先按基线顺序求和，再归一化各项。避免在线缩放改变后续的专家选择。
    float total = 0.0f;
    for (uint j = lane; j < count; j += 32) {
        float w = exp2((scores[j / 32] - peak) * (Log2E / 16.0f));
        scores[j / 32] = w;
        total += w;
    }
    total = simd_sum(total);
    uint r = matrix_row(lane);
    // V 的输出列彼此独立。每条通道连续读取 8 个值，按相同的排列写回门控结果。
    uint c = matrix_col(lane) * 4 + sg * 32;
    simdgroup_float8x8 accum[4];
    for (uint i = 0; i < 4; ++i)
        accum[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint base = 0; base < count; base += Span) {
        uint span = min(Span, count - base);
        for (uint j = lane; j < (span + 7) / 8 * 8; j += 32)
            line[j] = j < span ? scores[(base + j) / 32] / total : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint entry = 0; entry < span; entry += 8) {
            uint token = sparse_position(min(base + entry + r, count - 1), complete, groups);
            device const uchar *v = kv_row(pages, token, Int8);
            float scale = head_scale<Int8>(v, KvHeads + head);
            simdgroup_float8x8 a;
            simdgroup_load(a, tile + entry, Span);
            uint offset = ((KvHeads + head) * HeadDim + c) / 4;
            #pragma unroll
            for (uint half_tile = 0; half_tile < 2; ++half_tile) {
                float4 values;
                if constexpr (Int8)
                    values = float4(reinterpret_cast<device const char4 *>(v)[offset + half_tile]) * scale;
                else
                    values = float4(reinterpret_cast<device const BFloat4 *>(v)[offset + half_tile]);
                #pragma unroll
                for (uint j = 0; j < 2; ++j) {
                    uint i = half_tile * 2 + j;
                    simdgroup_float8x8 b;
                    b.thread_elements()[0] = values[2 * j];
                    b.thread_elements()[1] = values[2 * j + 1];
                    simdgroup_multiply_accumulate(accum[i], a, b, accum[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint at = row * AttentionHeads + head * 8 + r;
    for (uint i = 0; i < 4; ++i) {
        float2 a = float2(accum[i].thread_elements()[0], accum[i].thread_elements()[1]);
        float2 gate = query_and_gate[(2 * at + 1) * HeadDim / 2 + i + c / 2];
        output[at * HeadDim / 2 + i + c / 2] = a / (1.0f + exp(-gate));
    }
}

template [[host_name("sparse_prefill_bf16")]] kernel void sparse_prefill<false>(
    device const float *, device const ulong *, device const uint *, device const float2 *,
    device float2 *, constant uint &, uint2, uint, uint);
template [[host_name("sparse_prefill_int8")]] kernel void sparse_prefill<true>(
    device const float *, device const ulong *, device const uint *, device const float2 *,
    device float2 *, constant uint &, uint2, uint, uint);

// 每个线程组内的 8 个 SIMD 组分别负责同一 KV 头的 8 个查询头，共享 8 行 KV 缓存以减少 8 倍访存。
kernel void attention_apply_gqa_bf16(
    device const float4 *query [[buffer(0)]],
    device const float4 *query_and_gate [[buffer(1)]],
    device const ulong *pages [[buffer(2)]],
    device const uint *selected [[buffer(3)]],
    device float *partial [[buffer(4)]],
    device float4 *output [[buffer(5)]],
    constant TileParams &params [[buffer(6)]],
    uint3 block [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint kv_head = block.x;
    uint head = kv_head * SimdGroups + simd;
    uint row = params.first_row + block.y;
    uint part = block.z;
    uint visible = params.position + row + 1;
    uint complete = visible / GroupTokens;
    bool sparse = complete > GroupBudget;
    uint attended = sparse ? GroupBudget * GroupTokens + visible % GroupTokens : visible;
    uint start = part * params.part_size;
    if (start >= attended) {
        return;
    }
    uint end = min(attended, start + params.part_size);
    uint head_row = row * AttentionHeads + head;
    device const float4 *q = query + head_row * HeadDim / 4;
    float4 q_first = q[lane];
    float4 q_second = q[lane + SimdWidth];

    threadgroup BFloat4 tg_k[SimdGroups][HeadDim / 4];
    threadgroup BFloat4 tg_v[SimdGroups][HeadDim / 4];

    float maximum = -INFINITY;
    float denominator = 0.0f;
    float4 first = 0.0f;
    float4 second = 0.0f;

    for (uint base = start; base < end; base += SimdGroups) {
        uint entry = base + simd;
        if (entry < end) {
            uint position = entry;
            if (sparse) {
                uint group = entry / GroupTokens < GroupBudget
                    ? selected[row * GroupBudget + entry / GroupTokens] : complete;
                position = group * GroupTokens + entry % GroupTokens;
            }
            device const BFloat4 *kv = reinterpret_cast<device const BFloat4 *>(kv_row(pages, position, false));
            tg_k[simd][lane] = kv[kv_head * HeadDim / 4 + lane];
            tg_k[simd][lane + SimdWidth] = kv[kv_head * HeadDim / 4 + lane + SimdWidth];
            tg_v[simd][lane] = kv[(KvHeads + kv_head) * HeadDim / 4 + lane];
            tg_v[simd][lane + SimdWidth] = kv[(KvHeads + kv_head) * HeadDim / 4 + lane + SimdWidth];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint count = min(SimdGroups, end - base);
        for (uint t = 0; t < count; ++t) {
            float4 kf = float4(tg_k[t][lane]);
            float4 ks = float4(tg_k[t][lane + SimdWidth]);
            float score = simd_sum(dot(q_first, kf) + dot(q_second, ks)) * (Log2E / 16.0f);
            float new_max = max(maximum, score);
            float prior = exp2(maximum - new_max);
            float weight = exp2(score - new_max);
            float4 vf = float4(tg_v[t][lane]);
            float4 vs = float4(tg_v[t][lane + SimdWidth]);
            first = fma(weight, vf, first * prior);
            second = fma(weight, vs, second * prior);
            denominator = fma(denominator, prior, weight);
            maximum = new_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (params.parts == 1) {
        device const float4 *gate = query_and_gate + (2 * head_row + 1) * HeadDim / 4;
        device float4 *dest = output + head_row * HeadDim / 4;
        dest[lane] = gate_value(first / denominator, gate[lane]);
        dest[lane + SimdWidth] = gate_value(second / denominator, gate[lane + SimdWidth]);
    } else {
        uint partial_row = (block.y * AttentionHeads + head) * params.parts + part;
        device float *dest = partial + partial_row * PartialStride;
        device float4 *vectors = reinterpret_cast<device float4 *>(dest);
        vectors[lane] = first;
        vectors[lane + SimdWidth] = second;
        if (lane == 0) {
            dest[HeadDim] = maximum;
            dest[HeadDim + 1] = denominator;
        }
    }
}

kernel void attention_apply_gqa_int8(
    device const float4 *query [[buffer(0)]],
    device const float4 *query_and_gate [[buffer(1)]],
    device const ulong *pages [[buffer(2)]],
    device const uint *selected [[buffer(3)]],
    device float *partial [[buffer(4)]],
    device float4 *output [[buffer(5)]],
    constant TileParams &params [[buffer(6)]],
    uint3 block [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint kv_head = block.x;
    uint head = kv_head * SimdGroups + simd;
    uint row = params.first_row + block.y;
    uint part = block.z;
    uint visible = params.position + row + 1;
    uint complete = visible / GroupTokens;
    bool sparse = complete > GroupBudget;
    uint attended = sparse ? GroupBudget * GroupTokens + visible % GroupTokens : visible;
    uint start = part * params.part_size;
    if (start >= attended) {
        return;
    }
    uint end = min(attended, start + params.part_size);
    uint head_row = row * AttentionHeads + head;
    device const float4 *q = query + head_row * HeadDim / 4;
    float4 q_first = q[lane];
    float4 q_second = q[lane + SimdWidth];

    threadgroup char4 tg_k[SimdGroups][HeadDim / 4];
    threadgroup char4 tg_v[SimdGroups][HeadDim / 4];
    threadgroup float tg_ks[SimdGroups];
    threadgroup float tg_vs[SimdGroups];

    float maximum = -INFINITY;
    float denominator = 0.0f;
    float4 first = 0.0f;
    float4 second = 0.0f;

    for (uint base = start; base < end; base += SimdGroups) {
        uint entry = base + simd;
        if (entry < end) {
            uint position = entry;
            if (sparse) {
                uint group = entry / GroupTokens < GroupBudget
                    ? selected[row * GroupBudget + entry / GroupTokens] : complete;
                position = group * GroupTokens + entry % GroupTokens;
            }
            device const uchar *raw = kv_row(pages, position, true);
            device const char4 *kv = reinterpret_cast<device const char4 *>(raw);
            tg_k[simd][lane] = kv[kv_head * HeadDim / 4 + lane];
            tg_k[simd][lane + SimdWidth] = kv[kv_head * HeadDim / 4 + lane + SimdWidth];
            tg_v[simd][lane] = kv[(KvHeads + kv_head) * HeadDim / 4 + lane];
            tg_v[simd][lane + SimdWidth] = kv[(KvHeads + kv_head) * HeadDim / 4 + lane + SimdWidth];
            if (lane == 0) {
                device const float *scales = reinterpret_cast<device const float *>(raw + 2 * KvHeads * HeadDim);
                tg_ks[simd] = scales[kv_head];
                tg_vs[simd] = scales[KvHeads + kv_head];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint count = min(SimdGroups, end - base);
        for (uint t = 0; t < count; ++t) {
            float kscale = tg_ks[t];
            float vscale = tg_vs[t];
            float4 kf = float4(tg_k[t][lane]);
            float4 ks = float4(tg_k[t][lane + SimdWidth]);
            float score = simd_sum(dot(q_first, kf) + dot(q_second, ks)) * (kscale * (Log2E / 16.0f));
            float new_max = max(maximum, score);
            float prior = exp2(maximum - new_max);
            float weight = exp2(score - new_max);
            float vweight = weight * vscale;
            float4 vf = float4(tg_v[t][lane]);
            float4 vs = float4(tg_v[t][lane + SimdWidth]);
            first = fma(vweight, vf, first * prior);
            second = fma(vweight, vs, second * prior);
            denominator = fma(denominator, prior, weight);
            maximum = new_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (params.parts == 1) {
        device const float4 *gate = query_and_gate + (2 * head_row + 1) * HeadDim / 4;
        device float4 *dest = output + head_row * HeadDim / 4;
        dest[lane] = gate_value(first / denominator, gate[lane]);
        dest[lane + SimdWidth] = gate_value(second / denominator, gate[lane + SimdWidth]);
    } else {
        uint partial_row = (block.y * AttentionHeads + head) * params.parts + part;
        device float *dest = partial + partial_row * PartialStride;
        device float4 *vectors = reinterpret_cast<device float4 *>(dest);
        vectors[lane] = first;
        vectors[lane + SimdWidth] = second;
        if (lane == 0) {
            dest[HeadDim] = maximum;
            dest[HeadDim + 1] = denominator;
        }
    }
}

kernel void attention_finish(
    device const float4 *query_and_gate [[buffer(0)]],
    device const float *partial [[buffer(1)]],
    device float4 *output [[buffer(2)]],
    constant TileParams &params [[buffer(3)]],
    uint2 block [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = block.x;
    uint row = params.first_row + block.y;
    uint visible = params.position + row + 1;
    uint attended = min(visible / GroupTokens, GroupBudget) * GroupTokens + visible % GroupTokens;
    uint part_count = (attended + params.part_size - 1) / params.part_size;
    device const float *parts = partial + (block.y * AttentionHeads + head) * params.parts * PartialStride;
    float local_max = -INFINITY;
    for (uint p = lane; p < part_count; p += SimdWidth) {
        local_max = max(local_max, parts[p * PartialStride + HeadDim]);
    }
    float max_score = simd_max(local_max);
    float local_denom = 0.0f;
    for (uint p = lane; p < part_count; p += SimdWidth) {
        float m = parts[p * PartialStride + HeadDim];
        float d = parts[p * PartialStride + HeadDim + 1];
        local_denom = fma(d, exp2(m - max_score), local_denom);
    }
    float denom = simd_sum(local_denom);
    float4 first = 0.0f;
    float4 second = 0.0f;
    for (uint part = 0; part < part_count; ++part) {
        float weight = exp2(parts[part * PartialStride + HeadDim] - max_score);
        device const float4 *vectors = reinterpret_cast<device const float4 *>(parts + part * PartialStride);
        first = fma(weight, vectors[lane], first);
        second = fma(weight, vectors[lane + SimdWidth], second);
    }
    uint head_row = row * AttentionHeads + head;
    device const float4 *gate = query_and_gate + (2 * head_row + 1) * HeadDim / 4;
    device float4 *dest = output + head_row * HeadDim / 4;
    dest[lane] = gate_value(first / denom, gate[lane]);
    dest[lane + SimdWidth] = gate_value(second / denom, gate[lane + SimdWidth]);
}
