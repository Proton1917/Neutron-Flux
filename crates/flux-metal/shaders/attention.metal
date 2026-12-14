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

inline float2 rotary_pair(uint position, uint pair) {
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
    constant AppendParams &params [[buffer(10)]],
    uint row [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint position = params.position + row;
    threadgroup float2 rope[RotaryPairs];
    if (simd == 0) {
        rope[lane] = rotary_pair(position, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint head = simd; head < AttentionHeads; head += SimdGroups) {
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
    } else if (simd < KvHeads + IndexHeads && (position + 1) / GroupTokens > GroupBudget) {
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
    constant AppendParams &params [[buffer(4)]],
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
    rope[lane] = rotary_pair(start, lane);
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
    threadgroup uint bin_counts[TileThreads];
    threadgroup uint threshold;
    threadgroup uint equal_needed;
    if (thread_id == 0) {
        threshold = 0;
        equal_needed = GroupBudget;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 非负 F32 的位模式按无符号整数排序。逐字节确定第 512 名的分数。
    uint mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint shard = 0; shard < SimdGroups; ++shard) {
            atomic_store_explicit(&histogram[shard][thread_id], 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint prefix = threshold;
        for (uint group = thread_id; group < complete; group += TileThreads) {
            uint key = row[group];
            if ((key & mask) == prefix) {
                atomic_fetch_add_explicit(&histogram[simd][(key >> shift) & 255], 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint count = 0;
        for (uint shard = 0; shard < SimdGroups; ++shard) {
            count += atomic_load_explicit(&histogram[shard][thread_id], memory_order_relaxed);
        }
        bin_counts[thread_id] = count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (thread_id == 0) {
            uint need = equal_needed;
            uint digit = 255;
            while (bin_counts[digit] < need) {
                need -= bin_counts[digit];
                --digit;
            }
            threshold |= digit << shift;
            equal_needed = need;
        }
        mask |= 255u << shift;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 以组号为顺序压缩，分数相同的条目优先保留较早出现的组。
    threadgroup uint equal_per_simd[SimdGroups];
    threadgroup uint keep_per_simd[SimdGroups];
    uint equal_left = equal_needed;
    uint written = 0;
    for (uint start = 0; start < complete && written < GroupBudget; start += TileThreads) {
        uint group = start + thread_id;
        uint key = group < complete ? row[group] : 0;
        uint equal = uint(group < complete && key == threshold);
        uint equal_before = simd_prefix_exclusive_sum(equal);
        uint equal_count = simd_sum(equal);
        if (lane == 0) {
            equal_per_simd[simd] = equal_count;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint total_equal = 0;
        for (uint shard = 0; shard < SimdGroups; ++shard) {
            uint shard_count = equal_per_simd[shard];
            equal_before += shard < simd ? shard_count : 0;
            total_equal += shard_count;
        }
        uint keep = uint(group < complete && (key > threshold || (equal && equal_before < equal_left)));
        uint keep_before = simd_prefix_exclusive_sum(keep);
        uint keep_count = simd_sum(keep);
        if (lane == 0) {
            keep_per_simd[simd] = keep_count;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint total_keep = 0;
        for (uint shard = 0; shard < SimdGroups; ++shard) {
            uint shard_count = keep_per_simd[shard];
            keep_before += shard < simd ? shard_count : 0;
            total_keep += shard_count;
        }
        if (keep) {
            selected[(params.first_row + row_offset) * GroupBudget + written + keep_before] = group;
        }
        equal_left -= min(equal_left, total_equal);
        written += total_keep;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline float4 load_kv(device const uchar *row, uint head, uint dimension4, bool quantized) {
    if (quantized) {
        device const float *scales = reinterpret_cast<device const float *>(row + 2 * KvHeads * HeadDim);
        return float4(reinterpret_cast<device const char4 *>(row)[head * HeadDim / 4 + dimension4])
               * scales[head];
    }
    return float4(reinterpret_cast<device const BFloat4 *>(row)[head * HeadDim / 4 + dimension4]);
}

inline float4 gate_value(float4 value, float4 gate) {
    return value / (1.0f + exp(-gate));
}

kernel void attention_apply(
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
    uint head = block.x;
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
    uint kv_head = head / (AttentionHeads / KvHeads);
    device const float4 *q = query + head_row * HeadDim / 4;
    float4 q_first = q[lane];
    float4 q_second = q[lane + SimdWidth];
    float maximum = -INFINITY;
    float denominator = 0.0f;
    float4 first = 0.0f;
    float4 second = 0.0f;
    for (uint entry = start + simd; entry < end; entry += SimdGroups) {
        uint position = entry;
        if (sparse) {
            uint group = entry / GroupTokens < GroupBudget
                ? selected[row * GroupBudget + entry / GroupTokens] : complete;
            position = group * GroupTokens + entry % GroupTokens;
        }
        device const uchar *kv = kv_row(pages, position, params.quantized);
        float4 key_first = load_kv(kv, kv_head, lane, params.quantized);
        float4 key_second = load_kv(kv, kv_head, lane + SimdWidth, params.quantized);
        float score = simd_sum(dot(q_first, key_first) + dot(q_second, key_second)) * (Log2E / 16.0f);
        float new_max = max(maximum, score);
        float prior = exp2(maximum - new_max);
        float weight = exp2(score - new_max);
        float4 value_first = load_kv(kv, KvHeads + kv_head, lane, params.quantized);
        float4 value_second = load_kv(kv, KvHeads + kv_head, lane + SimdWidth, params.quantized);
        first = fma(weight, value_first, first * prior);
        second = fma(weight, value_second, second * prior);
        denominator = fma(denominator, prior, weight);
        maximum = new_max;
    }

    threadgroup float4 accumulated[SimdGroups][HeadDim / 4];
    threadgroup float maxima[SimdGroups];
    threadgroup float denominators[SimdGroups];
    accumulated[simd][lane] = first;
    accumulated[simd][lane + SimdWidth] = second;
    if (lane == 0) {
        maxima[simd] = maximum;
        denominators[simd] = denominator;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0) {
        float local_max = lane < SimdGroups ? maxima[lane] : -INFINITY;
        float max_score = simd_max(local_max);
        float local_weight = exp2(local_max - max_score);
        float local_denom = lane < SimdGroups ? denominators[lane] : 0.0f;
        float denom = simd_sum(local_denom * local_weight);
        float4 sum_first = 0.0f;
        float4 sum_second = 0.0f;
        for (uint source = 0; source < SimdGroups; ++source) {
            float weight = simd_shuffle(local_weight, source);
            sum_first = fma(weight, accumulated[source][lane], sum_first);
            sum_second = fma(weight, accumulated[source][lane + SimdWidth], sum_second);
        }

        if (params.parts == 1) {
            device const float4 *gate = query_and_gate + (2 * head_row + 1) * HeadDim / 4;
            device float4 *dest = output + head_row * HeadDim / 4;
            dest[lane] = gate_value(sum_first / denom, gate[lane]);
            dest[lane + SimdWidth] = gate_value(sum_second / denom, gate[lane + SimdWidth]);
        } else {
            uint partial_row = (block.y * AttentionHeads + head) * params.parts + part;
            device float *dest = partial + partial_row * PartialStride;
            device float4 *vectors = reinterpret_cast<device float4 *>(dest);
            vectors[lane] = sum_first;
            vectors[lane + SimdWidth] = sum_second;
            if (lane == 0) {
                dest[HeadDim] = max_score;
                dest[HeadDim + 1] = denom;
            }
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
    float local_max = lane < part_count ? parts[lane * PartialStride + HeadDim] : -INFINITY;
    float max_score = simd_max(local_max);
    float local_weight = exp2(local_max - max_score);
    float local_denom = lane < part_count ? parts[lane * PartialStride + HeadDim + 1] : 0.0f;
    float denom = simd_sum(local_weight * local_denom);
    float4 first = 0.0f;
    float4 second = 0.0f;
    for (uint part = 0; part < part_count; ++part) {
        float weight = simd_shuffle(local_weight, part);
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
