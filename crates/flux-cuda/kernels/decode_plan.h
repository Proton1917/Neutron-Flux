#pragma once
#include <cstddef>
#include <cstdint>

namespace flux {
constexpr int StdAttnTile = 32;

// A zero bound keeps the original launch for graphs whose positions change on device.
// Only remove empty trailing shards. Keeping at least two shards on a split path
// also preserves its divide-based final normalization for single-tile contexts.
constexpr int std_decode_splits(int rows, size_t max_visible = 0) {
    int splits = rows <= 8 ? 16 : rows <= 24 ? 8 : rows <= 64 ? 4 : rows <= 128 ? 2 : 1;
    while (max_visible && splits > 2 && max_visible <= size_t(splits / 2) * StdAttnTile)
        splits /= 2;
    return splits;
}

// A graph captures the grid and the partial-buffer stride. Positions and page
// tables stay dynamic. The five bits above the output flags hold splits (1..16).
constexpr uint32_t std_decode_graph_key(int rows, int splits, bool batch, bool topk, bool greedy) {
    return (uint32_t(rows) << 8) | (uint32_t(splits) << 3) | (uint32_t(batch) << 2) |
           (uint32_t(topk) << 1) | uint32_t(greedy);
}
}
