// c++ -std=c++17 -O2 validation/decode_plan.cpp -o .work/decode_plan && .work/decode_plan
#include "../crates/flux-cuda/kernels/decode_plan.h"
#include <cassert>
#include <set>

using namespace flux;

static_assert(std_decode_splits(1, 1) == 2);
static_assert(std_decode_splits(8, 128) == 4);
static_assert(std_decode_splits(8, 129) == 8);
static_assert(std_decode_splits(8, 256) == 8);
static_assert(std_decode_splits(8, 257) == 16);
static_assert(std_decode_splits(8, 0) == 16);
static_assert(std_decode_splits(129, 1) == 1);

int main() {
    std::set<uint32_t> keys;
    for (int rows = 1; rows <= 256; ++rows) {
        const int old = rows <= 8 ? 16 : rows <= 24 ? 8 : rows <= 64 ? 4 : rows <= 128 ? 2 : 1;
        assert(std_decode_splits(rows) == old);
        for (int splits = 1; splits <= old; splits *= 2) {
            for (int mode = 0; mode < 8; ++mode) {
                const auto key = std_decode_graph_key(rows, splits, mode & 4, mode & 2, mode & 1);
                assert(keys.insert(key).second);
            }
        }

        for (int visible = 1; visible <= 1025; ++visible) {
            const int splits = std_decode_splits(rows, visible);
            assert(splits <= old && (splits == 1) == (old == 1));
            // All shorter rows in a heterogeneous batch retain their original
            // per-shard tile ranges. Any omitted shards were empty.
            const int max_tiles = (visible + StdAttnTile - 1) / StdAttnTile;
            for (int tiles = 1; tiles <= max_tiles; ++tiles) {
                const int width = (tiles + splits - 1) / splits;
                assert(width == (tiles + old - 1) / old);
                assert(splits * width >= tiles);
            }
        }
    }
}
