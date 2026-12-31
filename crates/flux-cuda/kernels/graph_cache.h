#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>

namespace flux {
// Each engine owns one replay cache. The engine finishes a submission before
// starting the next, so eviction happens outside capture on an idle graph.
template <class GraphType> class GraphCache {
    struct Entry {
        GraphType graph;
        uint64_t used = 0;
    };
    std::unordered_map<uint32_t, Entry> entries;
    uint64_t tick = 0;
    std::optional<uint32_t> recent[2];

  public:
    GraphType *acquire(uint32_t key, size_t limit) {
        if (!limit)
            return nullptr;
        auto it = entries.find(key);
        if (it == entries.end()) {
            if (entries.size() >= limit) {
                // Avoid a capture storm when a batch drains through many
                // one-off sizes. Track two keys for alternating draft/verify calls.
                if (recent[0] != key && recent[1] != key) {
                    recent[1] = recent[0];
                    recent[0] = key;
                    return nullptr;
                }
                auto oldest = std::min_element(entries.begin(), entries.end(), [](const auto &a, const auto &b) {
                    return a.second.used < b.second.used;
                });
                entries.erase(oldest);
            }
            if (recent[0] == key) {
                recent[0] = recent[1];
                recent[1].reset();
            } else if (recent[1] == key) {
                recent[1].reset();
            }
            it = entries.try_emplace(key).first;
        }
        it->second.used = ++tick;
        return &it->second.graph;
    }
};
}
