#pragma once
#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace flux {
// Passed from nf_device to the engine on the same worker. See ffi::DeviceCaps.
struct DeviceCaps {
    int major;
    int sm_count;
    int l2_bytes;
    int baseline;
};

// Host-only launch heuristics. Preserve the measured 188-SM policy at its
// calibration point. Matrix alignment and precision rules are independent.
struct Dispatch {
    static constexpr int ReferenceSMs = 188;
    int sms, split2_ctas, m37_ctas, pair_ctas;
    size_t strip_bytes;

    static constexpr int scale(int blocks, int sms) {
        return int((1LL * blocks * sms + ReferenceSMs - 1) / ReferenceSMs);
    }

    explicit constexpr Dispatch(DeviceCaps caps)
        : sms(caps.baseline || caps.sm_count <= 0 ? ReferenceSMs : caps.sm_count),
          split2_ctas(scale(360, sms)), m37_ctas(scale(160, sms)), pair_ctas(scale(128, sms)),
          strip_bytes(caps.baseline || caps.l2_bytes <= 0 ? 64u << 20 : size_t(caps.l2_bytes) / 2) {}

    constexpr int fp8_splits(int blocks, int k_groups, bool bf16_output) const {
        // Split-K accumulates into FP32. BF16 consumers require a single writer.
        if (bf16_output)
            return 1;
        if (blocks < sms && k_groups >= 16)
            return 4;
        return blocks < split2_ctas && k_groups >= 8 ? 2 : 1;
    }

    constexpr int packed_width(int tiles, int groups) const {
        if (tiles * ((groups + 3) / 4) >= sms)
            return 4;
        return tiles * ((groups + 1) / 2) >= pair_ctas ? 2 : 1;
    }

    // The L2 target is a soft limit. Always fit at least one aligned group
    // without exceeding the actual scratch allocation, even on tiny caches.
    int strip_rows(size_t row_bytes, size_t scratch_bytes, int alignment) const {
        if (!row_bytes || alignment <= 0)
            throw std::runtime_error("Invalid CUDA weight strip geometry");
        size_t capacity = scratch_bytes / row_bytes;
        if (capacity < size_t(alignment))
            throw std::runtime_error("CUDA weight strip exceeds scratch capacity");
        size_t budget = std::max(size_t(alignment), strip_bytes / row_bytes);
        return int(std::min(capacity, budget) / alignment) * alignment;
    }
};
}
