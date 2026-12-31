#pragma once
#include <cstddef>

namespace flux {
// Host-only geometry for direct FP4 / per-tensor FP8 projections.
// Quantization and amax use the original N. Only the Lt descriptors see padded N.
constexpr int lt_rounded_rows(int n) { return (n + 15) & ~15; }

constexpr bool lt_rows_fit(int n, int outputs, int inputs, bool fp4, bool direct, bool pad,
                           size_t x_bytes, size_t scale_bytes, size_t staging_bytes) {
    if (n <= 0 || inputs <= 0 || outputs <= 0)
        return false;
    if (n & 15) {
        // Keep small fused kernels and the >=128-row BF16 intermediate path unchanged.
        // Staging borrows the weight-strip buffer, so packed weights are ineligible.
        if (!pad || !direct || n < 16 || n >= 128)
            return false;
        const int padded = lt_rounded_rows(n);
        if ((padded - n) * 8 > n || size_t(padded) * outputs * sizeof(float) > staging_bytes)
            return false;
        n = padded;
    }
    if (fp4 && ((size_t(n) + 127) / 128) * 128 * (inputs >> 4) > scale_bytes)
        return false;
    return size_t(n) * (fp4 ? inputs >> 1 : inputs) <= x_bytes;
}
}
