// c++ -std=c++17 -Wall -Wextra -Werror validation/cuda_lt_padding.cpp -o .work/lt_padding
#include "../crates/flux-cuda/kernels/lt_padding.h"
#include <cassert>

using flux::lt_rounded_rows;
using flux::lt_rows_fit;

int main() {
    constexpr int inputs = 4096, outputs = 12288;
    constexpr size_t capacity = 64u << 20;
    for (int n = 1; n <= 4096; ++n) {
        for (int format = 0; format < 2; ++format) {
            const bool fp4 = format != 0;
            auto fits = [&](bool direct, bool pad) {
                return lt_rows_fit(n, outputs, inputs, fp4, direct, pad, capacity, capacity, capacity);
            };
            const int aligned = (n + 15) / 16 * 16;
            assert(lt_rounded_rows(n) == aligned);
            assert(fits(false, false) == (aligned == n));
            assert(fits(true, false) == (aligned == n));
            assert(fits(false, true) == (aligned == n));
            assert(fits(true, true) ==
                   (aligned == n || (n >= 16 && n < 128 && aligned - n <= n / 8)));
        }
    }
    // Every capacity is for the padded shape, including the 128-row scale tile.
    constexpr size_t x4 = 32 * inputs / 2, sx = 128 * inputs / 16;
    constexpr size_t dst = 32 * outputs * sizeof(float);
    static_assert(lt_rows_fit(31, outputs, inputs, true, true, true, x4, sx, dst));
    static_assert(!lt_rows_fit(31, outputs, inputs, true, true, true, x4 - 1, sx, dst));
    static_assert(!lt_rows_fit(31, outputs, inputs, true, true, true, x4, sx - 1, dst));
    static_assert(!lt_rows_fit(31, outputs, inputs, true, true, true, x4, sx, dst - 1));
    static_assert(lt_rows_fit(31, outputs, inputs, false, true, true, 2 * x4, 0, dst));
    static_assert(!lt_rows_fit(31, outputs, inputs, false, true, true, 2 * x4 - 1, 0, dst));
    static_assert(lt_rows_fit(32, outputs, inputs, true, false, false, x4, sx, 0));
}
