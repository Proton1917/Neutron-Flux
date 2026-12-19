// Host-only regression checks for CUDA launch decisions. No CUDA SDK required.
#include "../crates/flux-cuda/kernels/dispatch.h"
#include <cassert>

using flux::Dispatch;
constexpr int MiB = 1 << 20;
constexpr Dispatch pro({12, 188, 128 * MiB, 0});
constexpr Dispatch smaller({12, 170, 96 * MiB, 0});
constexpr Dispatch baseline({12, 170, 96 * MiB, 1});
constexpr Dispatch unknown({12, 0, 0, 0});

static_assert(smaller.fp8_splits(169, 16, false) == 4);
static_assert(smaller.fp8_splits(170, 16, false) == 2);
static_assert(smaller.fp8_splits(176, 16, false) == 2);
static_assert(pro.fp8_splits(176, 16, false) == 4);
static_assert(smaller.fp8_splits(326, 16, false) == 1);
static_assert(smaller.fp8_splits(16, 7, false) == 1);
static_assert(smaller.m37_ctas == 145);
static_assert(smaller.packed_width(176, 4) == 4);
static_assert(pro.packed_width(176, 4) == 2);

int main() {
    // Match the old branch conditions, including both sides of each cutoff.
    for (const auto &policy : {pro, baseline, unknown}) {
        assert(policy.m37_ctas == 160);
        for (int blocks = 1; blocks <= 512; ++blocks) {
            for (int k : {1, 7, 8, 15, 16, 128}) {
                int expected = blocks < 188 && k >= 16 ? 4 : (blocks < 360 && k >= 8 ? 2 : 1);
                assert(policy.fp8_splits(blocks, k, false) == expected);
            }
            for (int groups = 1; groups <= 32; ++groups) {
                int expected = blocks * ((groups + 3) / 4) >= 188 ? 4
                             : blocks * ((groups + 1) / 2) >= 128 ? 2 : 1;
                assert(policy.packed_width(blocks, groups) == expected);
            }
        }
        assert(policy.strip_rows(4096, 64 * MiB, 16) == 16384);
    }

    assert(smaller.strip_rows(4096, 64 * MiB, 16) == 12288);
    for (const auto &policy : {pro, smaller, Dispatch({8, 8, 1024, 0}), Dispatch({12, 224, 0, 0})}) {
        assert(policy.fp8_splits(188, 16, true) == 1);
        for (int bytes : {64, 2048, 5120, 17408, 34816}) {
            for (int align : {16, 128}) {
                for (int scratch : {8 * MiB, 32 * MiB, 64 * MiB}) {
                    int rows = policy.strip_rows(bytes, scratch, align);
                    assert(rows >= align && rows % align == 0 && rows * bytes <= scratch);
                }
            }
        }
    }
    try {
        smaller.strip_rows(1024, 1024, 128);
        return 1;
    } catch (const std::runtime_error &) {
        return 0;
    }
}
