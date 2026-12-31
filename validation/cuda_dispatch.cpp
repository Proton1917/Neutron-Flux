// Host-only regression checks for CUDA launch decisions. No CUDA SDK required.
#include "../crates/flux-cuda/kernels/dispatch.h"
#include "../crates/flux-cuda/kernels/nvfp4_tuning.h"
#include <cassert>
#include <limits>

using flux::Dispatch;
using flux::KernelLimits;
static_assert(!KernelLimits{8, 0, 0}.fp8_lt());
static_assert(!KernelLimits{8, 6, 0}.fp8_lt());
static_assert(KernelLimits{8, 9, 0}.fp8_lt());
static_assert(!KernelLimits{8, 9, 0}.fp4_lt());
static_assert(KernelLimits{9, 0, 0}.fp8_lt());
static_assert(!KernelLimits{9, 0, 0}.fp4_lt());
static_assert(KernelLimits{10, 0, 0}.fp4_lt());
static_assert(KernelLimits{12, 0, 0}.fp4_lt());
static_assert(!KernelLimits{12, 0, 49 * 1024 - 1}.m37());
static_assert(KernelLimits{12, 0, 49 * 1024}.m37());
static_assert(!KernelLimits{12, 0, 64 * 1024 - 1}.fa2_d256());
static_assert(KernelLimits{12, 0, 64 * 1024}.fa2_d256());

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
static_assert(smaller.affine_splits(15, 2, 128) == 8);
static_assert(smaller.affine_splits(14, 2, 128) == 16);
static_assert(smaller.affine_splits(30, 4, 32) == 1);
static_assert(smaller.affine_splits(29, 4, 32) == 8);
static_assert(smaller.affine_splits(1, 2, 33) == 1);
static_assert(smaller.affine_splits(1, 2, 136) == 8);
static_assert(!smaller.narrow_gemv(6144));
static_assert(smaller.narrow_gemv(5120));
static_assert(!smaller.wide_packed(128));
static_assert(!smaller.wide_multi(512));
static_assert(smaller.packed_width(176, 4) == 4);
static_assert(pro.packed_width(176, 4) == 2);

static void test_nvfp4_selection() {
    using flux::Nvfp4Trial;
    Nvfp4Trial single;
    single.run(1, [](int, float *) { assert(false); return false; });
    assert(single.measured == 0 && single.selected == 0);

    // Discard an outlier by taking medians. A failed warmup, a failed timed
    // launch and a non-finite measurement must not win.
    int calls[6] = {};
    Nvfp4Trial trial;
    trial.run(6, [&](int i, float *ms) {
        int pass = calls[i]++;
        if (!ms)
            return i != 1;
        if (i == 2 && pass == 2)
            return false;
        if (i == 3)
            *ms = std::numeric_limits<float>::quiet_NaN();
        else if (i == 4)
            *ms = pass == 2 ? 200.f : 90.f;
        else
            *ms = i == 5 ? 95.f : 100.f;
        return true;
    });
    assert(calls[0] == 4 && calls[1] == 1 && calls[2] == 3 && calls[3] == 2);
    assert(trial.measured == 3 && trial.selected == 4);
    assert(trial.first_ms == 100 && trial.best_ms == 90);

    for (float first : {0.f, 100.f}) {
        Nvfp4Trial fallback;
        fallback.run(2, [first](int i, float *ms) {
            if (ms)
                *ms = i == 0 ? first : 97.f;
            return true;
        });
        assert(fallback.selected == 0 && fallback.measured == (first == 0 ? 0 : 2));
    }
}

int main() {
    test_nvfp4_selection();
    // Match the old branch conditions, including both sides of each cutoff.
    for (const auto &policy : {pro, baseline, unknown}) {
        assert(policy.m37_ctas == 160);
        assert(policy.narrow_gemv(6144) && !policy.narrow_gemv(6145));
        assert(policy.wide_packed(128) && !policy.wide_packed(129));
        assert(policy.wide_multi(512) && !policy.wide_multi(513));
        assert(policy.affine_splits(16, 2, 128) == 16);
        assert(policy.affine_splits(17, 2, 128) == 8);
        assert(policy.affine_splits(32, 4, 32) == 8);
        assert(policy.affine_splits(32, 5, 32) == 1);
        assert(policy.affine_splits(33, 2, 32) == 1);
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
