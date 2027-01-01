// c++ -std=c++17 -O2 validation/kv_residual.cpp -o .work/kv_residual
#include "../crates/flux-cuda/kernels/kv_residual.h"
#include <cassert>
#include <climits>

using flux::KvResidualPlan;

int main() {
    for (const char *value : {"", "00", "-1", "31", "33", "0x20", "32 ", " 32", "32x", "2147483648"}) {
        try {
            KvResidualPlan::make(value, 4096, 12, 128);
            assert(false);
        } catch (const std::invalid_argument &) {}
    }
    assert(!KvResidualPlan::make(nullptr, 4096, 8, 1024).bytes);
    assert(!KvResidualPlan::make("0", 4096, 8, 1024).tokens);
    assert(!KvResidualPlan::make("512", 4096, 0, 1024).bytes);
    for (int layers : {1, 16, 17, 128})
        for (int width : {64, 128, 256, 1024, 8192})
            for (int context : {1, 31, 32, 255, 511, 512, 513, 262144}) {
                auto plan = KvResidualPlan::make("512", context, layers, width);
                assert(plan.tokens == std::min(512, context));
                assert(plan.bytes == size_t(4) * plan.tokens * layers * width);
            }
    try {
        KvResidualPlan::make("2147483616", INT_MAX, 128, INT_MAX);
        assert(false);
    } catch (const std::overflow_error &) {}
}
