#pragma once
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace flux {
// A fixed private prefix. Never wrap over live or speculatively written history.
struct KvResidualPlan {
    int tokens = 0;
    size_t bytes = 0;

    static KvResidualPlan make(const char *value, int context, int layers, int width) {
        if (!value || (value[0] == '0' && value[1] == '\0'))
            return {};
        const char *err = "NFLUX_CUDA_KV_RESIDUAL_TOKENS expects 0 or a positive multiple of 32";
        int n = 0;
        for (auto p = value; *p; ++p) {
            if (*p < '0' || *p > '9' || n > (std::numeric_limits<int>::max() - (*p - '0')) / 10)
                throw std::invalid_argument(err);
            n = n * 10 + (*p - '0');
        }
        if (!n || n % 32 || context < 1 || layers < 0 || width < 1)
            throw std::invalid_argument(err);
        if (!layers)
            return {};
        n = std::min(n, context);
        size_t bytes = size_t(n) * 4; // K and V, one BF16 residual per element
        if (bytes > std::numeric_limits<size_t>::max() / layers / width)
            throw std::overflow_error("KV residual allocation overflow");
        return {n, bytes * layers * width};
    }
};
}
