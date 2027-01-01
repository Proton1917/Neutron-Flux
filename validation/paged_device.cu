// nvcc -std=c++17 -O3 -arch=sm_120a validation/paged_device.cu -lcublas -lcublasLt -o .work/paged_device
// Rebuild with -DNFLUX_CUDA_KV_PAGE_TOKENS=32, 64, 128 or 256.
#include "../crates/flux-cuda/kernels/network.cuh"
#include "../crates/flux-cuda/kernels/standard.cuh"

using namespace flux;

namespace {
constexpr int N = 512, H = 2, Layer = 1;
constexpr int Pages = N / StdPageTokens;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;

// A repeated signal with deterministic, position-dependent perturbations.
// Choose exact power-of-two E4M3 scales so the page byte check is independent
// of the reciprocal instruction used to scale the vector on the device.
float sample(int plane, int t, int h, int d, int dim) {
    auto noise = [&](int i) {
        uint32_t u = ((uint32_t(plane * 521 + i) * 31 + h) * 257 + d) * 0x9e3779b9u;
        u = (u ^ (u >> 16)) * 0x85ebca6bu;
        u ^= u >> 13;
        return float(int(u & 65535) - 32768) / 32768.f;
    };
    float a = std::ldexp(1.75f, (plane + t + h) % 3 - 1);
    return a * (d == dim - 1 ? 1.f : 0.93f * noise(t % 11) + 0.03f * noise(t));
}

uint16_t bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float rounded(float x) {
    uint32_t u = uint32_t(bits(x)) << 16;
    std::memcpy(&x, &u, 4);
    return x;
}

float e4(int i) {
    return i < 8 ? i / 512.f : std::ldexp(1.f + (i % 8) / 8.f, i / 8 - 7);
}

// Host oracle for both the native page bytes and the values consumed by MMA.
template <int D, bool FP8>
Floats encode(const Floats &x, int plane, int budget, const std::vector<int> &order,
              Bytes &pages, Bytes &low) {
    constexpr int rows = 2 * StdPageTokens * H;
    constexpr size_t stride = rows * (FP8 ? D + 4 : 2 * D);
    Floats decoded(x.size());
    for (int t = 0; t < N; ++t) {
        size_t offset = (order[t / StdPageTokens] * 2 + Layer) * stride;
        for (int h = 0; h < H; ++h) {
            int row = (plane * StdPageTokens + t % StdPageTokens) * H + h;
            size_t base = (t * H + h) * D;
            float scale = x[base + D - 1] / 448.f;
            if constexpr (FP8)
                std::memcpy(&pages[offset + rows * D + 4 * row], &scale, 4);
            for (int d = 0; d < D; ++d) {
                float v = x[base + d], hi;
                if constexpr (FP8) {
                    float a = std::fabs(v) / scale;
                    int l = 0, r = 126;
                    while (l < r) {
                        int mid = (l + r) / 2;
                        float cut = (e4(mid) + e4(mid + 1)) * 0.5f;
                        if (a > cut || (a == cut && (mid & 1)))
                            l = mid + 1;
                        else
                            r = mid;
                    }
                    pages[offset + row * D + d] = uint8_t(l | (std::signbit(v) ? 128 : 0));
                    hi = rounded(std::copysign(e4(l) * scale, v));
                } else {
                    uint16_t b = bits(v);
                    std::memcpy(&pages[offset + 2 * (row * D + d)], &b, 2);
                    hi = rounded(v);
                }
                if (t < budget) {
                    size_t i = size_t(2 * Layer + plane) * budget * H * D + base + d;
                    uint16_t b = bits(v - hi);
                    std::memcpy(&low[2 * i], &b, 2);
                    hi += rounded(v - hi);
                }
                decoded[base + d] = hi;
            }
        }
    }
    return decoded;
}

// Direct FP64 GQA with a single denominator over all causal positions.
std::vector<double> oracle(const Floats &q, const Floats &k, const Floats &v, int heads, int dim) {
    std::vector<double> out(q.size()), scores(N);
    for (int i = 0; i < N * heads; ++i) {
        int last = i / heads, kv = (i % heads) / (heads / H);
        for (int t = 0; t <= last; ++t) {
            double dot = 0;
            for (int d = 0; d < dim; ++d)
                dot += double(q[i * dim + d]) * k[(t * H + kv) * dim + d];
            scores[t] = dot / std::sqrt(double(dim));
        }
        double peak = *std::max_element(scores.begin(), scores.begin() + last + 1), denom = 0;
        for (int t = 0; t <= last; ++t) {
            double p = std::exp(scores[t] - peak);
            denom += p;
            for (int d = 0; d < dim; ++d)
                out[i * dim + d] += p * v[(t * H + kv) * dim + d];
        }
        for (int d = 0; d < dim; ++d)
            out[i * dim + d] /= denom;
    }
    return out;
}

double worst(const Floats &got, const std::vector<double> &ref, int width) {
    double peak = 0;
    for (int t = 0; t < N; ++t) {
        double err = 0, norm = 0;
        for (int j = t * width; j < (t + 1) * width; ++j) {
            double diff = got[j] - ref[j];
            err += diff * diff;
            norm += ref[j] * ref[j];
        }
        require(std::isfinite(err) && std::isfinite(norm) && norm > 0, "invalid attention row");
        peak = std::max(peak, std::sqrt(err / norm));
    }
    return peak;
}

template <int D, bool FP8>
void exercise(Device &gpu, int heads) {
    auto input = [](int plane, int count) {
        Floats x(N * count * D);
        for (int i = 0; i < N * count * D; ++i)
            x[i] = sample(plane, i / (count * D), i / D % count, i % D, D);
        return x;
    };
    auto q = input(2, heads), k = input(0, H), v = input(1, H);
    auto raw = oracle(q, k, v, heads, D);
    StdConfig cfg{};
    cfg.num_full_layers = 2;
    cfg.kv_heads = H;
    cfg.head_dim = D;
    cfg.fp8_kv = FP8;
    const size_t page_bytes = cfg.kv_page_bytes();
    Buffer pool(2 * Pages * page_bytes), table(Pages * sizeof(bf16 *)), params(sizeof(StdParams));
    Buffer qin(q.size() * 4), kin(k.size() * 4), vin(v.size() * 4), query(qin.bytes), dst(qin.bytes);
    const size_t capacity = 256 * heads * (D + 4);
    Buffer partial(capacity * 4);
    const std::vector<std::vector<int>> runs = {
        {N}, {N / 2, N},
        {1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 191, 255, 256, 257, 265, 289, 385, 511, N}};
    double baseline = 0;
    for (int budget : {0, N / 2, N}) {
        Buffer residual(2 * 2 * budget * H * D * sizeof(bf16));
        std::vector<double> stored;
        Floats single;
        for (const auto &ends : runs) {
            Floats previous;
            for (int trial = 0; trial < 2; ++trial) {
                std::vector<int> order(Pages);
                std::vector<bf16 *> pointers(Pages);
                for (int i = 0; i < Pages; ++i) {
                    order[i] = trial ? 2 * (Pages - i) - 1 : i;
                    pointers[i] = pool.as<bf16>() + order[i] * (page_bytes / sizeof(bf16));
                }
                Bytes expected(pool.bytes, 0xff), low(residual.bytes, 0xff);
                auto dk = encode<D, FP8>(k, 0, budget, order, expected, low);
                auto dv = encode<D, FP8>(v, 1, budget, order, expected, low);
                if (stored.empty())
                    stored = oracle(q, dk, dv, heads, D);
                gpu.upload(table.ptr, pointers.data(), table.bytes);
                gpu.upload(qin.ptr, q.data(), qin.bytes);
                gpu.upload(kin.ptr, k.data(), kin.bytes);
                gpu.upload(vin.ptr, v.data(), vin.bytes);
                for (auto *buf : {&pool, &residual, &query, &partial, &dst})
                    if (buf->bytes)
                        check(cudaMemsetAsync(buf->ptr, 0xff, buf->bytes, gpu.stream));
                StdParams p{};
                p.pages = table.as<bf16 *>();
                p.residual = StdResidual{residual.as<bf16>(), budget};
                for (int end : ends) {
                    int n = end - p.position, qi = p.position * heads * D, ki = p.position * H * D;
                    gpu.upload(params.ptr, &p, sizeof(p));
                    // No bias, normalization or RoPE: host inputs are already prepared.
                    std_prepare_qkv<false, FP8><<<dim3(heads + H, n), D, 0, gpu.stream>>>(
                        params.as<StdParams>(), Layer, 0, heads, H, D, 0, 1e-6f, 10000.f, 1.f, 1.f, 1.f,
                        0, qin.as<float>() + qi, query.as<float>() + qi, nullptr, kin.as<float>() + ki,
                        vin.as<float>() + ki, nullptr, nullptr, nullptr, nullptr, nullptr);
                    launch_std_attn_dim<false, D, FP8>(
                        gpu, params.as<StdParams>(), Layer, 0, heads, H, n, query.as<float>() + qi,
                        partial.as<float>(), dst.as<float>() + qi, capacity, std_decode_splits(n, end),
                        budget > 0);
                    check(cudaGetLastError());
                    check(cudaStreamSynchronize(gpu.stream));
                    p.position = end;
                }
                Floats got(q.size());
                Bytes actual(pool.bytes), actual_low(residual.bytes);
                gpu.read(got.data(), dst.ptr, dst.bytes);
                gpu.read(actual.data(), pool.ptr, pool.bytes);
                if (budget)
                    gpu.read(actual_low.data(), residual.ptr, residual.bytes);
                check(cudaStreamSynchronize(gpu.stream));
                require(actual == expected, "KV page payload, scale, or poisoned guard mismatch");
                require(actual_low == low, "residual plane or poisoned guard mismatch");
                if (trial) {
                    require(!std::memcmp(got.data(), previous.data(), dst.bytes),
                            "permuting physical pages changed output bits");
                    continue;
                }
                // Both balanced schedules have a single partition and the same
                // absolute 32-key tile order. Irregular schedules may change splits.
                if (ends.size() == 1)
                    single = got;
                if (ends.size() == 2)
                    require(!std::memcmp(got.data(), single.data(), dst.bytes),
                            "512 and 256 + 256 differ with identical Q, K, V and tiling");
                double math = worst(got, stored, heads * D), total = worst(got, raw, heads * D);
                std::printf("page=%d D=%d GQA=%d KV=%s prefix=%d calls=%zu stored_l2=%.9g raw_l2=%.9g\n",
                            StdPageTokens, D, heads / H, FP8 ? "fp8" : "bf16", budget, ends.size(), math, total);
                // Local attention-only bounds. Model acceptance uses its own unchanged logits gates.
                require(math < (budget ? 0.0015 : 0.015), "attention disagrees with stored-KV reference");
                if (!budget && ends.size() == 1)
                    baseline = total;
                if (budget == N)
                    require(total < 0.002 && total < baseline, "full residual did not recover attention");
                previous = std::move(got);
            }
        }
    }
}
} // namespace

int main() {
    try {
        int index;
        cudaDeviceProp props{};
        check(cudaGetDevice(&index));
        check(cudaGetDeviceProperties(&props, index));
        std::printf("device=%s sm=%d%d\n", props.name, props.major, props.minor);
        Device gpu({props.major, props.multiProcessorCount, props.l2CacheSize, 0});
        exercise<64, false>(gpu, 18);
        exercise<64, true>(gpu, 18);
        exercise<128, false>(gpu, 6);
        exercise<128, true>(gpu, 6);
        exercise<256, false>(gpu, 4);
        exercise<256, true>(gpu, 4);
        std::puts("paged_device passed");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "paged_device failed: %s\n", e.what());
        return 1;
    }
}
