// nvcc -std=c++17 -O2 -arch=sm_120a validation/cuda_lt_padding_device.cu -lcublas -lcublasLt -o .work/lt_device
#include "../crates/flux-cuda/kernels/linear.cuh"

using namespace flux;

static void validate_projection(Device &gpu, int bits, int n) {
    constexpr int k = 256, m = 512;
    constexpr float guard = -12345.f;
    const int padded = lt_rounded_rows(n);
    const size_t valid = size_t(n) * m;
    const size_t total = size_t(padded) * m;
    const bool is_fp8 = bits == 9;
    Buffer weights(size_t(m) * k / (is_fp8 ? 1 : 2)), scales(m * k / 16);
    Buffer x(size_t(padded) * k * sizeof(float)), result(total * sizeof(float)), ref(result.bytes);
    Matrix w{};
    w.rows = m;
    w.cols = k;
    w.bits = bits;
    w.fp8_per_tensor = is_fp8;
    w.fp8_w_scale = 1.f;
    w.lt_w = weights.as<uint8_t>();
    w.lt_sw = is_fp8 ? nullptr : scales.as<uint8_t>();
    // E4M3 0x38 and each nibble of E2M1 0x22 encode +1.
    check(cudaMemsetAsync(weights.ptr, is_fp8 ? 0x38 : 0x22, weights.bytes, gpu.stream));
    check(cudaMemsetAsync(scales.ptr, 0x38, scales.bytes, gpu.stream));
    gpu.lt_pad = false;
    auto use_lt = [&] { return linear_uses_fp4_lt(gpu, w, n) || linear_uses_fp8_lt(gpu, w, n); };
    require(!use_lt(), "unaligned control unexpectedly took Lt");
    gpu.lt_pad = true;
    require(use_lt(), "padded dispatch skipped Lt");
    std::vector<float> input(size_t(padded) * k), expected(total), actual(total), canary(total, guard);
    Graph graph;
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < n * k; ++i)
            input[i] = (pass ? -1.f : 1.f) * float(1 + i % 17) / 17.f;
        // The reference uses an explicit zero tail. Poison only the candidate's unused input.
        auto poisoned = input;
        std::fill(poisoned.begin() + n * k, poisoned.end(), guard);
        gpu.upload(x.ptr, input.data(), x.bytes);
        linear(gpu, w, x.as<float>(), ref.as<float>(), padded);
        gpu.upload(result.ptr, canary.data(), result.bytes);
        gpu.upload(x.ptr, poisoned.data(), x.bytes);
        graph.submit(gpu, [&] { linear(gpu, w, x.as<float>(), result.as<float>(), n); });
        gpu.read(actual.data(), result.ptr, result.bytes);
        gpu.read(expected.data(), ref.ptr, ref.bytes);
        check(cudaStreamSynchronize(gpu.stream));
        require(std::isfinite(expected[0]) && expected[0] != 0.f, "invalid reference");
        require(std::equal(expected.begin(), expected.begin() + valid, actual.begin()), "valid rows differ");
        require(std::equal(actual.begin() + valid, actual.end(), canary.begin()), "output tail overwritten");
    }
}

int main() {
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, 0));
    Device gpu({props.major, props.multiProcessorCount, props.l2CacheSize, 0});
    for (int bits : {5, 10, 9})
        for (int n : {31, 47, 63, 95, 127})
            validate_projection(gpu, bits, n);
}
