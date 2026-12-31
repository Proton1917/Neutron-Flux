// nvcc -std=c++17 -O2 -arch=native validation/cuda_lt_padding_device.cu -lcublas -lcublasLt -o .work/lt_device
#include "../crates/flux-cuda/kernels/linear.cuh"

using namespace flux;

__global__ void expand_pairs(u32 *result) {
    u32 v = blockIdx.x * blockDim.x + threadIdx.x;
    u32 word = v | ((65535u - v) << 16);
    result[2 * v] = expand_e4m3(word, 0);
    result[2 * v + 1] = expand_e4m3(word, 16);
}

static void validate_expansion(Device &gpu) {
    std::vector<u32> actual(2 * 65536);
    Buffer result(actual.size() * sizeof(u32));
    expand_pairs<<<256, 256, 0, gpu.stream>>>(result.as<u32>());
    gpu.read(actual.data(), result.ptr, result.bytes);
    check(cudaStreamSynchronize(gpu.stream));
    for (u32 v = 0; v < 65536; ++v) {
        auto pair = __nv_cvt_fp8x2_to_halfraw2(uint16_t(v), __NV_E4M3);
        u32 expected;
        std::memcpy(&expected, &pair, sizeof(expected));
        require(actual[2 * v] == expected && actual[2 * (65535 - v) + 1] == expected,
                "E4M3 pair conversion differs from CUDA");
    }
}

// Small integer inputs give exact reference products and exercise every byte
// of the m16n8k32 fragments, including the FP16 expansion on newer devices.
__host__ __device__ static int sample(int row, int k) {
    return ((row + 3) * (k + 5) + k * k) % 11 - 5;
}

__device__ static u32 packed_sample(int row, int k) {
    return u32(float2_to_fp8x2(sample(row, k), sample(row, k + 1))) |
           (u32(float2_to_fp8x2(sample(row, k + 2), sample(row, k + 3))) << 16);
}

__global__ void check_mma(float *result) {
    int group = threadIdx.x / 4, lane = threadIdx.x % 4;
    u32 a[4], b[2];
    for (int i = 0; i < 2; ++i) {
        int k = lane * 4 + i * 16;
        a[2 * i] = packed_sample(group, k);
        a[2 * i + 1] = packed_sample(group + 8, k);
        b[i] = packed_sample(group + 16, k);
    }
    float c[4] = {1, 1, 1, 1}, expanded[4];
    mma_e4m3_via_f16(expanded, a, b, c);
    mma_m16n8k32_e4m3(c, a, b, c);
    for (int i = 0; i < 4; ++i) {
        int idx = (group + (i / 2) * 8) * 8 + lane * 2 + i % 2;
        result[idx] = expanded[i];
        result[idx + 128] = c[i];
    }
}

static void validate_mma(Device &gpu) {
    float actual[256];
    Buffer result(sizeof(actual));
    check_mma<<<1, 32, 0, gpu.stream>>>(result.as<float>());
    gpu.read(actual, result.ptr, result.bytes);
    check(cudaStreamSynchronize(gpu.stream));
    for (int i = 0; i < 128; ++i) {
        int expected = 1;
        for (int k = 0; k < 32; ++k)
            expected += sample(i / 8, k) * sample(i % 8 + 16, k);
        require(actual[i] == expected, "FP8 expansion mismatch");
        require(actual[i + 128] == expected, "FP8 MMA mismatch");
    }
}

static void validate_projection(Device &gpu, int bits, int n) {
    constexpr int k = 256, m = 512;
    constexpr float guard = -12345.f;
    const int padded = lt_rounded_rows(n);
    const size_t valid = size_t(n) * m;
    const size_t total = size_t(padded) * m;
    const bool is_fp8 = bits == 9;
    Buffer weights(size_t(m) * k / (is_fp8 ? 1 : 2)), scales(m * k / 16);
    Buffer mx(bits == 10 ? m * k / 32 : 0);
    Buffer x(size_t(padded) * k * sizeof(float)), result(total * sizeof(float)), ref(result.bytes);
    Matrix w{};
    w.rows = m;
    w.cols = k;
    w.bits = bits;
    w.fp8_per_tensor = is_fp8;
    w.fp8_w_scale = 1.f;
    w.lt_w = weights.as<uint8_t>();
    w.lt_sw = is_fp8 ? nullptr : scales.as<uint8_t>();
    // MXFP4 stores the same unit scale as UE8M0 and as 256 times E4M3.
    if (bits == 10) {
        w.raw_s = mx.as<uint8_t>();
        check(cudaMemsetAsync(mx.ptr, 127, mx.bytes, gpu.stream));
    }
    // E4M3 0x38 and each nibble of E2M1 0x22 encode +1.
    check(cudaMemsetAsync(weights.ptr, is_fp8 ? 0x38 : 0x22, weights.bytes, gpu.stream));
    check(cudaMemsetAsync(scales.ptr, bits == 10 ? 0x78 : 0x38, scales.bytes, gpu.stream));
    gpu.lt_pad = false;
    auto use_lt = [&] { return linear_uses_fp4_lt(gpu, w, n) || linear_uses_fp8_lt(gpu, w, n); };
    require(!use_lt(), "unaligned control unexpectedly took Lt");
    std::vector<float> input(size_t(padded) * k, 1.f), actual(total);
    gpu.upload(x.ptr, input.data(), x.bytes);
    linear(gpu, w, x.as<float>(), result.as<float>(), n);
    gpu.read(actual.data(), result.ptr, valid * sizeof(float));
    check(cudaStreamSynchronize(gpu.stream));
    require(std::all_of(actual.begin(), actual.begin() + valid, [](float v) { return v == k; }),
            "unpacked projection mismatch");
    gpu.lt_pad = true;
    bool supported = is_fp8 ? gpu.limits.fp8_lt() : gpu.fp4_lt_available;
    require(use_lt() == supported, "padded dispatch disagrees with device capability");
    if (!supported)
        return;
    std::fill(input.begin(), input.end(), 0.f);
    std::vector<float> expected(total), canary(total, guard);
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
    int device;
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&props, device));
    Device gpu({props.major, props.multiProcessorCount, props.l2CacheSize, 0});
    validate_expansion(gpu);
    validate_mma(gpu);
    std::printf("SM %d.%d  FP8 MMA checked  FP8 Lt %s  FP4 Lt %s\n", props.major, props.minor,
                gpu.limits.fp8_lt() ? "enabled" : "unsupported",
                gpu.fp4_lt_available ? "enabled" : "unsupported");
    for (int bits : {5, 10, 9})
        for (int n : {31, 47, 63, 95, 127})
            validate_projection(gpu, bits, n);
}
