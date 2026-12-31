#include "network.cuh"
#include "standard.cuh"

// Specialize the two FP32 expressions with the same freedom as the Tile kernels.
// Excluding auxiliary stores and barriers here is valid only in this isolated test.
template <class V, bool Sigmoid>
__global__ void activation(V *__restrict__ x, const V *__restrict__ other, size_t length) {
    const auto i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= length) return;
    V a = x[i], b = other[i];
    auto apply = [](float x, float y) {
        return Sigmoid ? x * flux::sigmoid(y) : flux::silu(x) * y;
    };
    if constexpr (std::is_same_v<V, float>) {
        a = apply(a, b);
    } else {
        a.x = apply(a.x, b.x);
        a.y = apply(a.y, b.y);
        if constexpr (std::is_same_v<V, float4>) {
            a.z = apply(a.z, b.z);
            a.w = apply(a.w, b.w);
        }
    }
    x[i] = a;
}

template <class V>
static void launch(int op, cudaStream_t stream, float *x, const float *other, size_t n, int threads) {
    const auto length = n / (sizeof(V) / sizeof(float));
    const auto blocks = (length + threads - 1) / threads;
    auto a = reinterpret_cast<V *>(x);
    auto b = reinterpret_cast<const V *>(other);
    if (op == 2)
        activation<V, true><<<blocks, threads, 0, stream>>>(a, b, length);
    else
        activation<V, false><<<blocks, threads, 0, stream>>>(a, b, length);
}

// Use the production grid and the FP32 path without optional quantization outputs.
extern "C" int flux_activation(int op, cudaStream_t stream, float *x, const float *other, size_t n,
                                int threads, int lanes) {
    if (threads) {
        if (lanes == 1) launch<float>(op, stream, x, other, n, threads);
        else if (lanes == 2 && n % 2 == 0) launch<float2>(op, stream, x, other, n, threads);
        else if (lanes == 4 && n % 4 == 0) launch<float4>(op, stream, x, other, n, threads);
        else return cudaErrorInvalidValue;
        return cudaGetLastError();
    }
    switch (op) {
    case 0:
        if (n % 4) return cudaErrorInvalidValue;
        flux::std_swiglu<<<(n / 4 + 255) / 256, 256, 0, stream>>>(x, other, n);
        break;
    case 1:
        if (n % 256) return cudaErrorInvalidValue;
        flux::swiglu<<<n / 256, 256, 0, stream>>>(x, other);
        break;
    case 2:
        if (n % 4) return cudaErrorInvalidValue;
        flux::std_mul_sigmoid<<<(n / 4 + 255) / 256, 256, 0, stream>>>(x, other, n / 4);
        break;
    default:
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
