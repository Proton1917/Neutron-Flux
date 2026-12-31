#include "../crates/flux-cuda/kernels/device.cuh"

struct Counter {
    int count, target;
};

__global__ void step(Counter *counter, cudaGraphConditionalHandle handle) {
    cudaGraphSetConditional(handle, ++counter->count < counter->target);
}

int main() {
    int device;
    cudaDeviceProp props{};
    flux::check(cudaGetDevice(&device));
    flux::check(cudaGetDeviceProperties(&props, device));
    flux::Device gpu({props.major, props.multiProcessorCount, props.l2CacheSize, 0});
    flux::Buffer state(sizeof(Counter));
    flux::DraftLoopGraph loop;
    int captures = 0;
    for (int target : {1, 5, 7, 2, 1}) {
        Counter input{0, target}, output{};
        gpu.upload(state.ptr, &input, sizeof(input));
        loop.submit(gpu, [&](cudaGraphConditionalHandle handle) {
            ++captures;
            step<<<1, 1, 0, gpu.stream>>>(state.as<Counter>(), handle);
        });
        gpu.read(&output, state.ptr, sizeof(output));
        flux::check(cudaStreamSynchronize(gpu.stream));
        std::printf("target=%d count=%d captures=%d\n", target, output.count, captures);
        flux::require(output.count == target, "CUDA draft loop count mismatch");
        flux::require(captures == 1, "CUDA draft loop was not reused");
    }
}
