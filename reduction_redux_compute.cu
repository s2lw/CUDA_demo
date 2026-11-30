#include <cuda_runtime.h>
#include <iostream>
#include <vector>

#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error: " << cudaGetErrorString(err) << " at line " << __LINE__ << "\n"; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

__inline__ __device__ unsigned int warpReduceSumShfl(unsigned int val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void bench_shfl(unsigned int* __restrict__ d_out, unsigned int iters) {
    unsigned int lane = threadIdx.x & 31;
    unsigned int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    unsigned int acc = 0;

    for (unsigned int i = 0; i < iters; ++i) {
        unsigned int val = lane + i;
        acc += warpReduceSumShfl(val);
    }

    if (lane == 0) d_out[warp_id] = acc;
}

__global__ void bench_redux(unsigned int* __restrict__ d_out, unsigned int iters) {
    unsigned int lane = threadIdx.x & 31;
    unsigned int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    unsigned int acc = 0;

    for (unsigned int i = 0; i < iters; ++i) {
        unsigned int val = lane + i;
        acc += __reduce_add_sync(0xffffffff, val);
    }

    if (lane == 0) d_out[warp_id] = acc;
}

template <typename Func>
float measure(Func launcher, unsigned int* d_out, int num_warps, unsigned int expected) {
    launcher();
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<unsigned int> h_out(num_warps);
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, num_warps * sizeof(unsigned int), cudaMemcpyDeviceToHost));
    if (h_out[0] != expected) {
        std::cerr << "Verification failed: " << h_out[0] << " != " << expected << "\n";
        exit(EXIT_FAILURE);
    }

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    const int runs = 20;
    CHECK_CUDA(cudaEventRecord(start));
    for (int r = 0; r < runs; ++r) {
        launcher();
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    return ms / runs;
}

int main() {
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));

    const int blockSize = 256;
    const int gridSize = prop.multiProcessorCount * 16;
    const int num_warps = (gridSize * blockSize) / 32;
    const unsigned int iters = 50000;

    unsigned long long expected_ull = 0;
    for (unsigned int i = 0; i < iters; ++i) expected_ull += (496ULL + 32ULL * i);
    unsigned int expected = static_cast<unsigned int>(expected_ull);

    unsigned int* d_out;
    CHECK_CUDA(cudaMalloc(&d_out, num_warps * sizeof(unsigned int)));

    float t_shfl = measure([&]() {
        bench_shfl<<<gridSize, blockSize>>>(d_out, iters);
    }, d_out, num_warps, expected);

    float t_redux = measure([&]() {
        bench_redux<<<gridSize, blockSize>>>(d_out, iters);
    }, d_out, num_warps, expected);

    std::cout << "GPU: " << prop.name << " | Warps: " << num_warps << " | Iters/warp: " << iters << "\n";
    std::cout << "__shfl_down_sync : " << t_shfl << " ms\n";
    std::cout << "__reduce_add_sync: " << t_redux << " ms\n";
    std::cout << "Speedup          : " << (t_shfl / t_redux) << "x\n";

    CHECK_CUDA(cudaFree(d_out));
    return 0;
}
