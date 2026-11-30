#include <cuda_runtime.h>
#include <cmath>
#include <fstream>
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

__global__ void reduce_v0(const float* __restrict__ g_idata, float* __restrict__ g_odata, int n) {
    extern __shared__ float sdata[];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    sdata[tid] = (i < n) ? g_idata[i] : 0.0f;
    __syncthreads();

    for (unsigned int s = 1; s < blockDim.x; s *= 2) {
        if (tid % (2 * s) == 0) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) atomicAdd(g_odata, sdata[0]);
}

__global__ void reduce_v1(const float* __restrict__ g_idata, float* __restrict__ g_odata, int n) {
    extern __shared__ float sdata[];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    sdata[tid] = (i < n) ? g_idata[i] : 0.0f;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) atomicAdd(g_odata, sdata[0]);
}

__global__ void reduce_v2(const float* __restrict__ g_idata, float* __restrict__ g_odata, int n) {
    extern __shared__ float sdata[];
    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int stride = blockDim.x * gridDim.x;

    float sum = 0.0f;
    for (unsigned int i = idx; i < n; i += stride) {
        sum += g_idata[i];
    }
    sdata[tid] = sum;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) atomicAdd(g_odata, sdata[0]);
}

template <unsigned int BLOCK_SIZE>
__global__ void reduce_v3(const float* __restrict__ g_idata, float* __restrict__ g_odata, int n) {
    __shared__ float sdata[BLOCK_SIZE];
    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    unsigned int stride = BLOCK_SIZE * gridDim.x;

    float sum = 0.0f;
    for (unsigned int i = idx; i < n; i += stride) {
        sum += g_idata[i];
    }
    sdata[tid] = sum;
    __syncthreads();

    #pragma unroll
    for (unsigned int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) atomicAdd(g_odata, sdata[0]);
}

__inline__ __device__ float warpReduceSum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void reduce_v4(const float* __restrict__ g_idata, float* __restrict__ g_odata, int n) {
    float sum = 0.0f;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int stride = blockDim.x * gridDim.x;

    const float4* g_idata4 = reinterpret_cast<const float4*>(g_idata);
    int n4 = n / 4;
    for (int i = idx; i < n4; i += stride) {
        float4 v = g_idata4[i];
        sum += v.x + v.y + v.z + v.w;
    }

    sum = warpReduceSum(sum);

    __shared__ float warpSums[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;

    if (lane == 0) warpSums[wid] = sum;
    __syncthreads();

    sum = (threadIdx.x < (blockDim.x >> 5)) ? warpSums[lane] : 0.0f;
    if (wid == 0) {
        sum = warpReduceSum(sum);
        if (lane == 0) atomicAdd(g_odata, sum);
    }
}

template <typename Func>
float benchmark_kernel(Func kernel_launcher, float* d_out, int iters, float expected) {
    CHECK_CUDA(cudaMemset(d_out, 0, sizeof(float)));
    kernel_launcher();
    CHECK_CUDA(cudaDeviceSynchronize());

    float h_out = 0.0f;
    CHECK_CUDA(cudaMemcpy(&h_out, d_out, sizeof(float), cudaMemcpyDeviceToHost));
    if (std::fabs(h_out - expected) / expected > 1e-3f) {
        std::cerr << "Verification failed: got " << h_out << ", expected " << expected << "\n";
    }

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        kernel_launcher();
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    return ms / iters;
}

int main() {
    const int N = 1 << 24;
    const size_t bytes = N * sizeof(float);
    const int iters = 100;

    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    int memClockKHz = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, 0));
    double peak_bw = 2.0 * memClockKHz * (prop.memoryBusWidth / 8.0) / 1e6;
    std::cout << "GPU: " << prop.name << " | Peak BW: " << peak_bw << " GB/s\n";

    std::vector<float> h_in(N, 1.0f);
    float expected = static_cast<float>(N);

    float *d_in, *d_out;
    CHECK_CUDA(cudaMalloc(&d_in, bytes));
    CHECK_CUDA(cudaMalloc(&d_out, sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));

    const int blockSize = 256;
    const int fullGrid = (N + blockSize - 1) / blockSize;
    const int smGrid = prop.multiProcessorCount * 32;

    std::ofstream csv("results.csv");
    csv << "Version,Time_ms,Bandwidth_GBs,Peak_Pct\n";

    auto log_res = [&](const char* name, float ms) {
        double bw = (bytes / 1e9) / (ms / 1e3);
        double pct = (bw / peak_bw) * 100.0;
        std::cout << name << ": " << ms << " ms | " << bw << " GB/s (" << pct << "% peak)\n";
        csv << name << "," << ms << "," << bw << "," << pct << "\n";
    };

    log_res("V0_Naive", benchmark_kernel([&]() {
        reduce_v0<<<fullGrid, blockSize, blockSize * sizeof(float)>>>(d_in, d_out, N);
    }, d_out, iters, expected));

    log_res("V1_Coalesced_Seq", benchmark_kernel([&]() {
        reduce_v1<<<fullGrid, blockSize, blockSize * sizeof(float)>>>(d_in, d_out, N);
    }, d_out, iters, expected));

    log_res("V2_GridStride", benchmark_kernel([&]() {
        reduce_v2<<<smGrid, blockSize, blockSize * sizeof(float)>>>(d_in, d_out, N);
    }, d_out, iters, expected));

    log_res("V3_Unrolled", benchmark_kernel([&]() {
        reduce_v3<256><<<smGrid, 256>>>(d_in, d_out, N);
    }, d_out, iters, expected));

    log_res("V4_WarpShuffle_Float4", benchmark_kernel([&]() {
        reduce_v4<<<smGrid, blockSize>>>(d_in, d_out, N);
    }, d_out, iters, expected));
    csv.close();

    std::ofstream occ_csv("occupancy.csv");
    occ_csv << "BlockSize,MaxActiveBlocksPerSM,Occupancy_Pct,Time_ms,Bandwidth_GBs\n";
    int blockSizes[] = {32, 64, 128, 256, 512, 1024};
    for (int bs : blockSizes) {
        int maxActiveBlocks = 0;
        CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxActiveBlocks, reduce_v4, bs, 0));
        double occ = (double)(maxActiveBlocks * bs) / prop.maxThreadsPerMultiProcessor * 100.0;
        float ms = benchmark_kernel([&]() {
            reduce_v4<<<smGrid, bs>>>(d_in, d_out, N);
        }, d_out, iters, expected);
        double bw = (bytes / 1e9) / (ms / 1e3);
        occ_csv << bs << "," << maxActiveBlocks << "," << occ << "," << ms << "," << bw << "\n";
    }
    occ_csv.close();

    CHECK_CUDA(cudaFree(d_in));
    CHECK_CUDA(cudaFree(d_out));
    return 0;
}
