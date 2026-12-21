#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error: " << cudaGetErrorString(err) \
                  << " at " << __FILE__ << ":" << __LINE__ << '\n'; \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

// Baseline: one thread computes one output element.
__global__ void matmul_naive(const float* A, const float* B, float* C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n && col < n) {
        float sum = 0.0f;
        for (int k = 0; k < n; ++k) sum += A[row * n + k] * B[k * n + col];
        C[row * n + col] = sum;
    }
}

// Tiled implementation: shared memory reuses matrix tiles across threads.
template <int TILE>
__global__ void matmul_tiled(const float* A, const float* B, float* C, int n) {
    __shared__ float tileA[TILE][TILE];
    __shared__ float tileB[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;

    for (int base = 0; base < n; base += TILE) {
        int aCol = base + threadIdx.x;
        int bRow = base + threadIdx.y;
        tileA[threadIdx.y][threadIdx.x] = (row < n && aCol < n) ? A[row * n + aCol] : 0.0f;
        tileB[threadIdx.y][threadIdx.x] = (bRow < n && col < n) ? B[bRow * n + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k) sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
        __syncthreads();
    }
    if (row < n && col < n) C[row * n + col] = sum;
}

static void run_kernel(const std::string& name, const float* dA, const float* dB,
                       float* dC, int n, int iterations) {
    dim3 block(16, 16);
    dim3 grid((n + block.x - 1) / block.x, (n + block.y - 1) / block.y);
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    // Warm-up before timing.
    if (name == "naive") matmul_naive<<<grid, block>>>(dA, dB, dC, n);
    else matmul_tiled<16><<<grid, block>>>(dA, dB, dC, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
        if (name == "naive") matmul_naive<<<grid, block>>>(dA, dB, dC, n);
        else matmul_tiled<16><<<grid, block>>>(dA, dB, dC, n);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float totalMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&totalMs, start, stop));
    double avgMs = totalMs / iterations;
    double gflops = (2.0 * n * n * n) / (avgMs * 1.0e6);
    std::cout << std::left << std::setw(10) << name
              << " average=" << std::fixed << std::setprecision(3) << avgMs
              << " ms, throughput=" << std::setprecision(2) << gflops << " GFLOP/s\n";
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
}

int main(int argc, char** argv) {
    int n = (argc > 1) ? std::stoi(argv[1]) : 1024;
    int iterations = (argc > 2) ? std::stoi(argv[2]) : 20;
    if (n <= 0 || iterations <= 0) throw std::invalid_argument("n and iterations must be positive");

    size_t bytes = static_cast<size_t>(n) * n * sizeof(float);
    std::vector<float> A(static_cast<size_t>(n) * n, 0.5f);
    std::vector<float> B(static_cast<size_t>(n) * n, 0.25f);
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));
    CUDA_CHECK(cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice));

    cudaDeviceProp prop{};
    int device = 0;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    std::cout << "GPU: " << prop.name << " | Matrix: " << n << "x" << n
              << " | Iterations: " << iterations << "\n";
    run_kernel("naive", dA, dB, dC, n, iterations);
    run_kernel("tiled", dA, dB, dC, n, iterations);

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    return 0;
}
