///
/// q3.cu
/// Vector addition on GPU using CUDA Unified Memory.
/// Same three launch configurations as q2.cu, but uses cudaMallocManaged()
/// instead of cudaMalloc() + cudaMemcpy(). The unified memory pointer is
/// accessible from both host and device without explicit transfers.
///
/// Scenario 1: 1 block,  1 thread
/// Scenario 2: 1 block, 256 threads
/// Scenario 3: N/256 blocks, 256 threads/block — one thread per element
///
/// Usage: ./q3 <K>
///

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define THREADS_PER_BLOCK 256

// ---------------------------------------------------------------------------
// Kernels (identical to q2.cu — only memory model changes in main)
// ---------------------------------------------------------------------------

__global__ void addKernel1(const float *A, const float *B, float *C, long N)
{
    for (long i = 0; i < N; ++i)
        C[i] = A[i] + B[i];
}

__global__ void addKernel2(const float *A, const float *B, float *C, long N)
{
    long i = threadIdx.x;
    while (i < N) {
        C[i] = A[i] + B[i];
        i += blockDim.x;
    }
}

__global__ void addKernel3(const float *A, const float *B, float *C, long N)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N)
        C[i] = A[i] + B[i];
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static void checkCuda(cudaError_t err, const char *msg)
{
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(err));
        exit(1);
    }
}

static float timeKernel(cudaEvent_t start, cudaEvent_t stop)
{
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    return ms;
}

// With unified memory the result is readable directly on the host after
// cudaDeviceSynchronize() — no cudaMemcpy needed.
static int verify(const float *C, long N)
{
    for (long i = 0; i < N; ++i)
        if (fabsf(C[i] - (float)N) > 1e-3f) return 0;
    return 1;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

int main(int argc, char **argv)
{
    if (argc != 2) {
        printf("Usage: %s K\n  K = millions of elements\n", argv[0]);
        return 1;
    }

    long K = atol(argv[1]);
    long N = K * 1000000L;
    size_t bytes = N * sizeof(float);

    printf("K=%ld million, N=%ld elements, %.1f MB per array\n\n",
           K, N, bytes / 1e6);

    // ---- Unified Memory ----------------------------------------------------
    // cudaMallocManaged returns a single pointer usable on both CPU and GPU.
    // No cudaMemcpy is needed to move data between host and device.
    float *A, *B, *C;
    checkCuda(cudaMallocManaged(&A, bytes), "cudaMallocManaged A");
    checkCuda(cudaMallocManaged(&B, bytes), "cudaMallocManaged B");
    checkCuda(cudaMallocManaged(&C, bytes), "cudaMallocManaged C");

    // Initialize directly through the managed pointer (CPU side).
    for (long i = 0; i < N; ++i) {
        A[i] = (float)i;
        B[i] = (float)(N - i);   // A[i]+B[i] should always equal N
    }

    // ---- CUDA timing events ------------------------------------------------
    cudaEvent_t evStart, evStop;
    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);

    // ========================================================================
    // Scenario 1 — 1 block, 1 thread
    // ========================================================================
    printf("--- Scenario 1: 1 block, 1 thread ---\n");
    {
        dim3 grid(1), block(1);

        // warmup
        addKernel1<<<grid, block>>>(A, B, C, N);
        cudaDeviceSynchronize();

        cudaEventRecord(evStart);
        addKernel1<<<grid, block>>>(A, B, C, N);
        cudaEventRecord(evStop);
        cudaEventSynchronize(evStop);

        checkCuda(cudaGetLastError(), "kernel1");
        float ms = timeKernel(evStart, evStop);

        // cudaDeviceSynchronize() already called via cudaEventSynchronize;
        // the managed pointer C is safe to read on the CPU now.
        printf("Grid: 1x1   Block: 1x1\n");
        printf("Time: %.4f ms\n", ms);
        printf("Test %s\n\n", verify(C, N) ? "PASSED" : "FAILED");
    }

    // ========================================================================
    // Scenario 2 — 1 block, 256 threads
    // ========================================================================
    printf("--- Scenario 2: 1 block, 256 threads ---\n");
    {
        dim3 grid(1), block(THREADS_PER_BLOCK);

        // warmup
        addKernel2<<<grid, block>>>(A, B, C, N);
        cudaDeviceSynchronize();

        cudaEventRecord(evStart);
        addKernel2<<<grid, block>>>(A, B, C, N);
        cudaEventRecord(evStop);
        cudaEventSynchronize(evStop);

        checkCuda(cudaGetLastError(), "kernel2");
        float ms = timeKernel(evStart, evStop);

        printf("Grid: 1x1   Block: 256x1\n");
        printf("Time: %.4f ms\n", ms);
        printf("Test %s\n\n", verify(C, N) ? "PASSED" : "FAILED");
    }

    // ========================================================================
    // Scenario 3 — N/256 blocks, 256 threads per block
    // ========================================================================
    printf("--- Scenario 3: %ld blocks, 256 threads/block ---\n",
           (N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
    {
        long numBlocks = (N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        dim3 grid((unsigned)numBlocks), block(THREADS_PER_BLOCK);

        // warmup
        addKernel3<<<grid, block>>>(A, B, C, N);
        cudaDeviceSynchronize();

        cudaEventRecord(evStart);
        addKernel3<<<grid, block>>>(A, B, C, N);
        cudaEventRecord(evStop);
        cudaEventSynchronize(evStop);

        checkCuda(cudaGetLastError(), "kernel3");
        float ms = timeKernel(evStart, evStop);

        printf("Grid: %ldx1   Block: 256x1\n", numBlocks);
        printf("Time: %.4f ms\n", ms);
        printf("Test %s\n\n", verify(C, N) ? "PASSED" : "FAILED");
    }

    // ---- Cleanup -----------------------------------------------------------
    // cudaFree handles unified memory — no separate free() needed.
    cudaEventDestroy(evStart);
    cudaEventDestroy(evStop);

    cudaFree(A);
    cudaFree(B);
    cudaFree(C);

    return 0;
}
