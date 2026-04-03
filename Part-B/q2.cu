///
/// q2.cu
/// Vector addition on GPU using three launch configurations.
/// K (millions of elements) is a command-line parameter.
///
/// Scenario 1: 1 block,  1 thread   — single thread loops over all N elements
/// Scenario 2: 1 block, 256 threads — 256 threads stride across all N elements
/// Scenario 3: N/256 blocks, 256 threads/block — one thread per element
///
/// Usage: ./q2 <K>
///

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define THREADS_PER_BLOCK 256

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

// Scenario 1: single thread does all work in a loop.
__global__ void addKernel1(const float *A, const float *B, float *C, long N)
{
    for (long i = 0; i < N; ++i)
        C[i] = A[i] + B[i];
}

// Scenario 2: 1 block, 256 threads — each thread strides through the array.
__global__ void addKernel2(const float *A, const float *B, float *C, long N)
{
    long i = threadIdx.x;
    while (i < N) {
        C[i] = A[i] + B[i];
        i += blockDim.x;
    }
}

// Scenario 3: one thread per element, multiple blocks.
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

// Returns elapsed GPU time in milliseconds using CUDA events.
static float timeKernel(cudaEvent_t start, cudaEvent_t stop)
{
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    return ms;
}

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

    // ---- Host memory -------------------------------------------------------
    float *h_A = (float*)malloc(bytes);
    float *h_B = (float*)malloc(bytes);
    float *h_C = (float*)malloc(bytes);
    if (!h_A || !h_B || !h_C) { fprintf(stderr, "malloc failed\n"); return 1; }

    for (long i = 0; i < N; ++i) {
        h_A[i] = (float)i;
        h_B[i] = (float)(N - i);   // A[i]+B[i] should always equal N
    }

    // ---- Device memory -----------------------------------------------------
    float *d_A, *d_B, *d_C;
    checkCuda(cudaMalloc(&d_A, bytes), "cudaMalloc d_A");
    checkCuda(cudaMalloc(&d_B, bytes), "cudaMalloc d_B");
    checkCuda(cudaMalloc(&d_C, bytes), "cudaMalloc d_C");

    checkCuda(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice), "memcpy A");
    checkCuda(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice), "memcpy B");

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
        addKernel1<<<grid, block>>>(d_A, d_B, d_C, N);
        cudaDeviceSynchronize();

        cudaEventRecord(evStart);
        addKernel1<<<grid, block>>>(d_A, d_B, d_C, N);
        cudaEventRecord(evStop);
        cudaEventSynchronize(evStop);

        checkCuda(cudaGetLastError(), "kernel1");
        float ms = timeKernel(evStart, evStop);

        cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);
        printf("Grid: 1x1   Block: 1x1\n");
        printf("Time: %.4f ms\n", ms);
        printf("Test %s\n\n", verify(h_C, N) ? "PASSED" : "FAILED");
    }

    // ========================================================================
    // Scenario 2 — 1 block, 256 threads
    // ========================================================================
    printf("--- Scenario 2: 1 block, 256 threads ---\n");
    {
        dim3 grid(1), block(THREADS_PER_BLOCK);

        // warmup
        addKernel2<<<grid, block>>>(d_A, d_B, d_C, N);
        cudaDeviceSynchronize();

        cudaEventRecord(evStart);
        addKernel2<<<grid, block>>>(d_A, d_B, d_C, N);
        cudaEventRecord(evStop);
        cudaEventSynchronize(evStop);

        checkCuda(cudaGetLastError(), "kernel2");
        float ms = timeKernel(evStart, evStop);

        cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);
        printf("Grid: 1x1   Block: 256x1\n");
        printf("Time: %.4f ms\n", ms);
        printf("Test %s\n\n", verify(h_C, N) ? "PASSED" : "FAILED");
    }

    // ========================================================================
    // Scenario 3 — N/256 blocks, 256 threads per block (1 thread per element)
    // ========================================================================
    printf("--- Scenario 3: %ld blocks, 256 threads/block ---\n",
           (N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
    {
        long numBlocks = (N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        dim3 grid((unsigned)numBlocks), block(THREADS_PER_BLOCK);

        // warmup
        addKernel3<<<grid, block>>>(d_A, d_B, d_C, N);
        cudaDeviceSynchronize();

        cudaEventRecord(evStart);
        addKernel3<<<grid, block>>>(d_A, d_B, d_C, N);
        cudaEventRecord(evStop);
        cudaEventSynchronize(evStop);

        checkCuda(cudaGetLastError(), "kernel3");
        float ms = timeKernel(evStart, evStop);

        cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);
        printf("Grid: %ldx1   Block: 256x1\n", numBlocks);
        printf("Time: %.4f ms\n", ms);
        printf("Test %s\n\n", verify(h_C, N) ? "PASSED" : "FAILED");
    }

    // ---- Cleanup -----------------------------------------------------------
    cudaEventDestroy(evStart);
    cudaEventDestroy(evStop);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    free(h_A);
    free(h_B);
    free(h_C);

    return 0;
}
