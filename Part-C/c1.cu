///
/// c1.cu
/// For COMS E6998 Spring 2026
///
/// Simple CUDA convolution — no tiling, no shared memory.
///
/// Tensors (all double precision):
///   I  : (C, H, W)            input,   I[c,x,y]  = c*(x+y)
///   I0 : (C, H+2P, W+2P)      padded input, P=1 border of zeros
///   F  : (K, C, FH, FW)       filters, F[k,c,i,j] = (c+k)*(i+j)
///   O  : (K, H, W)            output
///
/// Output formula (convolution with transposed filter):
///   O[k,x,y] = sum_{c} sum_{j=0}^{FH-1} sum_{i=0}^{FW-1}
///                  F[k, c, FW-1-i, FH-1-j] * I0[c, x+i, y+j]
///
/// Prints kernel execution time and checksum of O.
///

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------------------
// Problem dimensions
// ---------------------------------------------------------------------------
#define H_DIM  1024
#define W_DIM  1024
#define C_DIM  3
#define K_DIM  64
#define FH_DIM 3
#define FW_DIM 3
#define P_DIM  1

#define HP_DIM (H_DIM + 2*P_DIM)   // 1026
#define WP_DIM (W_DIM + 2*P_DIM)   // 1026

// ---------------------------------------------------------------------------
// Helper
// ---------------------------------------------------------------------------
static void checkCuda(cudaError_t err, const char *msg)
{
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error [%s]: %s\n", msg, cudaGetErrorString(err));
        exit(1);
    }
}

// ---------------------------------------------------------------------------
// Kernel: one thread per output element O[k, x, y]
// ---------------------------------------------------------------------------
__global__ void convKernel(const double * __restrict__ I0,
                           const double * __restrict__ F,
                           double       * __restrict__ O)
{
    // x: column index 0..W-1
    // y: row    index 0..H-1
    // k: filter index 0..K-1
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z;

    if (x >= W_DIM || y >= H_DIM) return;

    double val = 0.0;

    for (int c = 0; c < C_DIM; ++c) {
        for (int j = 0; j < FH_DIM; ++j) {         // j: filter row
            for (int i = 0; i < FW_DIM; ++i) {     // i: filter col
                // Transposed filter access for convolution (not cross-correlation)
                // F[k, c, FW-1-i, FH-1-j]
                double f  = F[  k * C_DIM * FH_DIM * FW_DIM
                              + c * FH_DIM * FW_DIM
                              + (FW_DIM - 1 - i) * FW_DIM
                              + (FH_DIM - 1 - j)];

                // I0[c, x+i, y+j]  (no explicit P offset needed — padding is
                // already embedded at I0 rows/cols 0 and H+2P-1 / W+2P-1)
                double i0 = I0[  c * HP_DIM * WP_DIM
                               + (x + i) * WP_DIM
                               + (y + j)];

                val += f * i0;
            }
        }
    }

    // O[k, x, y]
    O[k * H_DIM * W_DIM + x * W_DIM + y] = val;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main(void)
{
    // ---- Sizes in bytes ---------------------------------------------------
    size_t sz_I0 = (size_t)C_DIM * HP_DIM * WP_DIM * sizeof(double);
    size_t sz_F  = (size_t)K_DIM * C_DIM * FH_DIM * FW_DIM * sizeof(double);
    size_t sz_O  = (size_t)K_DIM * H_DIM * W_DIM * sizeof(double);

    printf("Memory: I0=%.1f MB  F=%.1f KB  O=%.1f MB\n",
           sz_I0 / 1e6, sz_F / 1e3, sz_O / 1e6);

    // ---- Host allocation --------------------------------------------------
    double *h_I0 = (double*)calloc(C_DIM * HP_DIM * WP_DIM, sizeof(double));
    double *h_F  = (double*)malloc(sz_F);
    double *h_O  = (double*)malloc(sz_O);
    if (!h_I0 || !h_F || !h_O) {
        fprintf(stderr, "host malloc failed\n");
        return 1;
    }

    // ---- Initialise I0 ----------------------------------------------------
    // I[c,x,y] = c*(x+y); copy into padded I0 at offset (x+P, y+P).
    // Border rows/cols remain 0 (calloc).
    for (int c = 0; c < C_DIM; ++c)
        for (int x = 0; x < H_DIM; ++x)
            for (int y = 0; y < W_DIM; ++y)
                h_I0[c * HP_DIM * WP_DIM + (x + P_DIM) * WP_DIM + (y + P_DIM)]
                    = (double)c * (x + y);

    // ---- Initialise F -----------------------------------------------------
    // F[k,c,i,j] = (c+k)*(i+j)
    for (int k = 0; k < K_DIM; ++k)
        for (int c = 0; c < C_DIM; ++c)
            for (int i = 0; i < FH_DIM; ++i)
                for (int j = 0; j < FW_DIM; ++j)
                    h_F[k*C_DIM*FH_DIM*FW_DIM + c*FH_DIM*FW_DIM + i*FW_DIM + j]
                        = (double)(c + k) * (i + j);

    // ---- Device allocation & copy -----------------------------------------
    double *d_I0, *d_F, *d_O;
    checkCuda(cudaMalloc(&d_I0, sz_I0), "cudaMalloc I0");
    checkCuda(cudaMalloc(&d_F,  sz_F),  "cudaMalloc F");
    checkCuda(cudaMalloc(&d_O,  sz_O),  "cudaMalloc O");

    checkCuda(cudaMemcpy(d_I0, h_I0, sz_I0, cudaMemcpyHostToDevice), "H2D I0");
    checkCuda(cudaMemcpy(d_F,  h_F,  sz_F,  cudaMemcpyHostToDevice), "H2D F");

    // ---- Launch configuration ---------------------------------------------
    // Each thread computes one O[k,x,y].
    // Grid: x covers W, y covers H, z covers K.
    dim3 block(16, 16, 1);
    dim3 grid((W_DIM + 15) / 16, (H_DIM + 15) / 16, K_DIM);

    printf("Grid: %dx%dx%d   Block: %dx%dx%d\n",
           grid.x, grid.y, grid.z, block.x, block.y, block.z);

    // ---- Warmup -----------------------------------------------------------
    convKernel<<<grid, block>>>(d_I0, d_F, d_O);
    checkCuda(cudaDeviceSynchronize(), "warmup");

    // ---- Timed run --------------------------------------------------------
    cudaEvent_t evStart, evStop;
    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);

    cudaEventRecord(evStart);
    convKernel<<<grid, block>>>(d_I0, d_F, d_O);
    cudaEventRecord(evStop);
    cudaEventSynchronize(evStop);
    checkCuda(cudaGetLastError(), "convKernel");

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, evStart, evStop);

    // ---- Copy result back & compute checksum ------------------------------
    checkCuda(cudaMemcpy(h_O, d_O, sz_O, cudaMemcpyDeviceToHost), "D2H O");

    double checksum = 0.0;
    long nO = (long)K_DIM * H_DIM * W_DIM;
    for (long idx = 0; idx < nO; ++idx)
        checksum += h_O[idx];

    printf("Kernel time : %.4f ms\n", ms);
    printf("Checksum    : %.6e\n", checksum);

    // ---- Cleanup ----------------------------------------------------------
    cudaEventDestroy(evStart);
    cudaEventDestroy(evStop);
    cudaFree(d_I0);
    cudaFree(d_F);
    cudaFree(d_O);
    free(h_I0);
    free(h_F);
    free(h_O);

    return 0;
}
