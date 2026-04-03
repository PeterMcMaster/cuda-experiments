///
/// c2.cu
/// For COMS E6998 Spring 2024
///
/// Tiled CUDA convolution using shared memory.
/// Same tensors, formula, and output as c1.cu — checksum must match.
///
/// Tiling strategy:
///   Each thread block (TILE x TILE threads) computes a TILE x TILE output
///   tile for one filter k.  Before computing, the block cooperatively loads
///   into shared memory:
///     sh_I0 : (TILE + FH - 1) x (TILE + FW - 1) x C  input halo patch
///     sh_F  : C x FH x FW                              filter slice for k
///   All inner-loop arithmetic then reads from fast shared memory.
///

#include <stdio.h>
#include <stdlib.h>

// ---------------------------------------------------------------------------
// Problem dimensions
// ---------------------------------------------------------------------------
#define H_DIM   1024
#define W_DIM   1024
#define C_DIM   3
#define K_DIM   64
#define FH_DIM  3
#define FW_DIM  3
#define P_DIM   1

#define HP_DIM  (H_DIM + 2*P_DIM)   // 1026
#define WP_DIM  (W_DIM + 2*P_DIM)   // 1026

// Tile size (output elements per block dimension)
#define TILE 16

// Halo size: input patch needed for a TILE x TILE output tile
#define HALO_X (TILE + FW_DIM - 1)   // 18
#define HALO_Y (TILE + FH_DIM - 1)   // 18

// Shared memory sizes (elements)
#define SH_I0_SIZE  (C_DIM  * HALO_X * HALO_Y)   // 3*18*18 = 972
#define SH_F_SIZE   (C_DIM  * FH_DIM * FW_DIM)   // 3*3*3   = 27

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
// Tiled convolution kernel
// ---------------------------------------------------------------------------
__global__ void convTiledKernel(const double * __restrict__ I0,
                                const double * __restrict__ F,
                                double       * __restrict__ O)
{
    int tx = threadIdx.x;   // 0..TILE-1  (column within tile)
    int ty = threadIdx.y;   // 0..TILE-1  (row within tile)
    int k  = blockIdx.z;    // filter index 0..K-1

    // Top-left corner of this tile in I0 / output space
    int tile_x0 = blockIdx.x * TILE;   // output x start (also I0 x start — no P shift)
    int tile_y0 = blockIdx.y * TILE;   // output y start

    // Global output indices for this thread
    int out_x = tile_x0 + tx;
    int out_y = tile_y0 + ty;

    // ---- Shared memory declarations ----------------------------------------
    __shared__ double sh_I0[SH_I0_SIZE];   // input halo for all C channels
    __shared__ double sh_F [SH_F_SIZE];    // filter slice F[k, *, *, *]

    int tid          = ty * TILE + tx;
    int block_threads = TILE * TILE;       // 256

    // ---- Cooperatively load filter F[k] into shared memory ----------------
    for (int idx = tid; idx < SH_F_SIZE; idx += block_threads)
        sh_F[idx] = F[k * SH_F_SIZE + idx];

    // ---- Cooperatively load I0 halo patch into shared memory ---------------
    // Patch covers I0 x in [tile_x0, tile_x0+HALO_X-1]
    //              I0 y in [tile_y0, tile_y0+HALO_Y-1]  for all C channels.
    for (int idx = tid; idx < SH_I0_SIZE; idx += block_threads) {
        int c   = idx / (HALO_X * HALO_Y);
        int rem = idx % (HALO_X * HALO_Y);
        int sx  = rem / HALO_Y;     // local x within halo
        int sy  = rem % HALO_Y;     // local y within halo
        int gx  = tile_x0 + sx;     // global x in I0
        int gy  = tile_y0 + sy;     // global y in I0
        sh_I0[idx] = I0[c * HP_DIM * WP_DIM + gx * WP_DIM + gy];
    }

    __syncthreads();

    // ---- Guard for edge tiles (not needed when W,H divisible by TILE) ------
    if (out_x >= W_DIM || out_y >= H_DIM) return;

    // ---- Compute O[k, out_x, out_y] from shared memory --------------------
    double val = 0.0;

    for (int c = 0; c < C_DIM; ++c) {
        for (int j = 0; j < FH_DIM; ++j) {         // j: filter row direction
            for (int i = 0; i < FW_DIM; ++i) {     // i: filter col direction

                // Transposed filter: F[k, c, FW-1-i, FH-1-j]
                double f = sh_F[c * FH_DIM * FW_DIM
                                + (FW_DIM - 1 - i) * FW_DIM
                                + (FH_DIM - 1 - j)];

                // I0 halo: local indices (tx+i, ty+j)
                double i0 = sh_I0[c * HALO_X * HALO_Y
                                  + (tx + i) * HALO_Y
                                  + (ty + j)];

                val += f * i0;
            }
        }
    }

    O[k * H_DIM * W_DIM + out_x * W_DIM + out_y] = val;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main(void)
{
    size_t sz_I0 = (size_t)C_DIM * HP_DIM * WP_DIM * sizeof(double);
    size_t sz_F  = (size_t)K_DIM * C_DIM * FH_DIM * FW_DIM * sizeof(double);
    size_t sz_O  = (size_t)K_DIM * H_DIM * W_DIM * sizeof(double);

    printf("Tile size   : %dx%d\n", TILE, TILE);
    printf("Halo size   : %dx%d per channel\n", HALO_X, HALO_Y);
    printf("sh_I0       : %d doubles = %d bytes\n", SH_I0_SIZE, (int)(SH_I0_SIZE*sizeof(double)));
    printf("sh_F        : %d doubles = %d bytes\n", SH_F_SIZE,  (int)(SH_F_SIZE *sizeof(double)));
    printf("Memory      : I0=%.1f MB  F=%.1f KB  O=%.1f MB\n\n",
           sz_I0/1e6, sz_F/1e3, sz_O/1e6);

    // ---- Host allocation & initialisation ----------------------------------
    double *h_I0 = (double*)calloc(C_DIM * HP_DIM * WP_DIM, sizeof(double));
    double *h_F  = (double*)malloc(sz_F);
    double *h_O  = (double*)malloc(sz_O);
    if (!h_I0 || !h_F || !h_O) { fprintf(stderr, "malloc failed\n"); return 1; }

    // I[c,x,y] = c*(x+y) placed at I0[c, x+P, y+P]
    for (int c = 0; c < C_DIM; ++c)
        for (int x = 0; x < H_DIM; ++x)
            for (int y = 0; y < W_DIM; ++y)
                h_I0[c * HP_DIM * WP_DIM + (x + P_DIM) * WP_DIM + (y + P_DIM)]
                    = (double)c * (x + y);

    // F[k,c,i,j] = (c+k)*(i+j)
    for (int k = 0; k < K_DIM; ++k)
        for (int c = 0; c < C_DIM; ++c)
            for (int i = 0; i < FH_DIM; ++i)
                for (int j = 0; j < FW_DIM; ++j)
                    h_F[k*C_DIM*FH_DIM*FW_DIM + c*FH_DIM*FW_DIM + i*FW_DIM + j]
                        = (double)(c + k) * (i + j);

    // ---- Device allocation & copy ------------------------------------------
    double *d_I0, *d_F, *d_O;
    checkCuda(cudaMalloc(&d_I0, sz_I0), "cudaMalloc I0");
    checkCuda(cudaMalloc(&d_F,  sz_F),  "cudaMalloc F");
    checkCuda(cudaMalloc(&d_O,  sz_O),  "cudaMalloc O");

    checkCuda(cudaMemcpy(d_I0, h_I0, sz_I0, cudaMemcpyHostToDevice), "H2D I0");
    checkCuda(cudaMemcpy(d_F,  h_F,  sz_F,  cudaMemcpyHostToDevice), "H2D F");

    // ---- Launch configuration ----------------------------------------------
    dim3 block(TILE, TILE, 1);
    dim3 grid((W_DIM + TILE - 1) / TILE,
              (H_DIM + TILE - 1) / TILE,
              K_DIM);

    printf("Grid: %dx%dx%d   Block: %dx%d\n\n",
           grid.x, grid.y, grid.z, block.x, block.y);

    // ---- Warmup ------------------------------------------------------------
    convTiledKernel<<<grid, block>>>(d_I0, d_F, d_O);
    checkCuda(cudaDeviceSynchronize(), "warmup");

    // ---- Timed run ---------------------------------------------------------
    cudaEvent_t evStart, evStop;
    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);

    cudaEventRecord(evStart);
    convTiledKernel<<<grid, block>>>(d_I0, d_F, d_O);
    cudaEventRecord(evStop);
    cudaEventSynchronize(evStop);
    checkCuda(cudaGetLastError(), "convTiledKernel");

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, evStart, evStop);

    // ---- Copy result back & checksum ---------------------------------------
    checkCuda(cudaMemcpy(h_O, d_O, sz_O, cudaMemcpyDeviceToHost), "D2H O");

    double checksum = 0.0;
    long nO = (long)K_DIM * H_DIM * W_DIM;
    for (long idx = 0; idx < nO; ++idx)
        checksum += h_O[idx];

    printf("Kernel time : %.4f ms\n", ms);
    printf("Checksum    : %.6e\n", checksum);

    // ---- Cleanup -----------------------------------------------------------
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
