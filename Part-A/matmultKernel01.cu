///
/// matmultKernel01.cu
/// For COMS E6998 Spring 2024
/// Instructor: Kaoutar El Maghraoui
///
/// Multiplies two matrices using CUDA: A x B = C
/// Each thread computes FOUR elements of the output C tile (a 2x2 sub-block).
/// FOOTPRINT_SIZE = 32 (passed via -DFOOTPRINT_SIZE=32 in the Makefile).
/// Thread block stays 16x16; each block covers a 32x32 footprint of C.
///
/// Coalescing: for any load/store instruction executed by a warp,
/// consecutive threads (varying thread_col) access consecutive memory
/// addresses — every global access is coalesced.
///
/// Loop unrolling: the inner accumulation loop is unrolled with #pragma unroll.
///

#include "matmultKernel.h"

// FOOTPRINT_SIZE is 32, injected by the Makefile (-DFOOTPRINT_SIZE=32).

__global__ void MatMulKernel(Matrix A, Matrix B, Matrix C)
{
    int thread_row = threadIdx.y;
    int thread_col = threadIdx.x;
    int block_row  = blockIdx.y;
    int block_col  = blockIdx.x;

    // Pointer to the top-left corner of this block's 32x32 output tile in C.
    float *Csub = &C.elements[C.stride * FOOTPRINT_SIZE * block_row
                                       + FOOTPRINT_SIZE * block_col];

    // Each thread accumulates 4 independent C values.
    // Layout within the 32x32 tile (FOOTPRINT_SIZE=32, BLOCK_SIZE=16):
    //   (thread_row,          thread_col         )
    //   (thread_row,          thread_col+BLOCK_SIZE)
    //   (thread_row+BLOCK_SIZE, thread_col         )
    //   (thread_row+BLOCK_SIZE, thread_col+BLOCK_SIZE)
    float Cvalue00 = 0, Cvalue01 = 0, Cvalue10 = 0, Cvalue11 = 0;

    // Step through FOOTPRINT_SIZE-wide column-strips of A and row-strips of B.
    for (int m = 0; m < (A.width / FOOTPRINT_SIZE); ++m) {

        float *Asub = &A.elements[A.stride * FOOTPRINT_SIZE * block_row
                                           + FOOTPRINT_SIZE * m];
        float *Bsub = &B.elements[B.stride * FOOTPRINT_SIZE * m
                                           + FOOTPRINT_SIZE * block_col];

        __shared__ float shared_A[FOOTPRINT_SIZE][FOOTPRINT_SIZE];
        __shared__ float shared_B[FOOTPRINT_SIZE][FOOTPRINT_SIZE];

        // Collaboratively load 32x32 tiles of A and B into shared memory.
        // Each thread loads 4 elements; consecutive thread_col → consecutive
        // global addresses → coalesced reads.
        shared_A[thread_row           ][thread_col           ] = Asub[ thread_row            * A.stride + thread_col           ];
        shared_A[thread_row           ][thread_col + BLOCK_SIZE] = Asub[ thread_row            * A.stride + thread_col + BLOCK_SIZE];
        shared_A[thread_row + BLOCK_SIZE][thread_col           ] = Asub[(thread_row + BLOCK_SIZE) * A.stride + thread_col           ];
        shared_A[thread_row + BLOCK_SIZE][thread_col + BLOCK_SIZE] = Asub[(thread_row + BLOCK_SIZE) * A.stride + thread_col + BLOCK_SIZE];

        shared_B[thread_row           ][thread_col           ] = Bsub[ thread_row            * B.stride + thread_col           ];
        shared_B[thread_row           ][thread_col + BLOCK_SIZE] = Bsub[ thread_row            * B.stride + thread_col + BLOCK_SIZE];
        shared_B[thread_row + BLOCK_SIZE][thread_col           ] = Bsub[(thread_row + BLOCK_SIZE) * B.stride + thread_col           ];
        shared_B[thread_row + BLOCK_SIZE][thread_col + BLOCK_SIZE] = Bsub[(thread_row + BLOCK_SIZE) * B.stride + thread_col + BLOCK_SIZE];

        __syncthreads();

        // Accumulate the partial dot products for all 4 C values.
        // The two shared_A fetches are reused across both column outputs,
        // halving the shared memory reads vs doing 4 independent loops.
#pragma unroll
        for (int e = 0; e < FOOTPRINT_SIZE; ++e) {
            float a0 = shared_A[thread_row           ][e];
            float a1 = shared_A[thread_row + BLOCK_SIZE][e];
            float b0 = shared_B[e][thread_col           ];
            float b1 = shared_B[e][thread_col + BLOCK_SIZE];
            Cvalue00 += a0 * b0;
            Cvalue01 += a0 * b1;
            Cvalue10 += a1 * b0;
            Cvalue11 += a1 * b1;
        }

        __syncthreads();
    }

    // Write the 4 results back to global memory — coalesced writes.
    Csub[ thread_row            * C.stride + thread_col           ] = Cvalue00;
    Csub[ thread_row            * C.stride + thread_col + BLOCK_SIZE] = Cvalue01;
    Csub[(thread_row + BLOCK_SIZE) * C.stride + thread_col           ] = Cvalue10;
    Csub[(thread_row + BLOCK_SIZE) * C.stride + thread_col + BLOCK_SIZE] = Cvalue11;
}
