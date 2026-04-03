///
/// vecAddKernel01.cu
/// Vector addition with coalesced global memory reads:
/// consecutive threads in a warp access consecutive indices for each
/// iteration (stride = gridDim.x * blockDim.x between elements per thread).
///

__global__ void AddVectors(const float* A, const float* B, float* C, int N)
{
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = gridDim.x * blockDim.x;
    int j;

    for (j = 0; j < N; ++j) {
        int i = tid + j * stride;
        C[i] = A[i] + B[i];
    }
}
