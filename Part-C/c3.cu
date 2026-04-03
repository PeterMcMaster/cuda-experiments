///
/// c3.cu
/// For COMS E6998 Spring 2024
///
/// Convolution using cuDNN with the fastest available algorithm.
/// Uses CUDNN_CONVOLUTION mode (= true convolution, filter is internally
/// flipped), which exactly reproduces the c1/c2 formula:
///
///   O[k,x,y] = sum_{c,j,i} F[k,c,FW-1-i,FH-1-j] * I0[c,x+i,y+j]
///
/// Algorithm is selected via cudnnGetConvolutionForwardAlgorithm_v7
/// (the cuDNN 8+ replacement for the deprecated
///  CUDNN_CONVOLUTION_FWD_PREFER_FASTEST preference mode).
///
/// Checksum of O must equal the value printed by c1 and c2.
/// Only kernel execution time is reported (not data-gen or memcpy time).
///

#include <stdio.h>
#include <stdlib.h>
#include <cudnn.h>

// ---------------------------------------------------------------------------
// Problem dimensions (same as c1/c2)
// ---------------------------------------------------------------------------
#define H_DIM   1024
#define W_DIM   1024
#define C_DIM   3
#define K_DIM   64
#define FH_DIM  3
#define FW_DIM  3
#define P_DIM   1

// ---------------------------------------------------------------------------
// Error-check helpers
// ---------------------------------------------------------------------------
static void checkCuda(cudaError_t e, const char *msg)
{
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA error [%s]: %s\n", msg, cudaGetErrorString(e));
        exit(1);
    }
}

static void checkCudnn(cudnnStatus_t e, const char *msg)
{
    if (e != CUDNN_STATUS_SUCCESS) {
        fprintf(stderr, "cuDNN error [%s]: %s\n", msg, cudnnGetErrorString(e));
        exit(1);
    }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main(void)
{
    // ---- Sizes -------------------------------------------------------------
    size_t sz_I = (size_t)C_DIM * H_DIM * W_DIM * sizeof(double);
    size_t sz_F = (size_t)K_DIM * C_DIM * FH_DIM * FW_DIM * sizeof(double);
    // Output size is determined after querying cuDNN descriptors below.

    // ---- Host allocation & initialisation ----------------------------------
    // cuDNN takes the unpadded input I; it applies padding via the descriptor.
    double *h_I = (double*)malloc(sz_I);
    double *h_F = (double*)malloc(sz_F);
    if (!h_I || !h_F) { fprintf(stderr, "malloc failed\n"); return 1; }

    // I[c,x,y] = c*(x+y)  — stored NCHW: flat = c*H*W + x*W + y
    for (int c = 0; c < C_DIM; ++c)
        for (int x = 0; x < H_DIM; ++x)
            for (int y = 0; y < W_DIM; ++y)
                h_I[c*H_DIM*W_DIM + x*W_DIM + y] = (double)c * (x + y);

    // F[k,c,i,j] = (c+k)*(i+j)  — stored NCHW (K,C,FH,FW)
    for (int k = 0; k < K_DIM; ++k)
        for (int c = 0; c < C_DIM; ++c)
            for (int i = 0; i < FH_DIM; ++i)
                for (int j = 0; j < FW_DIM; ++j)
                    h_F[k*C_DIM*FH_DIM*FW_DIM + c*FH_DIM*FW_DIM + i*FW_DIM + j]
                        = (double)(c + k) * (i + j);

    // ---- cuDNN setup -------------------------------------------------------
    cudnnHandle_t handle;
    checkCudnn(cudnnCreate(&handle), "cudnnCreate");

    // Input descriptor: N=1, C, H, W — double, NCHW
    cudnnTensorDescriptor_t inputDesc;
    checkCudnn(cudnnCreateTensorDescriptor(&inputDesc), "createInputDesc");
    checkCudnn(cudnnSetTensor4dDescriptor(inputDesc,
               CUDNN_TENSOR_NCHW, CUDNN_DATA_DOUBLE,
               1, C_DIM, H_DIM, W_DIM), "setInputDesc");

    // Filter descriptor: K, C, FH, FW — double, NCHW
    cudnnFilterDescriptor_t filterDesc;
    checkCudnn(cudnnCreateFilterDescriptor(&filterDesc), "createFilterDesc");
    checkCudnn(cudnnSetFilter4dDescriptor(filterDesc,
               CUDNN_DATA_DOUBLE, CUDNN_TENSOR_NCHW,
               K_DIM, C_DIM, FH_DIM, FW_DIM), "setFilterDesc");

    // Convolution descriptor: padding=P, stride=1, dilation=1
    // CUDNN_CONVOLUTION flips the filter, matching our c1/c2 formula exactly.
    cudnnConvolutionDescriptor_t convDesc;
    checkCudnn(cudnnCreateConvolutionDescriptor(&convDesc), "createConvDesc");
    checkCudnn(cudnnSetConvolution2dDescriptor(convDesc,
               P_DIM, P_DIM,   // pad_h, pad_w
               1, 1,            // stride_h, stride_w
               1, 1,            // dilation_h, dilation_w
               CUDNN_CONVOLUTION,
               CUDNN_DATA_DOUBLE), "setConvDesc");

    // Query output dimensions
    int on, ok, oh, ow;
    checkCudnn(cudnnGetConvolution2dForwardOutputDim(
               convDesc, inputDesc, filterDesc, &on, &ok, &oh, &ow),
               "getOutputDim");
    printf("Output dims (N,K,H,W): %d %d %d %d\n", on, ok, oh, ow);

    // Output descriptor
    cudnnTensorDescriptor_t outputDesc;
    checkCudnn(cudnnCreateTensorDescriptor(&outputDesc), "createOutputDesc");
    checkCudnn(cudnnSetTensor4dDescriptor(outputDesc,
               CUDNN_TENSOR_NCHW, CUDNN_DATA_DOUBLE,
               on, ok, oh, ow), "setOutputDesc");

    size_t sz_O = (size_t)on * ok * oh * ow * sizeof(double);

    // ---- Algorithm selection -----------------------------------------------
    // cudnnGetConvolutionForwardAlgorithm_v7 returns algorithms sorted by
    // estimated performance — the first entry is the fastest (equivalent to
    // the deprecated CUDNN_CONVOLUTION_FWD_PREFER_FASTEST preference).
    int returnedCount = 0;
    cudnnConvolutionFwdAlgoPerf_t algoPerf;
    checkCudnn(cudnnGetConvolutionForwardAlgorithm_v7(
               handle, inputDesc, filterDesc, convDesc, outputDesc,
               1, &returnedCount, &algoPerf), "GetAlgo_v7");

    cudnnConvolutionFwdAlgo_t algo = algoPerf.algo;
    printf("Selected algorithm : %d  (status=%d)\n", (int)algo, (int)algoPerf.status);

    // Workspace
    size_t workspaceBytes = 0;
    checkCudnn(cudnnGetConvolutionForwardWorkspaceSize(
               handle, inputDesc, filterDesc, convDesc, outputDesc,
               algo, &workspaceBytes), "getWorkspaceSize");
    printf("Workspace required : %.2f MB\n\n", workspaceBytes / 1e6);

    // ---- Device allocation -------------------------------------------------
    double *d_I, *d_F, *d_O;
    void   *d_workspace = NULL;

    checkCuda(cudaMalloc(&d_I, sz_I), "cudaMalloc I");
    checkCuda(cudaMalloc(&d_F, sz_F), "cudaMalloc F");
    checkCuda(cudaMalloc(&d_O, sz_O), "cudaMalloc O");
    if (workspaceBytes > 0)
        checkCuda(cudaMalloc(&d_workspace, workspaceBytes), "cudaMalloc ws");

    checkCuda(cudaMemcpy(d_I, h_I, sz_I, cudaMemcpyHostToDevice), "H2D I");
    checkCuda(cudaMemcpy(d_F, h_F, sz_F, cudaMemcpyHostToDevice), "H2D F");

    // ---- Warmup ------------------------------------------------------------
    double alpha = 1.0, beta = 0.0;
    checkCudnn(cudnnConvolutionForward(
               handle, &alpha,
               inputDesc,  d_I,
               filterDesc, d_F,
               convDesc, algo, d_workspace, workspaceBytes,
               &beta,
               outputDesc, d_O), "warmup fwd");
    checkCuda(cudaDeviceSynchronize(), "warmup sync");

    // ---- Timed run ---------------------------------------------------------
    cudaEvent_t evStart, evStop;
    cudaEventCreate(&evStart);
    cudaEventCreate(&evStop);

    cudaEventRecord(evStart);
    checkCudnn(cudnnConvolutionForward(
               handle, &alpha,
               inputDesc,  d_I,
               filterDesc, d_F,
               convDesc, algo, d_workspace, workspaceBytes,
               &beta,
               outputDesc, d_O), "fwd");
    cudaEventRecord(evStop);
    cudaEventSynchronize(evStop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, evStart, evStop);

    // ---- Copy result back & checksum ---------------------------------------
    double *h_O = (double*)malloc(sz_O);
    checkCuda(cudaMemcpy(h_O, d_O, sz_O, cudaMemcpyDeviceToHost), "D2H O");

    double checksum = 0.0;
    long nO = (long)on * ok * oh * ow;
    for (long idx = 0; idx < nO; ++idx)
        checksum += h_O[idx];

    printf("Kernel time : %.4f ms\n", ms);
    printf("Checksum    : %.6e\n", checksum);

    // ---- Cleanup -----------------------------------------------------------
    cudaEventDestroy(evStart);
    cudaEventDestroy(evStop);

    cudnnDestroyTensorDescriptor(inputDesc);
    cudnnDestroyTensorDescriptor(outputDesc);
    cudnnDestroyFilterDescriptor(filterDesc);
    cudnnDestroyConvolutionDescriptor(convDesc);
    cudnnDestroy(handle);

    cudaFree(d_I);
    cudaFree(d_F);
    cudaFree(d_O);
    if (d_workspace) cudaFree(d_workspace);

    free(h_I);
    free(h_F);
    free(h_O);

    return 0;
}
