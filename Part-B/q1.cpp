///
/// q1.cpp
/// Adds two arrays of K million elements each on the CPU.
/// K is supplied as a command-line argument.
/// Usage: ./q1 <K>
///

#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>

// Returns current time in seconds as a double.
static double now()
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1e-6;
}

int main(int argc, char** argv)
{
    if (argc != 2) {
        printf("Usage: %s K\n", argv[0]);
        printf("  K = number of millions of elements (e.g. 10 => 10,000,000 elements)\n");
        return 1;
    }

    int K = atoi(argv[1]);
    long N = (long)K * 1000000;

    printf("K = %d million elements, N = %ld\n", K, N);

    // Allocate arrays on the heap.
    float *A = (float*)malloc(N * sizeof(float));
    float *B = (float*)malloc(N * sizeof(float));
    float *C = (float*)malloc(N * sizeof(float));

    if (!A || !B || !C) {
        printf("malloc failed\n");
        return 1;
    }

    // Initialize A and B with simple values.
    for (long i = 0; i < N; ++i) {
        A[i] = (float)i;
        B[i] = (float)(N - i);
    }

    // Time the addition.
    double t_start = now();

    for (long i = 0; i < N; ++i) {
        C[i] = A[i] + B[i];
    }

    double t_end = now();
    double elapsed = t_end - t_start;

    // Verify: every element of C should equal N.
    int errors = 0;
    for (long i = 0; i < N; ++i) {
        if (C[i] != (float)N) {
            errors++;
        }
    }

    printf("Time: %.6f sec\n", elapsed);
    printf("Throughput: %.3f GB/s\n",
           (3.0 * N * sizeof(float)) / elapsed * 1e-9);
    printf("Test %s\n", errors == 0 ? "PASSED" : "FAILED");

    free(A);
    free(B);
    free(C);

    return 0;
}
