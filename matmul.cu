// matmul.cu - Tiled matrix multiplication  C = A x B
// Compile: nvcc -o matmul matmul.cu && ./matmul

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define TILE 16

// ---------------------------------------------------------------------------
// Kernel: tiled C = A x B, all matrices are N x N, row-major
// ---------------------------------------------------------------------------
__global__ void matmul_tiled(const float *A, const float *B, float *C, int N) {
    __shared__ float tA[TILE][TILE];
    __shared__ float tB[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;

    // Loop over tiles along the shared K dimension
    for (int t = 0; t < (N + TILE - 1) / TILE; t++) {

        // Collaborative load: each thread loads one element of each tile
        int aCol = t * TILE + threadIdx.x;
        int bRow = t * TILE + threadIdx.y;

        tA[threadIdx.y][threadIdx.x] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;
        tB[threadIdx.y][threadIdx.x] = (bRow < N && col < N) ? B[bRow * N + col] : 0.0f;

        __syncthreads(); // wait until both tiles are fully loaded

        // Accumulate dot product for this tile
        for (int k = 0; k < TILE; k++)
            acc += tA[threadIdx.y][k] * tB[k][threadIdx.x];

        __syncthreads(); // done with tile before next iteration overwrites it
    }

    if (row < N && col < N)
        C[row * N + col] = acc;
}

// ---------------------------------------------------------------------------
// CPU reference (for correctness check on small N)
// ---------------------------------------------------------------------------
void matmul_cpu(const float *A, const float *B, float *C, int N) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            float s = 0.0f;
            for (int k = 0; k < N; k++)
                s += A[i * N + k] * B[k * N + j];
            C[i * N + j] = s;
        }
}

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error at %s:%d — %s\n",                      \
                    __FILE__, __LINE__, cudaGetErrorString(err));               \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main(void) {
    const int N = 512;            // matrix dimension (any value, not just multiples of TILE)
    size_t    sz = (size_t)N * N * sizeof(float);

    // --- Host allocation ---
    float *h_A   = (float *)malloc(sz);
    float *h_B   = (float *)malloc(sz);
    float *h_C   = (float *)malloc(sz);   // GPU result
    float *h_ref = (float *)malloc(sz);   // CPU reference (use small N to be fast)

    // Fill A and B with small values to avoid float overflow
    for (int i = 0; i < N * N; i++) {
        h_A[i] = (float)(rand() % 10) / 10.0f;
        h_B[i] = (float)(rand() % 10) / 10.0f;
    }

    // --- Device allocation ---
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, sz));
    CUDA_CHECK(cudaMalloc(&d_B, sz));
    CUDA_CHECK(cudaMalloc(&d_C, sz));

    // --- Copy A and B to device ---
    CUDA_CHECK(cudaMemcpy(d_A, h_A, sz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, sz, cudaMemcpyHostToDevice));

    // --- Launch: 2D grid of 2D blocks ---
    dim3 threads(TILE, TILE);
    dim3 blocks((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);

    matmul_tiled<<<blocks, threads>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // --- Copy result back ---
    CUDA_CHECK(cudaMemcpy(h_C, d_C, sz, cudaMemcpyDeviceToHost));

    // --- Correctness check (CPU reference, only practical for small N) ---
    if (N <= 256) {
        matmul_cpu(h_A, h_B, h_ref, N);
        float max_err = 0.0f;
        for (int i = 0; i < N * N; i++) {
            float err = fabsf(h_C[i] - h_ref[i]);
            if (err > max_err) max_err = err;
        }
        printf("Max error vs CPU reference: %.6e\n", max_err);
    }

    printf("MatMul %dx%d done. C[0][0] = %.4f\n", N, N, h_C[0]);

    // --- Cleanup ---
    free(h_A); free(h_B); free(h_C); free(h_ref);
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    return 0;
}
