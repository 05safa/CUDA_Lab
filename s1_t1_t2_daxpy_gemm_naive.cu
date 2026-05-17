// s1_t1_t2_daxpy_gemm_naive.cu
// Task 1: DAXPY block-size sweep — measures HBM bandwidth
// Task 2: Naive GEMM — one thread per output element

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <math.h>
#include <stdlib.h>

#define N      (1 << 26)   // ~64M doubles for DAXPY
#define SZ     2048        // GEMM matrix side
#define MIG_BW 478.0       // GB/s theoretical peak for MIG 3g.24gb

// ─────────────────────────────────────────────────────────────
// Task 1 kernel
// ─────────────────────────────────────────────────────────────
__global__ void daxpy(int n, double a, double *x, double *y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        y[i] = a * x[i] + y[i];
}

// ─────────────────────────────────────────────────────────────
// Task 2 kernel
// ─────────────────────────────────────────────────────────────
__global__ void gemm_naive(float *A, float *B, float *C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= n) return;
    float acc = 0.f;
    for (int k = 0; k < n; k++)
        acc += A[row * n + k] * B[k * n + col];
    C[row * n + col] = acc;
}

// ─────────────────────────────────────────────────────────────
// main
// ─────────────────────────────────────────────────────────────
int main(void) {
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0);
    printf("GPU: %s\n\n", p.name);

    // ── Task 1: bandwidth sweep ───────────────────────────────
    printf("=== Task 1: DAXPY bandwidth sweep ===\n");
    printf("%-12s %-12s %-10s\n", "block_size", "BW (GB/s)", "% peak");

    double *dx, *dy;
    cudaMalloc(&dx, N * sizeof(double));
    cudaMalloc(&dy, N * sizeof(double));

    int bsizes[] = {32, 64, 128, 256, 512, 1024};
    for (int b = 0; b < 6; b++) {
        int bs   = bsizes[b];
        int grid = (N + bs - 1) / bs;

        cudaEvent_t s, e;
        cudaEventCreate(&s); cudaEventCreate(&e);

        // warm-up
        daxpy<<<grid, bs>>>(N, 2.0, dx, dy);
        cudaDeviceSynchronize();

        cudaEventRecord(s);
        for (int r = 0; r < 20; r++)
            daxpy<<<grid, bs>>>(N, 2.0, dx, dy);
        cudaEventRecord(e);
        cudaEventSynchronize(e);

        float ms; cudaEventElapsedTime(&ms, s, e); ms /= 20.f;
        // reads x, reads y, writes y  →  3 × N × 8 bytes
        double bw = (3.0 * N * sizeof(double)) / 1e9 / (ms / 1e3);
        printf("%-12d %-12.1f %-10.1f\n", bs, bw, 100.0 * bw / MIG_BW);

        cudaEventDestroy(s); cudaEventDestroy(e);
    }

    cudaFree(dx); cudaFree(dy);

    // ── Task 2: naive GEMM ────────────────────────────────────
    printf("\n=== Task 2: Naive GEMM  M=N=K=%d ===\n", SZ);

    size_t bytes = (size_t)SZ * SZ * sizeof(float);
    float *hA = (float*)malloc(bytes);
    float *hB = (float*)malloc(bytes);
    float *hC = (float*)malloc(bytes);
    float *hR = (float*)malloc(bytes);

    // fill with small random values
    for (int i = 0; i < SZ * SZ; i++) {
        hA[i] = (float)rand() / RAND_MAX - 0.5f;
        hB[i] = (float)rand() / RAND_MAX - 0.5f;
    }

    float *dA, *dB, *dC, *dR;
    cudaMalloc(&dA, bytes); cudaMalloc(&dB, bytes);
    cudaMalloc(&dC, bytes); cudaMalloc(&dR, bytes);
    cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((SZ + 15) / 16, (SZ + 15) / 16);

    // warm-up
    gemm_naive<<<grid, block>>>(dA, dB, dC, SZ);
    cudaDeviceSynchronize();

    cudaEvent_t s, e;
    cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s);
    for (int r = 0; r < 5; r++)
        gemm_naive<<<grid, block>>>(dA, dB, dC, SZ);
    cudaEventRecord(e);
    cudaEventSynchronize(e);

    float ms; cudaEventElapsedTime(&ms, s, e); ms /= 5.f;
    double gflops = (2.0 * SZ * SZ * SZ / 1e9) / (ms / 1e3);
    printf("Time: %.2f ms   GFLOPS: %.1f\n", ms, gflops);

    // verify vs cuBLAS
    cublasHandle_t ch; cublasCreate(&ch);
    float alpha = 1.f, beta = 0.f;
    cublasSgemm(ch, CUBLAS_OP_N, CUBLAS_OP_N,
                SZ, SZ, SZ, &alpha, dB, SZ, dA, SZ, &beta, dR, SZ);
    cudaDeviceSynchronize();

    cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(hR, dR, bytes, cudaMemcpyDeviceToHost);

    double maxErr = 0.0;
    for (int i = 0; i < SZ * SZ; i++)
        if (fabs(hC[i] - hR[i]) > maxErr) maxErr = fabs(hC[i] - hR[i]);
    printf("Max error vs cuBLAS: %.4f  %s\n",
           maxErr, maxErr < 0.5 ? "[OK]" : "[FAIL]");

    cublasDestroy(ch);
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dR);
    free(hA); free(hB); free(hC); free(hR);
    cudaEventDestroy(s); cudaEventDestroy(e);
    return 0;
}
