// s1_t3_gemm_tiled.cu
// Task 3: Tiled GEMM with shared memory — tile sizes 8, 16, 32

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define SZ 2048

template <int T>
__global__ void gemm_tiled(float *A, float *B, float *C, int n) {
    __shared__ float As[T][T];
    __shared__ float Bs[T][T];

    int row = blockIdx.y * T + threadIdx.y;
    int col = blockIdx.x * T + threadIdx.x;
    float acc = 0.f;

    for (int t = 0; t < (n + T - 1) / T; t++) {
        int ac = t * T + threadIdx.x;
        int br = t * T + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < n && ac < n) ? A[row * n + ac] : 0.f;
        Bs[threadIdx.y][threadIdx.x] = (br  < n && col < n) ? B[br  * n + col] : 0.f;
        __syncthreads();
        for (int k = 0; k < T; k++) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < n && col < n) C[row * n + col] = acc;
}

static float run(int tile, float *dA, float *dB, float *dC) {
    cudaEvent_t s, e;
    cudaEventCreate(&s); cudaEventCreate(&e);

    auto launch = [&]() {
        if (tile == 8)  { dim3 b(8,8),  g((SZ+7)/8,  (SZ+7)/8);  gemm_tiled<8> <<<g,b>>>(dA,dB,dC,SZ); }
        if (tile == 16) { dim3 b(16,16), g((SZ+15)/16,(SZ+15)/16);gemm_tiled<16><<<g,b>>>(dA,dB,dC,SZ); }
        if (tile == 32) { dim3 b(32,32), g((SZ+31)/32,(SZ+31)/32);gemm_tiled<32><<<g,b>>>(dA,dB,dC,SZ); }
    };

    launch(); cudaDeviceSynchronize(); // warm-up

    cudaEventRecord(s);
    for (int r = 0; r < 10; r++) launch();
    cudaEventRecord(e); cudaEventSynchronize(e);

    float ms; cudaEventElapsedTime(&ms, s, e); ms /= 10.f;
    cudaEventDestroy(s); cudaEventDestroy(e);
    return ms;
}

int main(void) {
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
    printf("GPU: %s\n\n=== Task 3: Tiled GEMM  M=N=K=%d ===\n\n", p.name, SZ);

    size_t bytes = (size_t)SZ * SZ * sizeof(float);
    float *hA = (float*)malloc(bytes), *hB = (float*)malloc(bytes);
    float *hC = (float*)malloc(bytes), *hR = (float*)malloc(bytes);

    for (int i = 0; i < SZ*SZ; i++) {
        hA[i] = (float)rand()/RAND_MAX - 0.5f;
        hB[i] = (float)rand()/RAND_MAX - 0.5f;
    }

    float *dA, *dB, *dC, *dR;
    cudaMalloc(&dA, bytes); cudaMalloc(&dB, bytes);
    cudaMalloc(&dC, bytes); cudaMalloc(&dR, bytes);
    cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice);

    // cuBLAS reference
    cublasHandle_t ch; cublasCreate(&ch);
    float alpha = 1.f, beta = 0.f;
    cublasSgemm(ch, CUBLAS_OP_N, CUBLAS_OP_N,
                SZ, SZ, SZ, &alpha, dB, SZ, dA, SZ, &beta, dR, SZ);
    cudaDeviceSynchronize();
    cudaMemcpy(hR, dR, bytes, cudaMemcpyDeviceToHost);

    printf("%-8s %-10s %-10s %-10s %-12s\n",
           "Tile", "Time(ms)", "GFLOPS", "Speedup", "Shmem(KB)");

    int tiles[]   = {8, 16, 32};
    float base_ms = 0.f;

    for (int i = 0; i < 3; i++) {
        int T  = tiles[i];
        float ms = run(T, dA, dB, dC);
        if (i == 0) base_ms = ms;

        double gflops = (2.0 * SZ * SZ * SZ / 1e9) / (ms / 1e3);
        double shmem  = 2.0 * T * T * sizeof(float) / 1024.0;

        // correctness
        cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost);
        double maxErr = 0.0;
        for (int j = 0; j < SZ*SZ; j++)
            if (fabs(hC[j] - hR[j]) > maxErr) maxErr = fabs(hC[j] - hR[j]);

        printf("%-8d %-10.2f %-10.1f %-10.2f %-12.1f  err=%.3f %s\n",
               T, ms, gflops, base_ms / ms, shmem,
               maxErr, maxErr < 0.5 ? "[OK]" : "[FAIL]");
    }

    cublasDestroy(ch);
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dR);
    free(hA); free(hB); free(hC); free(hR);
    return 0;
}
