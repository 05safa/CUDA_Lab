// s1_t4_t5_t6_fusion.cu
// Task 4: Y = ReLU(X @ W.T + b)  with 3 separate kernels
// Task 5: same result with 1 fused kernel
// Task 6: compare timing and HBM traffic

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define BATCH    512
#define IN_F     768
#define OUT_F    3072
#define TILE     16

// ── Task 4: separate kernels ──────────────────────────────────

__global__ void add_bias(float *Z, float *b, int batch, int out_f) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < batch && col < out_f)
        Z[row * out_f + col] += b[col];
}

__global__ void relu(float *Z, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && Z[i] < 0.f) Z[i] = 0.f;
}

// ── Task 5: fused kernel ──────────────────────────────────────
// Tiled matmul with bias + ReLU applied in-register (no write of Z to HBM)

__global__ void fused_linear_relu(float *X, float *W, float *b, float *Y,
                                  int batch, int out_f, int in_f) {
    __shared__ float Xs[TILE][TILE];
    __shared__ float Ws[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.f;

    for (int t = 0; t < (in_f + TILE - 1) / TILE; t++) {
        int xc = t * TILE + threadIdx.x;
        int wc = t * TILE + threadIdx.y;
        Xs[threadIdx.y][threadIdx.x] = (row < batch  && xc < in_f)  ? X[row * in_f  + xc] : 0.f;
        Ws[threadIdx.y][threadIdx.x] = (col < out_f  && wc < in_f)  ? W[col * in_f  + wc] : 0.f;
        __syncthreads();
        for (int k = 0; k < TILE; k++) acc += Xs[threadIdx.y][k] * Ws[k][threadIdx.x];
        __syncthreads();
    }

    if (row < batch && col < out_f)
        Y[row * out_f + col] = fmaxf(acc + b[col], 0.f);  // bias + ReLU in register
}

// ─────────────────────────────────────────────────────────────
static float time_fn(int reps, auto fn) {
    fn(); cudaDeviceSynchronize();
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s);
    for (int r = 0; r < reps; r++) fn();
    cudaEventRecord(e); cudaEventSynchronize(e);
    float ms; cudaEventElapsedTime(&ms, s, e);
    cudaEventDestroy(s); cudaEventDestroy(e);
    return ms / reps;
}

int main(void) {
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
    printf("GPU: %s\n\n=== Tasks 4-5-6: Kernel Fusion ===\n"
           "Y = ReLU(X @ W.T + b)  batch=%d in=%d out=%d\n\n",
           p.name, BATCH, IN_F, OUT_F);

    size_t sX = (size_t)BATCH * IN_F  * sizeof(float);
    size_t sW = (size_t)OUT_F * IN_F  * sizeof(float);
    size_t sb = (size_t)OUT_F         * sizeof(float);
    size_t sY = (size_t)BATCH * OUT_F * sizeof(float);

    float *hX = (float*)malloc(sX), *hW = (float*)malloc(sW);
    float *hb = (float*)malloc(sb);
    float *hY1= (float*)malloc(sY), *hY2= (float*)malloc(sY);

    for (size_t i = 0; i < sX/4; i++) hX[i] = (float)rand()/RAND_MAX - 0.5f;
    for (size_t i = 0; i < sW/4; i++) hW[i] = (float)rand()/RAND_MAX - 0.5f;
    for (size_t i = 0; i < sb/4; i++) hb[i] = (float)rand()/RAND_MAX - 0.5f;

    float *dX, *dW, *db, *dZ, *dY1, *dY2;
    cudaMalloc(&dX, sX); cudaMalloc(&dW, sW); cudaMalloc(&db, sb);
    cudaMalloc(&dZ, sY); cudaMalloc(&dY1, sY); cudaMalloc(&dY2, sY);
    cudaMemcpy(dX, hX, sX, cudaMemcpyHostToDevice);
    cudaMemcpy(dW, hW, sW, cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb, sb, cudaMemcpyHostToDevice);

    cublasHandle_t ch; cublasCreate(&ch);
    float alpha = 1.f, beta = 0.f;

    // ── Task 4 ────────────────────────────────────────────────
    dim3 blkB(16, 16), grdB((OUT_F+15)/16, (BATCH+15)/16);
    dim3 blkR(256),    grdR((BATCH*OUT_F+255)/256);

    auto sep = [&]() {
        cublasSgemm(ch, CUBLAS_OP_T, CUBLAS_OP_N,
                    OUT_F, BATCH, IN_F, &alpha, dW, IN_F, dX, IN_F, &beta, dZ, OUT_F);
        cudaMemcpy(dY1, dZ, sY, cudaMemcpyDeviceToDevice);
        add_bias<<<grdB, blkB>>>(dY1, db, BATCH, OUT_F);
        relu<<<grdR, blkR>>>(dY1, BATCH * OUT_F);
    };
    float ms_sep = time_fn(20, sep);
    printf("Task 4 (separate): %.3f ms   (3 kernels)\n", ms_sep);

    // capture final result for correctness check
    sep(); cudaDeviceSynchronize();
    cudaMemcpy(hY1, dY1, sY, cudaMemcpyDeviceToHost);

    // ── Task 5 ────────────────────────────────────────────────
    dim3 blkF(TILE, TILE), grdF((OUT_F+TILE-1)/TILE, (BATCH+TILE-1)/TILE);

    auto fused = [&]() {
        fused_linear_relu<<<grdF, blkF>>>(dX, dW, db, dY2, BATCH, OUT_F, IN_F);
    };
    float ms_fused = time_fn(20, fused);
    printf("Task 5 (fused):    %.3f ms   (1 kernel)\n", ms_fused);

    fused(); cudaDeviceSynchronize();
    cudaMemcpy(hY2, dY2, sY, cudaMemcpyDeviceToHost);

    // ── Task 6 ────────────────────────────────────────────────
    double maxErr = 0.0;
    for (int i = 0; i < BATCH * OUT_F; i++)
        if (fabs(hY1[i] - hY2[i]) > maxErr) maxErr = fabs(hY1[i] - hY2[i]);

    double hbm_saved = 2.0 * BATCH * OUT_F * sizeof(float) / 1e6; // Z written + read

    printf("\n=== Task 6: Fusion results ===\n");
    printf("Speedup:         %.2fx\n", ms_sep / ms_fused);
    printf("HBM saved:       %.1f MB  (intermediate Z never written)\n", hbm_saved);
    printf("Kernel launches: 3 → 1\n");
    printf("Correctness:     max_err=%.4f  %s\n",
           maxErr, maxErr < 0.1 ? "[OK]" : "[FAIL]");

    cublasDestroy(ch);
    cudaFree(dX); cudaFree(dW); cudaFree(db);
    cudaFree(dZ); cudaFree(dY1); cudaFree(dY2);
    free(hX); free(hW); free(hb); free(hY1); free(hY2);
    return 0;
}
