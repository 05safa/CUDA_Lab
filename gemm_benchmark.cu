#include <stdio.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>

#define M 4096
#define N 4096
#define K 4096

void check_cublas(cublasStatus_t status, const char *msg) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS error at %s: %d\n", msg, status);
        exit(1);
    }
}

float run_and_time(cublasHandle_t handle, int runs,
                   void (*fn)(cublasHandle_t, float*, __nv_bfloat16*, float*))
{
    // dummy args just for warmup signature — see actual bench functions below
    return 0;
}

// ─── fp32 GEMM (CUDA cores) ───────────────────────────────────────────────────

float bench_fp32(cublasHandle_t handle, float *d_A, float *d_B, float *d_C) {
    float alpha = 1.0f, beta = 0.0f;

    // Disable Tensor Cores
    cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH);

    // Warmup
    cublasSgemm(handle,
        CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
        &alpha, d_B, N, d_A, K,
        &beta,  d_C, N);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);

    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(start);
        cublasSgemm(handle,
            CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
            &alpha, d_B, N, d_A, K,
            &beta,  d_C, N);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms; cudaEventElapsedTime(&ms, start, stop);
        if (ms < best) best = ms;
    }

    cudaEventDestroy(start); cudaEventDestroy(stop);
    return best;
}

// ─── tf32 GEMM (Tensor Cores, fp32 interface) ─────────────────────────────────

float bench_tf32(cublasHandle_t handle, float *d_A, float *d_B, float *d_C) {
    float alpha = 1.0f, beta = 0.0f;

    // tf32 uses Tensor Cores but accepts fp32 input — H100 rounds internally
    cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH);

    // Warmup
    cublasSgemm(handle,
        CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
        &alpha, d_B, N, d_A, K,
        &beta,  d_C, N);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);

    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(start);
        cublasSgemm(handle,
            CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
            &alpha, d_B, N, d_A, K,
            &beta,  d_C, N);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms; cudaEventElapsedTime(&ms, start, stop);
        if (ms < best) best = ms;
    }

    cudaEventDestroy(start); cudaEventDestroy(stop);
    return best;
}

// ─── bf16 GEMM (Tensor Cores, full throughput) ────────────────────────────────

float bench_bf16(cublasHandle_t handle,
                 __nv_bfloat16 *d_A, __nv_bfloat16 *d_B, __nv_bfloat16 *d_C) {
    float alpha = 1.0f, beta = 0.0f;

    cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH);

    // Warmup
    cublasGemmEx(handle,
        CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
        &alpha,
        d_B, CUDA_R_16BF, N,
        d_A, CUDA_R_16BF, K,
        &beta,
        d_C, CUDA_R_16BF, N,
        CUDA_R_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);

    float best = 1e9f;
    for (int r = 0; r < 5; r++) {
        cudaEventRecord(start);
        cublasGemmEx(handle,
            CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
            &alpha,
            d_B, CUDA_R_16BF, N,
            d_A, CUDA_R_16BF, K,
            &beta,
            d_C, CUDA_R_16BF, N,
            CUDA_R_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms; cudaEventElapsedTime(&ms, start, stop);
        if (ms < best) best = ms;
    }

    cudaEventDestroy(start); cudaEventDestroy(stop);
    return best;
}

// ─── Main ─────────────────────────────────────────────────────────────────────

int main() {
    printf("=== GEMM Benchmark: fp32 vs tf32 vs bf16 ===\n");
    printf("Matrix size: %dx%d x %dx%d\n\n", M, K, K, N);

    size_t fp32_bytes = (size_t)M * K * sizeof(float);
    size_t bf16_bytes = (size_t)M * K * sizeof(__nv_bfloat16);

    // fp32 buffers
    float *d_A_fp32, *d_B_fp32, *d_C_fp32;
    cudaMalloc(&d_A_fp32, fp32_bytes);
    cudaMalloc(&d_B_fp32, fp32_bytes);
    cudaMalloc(&d_C_fp32, (size_t)M * N * sizeof(float));

    // Initialize fp32 with some values
    float *h_A = (float*)malloc(fp32_bytes);
    float *h_B = (float*)malloc(fp32_bytes);
    for (int i = 0; i < M * K; i++) h_A[i] = (float)i * 0.0001f;
    for (int i = 0; i < K * N; i++) h_B[i] = (float)i * 0.0001f;
    cudaMemcpy(d_A_fp32, h_A, fp32_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B_fp32, h_B, fp32_bytes, cudaMemcpyHostToDevice);

    // bf16 buffers
    __nv_bfloat16 *d_A_bf16, *d_B_bf16, *d_C_bf16;
    cudaMalloc(&d_A_bf16, bf16_bytes);
    cudaMalloc(&d_B_bf16, bf16_bytes);
    cudaMalloc(&d_C_bf16, (size_t)M * N * sizeof(__nv_bfloat16));

    // Convert fp32 → bf16 on host and upload
    __nv_bfloat16 *h_A_bf16 = (__nv_bfloat16*)malloc(bf16_bytes);
    __nv_bfloat16 *h_B_bf16 = (__nv_bfloat16*)malloc(bf16_bytes);
    for (int i = 0; i < M * K; i++) h_A_bf16[i] = __float2bfloat16(h_A[i]);
    for (int i = 0; i < K * N; i++) h_B_bf16[i] = __float2bfloat16(h_B[i]);
    cudaMemcpy(d_A_bf16, h_A_bf16, bf16_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B_bf16, h_B_bf16, bf16_bytes, cudaMemcpyHostToDevice);

    cublasHandle_t handle;
    cublasCreate(&handle);

    // Run benchmarks
    float ms_fp32 = bench_fp32(handle, d_A_fp32, d_B_fp32, d_C_fp32);
    float ms_tf32 = bench_tf32(handle, d_A_fp32, d_B_fp32, d_C_fp32);
    float ms_bf16 = bench_bf16(handle, d_A_bf16, d_B_bf16, d_C_bf16);

    double ops = 2.0 * M * N * K;

    printf("%-30s %8.2f ms  %8.1f TFLOPS\n",
           "fp32  (CUDA cores only):", ms_fp32, ops / (ms_fp32 * 1e-3) / 1e12);
    printf("%-30s %8.2f ms  %8.1f TFLOPS\n",
           "tf32  (Tensor Cores):", ms_tf32, ops / (ms_tf32 * 1e-3) / 1e12);
    printf("%-30s %8.2f ms  %8.1f TFLOPS\n",
           "bf16  (Tensor Cores):", ms_bf16, ops / (ms_bf16 * 1e-3) / 1e12);

    printf("\nSpeedup tf32 vs fp32: %.1fx\n", ms_fp32 / ms_tf32);
    printf("Speedup bf16 vs fp32: %.1fx\n", ms_fp32 / ms_bf16);

    cublasDestroy(handle);
    cudaFree(d_A_fp32); cudaFree(d_B_fp32); cudaFree(d_C_fp32);
    cudaFree(d_A_bf16); cudaFree(d_B_bf16); cudaFree(d_C_bf16);
    free(h_A); free(h_B); free(h_A_bf16); free(h_B_bf16);
    return 0;
}
