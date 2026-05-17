#include <stdio.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

int main() {
    int n = 5;
    float h_x[] = {1, 2, 3, 4, 5};
    float h_y[] = {1, 1, 1, 1, 1};

    float *d_x, *d_y;
    cudaMalloc(&d_x, n * sizeof(float));
    cudaMalloc(&d_y, n * sizeof(float));
    cudaMemcpy(d_x, h_x, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, h_y, n * sizeof(float), cudaMemcpyHostToDevice);

    cublasHandle_t handle;
    cublasCreate(&handle);

    float result;
    cublasSdot(handle, n, d_x, 1, d_y, 1, &result);
    //                        ^       ^    ^
    //                       incx   incy  output on HOST

    printf("dot = %.0f\n", result);
    // → 1*1 + 2*1 + 3*1 + 4*1 + 5*1 = 15

    cublasDestroy(handle);
    cudaFree(d_x);
    cudaFree(d_y);
}