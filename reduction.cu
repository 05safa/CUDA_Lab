// reduction.cu - Parallel sum reduction using shared memory
// Compile: nvcc -o reduction reduction.cu && ./reduction

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// ---------------------------------------------------------------------------
// Kernel: each block reduces its chunk into a single value in d_out
// ---------------------------------------------------------------------------
__global__ void reduce_sum(float *in, float *out, int n) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    // Load one element per thread; pad with 0 if out of range
    sdata[tid] = (gid < n) ? in[gid] : 0.0f;
    __syncthreads();

    // Tree reduction: halve active threads each step
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s)
            sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    // Thread 0 writes the block's partial sum
    if (tid == 0)
        out[blockIdx.x] = sdata[0];
}

// ---------------------------------------------------------------------------
// Helper: check CUDA errors
// ---------------------------------------------------------------------------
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
    const int N       = 1 << 20;   // 1 M elements
    const int THREADS = 256;
    const int BLOCKS  = (N + THREADS - 1) / THREADS;

    size_t bytes = N * sizeof(float);

    // --- Host allocation and initialisation ---
    float *h_in  = (float *)malloc(bytes);
    float *h_out = (float *)malloc(BLOCKS * sizeof(float));

    float cpu_sum = 0.0f;
    for (int i = 0; i < N; i++) {
        h_in[i]  = 1.0f;          // fill with 1s → expected sum == N
        cpu_sum += h_in[i];
    }

    // --- Device allocation ---
    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in,  bytes));
    CUDA_CHECK(cudaMalloc(&d_out, BLOCKS * sizeof(float)));

    // --- Copy input to device ---
    CUDA_CHECK(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));

    // --- Launch kernel (3rd arg = dynamic shared memory in bytes) ---
    reduce_sum<<<BLOCKS, THREADS, THREADS * sizeof(float)>>>(d_in, d_out, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // --- Copy partial sums back and finish on CPU ---
    CUDA_CHECK(cudaMemcpy(h_out, d_out, BLOCKS * sizeof(float),
                          cudaMemcpyDeviceToHost));

    float gpu_sum = 0.0f;
    for (int i = 0; i < BLOCKS; i++)
        gpu_sum += h_out[i];

    printf("N         = %d\n", N);
    printf("CPU sum   = %.0f\n", cpu_sum);
    printf("GPU sum   = %.0f\n", gpu_sum);
    printf("Max error = %.6e\n", fabsf(gpu_sum - cpu_sum));

    // --- Cleanup ---
    free(h_in);
    free(h_out);
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));

    return 0;
}
