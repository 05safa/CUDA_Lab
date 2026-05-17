// streams.cu - Overlapping H->D copy, kernel, D->H copy with CUDA streams
// Compile: nvcc -o streams streams.cu && ./streams
// Profile: nsys profile --stats=true ./streams

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// ---------------------------------------------------------------------------
// Simple element-wise kernel: multiply every element by a scalar
// ---------------------------------------------------------------------------
__global__ void scale(float *data, float k, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        data[i] *= k;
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
    const int N_STREAMS = 4;
    const int N         = 1 << 22;              // 4 M floats total
    const int CHUNK     = N / N_STREAMS;        // elements per stream
    const int THREADS   = 256;
    const float SCALE_K = 2.0f;

    size_t total_bytes = N     * sizeof(float);
    size_t chunk_bytes = CHUNK * sizeof(float);

    // --- Pinned host memory (REQUIRED for async transfers) ---
    float *h_in, *h_out;
    CUDA_CHECK(cudaMallocHost(&h_in,  total_bytes));
    CUDA_CHECK(cudaMallocHost(&h_out, total_bytes));

    // Fill input
    for (int i = 0; i < N; i++)
        h_in[i] = (float)i;

    // --- Device buffers (one contiguous allocation, split by offset) ---
    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in,  total_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, total_bytes));

    // --- Create streams ---
    cudaStream_t streams[N_STREAMS];
    for (int s = 0; s < N_STREAMS; s++)
        CUDA_CHECK(cudaStreamCreate(&streams[s]));

    // -------------------------------------------------------------------
    // Issue all work asynchronously.
    // Within each stream the three ops are serialised (copy→kernel→copy).
    // Across streams the GPU overlaps them — PCIe transfers from different
    // streams can run concurrently with kernels from other streams.
    // -------------------------------------------------------------------
    for (int s = 0; s < N_STREAMS; s++) {
        int    offset = s * CHUNK;
        int    blocks = (CHUNK + THREADS - 1) / THREADS;

        // H -> D (async)
        CUDA_CHECK(cudaMemcpyAsync(d_in  + offset,
                                   h_in  + offset,
                                   chunk_bytes,
                                   cudaMemcpyHostToDevice,
                                   streams[s]));

        // Kernel (issued into the same stream — executes after H->D finishes)
        scale<<<blocks, THREADS, 0, streams[s]>>>(d_in + offset, SCALE_K, CHUNK);
        CUDA_CHECK(cudaGetLastError());

        // D -> H (async, executes after kernel finishes in this stream)
        CUDA_CHECK(cudaMemcpyAsync(h_out + offset,
                                   d_in  + offset,
                                   chunk_bytes,
                                   cudaMemcpyDeviceToHost,
                                   streams[s]));
    }

    // --- Wait for ALL streams to complete ---
    CUDA_CHECK(cudaDeviceSynchronize());

    // --- Verify result ---
    float max_err = 0.0f;
    for (int i = 0; i < N; i++) {
        float expected = h_in[i] * SCALE_K;
        float err      = fabsf(h_out[i] - expected);
        if (err > max_err) max_err = err;
    }

    printf("N         = %d elements across %d streams\n", N, N_STREAMS);
    printf("Scale     = %.1f\n", SCALE_K);
    printf("Max error = %.6e  (%s)\n",
           max_err, max_err < 1e-5f ? "PASS" : "FAIL");

    // --- Cleanup ---
    for (int s = 0; s < N_STREAMS; s++)
        CUDA_CHECK(cudaStreamDestroy(streams[s]));

    CUDA_CHECK(cudaFreeHost(h_in));
    CUDA_CHECK(cudaFreeHost(h_out));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));

    return 0;
}
