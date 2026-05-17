#include <stdio.h>
#include <cuda_runtime.h>

#define N_CHUNKS    8
#define CHUNK_SIZE  (1 << 22)   // 4M floats = 16 MB per chunk
#define TOTAL_SIZE  (N_CHUNKS * CHUNK_SIZE)
#define N_STREAMS   N_CHUNKS

// Simple kernel: scale + offset
__global__ void process(float *in, float *out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = in[idx];
        // Artificial work: simulate some compute
        for (int i = 0; i < 20; i++)
            val = val * 1.0001f + 0.0001f;
        out[idx] = val;
    }
}

// ─── Helper ───────────────────────────────────────────────────────────────────

void check(cudaError_t err, const char *msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(err));
        exit(1);
    }
}

float elapsed_ms(cudaEvent_t start, cudaEvent_t stop) {
    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    return ms;
}

// ─── No streams (sequential) ──────────────────────────────────────────────────

float bench_no_streams(float *h_in, float *h_out, float *d_in, float *d_out) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    dim3 block(256);
    dim3 grid((CHUNK_SIZE + 255) / 256);

    cudaEventRecord(start);

    for (int i = 0; i < N_CHUNKS; i++) {
        size_t offset = (size_t)i * CHUNK_SIZE;
        size_t bytes  = CHUNK_SIZE * sizeof(float);

        // Fully sequential: copy → kernel → copy
        cudaMemcpy(d_in, h_in + offset, bytes, cudaMemcpyHostToDevice);
        process<<<grid, block>>>(d_in, d_out, CHUNK_SIZE);
        cudaMemcpy(h_out + offset, d_out, bytes, cudaMemcpyDeviceToHost);
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = elapsed_ms(start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms;
}

// ─── With streams (pipelined) ─────────────────────────────────────────────────

float bench_with_streams(float *h_in, float *h_out, float *d_in[], float *d_out[]) {
    cudaStream_t streams[N_STREAMS];
    for (int i = 0; i < N_STREAMS; i++)
        cudaStreamCreate(&streams[i]);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    dim3 block(256);
    dim3 grid((CHUNK_SIZE + 255) / 256);

    cudaEventRecord(start);

    // Separate loops → kernels from different streams can overlap
    for (int i = 0; i < N_CHUNKS; i++) {
        size_t offset = (size_t)i * CHUNK_SIZE;
        cudaMemcpyAsync(d_in[i], h_in + offset,
                        CHUNK_SIZE * sizeof(float),
                        cudaMemcpyHostToDevice, streams[i]);
    }
    for (int i = 0; i < N_CHUNKS; i++) {
        process<<<grid, block, 0, streams[i]>>>(d_in[i], d_out[i], CHUNK_SIZE);
    }
    for (int i = 0; i < N_CHUNKS; i++) {
        size_t offset = (size_t)i * CHUNK_SIZE;
        cudaMemcpyAsync(h_out + offset, d_out[i],
                        CHUNK_SIZE * sizeof(float),
                        cudaMemcpyDeviceToHost, streams[i]);
    }

    cudaEventRecord(stop);
    cudaDeviceSynchronize();
    cudaEventSynchronize(stop);

    float ms = elapsed_ms(start, stop);

    for (int i = 0; i < N_STREAMS; i++)
        cudaStreamDestroy(streams[i]);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms;
}

// ─── Main ─────────────────────────────────────────────────────────────────────

int main() {
    size_t total_bytes = (size_t)TOTAL_SIZE * sizeof(float);
    size_t chunk_bytes = (size_t)CHUNK_SIZE * sizeof(float);

    printf("=== CUDA Streams Benchmark ===\n");
    printf("Chunks: %d x %.0f MB = %.0f MB total\n\n",
           N_CHUNKS,
           chunk_bytes / 1e6,
           total_bytes / 1e6);

    // Pinned host memory (required for async transfers to overlap)
    float *h_in, *h_out_seq, *h_out_str;
    check(cudaMallocHost(&h_in,      total_bytes), "h_in");
    check(cudaMallocHost(&h_out_seq, total_bytes), "h_out_seq");
    check(cudaMallocHost(&h_out_str, total_bytes), "h_out_str");

    for (size_t i = 0; i < TOTAL_SIZE; i++) h_in[i] = (float)i * 0.001f;

    // Device buffers — single pair for no-stream version
    float *d_in_single, *d_out_single;
    check(cudaMalloc(&d_in_single,  chunk_bytes), "d_in_single");
    check(cudaMalloc(&d_out_single, chunk_bytes), "d_out_single");

    // Per-stream device buffers
    float *d_in[N_STREAMS], *d_out[N_STREAMS];
    for (int i = 0; i < N_STREAMS; i++) {
        check(cudaMalloc(&d_in[i],  chunk_bytes), "d_in[i]");
        check(cudaMalloc(&d_out[i], chunk_bytes), "d_out[i]");
    }

    // Warmup
    float *tmp; cudaMalloc(&tmp, chunk_bytes);
    process<<<(CHUNK_SIZE+255)/256, 256>>>(d_in_single, tmp, CHUNK_SIZE);
    cudaDeviceSynchronize();
    cudaFree(tmp);

    // Benchmark — run 3 times each, take best
    float best_seq = 1e9f, best_str = 1e9f;
    for (int r = 0; r < 3; r++) {
        float t;
        t = bench_no_streams(h_in, h_out_seq, d_in_single, d_out_single);
        if (t < best_seq) best_seq = t;
        t = bench_with_streams(h_in, h_out_str, d_in, d_out);
        if (t < best_str) best_str = t;
    }

    printf("No streams (sequential):  %8.2f ms\n", best_seq);
    printf("With streams (pipelined): %8.2f ms\n", best_str);
    printf("Speedup:                  %8.2fx\n\n", best_seq / best_str);

    // Verify results match
    int mismatch = 0;
    for (size_t i = 0; i < TOTAL_SIZE; i++) {
        if (fabsf(h_out_seq[i] - h_out_str[i]) > 1e-3f) { mismatch++; }
    }
    printf("Result check: %s\n", mismatch == 0 ? "PASS" : "FAIL (mismatch)");

    // Cleanup
    cudaFreeHost(h_in); cudaFreeHost(h_out_seq); cudaFreeHost(h_out_str);
    cudaFree(d_in_single); cudaFree(d_out_single);
    for (int i = 0; i < N_STREAMS; i++) { cudaFree(d_in[i]); cudaFree(d_out[i]); }

    return 0;
}
