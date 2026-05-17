// hello_world.cu
// Test that nvcc, the GPU, and run.sh all work correctly.
// Run with: ./run.sh hello_world.cu

#include <cuda_runtime.h>
#include <stdio.h>

__global__ void hello(int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        printf("  I am %d Hello from thread %d (block %d)\n", i, threadIdx.x, blockIdx.x);
}

int main(void) {
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0);
    printf("GPU: %s\n", p.name);
    printf("SMs: %d\n\n", p.multiProcessorCount);

    hello<<<2, 4>>>(8);
    cudaDeviceSynchronize();

    printf("\nDone.\n");
    return 0;
}
