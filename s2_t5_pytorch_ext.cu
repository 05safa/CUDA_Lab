// s2_t5_pytorch_ext.cu
// A minimal PyTorch CUDA extension.
//
// Kernel: element-wise ReLU on a float32 tensor.
// This is intentionally simple so you can focus on
// HOW to wrap a kernel, not on the kernel itself.
//
// What you learn:
//   1. Write a plain CUDA kernel as usual.
//   2. Write a C++ launcher that accepts torch::Tensor.
//   3. Expose it to Python with PYBIND11_MODULE.
//   4. Call it from Python via load_inline.

#include <torch/extension.h>   // includes pybind11 + ATen
#include <cuda_runtime.h>

// ── 1. The CUDA kernel ────────────────────────────────────────
// Nothing special here — exactly like any other kernel.
__global__ void relu_kernel(float *x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && x[i] < 0.f)
        x[i] = 0.f;
}

// ── 2. C++ launcher called from Python ───────────────────────
// torch::Tensor is PyTorch's tensor type.
// .data_ptr<float>() gives a raw float* to the GPU data.
torch::Tensor relu_cuda(torch::Tensor x) {
    // Basic checks
    TORCH_CHECK(x.is_cuda(),   "x must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32");

    int n = x.numel();           // total number of elements
    int block = 256;
    int grid  = (n + block - 1) / block;

    // Launch kernel — operates in-place on x's GPU memory
    relu_kernel<<<grid, block>>>(x.data_ptr<float>(), n);

    return x;   // return the same tensor (in-place)
}

// ── 3. Expose to Python ───────────────────────────────────────
// TORCH_EXTENSION_NAME is set by load_inline to the module name.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("relu_cuda", &relu_cuda, "In-place ReLU (CUDA)");
}
