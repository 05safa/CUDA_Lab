#!/usr/bin/env python3
"""
Session 2 — Task 5: PyTorch CUDA Extension
===========================================
Shows step-by-step how to wrap a CUDA kernel as a PyTorch op.

Run inside the pod:
    pip install torch --index-url https://download.pytorch.org/whl/cu124
    python /work/s2_t5_pytorch_ext_bind.py
"""

import torch
from torch.utils.cpp_extension import load_inline
import os

# ── Step 1: read the .cu source ───────────────────────────────
# load_inline compiles it with nvcc and loads the .so at runtime.
print("Step 1: Compiling CUDA extension ...")

with open("/work/s2_t5_pytorch_ext.cu") as f:
    cuda_src = f.read()

ext = load_inline(
    name="my_relu",
    cpp_sources="",          # no separate .cpp needed
    cuda_sources=cuda_src,
    functions=["relu_cuda"],
    extra_cuda_cflags=["-O3", "-arch=sm_90"],
    build_directory="/work/output/ext_build",
    verbose=True,            # set False to suppress compile log
)
print("Done.\n")

# ── Step 2: call the custom op ────────────────────────────────
print("Step 2: Call ext.relu_cuda() ...")

x = torch.tensor([-3.0, -1.0, 0.0, 1.0, 2.0], device="cuda")
print(f"  Input:  {x.tolist()}")

ext.relu_cuda(x)            # in-place, modifies x on the GPU
print(f"  Output: {x.tolist()}")

expected = [0.0, 0.0, 0.0, 1.0, 2.0]
assert x.tolist() == expected, f"Mismatch: {x.tolist()} != {expected}"
print("  Correctness: [OK]\n")

# ── Step 3: verify against torch.nn.functional.relu ──────────
print("Step 3: Compare with torch.nn.functional.relu ...")

import torch.nn.functional as F

x2 = torch.randn(1024, 1024, device="cuda")
ref = F.relu(x2.clone())
ext.relu_cuda(x2)

max_err = (x2 - ref).abs().max().item()
print(f"  max error vs F.relu: {max_err:.2e}  {'[OK]' if max_err == 0 else '[FAIL]'}\n")

# ── Step 4: benchmark ──────────────────────────────────────────
print("Step 4: Benchmark on 4096x4096 tensor ...")

N = 4096 * 4096
x3 = torch.randn(N, device="cuda")

# warm-up
for _ in range(5):
    ext.relu_cuda(x3)
torch.cuda.synchronize()

import time
REPS = 100
t0 = time.perf_counter()
for _ in range(REPS):
    ext.relu_cuda(x3)
torch.cuda.synchronize()
ms = (time.perf_counter() - t0) * 1000 / REPS

# BW: 2 accesses (read + write) x N x 4 bytes
bw = (2 * N * 4) / 1e9 / (ms / 1e3)
print(f"  {ms:.3f} ms   {bw:.1f} GB/s\n")

# ── Step 5: use inside nn.Module ──────────────────────────────
print("Step 5: Use inside nn.Module ...")

class MyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(768, 3072)

    def forward(self, x):
        z = self.linear(x)    # standard PyTorch linear
        ext.relu_cuda(z)      # our custom CUDA ReLU (in-place)
        return z

model = MyModel().cuda()
inp   = torch.randn(32, 768, device="cuda")
out   = model(inp)
print(f"  Input shape:  {inp.shape}")
print(f"  Output shape: {out.shape}")
print(f"  All outputs >= 0: {(out >= 0).all().item()}")
print("  [OK]\n")

os.makedirs("/work/output", exist_ok=True)
import json
with open("/work/output/pytorch_ext_results.json", "w") as f:
    json.dump({
        "correctness_vs_F_relu": float(max_err),
        "benchmark_ms": round(ms, 4),
        "benchmark_bw_gbs": round(bw, 2),
    }, f, indent=2)
print("Results written to /work/output/pytorch_ext_results.json")
