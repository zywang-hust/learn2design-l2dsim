#!/usr/bin/env bash
# Build both fused CUDA XLA FFI libraries (l2dsim/fused/libl2dsig.so and l2dsim/fused_aux/libl2daux.so).
#
# Environment overrides:
#   PY           Python executable with JAX installed (default: python3)
#   NVCC         Path to nvcc (default: nvcc on PATH or /usr/local/cuda/bin/nvcc)
#   CUDA_GENCODE nvcc -gencode flags (default: sm_90 + sm_100; e.g. "-gencode arch=compute_80,code=sm_80" for A100)
#   NVFLAGS      Extra nvcc flags
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
echo "==> Building l2dsim/fused/libl2dsig.so"
"$ROOT/l2dsim/fused/build.sh"
echo "==> Building l2dsim/fused_aux/libl2daux.so"
"$ROOT/l2dsim/fused_aux/build.sh"
echo "==> Done."
