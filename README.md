# rust-lm

A minimal deep learning library in Rust, inspired by [tinygrad](https://github.com/tinygrad/tinygrad).

rust-lm provides building blocks rather than a full framework: tensors, kernels, quantization, autograd, and a small set of neural network primitives that you compose for your own model and hardware.

## Features

- **Tensors**: N-dimensional arrays over a unified byte storage, with strided zero-copy views, broadcasting, and copy-on-write with version tracking.
- **Data types**: FP32, FP16, BF16, FP8 (E4M3/E5M2), FP4 (E2M1), and integer types, with bit-level packing.
- **CPU backend**: AVX2 SIMD and Rayon parallelism, with optional BLAS for matmul.
- **CUDA backend**: Custom kernels for element-wise, reduction, activation, scatter/gather, and top-k ops. GEMM runs through CUTLASS (FP32/FP8/FP4) and cuBLAS (FP16/BF16).
- **Autograd**: Reverse-mode automatic differentiation, plus `NoGradGuard` for inference.
- **Quantization**: AbsMax, MinMax, and NF4 scaling at per-tensor, per-channel, or per-block granularity.
- **NN layers**: `Linear`, `Embedding`, `RMSNorm`, `ReLU`, `GELU`, `SiLU`, `SwiGLU`, `Softmax`, `Sequential`.
- **Losses**: MSE, NLL, cross-entropy, BCE.
- **Optimizers**: SGD, Adam, AdamW.

For how the indexing and masking ops line up with PyTorch, see [PYTORCH_COMPARISON.md](PYTORCH_COMPARISON.md).

## Layout

```
src/            core library (tensor, storage, dtype, autograd, nn, ops, backends)
kernels/        rust-lm-kernels crate: CUDA/CUTLASS kernels and their Rust bindings
  cuda/cutlass  CUTLASS, as a git submodule
examples/       runnable demos
tests/          integration tests
benches/        Criterion benchmarks
```

## Getting started

### Prerequisites

- Rust with edition 2024 support (1.85 or newer)
- OpenBLAS. `.cargo/config.toml` links it from `/usr/lib64`, so edit that path if your system keeps it elsewhere.
- For GPU builds: CUDA Toolkit 12.x, with `CUDA_PATH` set (for example `/usr/local/cuda`)

### Clone

```bash
git clone <repo-url> rust-lm
cd rust-lm
git submodule update --init   # only needed for the cutlass feature
```

### Build and test

```bash
# CPU only (default)
cargo build --release
cargo test

# CUDA kernels
cargo build --release --features cuda

# CUDA plus CUTLASS GEMMs
cargo build --release --features cutlass
```

| Feature   | What it enables                                          |
|-----------|----------------------------------------------------------|
| `cpu`     | CPU backend (default)                                    |
| `cuda`    | CUDA backend and the `rust-lm-kernels` crate             |
| `cutlass` | CUTLASS GEMM kernels (implies `cuda`)                    |
| `blas`    | BLAS `sgemm` for CPU matmul                              |
| `candle`  | Optional interop with `candle-core` / `candle-nn`        |

CUDA kernels are compiled for `sm_80` (Ampere), `sm_90` (Hopper), and `sm_120` (Blackwell consumer), plus PTX for newer GPUs. See `kernels/build.rs` and [kernels/cuda/README.md](kernels/cuda/README.md).

### Examples

```bash
cargo run --release --example autograd_demo
cargo run --release --example modern_activations_demo
cargo run --release --example quantization_scaling
cargo run --release --example conversions                          # add --features cuda for GPU paths
cargo run --release --example benchmark_memory_types --features cuda
cargo run --release --example quantized_inference_demo --features cutlass
```

### Benchmarks

```bash
cargo bench
```

## License

MIT. See [LICENSE](LICENSE).
