# CUDA and CUTLASS kernels

## Prerequisites

1. **CUDA Toolkit 12.x**
   ```bash
   export CUDA_PATH=/usr/local/cuda
   ```

2. **CUTLASS** (NVIDIA's CUDA Templates for Linear Algebra Subroutines), included as a git submodule:
   ```bash
   # from the repository root
   git submodule update --init
   ```

3. **Optional: CUTLASS library build**. The FP8/FP4 paths that use CUTLASS library dispatch look for a CUTLASS build in `kernels/cuda/cutlass/build`. To point them somewhere else, set:
   ```bash
   export CUTLASS_BUILD_PATH=/path/to/cutlass/build
   ```

## Build behaviour

`kernels/build.rs` does the following:
- If `CUDA_PATH` isn't set, it skips CUDA kernel compilation and prints a warning.
- If `kernels/cuda/cutlass` is present, it compiles the CUTLASS GEMM kernels.
- It links the CUTLASS library when `$CUTLASS_BUILD_PATH/tools/library` exists.

## GPU architectures

The kernels are compiled for:
- `sm_80`: Ampere (A100, RTX 30-series)
- `sm_90`: Hopper (H100)
- `sm_120`: Blackwell consumer (RTX 50-series)
- `compute_120` PTX, so newer GPUs can JIT-compile

To change the targets, edit the `-gencode` flags in `kernels/build.rs`.

## Building

```bash
cargo build --release --features cuda      # CUDA kernels
cargo build --release --features cutlass   # plus CUTLASS GEMMs
cargo test --features cutlass
```
