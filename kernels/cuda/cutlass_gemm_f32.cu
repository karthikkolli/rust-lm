#include "cutlass/gemm/device/gemm.h"
#include "cutlass/util/host_tensor.h"
#include "cutlass/gemm/gemm.h"

// ============================================================================
// Dual-Kernel Strategy for FP32 GEMM
// ============================================================================
// Small kernel: Optimized for matrices < 2048 (low overhead, better cache)
// Large kernel: Optimized for LLM attention blocks >= 2048 (high throughput)

// Small matrix kernel (< 2048)
// - Smaller tiles (64×64) for lower overhead
// - Sm50 for broad compatibility
// - Best for: batch operations, embeddings, small attention
using GemmF32_Small = cutlass::gemm::device::Gemm<
    float,                                     // ElementA
    cutlass::layout::RowMajor,                 // LayoutA
    float,                                     // ElementB
    cutlass::layout::RowMajor,                 // LayoutB
    float,                                     // ElementC
    cutlass::layout::RowMajor,                 // LayoutC
    float,                                     // ElementAccumulator
    cutlass::arch::OpClassSimt,                // SIMT (CUDA cores)
    cutlass::arch::Sm50,                       // Maxwell for compatibility
    cutlass::gemm::GemmShape<64, 64, 8>,       // Small tiles
    cutlass::gemm::GemmShape<32, 32, 8>,       // Warp shape
    cutlass::gemm::GemmShape<1, 1, 1>,         // Instruction shape
    cutlass::epilogue::thread::LinearCombination<float, 1, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    2                                          // Stages
>;

// Large matrix kernel (>= 2048)
// - Larger tiles (128×128) for better GPU saturation
// - Sm80 for modern architectures (Ampere+)
// - Best for: LLM attention, large FFN layers
using GemmF32_Large = cutlass::gemm::device::Gemm<
    float,                                     // ElementA
    cutlass::layout::RowMajor,                 // LayoutA
    float,                                     // ElementB
    cutlass::layout::RowMajor,                 // LayoutB
    float,                                     // ElementC
    cutlass::layout::RowMajor,                 // LayoutC
    float,                                     // ElementAccumulator
    cutlass::arch::OpClassSimt,                // SIMT (CUDA cores)
    cutlass::arch::Sm80,                       // Ampere+ optimization
    cutlass::gemm::GemmShape<128, 128, 16>,    // Larger tiles
    cutlass::gemm::GemmShape<64, 64, 16>,      // Larger warp
    cutlass::gemm::GemmShape<1, 1, 1>,         // Instruction shape
    cutlass::epilogue::thread::LinearCombination<float, 1, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    4                                          // More stages
>;

extern "C" {

/// Compute C = alpha * A @ B + beta * C (Small matrix kernel)
/// Optimized for matrices < 2048
int cutlass_gemm_f32_small(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    float alpha,
    float beta,
    cudaStream_t stream
) {
    typename GemmF32_Small::Arguments args{
        {M, N, K},
        {A, K},
        {B, N},
        {C, N},
        {C, N},
        {alpha, beta}
    };

    GemmF32_Small gemm_op;
    size_t workspace_size = gemm_op.get_workspace_size(args);
    void* workspace = nullptr;

    if (workspace_size > 0) {
        cudaError_t alloc_result = cudaMalloc(&workspace, workspace_size);
        if (alloc_result != cudaSuccess) {
            return -1;
        }
    }

    cutlass::Status status = gemm_op(args, workspace, stream);

    if (workspace != nullptr) {
        cudaFree(workspace);
    }

    cudaError_t cuda_error = cudaGetLastError();
    if (cuda_error != cudaSuccess) {
        return -1;
    }

    return status == cutlass::Status::kSuccess ? 0 : -1;
}

/// Compute C = alpha * A @ B + beta * C (Large matrix kernel)
/// Optimized for matrices >= 2048 (LLM attention blocks)
int cutlass_gemm_f32_large(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    float alpha,
    float beta,
    cudaStream_t stream
) {
    typename GemmF32_Large::Arguments args{
        {M, N, K},
        {A, K},
        {B, N},
        {C, N},
        {C, N},
        {alpha, beta}
    };

    GemmF32_Large gemm_op;
    size_t workspace_size = gemm_op.get_workspace_size(args);
    void* workspace = nullptr;

    if (workspace_size > 0) {
        cudaError_t alloc_result = cudaMalloc(&workspace, workspace_size);
        if (alloc_result != cudaSuccess) {
            return -1;
        }
    }

    cutlass::Status status = gemm_op(args, workspace, stream);

    if (workspace != nullptr) {
        cudaFree(workspace);
    }

    cudaError_t cuda_error = cudaGetLastError();
    if (cuda_error != cudaSuccess) {
        return -1;
    }

    return status == cutlass::Status::kSuccess ? 0 : -1;
}

/// Compute C = alpha * A @ B + beta * C (Auto-dispatch)
/// Automatically selects small or large kernel based on matrix size
///
/// # Dispatch Strategy
/// - M or N < 2048: Use small kernel (64×64 tiles, Sm50)
/// - M and N >= 2048: Use large kernel (128×128 tiles, Sm80)
///
/// # Arguments
/// * A: [M, K] row-major matrix
/// * B: [K, N] row-major matrix
/// * C: [M, N] row-major matrix (input/output)
/// * M, N, K: matrix dimensions
/// * alpha, beta: scaling factors
/// * stream: CUDA stream (0 for default stream)
///
/// # Returns
/// 0 on success, -1 on error
int cutlass_gemm_f32(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    float alpha,
    float beta,
    cudaStream_t stream
) {
    // Dispatch to appropriate kernel based on matrix size
    // Threshold at 2048 balances small-matrix overhead vs large-matrix throughput
    if (M < 2048 || N < 2048) {
        return cutlass_gemm_f32_small(A, B, C, M, N, K, alpha, beta, stream);
    } else {
        return cutlass_gemm_f32_large(A, B, C, M, N, K, alpha, beta, stream);
    }
}

/// Query whether CUTLASS GEMM can run with given dimensions
int cutlass_gemm_f32_can_implement(int M, int N, int K) {
    // Check both kernels (if either can run, we can handle it)
    typename GemmF32_Small::Arguments args_small{
        {M, N, K},
        {nullptr, K},
        {nullptr, N},
        {nullptr, N},
        {nullptr, N},
        {1.0f, 0.0f}
    };

    GemmF32_Small gemm_small;
    if (gemm_small.can_implement(args_small) == cutlass::Status::kSuccess) {
        return 1;
    }

    typename GemmF32_Large::Arguments args_large{
        {M, N, K},
        {nullptr, K},
        {nullptr, N},
        {nullptr, N},
        {nullptr, N},
        {1.0f, 0.0f}
    };

    GemmF32_Large gemm_large;
    return gemm_large.can_implement(args_large) == cutlass::Status::kSuccess ? 1 : 0;
}

} // extern "C"
