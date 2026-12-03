// cuBLAS GEMM wrappers for FP16, BF16, FP8, and FP4
// Provides simple FFI interface for Rust

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

extern "C" {

// ========== FP16 GEMM (cublasGemmEx) ==========

/// Compute C = alpha * A @ B + beta * C using cuBLAS FP16
/// A: [M x K] Row Major
/// B: [K x N] Row Major
/// C: [M x N] Row Major
int cublas_gemm_fp16(
    const void* A,
    const void* B,
    void* C,
    int M,
    int N,
    int K,
    float alpha,
    float beta,
    cudaStream_t stream
) {
    cublasHandle_t handle;
    cublasStatus_t status;

    // Create cuBLAS handle
    status = cublasCreate(&handle);
    if (status != CUBLAS_STATUS_SUCCESS) {
        return static_cast<int>(status);
    }

    // Set stream
    status = cublasSetStream(handle, stream);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(handle);
        return static_cast<int>(status);
    }

    // cuBLAS expects Column Major, but we have Row Major
    // For Row Major A @ B = C, we compute: B^T @ A^T = C^T in column major
    // So we swap A and B, and swap M and N
    status = cublasGemmEx(
        handle,
        CUBLAS_OP_N,  // B is not transposed (but treated as column major)
        CUBLAS_OP_N,  // A is not transposed (but treated as column major)
        N,            // Number of rows of B^T (and C^T)
        M,            // Number of columns of A^T (and C^T)
        K,            // Number of columns of B^T and rows of A^T
        &alpha,
        B,            // B comes first (N x K in column major view)
        CUDA_R_16F,   // FP16
        N,            // Leading dimension of B (N in column major)
        A,            // A comes second (K x M in column major view)
        CUDA_R_16F,   // FP16
        K,            // Leading dimension of A (K in column major)
        &beta,
        C,            // C (N x M in column major view)
        CUDA_R_16F,   // FP16
        N,            // Leading dimension of C (N in column major)
        CUBLAS_COMPUTE_32F,  // FP32 accumulation (like BF16)
        CUBLAS_GEMM_DEFAULT_TENSOR_OP  // Use Tensor Cores
    );

    cublasDestroy(handle);
    return (status == CUBLAS_STATUS_SUCCESS) ? 0 : static_cast<int>(status);
}

// ========== BF16 GEMM (cublasGemmEx) ==========

/// Compute C = alpha * A @ B + beta * C using cuBLAS BF16
/// A: [M x K] Row Major
/// B: [K x N] Row Major
/// C: [M x N] Row Major
int cublas_gemm_bf16(
    const void* A,
    const void* B,
    void* C,
    int M,
    int N,
    int K,
    float alpha,
    float beta,
    cudaStream_t stream
) {
    cublasHandle_t handle;
    cublasStatus_t status;

    status = cublasCreate(&handle);
    if (status != CUBLAS_STATUS_SUCCESS) {
        return static_cast<int>(status);
    }

    status = cublasSetStream(handle, stream);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(handle);
        return static_cast<int>(status);
    }

    // Same row-to-column major conversion as FP16
    status = cublasGemmEx(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, N,  // BF16
        A, CUDA_R_16BF, K,  // BF16
        &beta,
        C, CUDA_R_16BF, N,  // BF16
        CUBLAS_COMPUTE_32F,  // FP32 accumulation
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );

    cublasDestroy(handle);
    return (status == CUBLAS_STATUS_SUCCESS) ? 0 : static_cast<int>(status);
}

// ========== FP8 E4M3 GEMM (cublasLt with Per-Tensor FP32 Scaling) ==========

/// Compute C = alpha * (scale_a * A) @ (scale_b * B) + beta * C using cuBLAS FP8 E4M3
/// A: [M x K] Row Major, FP8 E4M3
/// B: [K x N] Row Major, FP8 E4M3
/// C: [M x N] Row Major, FP16 (accumulation output)
/// scale_a, scale_b: FP32 per-tensor scale factors on device (single value per matrix)
/// Uses standard FP8 scaling (like Transformer Engine), not MXFP8 block scaling
/// Compatible with: RTX 5090, H100, B100/B200 (all Blackwell/Hopper/Ada GPUs with FP8)
int cublas_gemm_fp8_e4m3(
    const void* A,
    const void* B,
    void* C,
    int M,
    int N,
    int K,
    float alpha,
    float beta,
    const void* d_scale_a,  // Device pointer to FP32 scale factor for A (single value)
    const void* d_scale_b,  // Device pointer to FP32 scale factor for B (single value)
    cudaStream_t stream
) {
    cublasLtHandle_t ltHandle;
    cublasStatus_t status;

    // Create cublasLt handle
    status = cublasLtCreate(&ltHandle);
    if (status != CUBLAS_STATUS_SUCCESS) {
        return static_cast<int>(status);
    }

    // Create operation descriptor (FP32 compute)
    cublasLtMatmulDesc_t operationDesc;
    status = cublasLtMatmulDescCreate(&operationDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasLtDestroy(ltHandle);
        return static_cast<int>(status);
    }

    // Set transpose mode (none - we'll handle row-major via layout)
    cublasOperation_t transa = CUBLAS_OP_N;
    cublasOperation_t transb = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
    cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb));

    // Don't use FAST_ACCUM for now - Transformer Engine uses it conditionally
    // int fastAccuMode = 0;
    // cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_FAST_ACCUM,
    //                                 &fastAccuMode, sizeof(fastAccuMode));

    // Set scale factor pointers for per-tensor FP32 scaling
    // For pointer attributes, pass the address of the pointer
    cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                    &d_scale_a, sizeof(void*));
    cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                    &d_scale_b, sizeof(void*));

    // Create matrix layout descriptors
    // For row-major A[M,K]: We treat as column-major with order [K,M] and lda=K
    cublasLtMatrixLayout_t Adesc, Bdesc, Cdesc;

    // A: Row-major [M x K] -> Column-major [K x M] with lda=K
    status = cublasLtMatrixLayoutCreate(&Adesc, CUDA_R_8F_E4M3, K, M, K);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulDescDestroy(operationDesc);
        cublasLtDestroy(ltHandle);
        return static_cast<int>(status);
    }

    // B: Row-major [K x N] -> Column-major [N x K] with ldb=N
    status = cublasLtMatrixLayoutCreate(&Bdesc, CUDA_R_8F_E4M3, N, K, N);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatrixLayoutDestroy(Adesc);
        cublasLtMatmulDescDestroy(operationDesc);
        cublasLtDestroy(ltHandle);
        return static_cast<int>(status);
    }

    // C: Row-major [M x N] -> Column-major [N x M] with ldc=N
    status = cublasLtMatrixLayoutCreate(&Cdesc, CUDA_R_16F, N, M, N);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatrixLayoutDestroy(Bdesc);
        cublasLtMatrixLayoutDestroy(Adesc);
        cublasLtMatmulDescDestroy(operationDesc);
        cublasLtDestroy(ltHandle);
        return static_cast<int>(status);
    }

    // Get algorithm heuristic
    cublasLtMatmulPreference_t preference;
    status = cublasLtMatmulPreferenceCreate(&preference);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatrixLayoutDestroy(Cdesc);
        cublasLtMatrixLayoutDestroy(Bdesc);
        cublasLtMatrixLayoutDestroy(Adesc);
        cublasLtMatmulDescDestroy(operationDesc);
        cublasLtDestroy(ltHandle);
        printf("cuBLASLt FP8 E4M3: PreferenceCreate failed with status %d\n", static_cast<int>(status));
        return static_cast<int>(status);
    }

    cublasLtMatmulHeuristicResult_t heuristicResult = {};
    int returnedResults = 0;
    status = cublasLtMatmulAlgoGetHeuristic(ltHandle, operationDesc, Bdesc, Adesc, Cdesc, Cdesc,
                                             preference, 1, &heuristicResult, &returnedResults);
    if (status != CUBLAS_STATUS_SUCCESS || returnedResults == 0) {
        cublasLtMatmulPreferenceDestroy(preference);
        cublasLtMatrixLayoutDestroy(Cdesc);
        cublasLtMatrixLayoutDestroy(Bdesc);
        cublasLtMatrixLayoutDestroy(Adesc);
        cublasLtMatmulDescDestroy(operationDesc);
        cublasLtDestroy(ltHandle);
        printf("cuBLASLt FP8 E4M3: AlgoGetHeuristic failed with status %d, returned %d results\n",
               static_cast<int>(status), returnedResults);
        return static_cast<int>(status);
    }

    // Perform matrix multiplication: C = alpha * (scale_a * A) @ (scale_b * B) + beta * C
    // Note: We swap B and A for row-major to column-major conversion
    status = cublasLtMatmul(ltHandle, operationDesc,
                            &alpha,
                            B, Bdesc,  // B comes first
                            A, Adesc,  // A comes second
                            &beta,
                            C, Cdesc,  // C for input
                            C, Cdesc,  // C for output
                            &heuristicResult.algo,
                            nullptr, 0,  // No workspace for now
                            stream);

    // Cleanup
    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(Cdesc);
    cublasLtMatrixLayoutDestroy(Bdesc);
    cublasLtMatrixLayoutDestroy(Adesc);
    cublasLtMatmulDescDestroy(operationDesc);
    cublasLtDestroy(ltHandle);

    return (status == CUBLAS_STATUS_SUCCESS) ? 0 : static_cast<int>(status);
}

// ========== FP8 E4M3 GEMM (NVIDIA Official Sample Approach) ==========

/// FP8 E4M3 GEMM following NVIDIA's official cuBLASLt sample
/// Based on: https://github.com/NVIDIA/CUDALibrarySamples/tree/master/cuBLASLt/LtFp8Matmul
///
/// Key differences from previous approach:
/// 1. Output C is BF16 (intermediate), D is FP8 E4M3 (final output)
/// 2. Requires 4 scale factors: A, B, C, D (not just 2)
/// 3. Beta is passed by reference to cublasLtMatmul
/// 4. Uses AMAX tracking for output
///
/// This is the exact pattern NVIDIA uses in their official samples!
extern "C" int cublas_gemm_fp8_e4m3_nvidia(
    const void* A,           // FP8 E4M3 input [M x K]
    const void* B,           // FP8 E4M3 input [K x N]
    void* D,                 // FP8 E4M3 output [M x N]
    int M,
    int N,
    int K,
    float alpha,             // Host scalar
    float beta,              // Host scalar
    const void* d_scale_a,   // Device FP32 scale for A
    const void* d_scale_b,   // Device FP32 scale for B
    const void* d_scale_c,   // Device FP32 scale for C (BF16 intermediate)
    const void* d_scale_d,   // Device FP32 scale for D (FP8 output)
    void* d_amax_d,          // Device FP32 for AMAX of D (can be nullptr)
    void* workspace,         // Workspace for split-K algorithms
    size_t workspaceSize,    // Workspace size in bytes
    cudaStream_t stream
) {
    cublasLtHandle_t ltHandle;
    cublasStatus_t status;

    // Create cublasLt handle
    status = cublasLtCreate(&ltHandle);
    if (status != CUBLAS_STATUS_SUCCESS) {
        return static_cast<int>(status);
    }

    // Create operation descriptor with FP32 compute
    cublasLtMatmulDesc_t operationDesc;
    status = cublasLtMatmulDescCreate(&operationDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasLtDestroy(ltHandle);
        return static_cast<int>(status);
    }

    // Set transpose operations (no transpose for row-major)
    cublasOperation_t transa = CUBLAS_OP_N;
    cublasOperation_t transb = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
    cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb));

    // Set ALL FOUR scale factor pointers (this is the key!)
    cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                    &d_scale_a, sizeof(d_scale_a));
    cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                    &d_scale_b, sizeof(d_scale_b));
    cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_C_SCALE_POINTER,
                                    &d_scale_c, sizeof(d_scale_c));
    cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER,
                                    &d_scale_d, sizeof(d_scale_d));

    // Set AMAX pointer if provided
    if (d_amax_d != nullptr) {
        cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_AMAX_D_POINTER,
                                        &d_amax_d, sizeof(d_amax_d));
    }

    // Create matrix layouts
    // A: FP8 E4M3 [M x K] row-major -> [K x M] column-major
    cublasLtMatrixLayout_t Adesc;
    status = cublasLtMatrixLayoutCreate(&Adesc, CUDA_R_8F_E4M3, K, M, K);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulDescDestroy(operationDesc);
        cublasLtDestroy(ltHandle);
        return static_cast<int>(status);
    }

    // B: FP8 E4M3 [K x N] row-major -> [N x K] column-major
    cublasLtMatrixLayout_t Bdesc;
    status = cublasLtMatrixLayoutCreate(&Bdesc, CUDA_R_8F_E4M3, N, K, N);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatrixLayoutDestroy(Adesc);
        cublasLtMatmulDescDestroy(operationDesc);
        cublasLtDestroy(ltHandle);
        return static_cast<int>(status);
    }

    // C: BF16 [M x N] row-major -> [N x M] column-major (NVIDIA uses BF16, not FP16!)
    cublasLtMatrixLayout_t Cdesc;
    status = cublasLtMatrixLayoutCreate(&Cdesc, CUDA_R_16BF, N, M, N);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatrixLayoutDestroy(Bdesc);
        cublasLtMatrixLayoutDestroy(Adesc);
        cublasLtMatmulDescDestroy(operationDesc);
        cublasLtDestroy(ltHandle);
        return static_cast<int>(status);
    }

    // D: FP8 E4M3 [M x N] row-major -> [N x M] column-major (final output)
    cublasLtMatrixLayout_t Ddesc;
    status = cublasLtMatrixLayoutCreate(&Ddesc, CUDA_R_8F_E4M3, N, M, N);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatrixLayoutDestroy(Cdesc);
        cublasLtMatrixLayoutDestroy(Bdesc);
        cublasLtMatrixLayoutDestroy(Adesc);
        cublasLtMatmulDescDestroy(operationDesc);
        cublasLtDestroy(ltHandle);
        return static_cast<int>(status);
    }

    // Create preference handle and set workspace
    cublasLtMatmulPreference_t preference;
    status = cublasLtMatmulPreferenceCreate(&preference);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatrixLayoutDestroy(Ddesc);
        cublasLtMatrixLayoutDestroy(Cdesc);
        cublasLtMatrixLayoutDestroy(Bdesc);
        cublasLtMatrixLayoutDestroy(Adesc);
        cublasLtMatmulDescDestroy(operationDesc);
        cublasLtDestroy(ltHandle);
        return static_cast<int>(status);
    }

    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                          &workspaceSize, sizeof(workspaceSize));

    // Get algorithm heuristic
    cublasLtMatmulHeuristicResult_t heuristicResult = {};
    int returnedResults = 0;
    status = cublasLtMatmulAlgoGetHeuristic(ltHandle, operationDesc, Adesc, Bdesc, Cdesc, Ddesc,
                                             preference, 1, &heuristicResult, &returnedResults);

    if (returnedResults == 0 || status != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceDestroy(preference);
        cublasLtMatrixLayoutDestroy(Ddesc);
        cublasLtMatrixLayoutDestroy(Cdesc);
        cublasLtMatrixLayoutDestroy(Bdesc);
        cublasLtMatrixLayoutDestroy(Adesc);
        cublasLtMatmulDescDestroy(operationDesc);
        cublasLtDestroy(ltHandle);
        printf("cuBLASLt FP8 E4M3 (NVIDIA style): AlgoGetHeuristic returned %d results, status %d\n",
               returnedResults, static_cast<int>(status));
        return returnedResults == 0 ? CUBLAS_STATUS_NOT_SUPPORTED : static_cast<int>(status);
    }

    // Allocate temporary BF16 buffer for C if we're outputting to D
    // In NVIDIA's sample, C and D can be the same buffer, but for safety we use separate
    void* d_C_bf16 = nullptr;
    cudaMalloc(&d_C_bf16, static_cast<size_t>(M) * N * sizeof(uint16_t));  // BF16 is 2 bytes

    // Perform matrix multiplication
    // Note: beta is passed by reference (NVIDIA's approach)
    status = cublasLtMatmul(ltHandle,
                            operationDesc,
                            &alpha,
                            B, Bdesc,  // B^T for row-major
                            A, Adesc,  // A^T for row-major
                            &beta,     // Pass by reference!
                            d_C_bf16, Cdesc,  // BF16 intermediate
                            D, Ddesc,         // FP8 output
                            &heuristicResult.algo,
                            workspace,
                            workspaceSize,
                            stream);

    // Cleanup
    if (d_C_bf16) cudaFree(d_C_bf16);
    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(Ddesc);
    cublasLtMatrixLayoutDestroy(Cdesc);
    cublasLtMatrixLayoutDestroy(Bdesc);
    cublasLtMatrixLayoutDestroy(Adesc);
    cublasLtMatmulDescDestroy(operationDesc);
    cublasLtDestroy(ltHandle);

    return (status == CUBLAS_STATUS_SUCCESS) ? 0 : static_cast<int>(status);
}

// ========== FP8 E5M2 GEMM (cublasLt with Per-Tensor FP32 Scaling) ==========

/// Compute C = alpha * (scale_a * A) @ (scale_b * B) + beta * C using cuBLAS FP8 E5M2
/// A: [M x K] Row Major, FP8 E5M2
/// B: [K x N] Row Major, FP8 E5M2
/// C: [M x N] Row Major, FP16 (accumulation output)
/// scale_a, scale_b: FP32 per-tensor scale factors on device (single value per matrix)
/// Uses standard FP8 scaling (like Transformer Engine), not MXFP8 block scaling
/// Compatible with: RTX 5090, H100, B100/B200 (all Blackwell/Hopper/Ada GPUs with FP8)
int cublas_gemm_fp8_e5m2(
    const void* A,
    const void* B,
    void* C,
    int M,
    int N,
    int K,
    float alpha,
    float beta,
    const void* d_scale_a,  // Device pointer to FP32 scale factor for A (single value)
    const void* d_scale_b,  // Device pointer to FP32 scale factor for B (single value)
    cudaStream_t stream
) {
    cublasLtHandle_t ltHandle;
    cublasStatus_t status;

    status = cublasLtCreate(&ltHandle);
    if (status != CUBLAS_STATUS_SUCCESS) {
        return static_cast<int>(status);
    }

    cublasLtMatmulDesc_t operationDesc;
    status = cublasLtMatmulDescCreate(&operationDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasLtDestroy(ltHandle);
        return static_cast<int>(status);
    }

    cublasOperation_t transa = CUBLAS_OP_N;
    cublasOperation_t transb = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
    cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb));

    // Don't use FAST_ACCUM for now - Transformer Engine uses it conditionally
    // int fastAccuMode = 0;
    // cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_FAST_ACCUM,
    //                                 &fastAccuMode, sizeof(fastAccuMode));

    // Set scale factor pointers for per-tensor FP32 scaling
    // For pointer attributes, pass the address of the pointer
    cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                    &d_scale_a, sizeof(void*));
    cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                    &d_scale_b, sizeof(void*));

    cublasLtMatrixLayout_t Adesc, Bdesc, Cdesc;

    status = cublasLtMatrixLayoutCreate(&Adesc, CUDA_R_8F_E5M2, K, M, K);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulDescDestroy(operationDesc);
        cublasLtDestroy(ltHandle);
        return static_cast<int>(status);
    }

    status = cublasLtMatrixLayoutCreate(&Bdesc, CUDA_R_8F_E5M2, N, K, N);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatrixLayoutDestroy(Adesc);
        cublasLtMatmulDescDestroy(operationDesc);
        cublasLtDestroy(ltHandle);
        return static_cast<int>(status);
    }

    status = cublasLtMatrixLayoutCreate(&Cdesc, CUDA_R_16F, N, M, N);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatrixLayoutDestroy(Bdesc);
        cublasLtMatrixLayoutDestroy(Adesc);
        cublasLtMatmulDescDestroy(operationDesc);
        cublasLtDestroy(ltHandle);
        return static_cast<int>(status);
    }

    cublasLtMatmulPreference_t preference;
    status = cublasLtMatmulPreferenceCreate(&preference);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatrixLayoutDestroy(Cdesc);
        cublasLtMatrixLayoutDestroy(Bdesc);
        cublasLtMatrixLayoutDestroy(Adesc);
        cublasLtMatmulDescDestroy(operationDesc);
        cublasLtDestroy(ltHandle);
        return static_cast<int>(status);
    }

    cublasLtMatmulHeuristicResult_t heuristicResult = {};
    int returnedResults = 0;
    status = cublasLtMatmulAlgoGetHeuristic(ltHandle, operationDesc, Bdesc, Adesc, Cdesc, Cdesc,
                                             preference, 1, &heuristicResult, &returnedResults);
    if (status != CUBLAS_STATUS_SUCCESS || returnedResults == 0) {
        cublasLtMatmulPreferenceDestroy(preference);
        cublasLtMatrixLayoutDestroy(Cdesc);
        cublasLtMatrixLayoutDestroy(Bdesc);
        cublasLtMatrixLayoutDestroy(Adesc);
        cublasLtMatmulDescDestroy(operationDesc);
        cublasLtDestroy(ltHandle);
        return static_cast<int>(status);
    }

    status = cublasLtMatmul(ltHandle, operationDesc,
                            &alpha,
                            B, Bdesc,
                            A, Adesc,
                            &beta,
                            C, Cdesc,
                            C, Cdesc,
                            &heuristicResult.algo,
                            nullptr, 0,
                            stream);

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(Cdesc);
    cublasLtMatrixLayoutDestroy(Bdesc);
    cublasLtMatrixLayoutDestroy(Adesc);
    cublasLtMatmulDescDestroy(operationDesc);
    cublasLtDestroy(ltHandle);

    return (status == CUBLAS_STATUS_SUCCESS) ? 0 : static_cast<int>(status);
}

// ========== FP32 GEMM (cublasSgemm - for comparison) ==========

/// Compute C = alpha * A @ B + beta * C using cuBLAS FP32
/// A: [M x K] Row Major
/// B: [K x N] Row Major
/// C: [M x N] Row Major
int cublas_gemm_fp32(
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
    cublasHandle_t handle;
    cublasStatus_t status;

    status = cublasCreate(&handle);
    if (status != CUBLAS_STATUS_SUCCESS) {
        return static_cast<int>(status);
    }

    status = cublasSetStream(handle, stream);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(handle);
        return static_cast<int>(status);
    }

    // Row major to column major conversion
    status = cublasSgemm(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, N,  // B is N x K
        A, K,  // A is K x M
        &beta,
        C, N   // C is N x M
    );

    cublasDestroy(handle);
    return (status == CUBLAS_STATUS_SUCCESS) ? 0 : static_cast<int>(status);
}

// ========== FP4 E2M1 GEMM (cublasLt with block scaling) ==========

/// Compute C = alpha * (scale_a * A) @ (scale_b * B) + beta * C using cuBLAS FP4 E2M1
/// A: [M x K] Row Major, FP4 E2M1
/// B: [K x N] Row Major, FP4 E2M1
/// C: [M x N] Row Major, FP16 (accumulation output)
/// scale_a, scale_b: E4M3 scale factors (16-element blocks) on device
/// Note: FP4 uses 16-element block scaling with CUDA_R_UE4M3 (unsigned E4M3) scales
int cublas_gemm_fp4_e2m1(
    const void* A,
    const void* B,
    void* C,
    int M,
    int N,
    int K,
    float alpha,
    float beta,
    const void* d_scale_a,  // Device pointer to E4M3 scale factors for A (16-element blocks)
    const void* d_scale_b,  // Device pointer to E4M3 scale factors for B (16-element blocks)
    cudaStream_t stream
) {
    cublasLtHandle_t ltHandle;
    cublasStatus_t status;

    status = cublasLtCreate(&ltHandle);
    if (status != CUBLAS_STATUS_SUCCESS) {
        return static_cast<int>(status);
    }

    cublasLtMatmulDesc_t operationDesc;
    status = cublasLtMatmulDescCreate(&operationDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasLtDestroy(ltHandle);
        return static_cast<int>(status);
    }

    cublasOperation_t transa = CUBLAS_OP_N;
    cublasOperation_t transb = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
    cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb));

    // Set scale factor pointers for FP4 (using CUDA_R_UE4M3 scales)
    cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                    &d_scale_a, sizeof(d_scale_a));
    cublasLtMatmulDescSetAttribute(operationDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                    &d_scale_b, sizeof(d_scale_b));

    cublasLtMatrixLayout_t Adesc, Bdesc, Cdesc;

    // A: Row-major [M x K] -> Column-major [K x M] with FP4
    status = cublasLtMatrixLayoutCreate(&Adesc, CUDA_R_4F_E2M1, K, M, K);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulDescDestroy(operationDesc);
        cublasLtDestroy(ltHandle);
        return static_cast<int>(status);
    }

    // B: Row-major [K x N] -> Column-major [N x K] with FP4
    status = cublasLtMatrixLayoutCreate(&Bdesc, CUDA_R_4F_E2M1, N, K, N);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatrixLayoutDestroy(Adesc);
        cublasLtMatmulDescDestroy(operationDesc);
        cublasLtDestroy(ltHandle);
        return static_cast<int>(status);
    }

    // C: Row-major [M x N] -> Column-major [N x M] with FP16
    status = cublasLtMatrixLayoutCreate(&Cdesc, CUDA_R_16F, N, M, N);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatrixLayoutDestroy(Bdesc);
        cublasLtMatrixLayoutDestroy(Adesc);
        cublasLtMatmulDescDestroy(operationDesc);
        cublasLtDestroy(ltHandle);
        return static_cast<int>(status);
    }

    cublasLtMatmulPreference_t preference;
    status = cublasLtMatmulPreferenceCreate(&preference);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatrixLayoutDestroy(Cdesc);
        cublasLtMatrixLayoutDestroy(Bdesc);
        cublasLtMatrixLayoutDestroy(Adesc);
        cublasLtMatmulDescDestroy(operationDesc);
        cublasLtDestroy(ltHandle);
        return static_cast<int>(status);
    }

    cublasLtMatmulHeuristicResult_t heuristicResult = {};
    int returnedResults = 0;
    status = cublasLtMatmulAlgoGetHeuristic(ltHandle, operationDesc, Bdesc, Adesc, Cdesc, Cdesc,
                                             preference, 1, &heuristicResult, &returnedResults);
    if (status != CUBLAS_STATUS_SUCCESS || returnedResults == 0) {
        cublasLtMatmulPreferenceDestroy(preference);
        cublasLtMatrixLayoutDestroy(Cdesc);
        cublasLtMatrixLayoutDestroy(Bdesc);
        cublasLtMatrixLayoutDestroy(Adesc);
        cublasLtMatmulDescDestroy(operationDesc);
        cublasLtDestroy(ltHandle);
        return static_cast<int>(status);
    }

    status = cublasLtMatmul(ltHandle, operationDesc,
                            &alpha,
                            B, Bdesc,
                            A, Adesc,
                            &beta,
                            C, Cdesc,
                            C, Cdesc,
                            &heuristicResult.algo,
                            nullptr, 0,
                            stream);

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(Cdesc);
    cublasLtMatrixLayoutDestroy(Bdesc);
    cublasLtMatrixLayoutDestroy(Adesc);
    cublasLtMatmulDescDestroy(operationDesc);
    cublasLtDestroy(ltHandle);

    return (status == CUBLAS_STATUS_SUCCESS) ? 0 : static_cast<int>(status);
}

}  // extern "C"
