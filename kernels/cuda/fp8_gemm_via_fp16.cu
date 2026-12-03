// FP8 GEMM implementation via FP16 conversion
// This provides working FP8 GEMM until CUTLASS 3.5+ is available
//
// Strategy:
// 1. Dequantize FP8 E4M3/E5M2 → FP16 on GPU
// 2. Use existing FP16 CUTLASS GEMM
// 3. Optionally quantize FP16 → FP8 result

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>

// FP8 E4M3 format: 1 sign, 4 exp, 3 mantissa
// Max: ~448, bias: 7
__device__ __forceinline__ half fp8_e4m3_to_fp16(uint8_t fp8_val) {
    // Extract components
    uint32_t sign = (fp8_val >> 7) & 0x1;
    uint32_t exp = (fp8_val >> 3) & 0xF;
    uint32_t mant = fp8_val & 0x7;

    // Special cases
    if (exp == 0xF) {  // Infinity or NaN
        if (mant == 0) {
            // Infinity
            uint16_t fp16_bits = (sign << 15) | (0x1F << 10);
            return __half_raw{fp16_bits};
        } else {
            // NaN
            uint16_t fp16_bits = (sign << 15) | (0x1F << 10) | 0x200;
            return __half_raw{fp16_bits};
        }
    }

    if (exp == 0) {
        if (mant == 0) {
            // Zero
            uint16_t fp16_bits = (sign << 15);
            return __half_raw{fp16_bits};
        }
        // Denormal - promote to FP16 denormal
        exp = 1;
    }

    // Convert exponent (FP8 bias 7, FP16 bias 15)
    uint32_t fp16_exp = exp + 8;  // 15 - 7 = 8

    // Convert mantissa (3 bits → 10 bits, shift left by 7)
    uint32_t fp16_mant = mant << 7;

    // Assemble FP16
    uint16_t fp16_bits = (sign << 15) | (fp16_exp << 10) | fp16_mant;
    return __half_raw{fp16_bits};
}

// FP8 E5M2 format: 1 sign, 5 exp, 2 mantissa
// Max: ~57344, bias: 15
__device__ __forceinline__ half fp8_e5m2_to_fp16(uint8_t fp8_val) {
    uint32_t sign = (fp8_val >> 7) & 0x1;
    uint32_t exp = (fp8_val >> 2) & 0x1F;
    uint32_t mant = fp8_val & 0x3;

    // Special cases
    if (exp == 0x1F) {  // Infinity or NaN
        if (mant == 0) {
            uint16_t fp16_bits = (sign << 15) | (0x1F << 10);
            return __half_raw{fp16_bits};
        } else {
            uint16_t fp16_bits = (sign << 15) | (0x1F << 10) | 0x200;
            return __half_raw{fp16_bits};
        }
    }

    if (exp == 0) {
        if (mant == 0) {
            uint16_t fp16_bits = (sign << 15);
            return __half_raw{fp16_bits};
        }
        exp = 1;
    }

    // E5M2 and FP16 have same exponent bias (15)
    uint32_t fp16_exp = exp;

    // Convert mantissa (2 bits → 10 bits, shift left by 8)
    uint32_t fp16_mant = mant << 8;

    uint16_t fp16_bits = (sign << 15) | (fp16_exp << 10) | fp16_mant;
    return __half_raw{fp16_bits};
}

// Kernel to convert FP8 E4M3 tensor to FP16
__global__ void fp8_e4m3_to_fp16_kernel(
    const uint8_t* __restrict__ input,
    half* __restrict__ output,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = fp8_e4m3_to_fp16(input[idx]);
    }
}

// Kernel to convert FP8 E5M2 tensor to FP16
__global__ void fp8_e5m2_to_fp16_kernel(
    const uint8_t* __restrict__ input,
    half* __restrict__ output,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = fp8_e5m2_to_fp16(input[idx]);
    }
}

// FP16 to FP8 E4M3 conversion
__device__ __forceinline__ uint8_t fp16_to_fp8_e4m3(half val) {
    uint16_t fp16_bits = __half_as_ushort(val);

    uint32_t sign = (fp16_bits >> 15) & 0x1;
    uint32_t exp = (fp16_bits >> 10) & 0x1F;
    uint32_t mant = fp16_bits & 0x3FF;

    // Handle special cases
    if (exp == 0x1F) {  // Infinity or NaN
        if (mant == 0) {
            // Infinity
            return (sign << 7) | (0xF << 3);
        } else {
            // NaN
            return (sign << 7) | (0xF << 3) | 0x1;
        }
    }

    if (exp == 0) {
        // Zero or denormal → zero
        return (sign << 7);
    }

    // Convert exponent (FP16 bias 15, FP8 E4M3 bias 7)
    int32_t fp8_exp = (int32_t)exp - 8;  // 15 - 7 = 8

    // Clamp to E4M3 range
    if (fp8_exp >= 15) {
        // Overflow → infinity
        return (sign << 7) | (0xF << 3);
    }
    if (fp8_exp <= 0) {
        // Underflow → zero
        return (sign << 7);
    }

    // Convert mantissa (10 bits → 3 bits, round)
    uint32_t fp8_mant = (mant + 64) >> 7;  // Round to nearest
    if (fp8_mant >= 8) {
        // Mantissa overflow, increase exponent
        fp8_exp++;
        fp8_mant = 0;
        if (fp8_exp >= 15) {
            return (sign << 7) | (0xF << 3);
        }
    }

    return (sign << 7) | (fp8_exp << 3) | fp8_mant;
}

// FP16 to FP8 E5M2 conversion
__device__ __forceinline__ uint8_t fp16_to_fp8_e5m2(half val) {
    uint16_t fp16_bits = __half_as_ushort(val);

    uint32_t sign = (fp16_bits >> 15) & 0x1;
    uint32_t exp = (fp16_bits >> 10) & 0x1F;
    uint32_t mant = fp16_bits & 0x3FF;

    // Special cases
    if (exp == 0x1F) {
        if (mant == 0) {
            return (sign << 7) | (0x1F << 2);
        } else {
            return (sign << 7) | (0x1F << 2) | 0x1;
        }
    }

    if (exp == 0) {
        return (sign << 7);
    }

    // E5M2 and FP16 have same exponent bias (15), just copy
    uint32_t fp8_exp = exp;

    // Convert mantissa (10 bits → 2 bits, round)
    uint32_t fp8_mant = (mant + 128) >> 8;
    if (fp8_mant >= 4) {
        fp8_exp++;
        fp8_mant = 0;
        if (fp8_exp >= 31) {
            return (sign << 7) | (0x1F << 2);
        }
    }

    return (sign << 7) | (fp8_exp << 2) | fp8_mant;
}

// Kernel to convert FP16 tensor to FP8 E4M3
__global__ void fp16_to_fp8_e4m3_kernel(
    const half* __restrict__ input,
    uint8_t* __restrict__ output,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = fp16_to_fp8_e4m3(input[idx]);
    }
}

// Kernel to convert FP16 tensor to FP8 E5M2
__global__ void fp16_to_fp8_e5m2_kernel(
    const half* __restrict__ input,
    uint8_t* __restrict__ output,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = fp16_to_fp8_e5m2(input[idx]);
    }
}

// C API for FFI
extern "C" {

// Convert FP8 E4M3 to FP16
void cuda_fp8_e4m3_to_fp16(
    const uint8_t* input,
    half* output,
    int64_t n,
    cudaStream_t stream
) {
    const int block_size = 256;
    const int grid_size = (n + block_size - 1) / block_size;

    fp8_e4m3_to_fp16_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output, n
    );
}

// Convert FP8 E5M2 to FP16
void cuda_fp8_e5m2_to_fp16(
    const uint8_t* input,
    half* output,
    int64_t n,
    cudaStream_t stream
) {
    const int block_size = 256;
    const int grid_size = (n + block_size - 1) / block_size;

    fp8_e5m2_to_fp16_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output, n
    );
}

// Convert FP16 to FP8 E4M3
void cuda_fp16_to_fp8_e4m3(
    const half* input,
    uint8_t* output,
    int64_t n,
    cudaStream_t stream
) {
    const int block_size = 256;
    const int grid_size = (n + block_size - 1) / block_size;

    fp16_to_fp8_e4m3_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output, n
    );
}

// Convert FP16 to FP8 E5M2
void cuda_fp16_to_fp8_e5m2(
    const half* input,
    uint8_t* output,
    int64_t n,
    cudaStream_t stream
) {
    const int block_size = 256;
    const int grid_size = (n + block_size - 1) / block_size;

    fp16_to_fp8_e5m2_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output, n
    );
}

} // extern "C"
