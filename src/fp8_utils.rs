// FP8/FP4 Utility Functions
// Scale factor computation and GPU transfer for low-precision GEMM
// Supports both per-tensor FP32 scales and MXFP8 block-scaled E8M0 scales

use crate::{Error, Result};
#[cfg(feature = "cuda")]
use crate::storage::CudaStorage;
use crate::DType;

/// Compute per-tensor scale factor for FP8 quantization
///
/// Scale = max(abs(tensor)) / FP8_MAX
/// For E4M3: max = 448
/// For E5M2: max = 57344
#[cfg(feature = "cuda")]
pub fn compute_fp8_scale(data: &[u8], num_elements: usize, fp8_type: DType) -> Result<f32> {
    // For FP8, we need to interpret the u8 data as FP8 values
    // This is a simplified version - in practice, you'd convert to FP32 to find max

    let fp8_max = match fp8_type {
        DType::FP8E4M3 => 448.0f32,
        DType::FP8E5M2 => 57344.0f32,
        _ => return Err(Error::InvalidOperation("Expected FP8 dtype".to_string())),
    };

    // Simple heuristic: assume data is already quantized, scale = 1.0
    // In a real implementation, you'd:
    // 1. Convert FP8 data back to FP32
    // 2. Find max absolute value
    // 3. Compute scale = max_abs / fp8_max

    // For now, return 1.0 as identity scale
    Ok(1.0f32)
}

/// Allocate and transfer a scale factor to GPU
#[cfg(feature = "cuda")]
pub fn create_gpu_scale(scale: f32, gpu_id: usize) -> Result<CudaStorage> {
    use cudarc::driver::CudaContext;
    use crate::storage::Storage;

    // Create GPU storage for a single FP32 value (initialized to zeros)
    let mut storage = CudaStorage::new(DType::FP32, 1, gpu_id)?;

    // Create CPU storage with the scale value
    let mut cpu_storage = Storage::new(DType::FP32, 1);
    cpu_storage.set_f32(0, scale);

    // Copy scale value from CPU to GPU
    let ctx = CudaContext::new(gpu_id)
        .map_err(|e| Error::DeviceError(format!("Failed to create CUDA context: {}", e)))?;
    let stream = ctx.default_stream();

    stream.memcpy_htod(cpu_storage.as_bytes(), &mut storage.buffer)
        .map_err(|e| Error::DeviceError(format!("Failed to copy scale to GPU: {}", e)))?;

    Ok(storage)
}

/// Simplified API: Create FP8 scale factors for matrix multiplication
///
/// For initial implementation, we use scale = 1.0 (identity)
/// This allows testing the cuBLASLt infrastructure without full quantization
#[cfg(feature = "cuda")]
pub fn create_fp8_scales_for_matmul(
    _a_data: &[u8],
    _a_size: usize,
    _b_data: &[u8],
    _b_size: usize,
    fp8_type: DType,
    gpu_id: usize,
) -> Result<(CudaStorage, CudaStorage)> {
    // Compute scales (currently returns 1.0)
    let scale_a = compute_fp8_scale(&[], 0, fp8_type)?;
    let scale_b = compute_fp8_scale(&[], 0, fp8_type)?;

    // Transfer to GPU
    let gpu_scale_a = create_gpu_scale(scale_a, gpu_id)?;
    let gpu_scale_b = create_gpu_scale(scale_b, gpu_id)?;

    Ok((gpu_scale_a, gpu_scale_b))
}

#[cfg(not(feature = "cuda"))]
pub fn create_fp8_scales_for_matmul(
    _a_data: &[u8],
    _a_size: usize,
    _b_data: &[u8],
    _b_size: usize,
    _fp8_type: crate::DType,
    _gpu_id: usize,
) -> Result<((), ())> {
    Err(Error::InvalidOperation("CUDA not available".to_string()))
}

// ========== MXFP8 Block Scaling (32-element blocks with E8M0 scales) ==========

/// Convert FP32 value to E8M0 format (8-bit exponent only, unsigned)
///
/// E8M0 format:
/// - 8 bits for exponent (bias = 127)
/// - No mantissa bits (implicit 1.0)
/// - Unsigned (values >= 1.0)
/// - Represents: 2^(exp - 127)
///
/// For MXFP8 scale inverse: If max_value = 448, scale_inverse = 1/448 = 0.00223
/// We encode this reciprocal in E8M0 format
#[cfg(feature = "cuda")]
pub fn fp32_to_e8m0(value: f32) -> u8 {
    if value <= 0.0 || !value.is_finite() {
        return 0; // 2^(-127) for zero/invalid values
    }

    // Get raw bits
    let bits = value.to_bits();

    // Extract exponent (bits 23-30) and add bias adjustment
    // FP32 bias: 127, E8M0 bias: 127 (same)
    let exp = ((bits >> 23) & 0xFF) as u8;

    // For E8M0, we just return the exponent byte directly
    // This represents 2^(exp - 127), which matches the FP32 magnitude
    exp
}

/// Compute MXFP8 block scale inverses (E8M0 format, 32-element blocks)
///
/// For each 32 consecutive FP8 values, compute:
/// 1. Max absolute value in the block
/// 2. Compute scale inverse = 1.0 / max_value
/// 3. Convert scale inverse to E8M0 format (8-bit exponent)
///
/// Returns Vec<u8> of E8M0 scale inverses (one per 32 elements)
/// NOTE: cuBLAS MXFP8 expects scale INVERSE, not scale!
#[cfg(feature = "cuda")]
pub fn compute_mxfp8_block_scales(
    _data: &[u8],
    num_elements: usize,
    fp8_type: DType,
) -> Result<Vec<u8>> {
    const BLOCK_SIZE: usize = 32;

    let num_blocks = (num_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
    let mut scales = vec![0u8; num_blocks];

    let fp8_max = match fp8_type {
        DType::FP8E4M3 => 448.0f32,
        DType::FP8E5M2 => 57344.0f32,
        _ => return Err(Error::InvalidOperation("Expected FP8 dtype".to_string())),
    };

    // For each 32-element block
    for block_idx in 0..num_blocks {
        // Simplified: For now, use fp8_max as the block max (identity quantization)
        // In a real implementation, you would:
        // 1. Decode each FP8 value to FP32
        // 2. Find max absolute value in block
        // 3. Use that as the block max

        let block_max = fp8_max;

        // Compute scale INVERSE (cuBLAS MXFP8 requirement!)
        let scale_inverse = 1.0 / block_max;

        scales[block_idx] = fp32_to_e8m0(scale_inverse);
    }

    Ok(scales)
}

/// Allocate and transfer MXFP8 E8M0 scale factors to GPU
#[cfg(feature = "cuda")]
pub fn create_gpu_mxfp8_scales(scales: &[u8], gpu_id: usize) -> Result<CudaStorage> {
    use cudarc::driver::CudaContext;

    // Create GPU storage for E8M0 scales (CUDA_R_8F_UE8M0)
    let num_scales = scales.len();
    let mut storage = CudaStorage::new(DType::FP8E4M3, num_scales, gpu_id)?; // Reuse FP8E4M3 storage (same byte size)

    // Copy scales from CPU to GPU
    let ctx = CudaContext::new(gpu_id)
        .map_err(|e| Error::DeviceError(format!("Failed to create CUDA context: {}", e)))?;
    let stream = ctx.default_stream();

    stream.memcpy_htod(scales, &mut storage.buffer)
        .map_err(|e| Error::DeviceError(format!("Failed to copy MXFP8 scales to GPU: {}", e)))?;

    Ok(storage)
}

/// Create MXFP8 E8M0 scale factors for matrix multiplication
///
/// Returns block-scaled E8M0 factors (32 consecutive FP8 values per scale)
/// Required for cuBLAS 12.9+ MXFP8 GEMM on Blackwell/Hopper/Ada GPUs
#[cfg(feature = "cuda")]
pub fn create_mxfp8_scales_for_matmul(
    a_data: &[u8],
    a_size: usize,
    b_data: &[u8],
    b_size: usize,
    fp8_type: DType,
    gpu_id: usize,
) -> Result<(CudaStorage, CudaStorage)> {
    // Compute E8M0 block scales (32-element blocks)
    let scales_a = compute_mxfp8_block_scales(a_data, a_size, fp8_type)?;
    let scales_b = compute_mxfp8_block_scales(b_data, b_size, fp8_type)?;

    // Transfer to GPU
    let gpu_scales_a = create_gpu_mxfp8_scales(&scales_a, gpu_id)?;
    let gpu_scales_b = create_gpu_mxfp8_scales(&scales_b, gpu_id)?;

    Ok((gpu_scales_a, gpu_scales_b))
}

#[cfg(not(feature = "cuda"))]
pub fn create_mxfp8_scales_for_matmul(
    _a_data: &[u8],
    _a_size: usize,
    _b_data: &[u8],
    _b_size: usize,
    _fp8_type: DType,
    _gpu_id: usize,
) -> Result<((), ())> {
    Err(Error::InvalidOperation("CUDA not available".to_string()))
}
