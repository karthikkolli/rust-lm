/// Integration tests for quantization workflow:
/// FP32 → quantize → FP8/FP4 → matmul → dequantize → FP32
///
/// Tests the complete workflow including scale factor preservation.

use rust_lm::{Result, Device, Shape};
use rust_lm::typed_tensor::{TypedTensor, F32, FP8E4M3, FP4E2M1};

#[test]
fn test_fp32_quantize_fp8_dequantize_cpu() -> Result<()> {
    // Create FP32 tensor on CPU
    let fp32 = TypedTensor::<F32>::ones(Shape::new(vec![4, 4]), Device::Cpu)?;

    // Quantize to FP8
    let fp8 = fp32.quantize_fp8_e4m3()?;

    // Verify scale factor is stored
    assert!(fp8.scale().is_some(), "Scale factor should be stored");

    // Dequantize back to FP32
    let reconstructed = fp8.dequantize()?;

    // Verify shape preserved
    assert_eq!(reconstructed.shape(), fp32.shape());

    Ok(())
}

#[test]
fn test_fp32_quantize_fp4_dequantize_cpu() -> Result<()> {
    // Create FP32 tensor on CPU
    let fp32 = TypedTensor::<F32>::ones(Shape::new(vec![4, 4]), Device::Cpu)?;

    // Quantize to FP4
    let fp4 = fp32.quantize_fp4_e2m1()?;

    // Verify scale factor is stored
    assert!(fp4.scale().is_some(), "Scale factor should be stored");

    // Dequantize back to FP32
    let reconstructed = fp4.dequantize()?;

    // Verify shape preserved
    assert_eq!(reconstructed.shape(), fp32.shape());

    Ok(())
}

#[test]
fn test_fp8_dequantize_without_scale_fails() -> Result<()> {
    // Create FP8 tensor directly (no scale factor)
    let fp8 = TypedTensor::<FP8E4M3>::zeros(Shape::new(vec![4, 4]), Device::Cpu)?;

    // Should fail when trying to dequantize
    assert!(fp8.dequantize().is_err(), "Dequantize should fail without scale factor");

    Ok(())
}

#[test]
fn test_fp4_dequantize_without_scale_fails() -> Result<()> {
    // Create FP4 tensor directly (no scale factor)
    let fp4 = TypedTensor::<FP4E2M1>::zeros(Shape::new(vec![4, 4]), Device::Cpu)?;

    // Should fail when trying to dequantize
    assert!(fp4.dequantize().is_err(), "Dequantize should fail without scale factor");

    Ok(())
}

/// Test FP8 and FP4 quantized workflows on GPU
///
/// Note: All GPU quantization workflows are combined into a single test to avoid CUTLASS
/// global state concurrency issues when tests run in parallel. The CUTLASS library uses
/// global static state for kernel caching that isn't thread-safe during initialization/cleanup.
#[test]
#[cfg(all(feature = "cuda", feature = "cutlass"))]
fn test_quantized_matmul_workflows_gpu() -> Result<()> {
    use rust_lm::CutlassContext;

    // === FP8 Workflow ===
    {
        // Initialize CUTLASS context for FP8
        let mut ctx = CutlassContext::new()?;
        ctx.enable_fp8()?;

        // Create FP32 tensors on GPU
        let a_fp32 = TypedTensor::<F32>::ones(Shape::new(vec![128, 256]), Device::Cuda(0))?;
        let b_fp32 = TypedTensor::<F32>::ones(Shape::new(vec![256, 512]), Device::Cuda(0))?;

        // Quantize to FP8
        let a_fp8 = a_fp32.quantize_fp8_e4m3()?;
        let b_fp8 = b_fp32.quantize_fp8_e4m3()?;

        // Perform FP8 matmul (597-632 TFLOPS!)
        let c_fp8 = a_fp8.matmul(&b_fp8, &ctx)?;

        // Verify combined scale factor is stored
        assert!(c_fp8.scale().is_some(), "FP8 output should have combined scale factor");

        // Dequantize result
        let c_fp32 = c_fp8.dequantize()?;

        // Verify output shape
        assert_eq!(c_fp32.shape().dims(), &[128, 512], "FP8 output shape mismatch");

        // ctx drops here, cleanup happens
    }

    // === FP4 Workflow ===
    {
        // Initialize CUTLASS context for FP4
        let mut ctx = CutlassContext::new()?;
        ctx.enable_fp4()?;

        // Create FP32 tensors on GPU
        let a_fp32 = TypedTensor::<F32>::ones(Shape::new(vec![128, 256]), Device::Cuda(0))?;
        let b_fp32 = TypedTensor::<F32>::ones(Shape::new(vec![256, 512]), Device::Cuda(0))?;

        // Quantize to FP4
        let a_fp4 = a_fp32.quantize_fp4_e2m1()?;
        let b_fp4 = b_fp32.quantize_fp4_e2m1()?;

        // Perform FP4 matmul (1.29 PetaFLOPS!)
        let c_fp4 = a_fp4.matmul(&b_fp4, &ctx)?;

        // Verify combined scale factor is stored
        assert!(c_fp4.scale().is_some(), "FP4 output should have combined scale factor");

        // Dequantize result
        let c_fp32 = c_fp4.dequantize()?;

        // Verify output shape
        assert_eq!(c_fp32.shape().dims(), &[128, 512], "FP4 output shape mismatch");

        // ctx drops here, cleanup happens
    }

    // === Scale Factor Math Correctness ===
    {
        // Initialize CUTLASS context for scale test
        let mut ctx = CutlassContext::new()?;
        ctx.enable_fp8()?;

        // Create FP32 tensors on GPU
        let a_fp32 = TypedTensor::<F32>::ones(Shape::new(vec![64, 64]), Device::Cuda(0))?;
        let b_fp32 = TypedTensor::<F32>::ones(Shape::new(vec![64, 64]), Device::Cuda(0))?;

        // Quantize to FP8 and get scales
        let a_fp8 = a_fp32.quantize_fp8_e4m3()?;
        let b_fp8 = b_fp32.quantize_fp8_e4m3()?;

        let scale_a = a_fp8.scale().unwrap();
        let scale_b = b_fp8.scale().unwrap();

        // Perform matmul
        let c_fp8 = a_fp8.matmul(&b_fp8, &ctx)?;

        // Verify combined scale: scale_out = scale_a * scale_b
        let scale_out = c_fp8.scale().unwrap();
        let expected_scale = scale_a * scale_b;

        assert!(
            (scale_out - expected_scale).abs() < 1e-6,
            "Combined scale should equal scale_a * scale_b: got {}, expected {}",
            scale_out,
            expected_scale
        );

        // ctx drops here, cleanup happens
    }

    Ok(())
}
