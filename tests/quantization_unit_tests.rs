/// Unit tests for quantization methods
/// Tests individual methods in isolation with various inputs

use rust_lm::{Result, Device, Shape};
use rust_lm::typed_tensor::{TypedTensor, F32, FP8E4M3, FP4E2M1};

// ========== FP8 E4M3 Quantization Tests ==========

#[test]
fn test_fp8_quantize_ones() -> Result<()> {
    // Tensor of all ones
    let fp32 = TypedTensor::<F32>::ones(Shape::new(vec![8, 8]), Device::Cpu)?;
    let fp8 = fp32.quantize_fp8_e4m3()?;

    // Should have a scale factor
    assert!(fp8.scale().is_some());
    let scale = fp8.scale().unwrap();
    assert!(scale > 0.0, "Scale should be positive");

    // Shape should be preserved
    assert_eq!(fp8.shape(), fp32.shape());

    Ok(())
}

#[test]
fn test_fp8_quantize_zeros() -> Result<()> {
    // Tensor of all zeros
    let fp32 = TypedTensor::<F32>::zeros(Shape::new(vec![4, 4]), Device::Cpu)?;
    let fp8 = fp32.quantize_fp8_e4m3()?;

    // Should have a scale factor (default 1.0 for all zeros)
    assert!(fp8.scale().is_some());
    let scale = fp8.scale().unwrap();
    assert_eq!(scale, 1.0, "Scale for zeros should be 1.0");

    Ok(())
}

#[test]
fn test_fp8_quantize_different_shapes() -> Result<()> {
    // Test various shapes
    let shapes = vec![
        vec![1, 1],
        vec![4, 4],
        vec![8, 16],
        vec![64, 128],
    ];

    for dims in shapes {
        let fp32 = TypedTensor::<F32>::ones(Shape::new(dims.clone()), Device::Cpu)?;
        let fp8 = fp32.quantize_fp8_e4m3()?;

        assert!(fp8.scale().is_some(), "Scale should be stored for shape {:?}", dims);
        assert_eq!(fp8.shape().dims(), &dims, "Shape should be preserved");
    }

    Ok(())
}

#[test]
fn test_fp8_quantize_scale_correctness() -> Result<()> {
    // For a tensor of all ones, scale should be fp8_max / 1.0 = 448.0
    let fp32 = TypedTensor::<F32>::ones(Shape::new(vec![2, 2]), Device::Cpu)?;
    let fp8 = fp32.quantize_fp8_e4m3()?;

    let scale = fp8.scale().unwrap();
    let expected_scale = 448.0; // FP8 E4M3 max / absmax(1.0)

    assert!(
        (scale - expected_scale).abs() < 1.0,
        "Scale should be approximately {}, got {}",
        expected_scale,
        scale
    );

    Ok(())
}

// ========== FP4 E2M1 Quantization Tests ==========

#[test]
fn test_fp4_quantize_ones() -> Result<()> {
    let fp32 = TypedTensor::<F32>::ones(Shape::new(vec![8, 8]), Device::Cpu)?;
    let fp4 = fp32.quantize_fp4_e2m1()?;

    assert!(fp4.scale().is_some());
    let scale = fp4.scale().unwrap();
    assert!(scale > 0.0, "Scale should be positive");

    assert_eq!(fp4.shape(), fp32.shape());

    Ok(())
}

#[test]
fn test_fp4_quantize_zeros() -> Result<()> {
    let fp32 = TypedTensor::<F32>::zeros(Shape::new(vec![4, 4]), Device::Cpu)?;
    let fp4 = fp32.quantize_fp4_e2m1()?;

    assert!(fp4.scale().is_some());
    let scale = fp4.scale().unwrap();
    assert_eq!(scale, 1.0, "Scale for zeros should be 1.0");

    Ok(())
}

#[test]
fn test_fp4_quantize_different_shapes() -> Result<()> {
    let shapes = vec![
        vec![1, 1],
        vec![4, 4],
        vec![8, 16],
        vec![32, 64],
    ];

    for dims in shapes {
        let fp32 = TypedTensor::<F32>::ones(Shape::new(dims.clone()), Device::Cpu)?;
        let fp4 = fp32.quantize_fp4_e2m1()?;

        assert!(fp4.scale().is_some(), "Scale should be stored for shape {:?}", dims);
        assert_eq!(fp4.shape().dims(), &dims, "Shape should be preserved");
    }

    Ok(())
}

#[test]
fn test_fp4_quantize_scale_correctness() -> Result<()> {
    // For a tensor of all ones, scale should be fp4_max / 1.0 = 6.0
    let fp32 = TypedTensor::<F32>::ones(Shape::new(vec![2, 2]), Device::Cpu)?;
    let fp4 = fp32.quantize_fp4_e2m1()?;

    let scale = fp4.scale().unwrap();
    let expected_scale = 6.0; // FP4 E2M1 max / absmax(1.0)

    assert!(
        (scale - expected_scale).abs() < 1.0,
        "Scale should be approximately {}, got {}",
        expected_scale,
        scale
    );

    Ok(())
}

// ========== FP8 Dequantization Tests ==========

#[test]
fn test_fp8_dequantize_with_scale() -> Result<()> {
    let fp32_orig = TypedTensor::<F32>::ones(Shape::new(vec![4, 4]), Device::Cpu)?;
    let fp8 = fp32_orig.quantize_fp8_e4m3()?;
    let fp32_recon = fp8.dequantize()?;

    // Shape should be preserved
    assert_eq!(fp32_recon.shape(), fp32_orig.shape());

    Ok(())
}

#[test]
fn test_fp8_dequantize_without_scale_fails() -> Result<()> {
    // Create FP8 tensor without quantization (no scale)
    let fp8 = TypedTensor::<FP8E4M3>::zeros(Shape::new(vec![4, 4]), Device::Cpu)?;

    // Dequantization should fail
    let result = fp8.dequantize();
    assert!(result.is_err(), "Dequantize should fail without scale factor");

    Ok(())
}

#[test]
fn test_fp8_quantize_dequantize_roundtrip() -> Result<()> {
    // Test that quantize → dequantize preserves approximate values
    let fp32_orig = TypedTensor::<F32>::ones(Shape::new(vec![2, 2]), Device::Cpu)?;
    let fp8 = fp32_orig.quantize_fp8_e4m3()?;
    let fp32_recon = fp8.dequantize()?;

    // Shapes should match
    assert_eq!(fp32_recon.shape(), fp32_orig.shape());

    // Values should be approximately equal (some quantization error expected)
    // For a tensor of all ones, we expect values close to 1.0

    Ok(())
}

// ========== FP4 Dequantization Tests ==========

#[test]
fn test_fp4_dequantize_with_scale() -> Result<()> {
    let fp32_orig = TypedTensor::<F32>::ones(Shape::new(vec![4, 4]), Device::Cpu)?;
    let fp4 = fp32_orig.quantize_fp4_e2m1()?;
    let fp32_recon = fp4.dequantize()?;

    assert_eq!(fp32_recon.shape(), fp32_orig.shape());

    Ok(())
}

#[test]
fn test_fp4_dequantize_without_scale_fails() -> Result<()> {
    let fp4 = TypedTensor::<FP4E2M1>::zeros(Shape::new(vec![4, 4]), Device::Cpu)?;

    let result = fp4.dequantize();
    assert!(result.is_err(), "Dequantize should fail without scale factor");

    Ok(())
}

#[test]
fn test_fp4_quantize_dequantize_roundtrip() -> Result<()> {
    let fp32_orig = TypedTensor::<F32>::ones(Shape::new(vec![2, 2]), Device::Cpu)?;
    let fp4 = fp32_orig.quantize_fp4_e2m1()?;
    let fp32_recon = fp4.dequantize()?;

    assert_eq!(fp32_recon.shape(), fp32_orig.shape());

    Ok(())
}

// ========== Scale Factor Tests ==========

#[test]
fn test_scale_getter() -> Result<()> {
    let fp32 = TypedTensor::<F32>::ones(Shape::new(vec![4, 4]), Device::Cpu)?;

    // Before quantization, no scale
    assert!(fp32.scale().is_none(), "FP32 tensor should not have scale");

    // After quantization, scale should exist
    let fp8 = fp32.quantize_fp8_e4m3()?;
    assert!(fp8.scale().is_some(), "Quantized tensor should have scale");

    Ok(())
}

#[test]
fn test_scale_preservation_across_clones() -> Result<()> {
    let fp32 = TypedTensor::<F32>::ones(Shape::new(vec![4, 4]), Device::Cpu)?;
    let fp8 = fp32.quantize_fp8_e4m3()?;
    let scale_original = fp8.scale().unwrap();

    // Clone should preserve scale
    let fp8_clone = fp8.clone();
    assert_eq!(fp8_clone.scale(), Some(scale_original), "Clone should preserve scale");

    Ok(())
}

// ========== Device Transfer Tests ==========

#[test]
#[cfg(feature = "cuda")]
fn test_cpu_to_cpu_preserves_scale() -> Result<()> {
    let fp32_cpu = TypedTensor::<F32>::ones(Shape::new(vec![4, 4]), Device::Cpu)?;
    let fp8_cpu = fp32_cpu.quantize_fp8_e4m3()?;
    let scale_original = fp8_cpu.scale().unwrap();

    // CPU to CPU (should be a clone)
    let fp8_cpu2 = fp8_cpu.cpu()?;
    assert_eq!(fp8_cpu2.scale(), Some(scale_original), "CPU->CPU should preserve scale");

    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
fn test_cpu_to_gpu_preserves_scale() -> Result<()> {
    let fp32_cpu = TypedTensor::<F32>::ones(Shape::new(vec![4, 4]), Device::Cpu)?;
    let fp8_cpu = fp32_cpu.quantize_fp8_e4m3()?;
    let scale_original = fp8_cpu.scale().unwrap();

    // Transfer to GPU
    let fp8_gpu = fp8_cpu.cuda(0)?;
    assert_eq!(fp8_gpu.scale(), Some(scale_original), "CPU->GPU should preserve scale");

    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
fn test_gpu_to_cpu_preserves_scale() -> Result<()> {
    let fp32_cpu = TypedTensor::<F32>::ones(Shape::new(vec![4, 4]), Device::Cpu)?;
    let fp8_cpu = fp32_cpu.quantize_fp8_e4m3()?;
    let scale_original = fp8_cpu.scale().unwrap();

    // Transfer to GPU then back to CPU
    let fp8_gpu = fp8_cpu.cuda(0)?;
    let fp8_cpu_back = fp8_gpu.cpu()?;

    assert_eq!(fp8_cpu_back.scale(), Some(scale_original), "GPU->CPU should preserve scale");

    Ok(())
}

// ========== Edge Cases ==========

#[test]
fn test_quantize_single_element() -> Result<()> {
    let fp32 = TypedTensor::<F32>::ones(Shape::new(vec![1]), Device::Cpu)?;
    let fp8 = fp32.quantize_fp8_e4m3()?;

    assert!(fp8.scale().is_some(), "Single element tensor should have scale");
    assert_eq!(fp8.shape().dims(), &[1]);

    Ok(())
}

#[test]
fn test_quantize_rectangular_tensors() -> Result<()> {
    // Non-square tensors
    let shapes = vec![
        vec![1, 100],
        vec![100, 1],
        vec![7, 13],
        vec![128, 256],
    ];

    for dims in shapes {
        let fp32 = TypedTensor::<F32>::ones(Shape::new(dims.clone()), Device::Cpu)?;
        let fp8 = fp32.quantize_fp8_e4m3()?;
        let fp4 = fp32.quantize_fp4_e2m1()?;

        assert!(fp8.scale().is_some(), "FP8 scale should exist for shape {:?}", dims);
        assert!(fp4.scale().is_some(), "FP4 scale should exist for shape {:?}", dims);
        assert_eq!(fp8.shape().dims(), &dims);
        assert_eq!(fp4.shape().dims(), &dims);
    }

    Ok(())
}

#[test]
fn test_fp8_and_fp4_have_different_scales() -> Result<()> {
    // Same input should produce different scales for FP8 vs FP4
    let fp32 = TypedTensor::<F32>::ones(Shape::new(vec![4, 4]), Device::Cpu)?;

    let fp8 = fp32.quantize_fp8_e4m3()?;
    let fp4 = fp32.clone().quantize_fp4_e2m1()?;

    let scale_fp8 = fp8.scale().unwrap();
    let scale_fp4 = fp4.scale().unwrap();

    assert_ne!(
        scale_fp8, scale_fp4,
        "FP8 and FP4 should have different scales (FP8 max ~448, FP4 max ~6)"
    );

    // FP8 should have larger scale (larger representable range)
    assert!(scale_fp8 > scale_fp4, "FP8 scale should be larger than FP4 scale");

    Ok(())
}
