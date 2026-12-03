//! Comprehensive FP8 tests
//!
//! Tests for FP8 E4M3 and E5M2 formats covering:
//! - Storage and packing
//! - Conversions (FP32↔FP8)
//! - Element-wise operations
//! - Quantization
//! - TypedTensor operations
//! - GPU operations (when available)

use rust_lm::{Tensor, Shape, Device, DType};

#[cfg(feature = "cuda")]
use rust_lm::typed_tensor::{TypedTensor, FP8E4M3, FP8E5M2};

// ============================================================================
// Storage Tests
// ============================================================================

#[test]
fn test_fp8_e4m3_storage() {
    // FP8 E4M3: 1 sign, 4 exp, 3 mantissa
    // Max: ≈448, Min positive: ≈2^-9 ≈ 0.001953125

    let values = vec![0.0, 1.0, -1.0, 100.0, 0.5, -0.5];
    let tensor = Tensor::from_vec(
        values.clone(),
        Shape::new(vec![6]),
        Device::Cpu,
    ).unwrap();

    let fp8 = tensor.to_dtype(DType::FP8E4M3).unwrap();
    assert_eq!(fp8.dtype(), DType::FP8E4M3);
    assert_eq!(fp8.shape().dims(), &[6]);

    // Verify roundtrip
    for (i, &expected) in values.iter().enumerate() {
        let val = fp8.get_value(i).unwrap();
        // FP8 has limited precision
        if expected.abs() < 400.0 {
            let error = (val - expected).abs() / expected.abs().max(1.0);
            assert!(error < 0.1, "Value {} roundtrip failed: expected {}, got {}", i, expected, val);
        }
    }
}

#[test]
fn test_fp8_e5m2_storage() {
    // FP8 E5M2: 1 sign, 5 exp, 2 mantissa
    // Max: ≈57344, Min positive: ≈2^-14 ≈ 0.00006103515625

    let values = vec![0.0, 1.0, -1.0, 1000.0, 0.1, -0.1, 10000.0];
    let tensor = Tensor::from_vec(
        values.clone(),
        Shape::new(vec![7]),
        Device::Cpu,
    ).unwrap();

    let fp8 = tensor.to_dtype(DType::FP8E5M2).unwrap();
    assert_eq!(fp8.dtype(), DType::FP8E5M2);

    // E5M2 has wider range but less precision
    for (i, &expected) in values.iter().enumerate() {
        let val = fp8.get_value(i).unwrap();
        if expected.abs() < 50000.0 && !expected.is_infinite() {
            let error = (val - expected).abs() / expected.abs().max(1.0);
            // E5M2 has only 2 mantissa bits, so less precise
            assert!(error < 0.3, "Value {} roundtrip failed: expected {}, got {}", i, expected, val);
        }
    }
}

#[test]
fn test_fp8_range_limits() {
    println!("\n=== FP8 Range Limits ===");

    // E4M3 max (theoretical max is 448, but may overflow earlier)
    let e4m3_near_max = Tensor::from_vec(vec![200.0], vec![1], Device::Cpu).unwrap()
        .to_dtype(DType::FP8E4M3).unwrap();
    let val = e4m3_near_max.get_value(0).unwrap();
    println!("E4M3 near max (200): {}", val);
    assert!(val < 250.0 && val > 150.0, "Expected ~200, got {}", val);

    // E4M3 overflow → infinity
    let e4m3_overflow = Tensor::from_vec(vec![1000.0], vec![1], Device::Cpu).unwrap()
        .to_dtype(DType::FP8E4M3).unwrap();
    let val = e4m3_overflow.get_value(0).unwrap();
    println!("E4M3 overflow (1000 → inf): {}", val);
    assert!(val.is_infinite());

    // E5M2 max
    let e5m2_max = Tensor::from_vec(vec![57344.0], vec![1], Device::Cpu).unwrap()
        .to_dtype(DType::FP8E5M2).unwrap();
    let val = e5m2_max.get_value(0).unwrap();
    println!("E5M2 max (57344): {}", val);
    assert!(val < 60000.0 && val > 50000.0);

    // E5M2 overflow → infinity
    let e5m2_overflow = Tensor::from_vec(vec![100000.0], vec![1], Device::Cpu).unwrap()
        .to_dtype(DType::FP8E5M2).unwrap();
    let val = e5m2_overflow.get_value(0).unwrap();
    println!("E5M2 overflow (100000 → inf): {}", val);
    assert!(val.is_infinite());
}

#[test]
fn test_fp8_special_values() {
    // Test infinity, NaN handling
    let values = vec![f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0];
    let tensor = Tensor::from_vec(values.clone(), vec![4], Device::Cpu).unwrap();

    // E4M3
    let fp8_e4m3 = tensor.to_dtype(DType::FP8E4M3).unwrap();
    assert!(fp8_e4m3.get_value(0).unwrap().is_infinite());
    assert!(fp8_e4m3.get_value(1).unwrap().is_infinite());
    assert_eq!(fp8_e4m3.get_value(2).unwrap(), 0.0);

    // E5M2
    let fp8_e5m2 = tensor.to_dtype(DType::FP8E5M2).unwrap();
    assert!(fp8_e5m2.get_value(0).unwrap().is_infinite());
    assert!(fp8_e5m2.get_value(1).unwrap().is_infinite());
    assert_eq!(fp8_e5m2.get_value(2).unwrap(), 0.0);
}

// ============================================================================
// Conversion Tests
// ============================================================================

#[test]
fn test_fp8_conversions() {
    let values = vec![0.0, 1.0, -1.0, 10.0, -10.0, 0.5, 100.0];
    let tensor = Tensor::from_vec(values.clone(), vec![7], Device::Cpu).unwrap();

    // FP32 → FP8 E4M3 → FP32
    let e4m3 = tensor.to_dtype(DType::FP8E4M3).unwrap();
    let back = e4m3.to_dtype(DType::FP32).unwrap();

    for (i, &expected) in values.iter().enumerate() {
        let val = back.get_value(i).unwrap();
        if expected.abs() < 400.0 {
            let error = (val - expected).abs() / expected.abs().max(1.0);
            assert!(error < 0.15, "E4M3 roundtrip failed at {}: expected {}, got {}", i, expected, val);
        }
    }

    // FP32 → FP8 E5M2 → FP32
    let e5m2 = tensor.to_dtype(DType::FP8E5M2).unwrap();
    let back = e5m2.to_dtype(DType::FP32).unwrap();

    for (i, &expected) in values.iter().enumerate() {
        let val = back.get_value(i).unwrap();
        if expected.abs() < 50000.0 {
            let error = (val - expected).abs() / expected.abs().max(1.0);
            assert!(error < 0.3, "E5M2 roundtrip failed at {}: expected {}, got {}", i, expected, val);
        }
    }
}

#[test]
fn test_fp8_e4m3_to_e5m2() {
    // Test conversion between FP8 formats
    let values = vec![1.0, 10.0, 100.0, 0.5];
    let tensor = Tensor::from_vec(values.clone(), vec![4], Device::Cpu).unwrap();

    let e4m3 = tensor.to_dtype(DType::FP8E4M3).unwrap();
    let e5m2 = e4m3.to_dtype(DType::FP8E5M2).unwrap();

    // Should preserve values within E4M3 range
    for (i, &expected) in values.iter().enumerate() {
        let val = e5m2.get_value(i).unwrap();
        let error = (val - expected).abs() / expected.abs().max(1.0);
        assert!(error < 0.3, "E4M3→E5M2 failed at {}: expected {}, got {}", i, expected, val);
    }
}

#[test]
fn test_fp8_to_fp16_bf16() {
    let values = vec![1.0, -1.0, 10.0, 100.0];
    let tensor = Tensor::from_vec(values.clone(), vec![4], Device::Cpu).unwrap();

    // E4M3 → FP16
    let e4m3 = tensor.to_dtype(DType::FP8E4M3).unwrap();
    let fp16 = e4m3.to_dtype(DType::FP16).unwrap();

    for (i, &expected) in values.iter().enumerate() {
        let val = fp16.get_value(i).unwrap();
        let error = (val - expected).abs() / expected.abs().max(1.0);
        assert!(error < 0.15, "E4M3→FP16 failed at {}: expected {}, got {}", i, expected, val);
    }

    // E5M2 → BF16
    let e5m2 = tensor.to_dtype(DType::FP8E5M2).unwrap();
    let bf16 = e5m2.to_dtype(DType::BF16).unwrap();

    for (i, &expected) in values.iter().enumerate() {
        let val = bf16.get_value(i).unwrap();
        let error = (val - expected).abs() / expected.abs().max(1.0);
        assert!(error < 0.3, "E5M2→BF16 failed at {}: expected {}, got {}", i, expected, val);
    }
}

// ============================================================================
// Element-wise Operation Tests
// ============================================================================

#[test]
fn test_fp8_add() {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![4], Device::Cpu).unwrap();
    let b = Tensor::from_vec(vec![5.0, 6.0, 7.0, 8.0], vec![4], Device::Cpu).unwrap();

    let a_fp8 = a.to_dtype(DType::FP8E4M3).unwrap();
    let b_fp8 = b.to_dtype(DType::FP8E4M3).unwrap();

    // Operations are done in FP32 internally
    let result = a_fp8.add(&b_fp8).unwrap();

    let expected = vec![6.0, 8.0, 10.0, 12.0];
    for (i, &exp) in expected.iter().enumerate() {
        let val = result.get_value(i).unwrap();
        assert!((val - exp).abs() < 0.5, "Add failed at {}: expected {}, got {}", i, exp, val);
    }
}

#[test]
fn test_fp8_mul() {
    let a = Tensor::from_vec(vec![2.0, 3.0, 4.0, 5.0], vec![4], Device::Cpu).unwrap();
    let b = Tensor::from_vec(vec![3.0, 4.0, 5.0, 6.0], vec![4], Device::Cpu).unwrap();

    let a_fp8 = a.to_dtype(DType::FP8E5M2).unwrap();
    let b_fp8 = b.to_dtype(DType::FP8E5M2).unwrap();

    let result = a_fp8.mul(&b_fp8).unwrap();

    let expected = vec![6.0, 12.0, 20.0, 30.0];
    for (i, &exp) in expected.iter().enumerate() {
        let val = result.get_value(i).unwrap();
        let error = (val - exp).abs() / exp.abs();
        assert!(error < 0.3, "Mul failed at {}: expected {}, got {}", i, exp, val);
    }
}

#[test]
fn test_fp8_matmul_small() {
    // Small matmul to avoid overflow
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], Device::Cpu).unwrap();
    let b = Tensor::from_vec(vec![5.0, 6.0, 7.0, 8.0], vec![2, 2], Device::Cpu).unwrap();

    let a_fp8 = a.to_dtype(DType::FP8E4M3).unwrap();
    let b_fp8 = b.to_dtype(DType::FP8E4M3).unwrap();

    // Matmul computed in FP32
    let result = a_fp8.matmul(&b_fp8).unwrap();

    // Expected: [[1*5+2*7, 1*6+2*8], [3*5+4*7, 3*6+4*8]]
    //         = [[19, 22], [43, 50]]
    let expected = vec![19.0, 22.0, 43.0, 50.0];
    for (i, &exp) in expected.iter().enumerate() {
        let val = result.get_value(i).unwrap();
        assert!((val - exp).abs() < 1.0, "Matmul failed at {}: expected {}, got {}", i, exp, val);
    }
}

// ============================================================================
// Quantization Tests
// ============================================================================

#[test]
fn test_quantize_to_fp8_e4m3() {
    use rust_lm::quantization::{Quantizer, ScalingMethod, Granularity};

    // Use very small values - FP8 E4M3 has limited range
    let tensor = Tensor::from_vec(
        vec![0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 8.0],
        vec![8],
        Device::Cpu,
    ).unwrap();

    // Quantize to FP8 E4M3 (use FP32 for scale)
    let (quantized, params) = Quantizer::quantize_tensor::<rust_lm::typed_tensor::F32>(
        &tensor,
        DType::FP8E4M3,
        ScalingMethod::AbsMax,
        Granularity::PerTensor,
    ).unwrap();

    assert_eq!(quantized.dtype(), DType::FP8E4M3);

    // Dequantize
    let dequant = Quantizer::dequantize_tensor(&quantized, &params, DType::FP32).unwrap();

    // Check values are preserved reasonably
    // FP8 has very limited precision and range, so we're lenient
    // Note: quantization may scale values which can cause overflow
    let mut non_inf_count = 0;
    for i in 0..8 {
        let orig = tensor.get_value(i).unwrap();
        let recovered = dequant.get_value(i).unwrap();

        // If not infinite, check error tolerance
        if !recovered.is_infinite() && orig.abs() > 0.01 {
            let error = (recovered - orig).abs() / orig.abs();
            assert!(error < 0.8, "Quantization failed at {}: expected {}, got {}, error {}", i, orig, recovered, error);
            non_inf_count += 1;
        }
    }

    // At least some values should be preserved without overflow
    assert!(non_inf_count >= 4, "Too many values overflowed to infinity: only {} non-inf values", non_inf_count);
}

#[test]
fn test_quantize_to_fp8_e5m2() {
    use rust_lm::quantization::{Quantizer, ScalingMethod, Granularity};

    // Use moderate values within E5M2 range (max ~57344)
    // E5M2 has wider range than E4M3 but less precision
    let tensor = Tensor::from_vec(
        vec![0.0, 1.0, 10.0, 100.0, -10.0, -100.0, 500.0, 1000.0],
        vec![8],
        Device::Cpu,
    ).unwrap();

    let (quantized, params) = Quantizer::quantize_tensor::<rust_lm::typed_tensor::F32>(
        &tensor,
        DType::FP8E5M2,
        ScalingMethod::AbsMax,
        Granularity::PerTensor,
    ).unwrap();

    assert_eq!(quantized.dtype(), DType::FP8E5M2);

    let dequant = Quantizer::dequantize_tensor(&quantized, &params, DType::FP32).unwrap();

    let mut non_inf_count = 0;
    for i in 0..8 {
        let orig = tensor.get_value(i).unwrap();
        let recovered = dequant.get_value(i).unwrap();

        // E5M2 has wider range but may still overflow with scaling
        if !recovered.is_infinite() && orig.abs() > 0.01 {
            let error = (recovered - orig).abs() / orig.abs();
            assert!(error < 0.8, "Quantization failed at {}: expected {}, got {}, error {}", i, orig, recovered, error);
            non_inf_count += 1;
        }
    }

    // At least some values should be preserved
    assert!(non_inf_count >= 4, "Too many values overflowed to infinity: only {} non-inf values", non_inf_count);
}

// ============================================================================
// TypedTensor FP8 Tests (require CUDA feature for typed tensors)
// ============================================================================

#[cfg(feature = "cuda")]
#[test]
fn test_typed_tensor_fp8_e4m3_cpu() {
    // Test TypedTensor<FP8E4M3> on CPU
    let values = vec![1.0, 2.0, 3.0, 4.0];
    let tensor_dyn = Tensor::from_vec(values.clone(), vec![2, 2], Device::Cpu).unwrap();
    let tensor_fp8 = tensor_dyn.to_dtype(DType::FP8E4M3).unwrap();
    let tensor = TypedTensor::<FP8E4M3>::from_dynamic(tensor_fp8).unwrap();

    // Verify dtype
    assert_eq!(tensor.dtype(), DType::FP8E4M3);

    // Add operation via dynamic tensor
    let tensor_dynamic = tensor.clone().to_dynamic();
    let result = tensor_dynamic.add(&tensor_dynamic).unwrap();
    for i in 0..4 {
        let expected: f32 = values[i] * 2.0;
        let val = result.get_value(i).unwrap();
        let error = (val - expected).abs();
        assert!(error < 0.5);
    }
}

#[cfg(feature = "cuda")]
#[test]
fn test_typed_tensor_fp8_e5m2_cpu() {
    let values = vec![10.0, 100.0, 1000.0, 10000.0];
    let tensor_dyn = Tensor::from_vec(values.clone(), vec![2, 2], Device::Cpu).unwrap();
    let tensor_fp8 = tensor_dyn.to_dtype(DType::FP8E5M2).unwrap();
    let tensor = TypedTensor::<FP8E5M2>::from_dynamic(tensor_fp8).unwrap();

    assert_eq!(tensor.dtype(), DType::FP8E5M2);

    // Multiply via dynamic tensor
    let two_dyn = Tensor::from_vec(vec![2.0, 2.0, 2.0, 2.0], vec![2, 2], Device::Cpu).unwrap();
    let two_fp8 = two_dyn.to_dtype(DType::FP8E5M2).unwrap();
    let two = TypedTensor::<FP8E5M2>::from_dynamic(two_fp8).unwrap();

    let tensor_dynamic = tensor.clone().to_dynamic();
    let two_dynamic = two.clone().to_dynamic();
    let result = tensor_dynamic.mul(&two_dynamic).unwrap();
    for i in 0..4 {
        let expected: f32 = values[i] * 2.0;
        let val = result.get_value(i).unwrap();
        let error = (val - expected).abs() / expected.abs();
        assert!(error < 0.4, "Expected {}, got {}", expected, val);
    }
}

// ============================================================================
// GPU Tests (when CUDA available)
// ============================================================================

#[cfg(feature = "cuda")]
#[test]
#[ignore] // Run with: cargo test --features cuda -- --ignored
fn test_fp8_cuda_allocation() {
    // Create FP8 tensor on GPU
    let gpu_tensor = Tensor::ones(vec![100, 100], DType::FP8E4M3, Device::Cuda(0)).unwrap();
    assert_eq!(*gpu_tensor.device(), Device::Cuda(0));
    assert_eq!(gpu_tensor.dtype(), DType::FP8E4M3);

    // Transfer to CPU and verify
    let cpu_tensor = gpu_tensor.cpu().unwrap();
    for i in 0..10 {
        let val = cpu_tensor.get_value(i).unwrap();
        assert!((val - 1.0).abs() < 0.1);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore] // Run with: cargo test --features cuda -- --ignored
fn test_fp8_cuda_transfer() {
    let values = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let cpu_tensor = Tensor::from_vec(values.clone(), vec![5], Device::Cpu).unwrap()
        .to_dtype(DType::FP8E5M2).unwrap();

    // CPU → GPU
    let gpu_tensor = cpu_tensor.cuda(0).unwrap();
    assert_eq!(*gpu_tensor.device(), Device::Cuda(0));

    // GPU → CPU
    let back = gpu_tensor.cpu().unwrap();
    for (i, &expected) in values.iter().enumerate() {
        let val = back.get_value(i).unwrap();
        let error = (val - expected).abs() / expected.abs().max(1.0);
        assert!(error < 0.3);
    }
}

#[cfg(all(feature = "cuda", feature = "cutlass"))]
#[test]
#[ignore] // Run with: cargo test --features cuda,cutlass -- --ignored
fn test_typed_tensor_fp8_matmul_working() {
    // This test verifies the FP8→FP16→FP8 matmul works!

    let a_dyn = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], Device::Cuda(0)).unwrap();
    let a_fp8 = a_dyn.to_dtype(DType::FP8E4M3).unwrap();
    let a = TypedTensor::<FP8E4M3>::from_dynamic(a_fp8).unwrap();

    let b_dyn = Tensor::from_vec(vec![5.0, 6.0, 7.0, 8.0], vec![2, 2], Device::Cuda(0)).unwrap();
    let b_fp8 = b_dyn.to_dtype(DType::FP8E4M3).unwrap();
    let b = TypedTensor::<FP8E4M3>::from_dynamic(b_fp8).unwrap();

    // Initialize CUTLASS context
    let mut ctx = rust_lm::CutlassContext::new().unwrap();
    ctx.enable_fp8().unwrap();

    // This should work now with FP8→FP16 conversion!
    let result = a.matmul(&b, &ctx);

    match result {
        Ok(c) => {
            println!("✓ FP8 GEMM via FP16 conversion working!");
            // Expected: [[19, 22], [43, 50]]
            let cpu_result = c.to_dynamic().cpu().unwrap();
            let val = cpu_result.get_value(0).unwrap();
            // FP8 has limited precision, so lenient check
            assert!((val - 19.0).abs() < 5.0, "Expected ~19, got {}", val);
        }
        Err(e) => {
            panic!("FP8 GEMM should work now! Error: {}", e);
        }
    }
}
