//! Tests for overflow behavior in FP4/FP8 operations
//!
//! These tests demonstrate what happens when matmul and other operations
//! produce results that exceed the representable range of low-precision formats.

use rust_lm::{Tensor, Shape, Device, DType};

#[test]
fn test_fp8_e4m3_matmul_overflow() {
    // FP8 E4M3: max value ≈ 448 (2^8 with 3 mantissa bits)
    // has_special_values = true, so overflow → infinity

    // Create matrices that will overflow when multiplied
    let a = Tensor::from_vec(
        vec![100.0, 100.0, 100.0, 100.0],
        Shape::new(vec![2, 2]),
        Device::Cpu,
    ).unwrap();

    let b = Tensor::from_vec(
        vec![10.0, 10.0, 10.0, 10.0],
        Shape::new(vec![2, 2]),
        Device::Cpu,
    ).unwrap();

    // Convert to FP8 E4M3
    let a_fp8 = a.to_dtype(DType::FP8E4M3).unwrap();
    let b_fp8 = b.to_dtype(DType::FP8E4M3).unwrap();

    // Matmul: [100, 100] @ [10, 10] = [2000, 2000]
    //         [100, 100]   [10, 10]   [2000, 2000]
    // 2000 > 448 (max FP8 E4M3) → should overflow to infinity

    // NOTE: matmul computes in FP32, returns FP32
    // We need to convert back to FP8 to see overflow behavior
    let result_fp32 = a_fp8.matmul(&b_fp8).unwrap();
    let result = result_fp32.to_dtype(DType::FP8E4M3).unwrap();

    println!("FP8 E4M3 matmul overflow test:");
    println!("  Input A (FP8): 100, 100, 100, 100");
    println!("  Input B (FP8): 10, 10, 10, 10");
    println!("  Matmul computed in FP32: ≈2000 per element");
    println!("  Converting FP32 result → FP8 E4M3 (max ≈448)");

    // Check result values - should be infinity
    for i in 0..4 {
        let val = result.get_value(i).unwrap();
        println!("  Result[{}]: {} (is_infinite: {})", i, val, val.is_infinite());
        assert!(val.is_infinite(), "Expected infinity from overflow, got {}", val);
    }
}

#[test]
fn test_fp8_e5m2_matmul_overflow() {
    // FP8 E5M2: max value ≈ 57,344 (2^15 with 2 mantissa bits)
    // has_special_values = true, so overflow → infinity

    let a = Tensor::from_vec(
        vec![1000.0, 1000.0, 1000.0, 1000.0],
        Shape::new(vec![2, 2]),
        Device::Cpu,
    ).unwrap();

    let b = Tensor::from_vec(
        vec![100.0, 100.0, 100.0, 100.0],
        Shape::new(vec![2, 2]),
        Device::Cpu,
    ).unwrap();

    let a_fp8 = a.to_dtype(DType::FP8E5M2).unwrap();
    let b_fp8 = b.to_dtype(DType::FP8E5M2).unwrap();

    // Matmul: 1000*100 + 1000*100 = 200,000
    // 200,000 > 57,344 → infinity
    let result_fp32 = a_fp8.matmul(&b_fp8).unwrap();
    let result = result_fp32.to_dtype(DType::FP8E5M2).unwrap();

    println!("\nFP8 E5M2 matmul overflow test:");
    println!("  Matmul computed in FP32: ≈200,000");
    println!("  Converting to FP8 E5M2 (max ≈57,344)");

    for i in 0..4 {
        let val = result.get_value(i).unwrap();
        println!("  Result[{}]: {} (is_infinite: {})", i, val, val.is_infinite());
        assert!(val.is_infinite(), "Expected infinity from overflow, got {}", val);
    }
}

#[test]
fn test_fp4_matmul_overflow_clamping() {
    // FP4 E2M1: max value ≈ 6 (2^2 with 1 mantissa bit)
    // has_special_values = false, so overflow → CLAMPS to max value

    let a = Tensor::from_vec(
        vec![3.0, 3.0, 3.0, 3.0],
        Shape::new(vec![2, 2]),
        Device::Cpu,
    ).unwrap();

    let b = Tensor::from_vec(
        vec![2.0, 2.0, 2.0, 2.0],
        Shape::new(vec![2, 2]),
        Device::Cpu,
    ).unwrap();

    let a_fp4 = a.to_dtype(DType::FP4E2M1).unwrap();
    let b_fp4 = b.to_dtype(DType::FP4E2M1).unwrap();

    // Matmul: 3*2 + 3*2 = 12
    // 12 > 6 (max FP4) → should clamp to max value
    let result_fp32 = a_fp4.matmul(&b_fp4).unwrap();
    let result = result_fp32.to_dtype(DType::FP4E2M1).unwrap();

    println!("\nFP4 E2M1 matmul overflow test (CLAMPING):");
    println!("  Matmul computed in FP32: ≈12");
    println!("  Converting to FP4 E2M1 (max ≈6)");
    println!("  FP4 does NOT have infinity, so it CLAMPS to max value");

    for i in 0..4 {
        let val = result.get_value(i).unwrap();
        println!("  Result[{}]: {} (NOT infinity - clamped)", i, val);
        assert!(!val.is_infinite(), "FP4 should not produce infinity");
        assert!(val > 2.0 && val < 7.0, "Expected clamping near 6, got {}", val);
    }
}

#[test]
fn test_fp8_underflow() {
    // Test underflow to zero
    let a = Tensor::from_vec(
        vec![0.0001, 0.0001, 0.0001, 0.0001],
        Shape::new(vec![2, 2]),
        Device::Cpu,
    ).unwrap();

    let b = Tensor::from_vec(
        vec![0.001, 0.001, 0.001, 0.001],
        Shape::new(vec![2, 2]),
        Device::Cpu,
    ).unwrap();

    let a_fp8 = a.to_dtype(DType::FP8E4M3).unwrap();
    let b_fp8 = b.to_dtype(DType::FP8E4M3).unwrap();

    // Matmul: 0.0001 * 0.001 = 0.0000001 (very small)
    let result = a_fp8.matmul(&b_fp8).unwrap();

    println!("\nFP8 E4M3 underflow test:");
    println!("  Very small values should underflow to zero or denormals");

    for i in 0..4 {
        let val = result.get_value(i).unwrap();
        println!("  Result[{}]: {} (underflow)", i, val);
        // Should be very small or zero
        assert!(val.abs() < 0.01, "Expected small value, got {}", val);
    }
}

#[test]
fn test_overflow_behavior_comparison() {
    println!("\n=== Overflow Behavior Summary ===\n");

    // Test a value that overflows all formats
    let large_value = 10000.0;

    println!("Testing value: {}", large_value);
    println!();

    // FP8 E5M2 (max ≈ 57,344)
    let fp8_e5m2 = Tensor::from_vec(vec![large_value], vec![1], Device::Cpu).unwrap()
        .to_dtype(DType::FP8E5M2).unwrap();
    let val_e5m2 = fp8_e5m2.get_value(0).unwrap();
    println!("FP8 E5M2 (max ≈57,344):");
    println!("  Value: {}", val_e5m2);
    println!("  Behavior: {} (has_special_values=true)",
        if val_e5m2.is_infinite() { "INFINITY" } else { "CLAMPED" });

    // FP8 E4M3 (max ≈ 448)
    let fp8_e4m3 = Tensor::from_vec(vec![large_value], vec![1], Device::Cpu).unwrap()
        .to_dtype(DType::FP8E4M3).unwrap();
    let val_e4m3 = fp8_e4m3.get_value(0).unwrap();
    println!("\nFP8 E4M3 (max ≈448):");
    println!("  Value: {}", val_e4m3);
    println!("  Behavior: {} (has_special_values=true)",
        if val_e4m3.is_infinite() { "INFINITY" } else { "CLAMPED" });

    // FP4 E2M1 (max ≈ 6)
    let fp4 = Tensor::from_vec(vec![large_value], vec![1], Device::Cpu).unwrap()
        .to_dtype(DType::FP4E2M1).unwrap();
    let val_fp4 = fp4.get_value(0).unwrap();
    println!("\nFP4 E2M1 (max ≈6):");
    println!("  Value: {}", val_fp4);
    println!("  Behavior: {} (has_special_values=false)",
        if val_fp4.is_infinite() { "INFINITY" } else { "CLAMPED" });

    println!("\n=== Key Differences ===");
    println!("- FP8 formats: Support infinity, overflow → inf");
    println!("- FP4 format: NO infinity support, overflow → clamps to max value");
    println!("- This matches IEEE 754-like behavior for FP8");
    println!("- FP4 is too limited for special values, uses saturation arithmetic");
}

#[test]
fn test_accumulation_overflow() {
    // Test overflow from accumulation in matmul (realistic scenario)
    // This simulates what happens in a real neural network layer

    println!("\n=== Accumulation Overflow Test ===");
    println!("Simulating a [1, 100] @ [100, 1] matmul in FP8 E4M3");

    // Create vectors that sum to overflow
    // Each value is 10, we have 100 of them
    // Expected: 10 * 10 * 100 = 10,000 (overflows 448)
    let a_data = vec![10.0; 100];
    let b_data = vec![10.0; 100];

    let a = Tensor::from_vec(a_data, vec![1, 100], Device::Cpu).unwrap();
    let b = Tensor::from_vec(b_data, vec![100, 1], Device::Cpu).unwrap();

    let a_fp8 = a.to_dtype(DType::FP8E4M3).unwrap();
    let b_fp8 = b.to_dtype(DType::FP8E4M3).unwrap();

    // This is common in neural networks: many small activations accumulated
    let result_fp32 = a_fp8.matmul(&b_fp8).unwrap();
    let result = result_fp32.to_dtype(DType::FP8E4M3).unwrap();
    let val = result.get_value(0).unwrap();

    println!("Expected mathematical result: 10,000");
    println!("FP8 E4M3 max: ≈448");
    println!("Result after FP32→FP8 conversion: {}", val);
    println!("Is infinite: {}", val.is_infinite());

    assert!(val.is_infinite(), "Large accumulation should overflow to infinity");

    println!("\n⚠️  IMPORTANT: In real ML systems:");
    println!("   - This is why FP8 training uses loss scaling");
    println!("   - Accumulation typically done in higher precision (FP16/FP32)");
    println!("   - Only weights/activations stored in FP8, compute in FP16+");
}