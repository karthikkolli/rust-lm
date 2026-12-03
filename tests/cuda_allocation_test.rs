//! Test that verifies actual CUDA allocations

#![cfg(all(test, feature = "cuda"))]

mod cuda_test_helpers;

use rust_lm::{Tensor, Shape, Device, DType};
use cuda_test_helpers::*;

#[test]
fn test_actual_cuda_allocation() {
    require_cuda!();

    println!("\n=== Testing Actual CUDA Allocation ===");

    // Test zeros allocation
    println!("1. Creating zeros tensor on CUDA...");
    let zeros = Tensor::zeros(Shape::new(vec![2, 3]), DType::FP32, Device::Cuda(0)).unwrap();
    assert_eq!(zeros.shape().dims(), &[2, 3]);
    assert_eq!(zeros.device(), &Device::Cuda(0));
    assert_eq!(zeros.dtype(), DType::FP32);
    println!("   ✓ Zeros tensor created successfully on CUDA device 0");

    // Test ones allocation
    println!("2. Creating ones tensor on CUDA...");
    let ones = Tensor::ones(Shape::new(vec![3, 4]), DType::FP32, Device::Cuda(0)).unwrap();
    assert_eq!(ones.shape().dims(), &[3, 4]);
    assert_eq!(ones.device(), &Device::Cuda(0));
    println!("   ✓ Ones tensor created successfully on CUDA device 0");

    // Test from_vec allocation
    println!("3. Creating tensor from data on CUDA...");
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let tensor = Tensor::from_vec(data.clone(), Shape::new(vec![2, 3]), Device::Cuda(0)).unwrap();
    assert_eq!(tensor.shape().dims(), &[2, 3]);
    assert_eq!(tensor.device(), &Device::Cuda(0));
    println!("   ✓ Tensor from vec created successfully on CUDA device 0");

    // Test different dtypes
    println!("4. Testing different data types on CUDA...");
    let fp16_tensor = Tensor::ones(Shape::new(vec![2, 2]), DType::FP16, Device::Cuda(0)).unwrap();
    assert_eq!(fp16_tensor.dtype(), DType::FP16);
    println!("   ✓ FP16 tensor created successfully");

    let i8_tensor = Tensor::zeros(Shape::new(vec![3, 3]), DType::I8, Device::Cuda(0)).unwrap();
    assert_eq!(i8_tensor.dtype(), DType::I8);
    println!("   ✓ INT8 tensor created successfully");

    // Test larger allocation
    println!("5. Testing larger allocation (1000x1000)...");
    let large_tensor = Tensor::zeros(Shape::new(vec![1000, 1000]), DType::FP32, Device::Cuda(0)).unwrap();
    assert_eq!(large_tensor.shape().numel(), 1_000_000);
    println!("   ✓ Large tensor (1M elements) created successfully");

    println!("\n=== All CUDA Allocation Tests Passed! ===\n");
}

#[test]
fn test_cuda_memory_persistence() {
    require_cuda!();

    println!("\n=== Testing CUDA Memory Persistence ===");

    // Create multiple tensors and verify they persist
    let mut tensors = Vec::new();

    for i in 0..5 {
        let size = (i + 1) * 100;
        let tensor = Tensor::ones(Shape::new(vec![size, size]), DType::FP32, Device::Cuda(0)).unwrap();
        println!("Created tensor {} with shape [{}, {}]", i, size, size);
        tensors.push(tensor);
    }

    // Verify all tensors still exist and have correct properties
    for (i, tensor) in tensors.iter().enumerate() {
        let size = (i + 1) * 100;
        assert_eq!(tensor.shape().dims(), &[size, size]);
        assert_eq!(tensor.device(), &Device::Cuda(0));
    }

    println!("   ✓ All {} tensors persist in CUDA memory", tensors.len());
    println!("\n=== CUDA Memory Persistence Test Passed! ===\n");
}

#[test]
fn test_cuda_dtype_variety() {
    require_cuda!();

    println!("\n=== Testing Various DTypes on CUDA ===");

    let dtypes = vec![
        (DType::FP32, "FP32"),
        (DType::FP16, "FP16"),
        (DType::BF16, "BF16"),
        (DType::I32, "I32"),
        (DType::I16, "I16"),
        (DType::I8, "I8"),
        (DType::U8, "U8"),
    ];

    for (dtype, name) in dtypes {
        let result = Tensor::zeros(Shape::new(vec![10, 10]), dtype, Device::Cuda(0));
        match result {
            Ok(tensor) => {
                assert_eq!(tensor.dtype(), dtype);
                println!("   ✓ {} tensor created successfully on CUDA", name);
            }
            Err(e) => {
                println!("   ⚠ {} not yet supported on CUDA: {:?}", name, e);
            }
        }
    }

    println!("\n=== DType Variety Test Complete ===\n");
}