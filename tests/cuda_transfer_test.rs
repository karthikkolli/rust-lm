//! Test CUDA data transfers between CPU and GPU

#![cfg(all(test, feature = "cuda"))]

mod cuda_test_helpers;

use rust_lm::{Tensor, Shape, Device, DType};
use cuda_test_helpers::*;

#[test]
fn test_cpu_to_cuda_transfer() {
    require_cuda!();

    println!("\n=== Testing CPU to CUDA Transfer ===");

    // Create a CPU tensor with known values
    let cpu_data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let cpu_tensor = Tensor::from_vec(
        cpu_data.clone(),
        Shape::new(vec![2, 3]),
        Device::Cpu
    ).unwrap();

    println!("Created CPU tensor with shape {:?}", cpu_tensor.shape());

    // Transfer to CUDA
    let cuda_tensor = cpu_tensor.cuda(0).unwrap();
    assert_eq!(cuda_tensor.device(), &Device::Cuda(0));
    assert_eq!(cuda_tensor.shape(), cpu_tensor.shape());
    assert_eq!(cuda_tensor.dtype(), cpu_tensor.dtype());

    println!("   ✓ Successfully transferred tensor to CUDA device 0");

    // Transfer back to CPU to verify data integrity
    let cpu_back = cuda_tensor.cpu().unwrap();
    assert_eq!(cpu_back.device(), &Device::Cpu);

    // Verify values
    for i in 0..6 {
        let value = cpu_back.get_value(i).unwrap();
        assert!((value - cpu_data[i]).abs() < 1e-6,
            "Value mismatch at index {}: expected {}, got {}", i, cpu_data[i], value);
    }

    println!("   ✓ Data integrity verified after round-trip transfer");
    println!("\n=== CPU to CUDA Transfer Test Passed! ===\n");
}

#[test]
fn test_cuda_to_cpu_transfer() {
    require_cuda!();

    println!("\n=== Testing CUDA to CPU Transfer ===");

    // Create a tensor directly on CUDA
    let cuda_tensor = Tensor::from_vec(
        vec![10.0, 20.0, 30.0, 40.0],
        Shape::new(vec![2, 2]),
        Device::Cuda(0)
    ).unwrap();

    println!("Created CUDA tensor with shape {:?}", cuda_tensor.shape());

    // Transfer to CPU
    let cpu_tensor = cuda_tensor.cpu().unwrap();
    assert_eq!(cpu_tensor.device(), &Device::Cpu);
    assert_eq!(cpu_tensor.shape(), cuda_tensor.shape());

    // Verify we can access values on CPU
    let expected = vec![10.0, 20.0, 30.0, 40.0];
    for i in 0..4 {
        let value = cpu_tensor.get_value(i).unwrap();
        assert!((value - expected[i]).abs() < 1e-6,
            "Value mismatch at index {}: expected {}, got {}", i, expected[i], value);
    }

    println!("   ✓ Successfully transferred tensor from CUDA to CPU");
    println!("   ✓ Values verified: {:?}", expected);
    println!("\n=== CUDA to CPU Transfer Test Passed! ===\n");
}

#[test]
fn test_multiple_transfers() {
    require_cuda!();

    println!("\n=== Testing Multiple Transfers ===");

    let original_data = vec![1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5];
    let shape = Shape::new(vec![2, 4]);

    // Start on CPU
    let tensor = Tensor::from_vec(original_data.clone(), shape.clone(), Device::Cpu).unwrap();
    println!("Starting with CPU tensor");

    // CPU -> CUDA -> CPU -> CUDA -> CPU
    let tensor = tensor.cuda(0).unwrap();
    println!("   Transferred to CUDA");
    assert_eq!(tensor.device(), &Device::Cuda(0));

    let tensor = tensor.cpu().unwrap();
    println!("   Transferred back to CPU");
    assert_eq!(tensor.device(), &Device::Cpu);

    let tensor = tensor.cuda(0).unwrap();
    println!("   Transferred to CUDA again");
    assert_eq!(tensor.device(), &Device::Cuda(0));

    let tensor = tensor.cpu().unwrap();
    println!("   Final transfer to CPU");
    assert_eq!(tensor.device(), &Device::Cpu);

    // Verify data integrity after multiple transfers
    for i in 0..original_data.len() {
        let value = tensor.get_value(i).unwrap();
        assert!((value - original_data[i]).abs() < 1e-6,
            "Data corruption at index {}: expected {}, got {}", i, original_data[i], value);
    }

    println!("   ✓ Data integrity maintained across multiple transfers");
    println!("\n=== Multiple Transfers Test Passed! ===\n");
}

#[test]
fn test_dtype_preserved_in_transfer() {
    require_cuda!();

    println!("\n=== Testing DType Preservation in Transfers ===");

    let dtypes = vec![
        (DType::FP32, "FP32"),
        (DType::FP16, "FP16"),
        (DType::I32, "I32"),
        (DType::I8, "I8"),
    ];

    for (dtype, name) in dtypes {
        // Create tensor with specific dtype on CPU
        let cpu_tensor = Tensor::zeros(Shape::new(vec![2, 2]), dtype, Device::Cpu).unwrap();

        // Transfer to CUDA
        let cuda_tensor = cpu_tensor.cuda(0).unwrap();
        assert_eq!(cuda_tensor.dtype(), dtype);

        // Transfer back to CPU
        let cpu_back = cuda_tensor.cpu().unwrap();
        assert_eq!(cpu_back.dtype(), dtype);

        println!("   ✓ {} dtype preserved through CPU->CUDA->CPU transfer", name);
    }

    println!("\n=== DType Preservation Test Passed! ===\n");
}

#[test]
fn test_large_tensor_transfer() {
    require_cuda!();

    println!("\n=== Testing Large Tensor Transfer ===");

    // Create a large tensor (10MB of FP32 data)
    let size = 1000 * 1000 * 10 / 4; // 2.5M elements
    let large_data: Vec<f32> = (0..size).map(|i| i as f32 * 0.1).collect();
    let shape = Shape::new(vec![500, 5000]);

    println!("Creating large tensor with {} elements ({:.1} MB)",
        size, size as f32 * 4.0 / 1_000_000.0);

    let cpu_tensor = Tensor::from_vec(large_data.clone(), shape, Device::Cpu).unwrap();

    // Transfer to CUDA
    println!("Transferring to CUDA...");
    let cuda_tensor = cpu_tensor.cuda(0).unwrap();
    assert_eq!(cuda_tensor.device(), &Device::Cuda(0));

    // Transfer back
    println!("Transferring back to CPU...");
    let cpu_back = cuda_tensor.cpu().unwrap();

    // Spot check some values
    let indices = vec![0, 1000, 10000, 100000, size - 1];
    for &idx in &indices {
        let value = cpu_back.get_value(idx).unwrap();
        let expected = idx as f32 * 0.1;
        assert!((value - expected).abs() < 1e-4,
            "Value mismatch at index {}: expected {}, got {}", idx, expected, value);
    }

    println!("   ✓ Large tensor transferred successfully");
    println!("   ✓ Spot checks passed at indices: {:?}", indices);
    println!("\n=== Large Tensor Transfer Test Passed! ===\n");
}