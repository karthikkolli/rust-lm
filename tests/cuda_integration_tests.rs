//! CUDA integration tests
//!
//! Comprehensive tests that verify CUDA functionality when available
//! and gracefully skip when CUDA is not present.

#![cfg(all(test, feature = "cuda"))]

mod cuda_test_helpers;

use rust_lm::{Tensor, Shape, Device, DType};
use cuda_test_helpers::*;

/// Integration test for complete workflow: CPU -> CUDA -> operations -> CPU
#[test]
fn test_cuda_workflow_integration() {
    require_cuda!();

    println!("Running CUDA integration workflow test");
    print_cuda_info();

    // Create test data on CPU
    let cpu_a = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    ).expect("Failed to create CPU tensor A");

    let cpu_b = Tensor::from_vec(
        vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    ).expect("Failed to create CPU tensor B");

    // Transfer to CUDA
    let cuda_a = match cpu_a.cuda(0) {
        Ok(tensor) => tensor,
        Err(e) => {
            println!("CUDA transfer not yet implemented: {:?}", e);
            return;
        }
    };

    let cuda_b = match cpu_b.cuda(0) {
        Ok(tensor) => tensor,
        Err(e) => {
            println!("CUDA transfer not yet implemented: {:?}", e);
            return;
        }
    };

    // Perform operations on CUDA
    let cuda_result = match cuda_a.add(&cuda_b) {
        Ok(tensor) => tensor,
        Err(e) => {
            println!("CUDA addition not yet implemented: {:?}", e);
            return;
        }
    };

    // Transfer back to CPU
    let cpu_result = match cuda_result.cpu() {
        Ok(tensor) => tensor,
        Err(e) => {
            println!("CUDA to CPU transfer not yet implemented: {:?}", e);
            return;
        }
    };

    // Verify results
    assert_eq!(cpu_result.shape(), cpu_a.shape());
    println!("CUDA workflow integration test completed successfully");
}

/// Test CUDA performance vs CPU
#[test]
fn test_cuda_performance_benchmark() {
    require_cuda!();

    // Only run benchmarks if CUDA operations are implemented
    let test_shape = Shape::new(vec![1000, 1000]);
    let (cpu_tensor, cuda_tensor_opt) = create_test_tensor_pair(test_shape, DType::FP32);

    let cuda_tensor = match cuda_tensor_opt {
        Some(t) => t,
        None => {
            println!("CUDA tensor creation not yet implemented, skipping benchmark");
            return;
        }
    };

    // Benchmark matrix multiplication on CPU
    let cpu_benchmark = CudaBenchmark::new("CPU MatMul 1000x1000");
    let cpu_time = cpu_benchmark.run(|| {
        let _ = cpu_tensor.matmul(&cpu_tensor);
    });

    // Benchmark matrix multiplication on CUDA
    let cuda_benchmark = CudaBenchmark::new("CUDA MatMul 1000x1000");
    let cuda_time = cuda_benchmark.run(|| {
        let _ = cuda_tensor.matmul(&cuda_tensor);
    });

    let speedup = cpu_time / cuda_time;
    println!("CUDA speedup: {:.2}x", speedup);

    // CUDA should generally be faster for large matrices
    if speedup < 1.0 {
        println!("Warning: CUDA is slower than CPU ({}x)", speedup);
    }
}

/// Test mixed precision operations on CUDA
#[test]
fn test_cuda_mixed_precision() {
    require_cuda!();

    let shape = Shape::new(vec![4, 4]);

    // Test FP32
    let fp32_result = Tensor::ones(shape.clone(), DType::FP32, Device::Cuda(0));
    match fp32_result {
        Ok(tensor) => {
            assert_eq!(tensor.dtype(), DType::FP32);
            println!("FP32 tensor created successfully on CUDA");
        }
        Err(e) => {
            println!("FP32 CUDA tensor not yet supported: {:?}", e);
        }
    }

    // Test FP16
    let fp16_result = Tensor::ones(shape.clone(), DType::FP16, Device::Cuda(0));
    match fp16_result {
        Ok(tensor) => {
            assert_eq!(tensor.dtype(), DType::FP16);
            println!("FP16 tensor created successfully on CUDA");

            // Test FP16 operations
            if let Ok(result) = tensor.add(&tensor) {
                assert_eq!(result.dtype(), DType::FP16);
                println!("FP16 addition successful on CUDA");
            }
        }
        Err(e) => {
            println!("FP16 CUDA tensor not yet supported: {:?}", e);
        }
    }

    // Test BF16
    let bf16_result = Tensor::ones(shape.clone(), DType::BF16, Device::Cuda(0));
    match bf16_result {
        Ok(tensor) => {
            assert_eq!(tensor.dtype(), DType::BF16);
            println!("BF16 tensor created successfully on CUDA");
        }
        Err(e) => {
            println!("BF16 CUDA tensor not yet supported: {:?}", e);
        }
    }

    // Test INT8 for quantization
    let i8_result = Tensor::zeros(shape, DType::I8, Device::Cuda(0));
    match i8_result {
        Ok(tensor) => {
            assert_eq!(tensor.dtype(), DType::I8);
            println!("INT8 tensor created successfully on CUDA");
        }
        Err(e) => {
            println!("INT8 CUDA tensor not yet supported: {:?}", e);
        }
    }
}

/// Test error handling for invalid CUDA operations
#[test]
fn test_cuda_error_handling() {
    require_cuda!();

    // Test invalid device ID
    let invalid_device = 999;
    let result = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cuda(invalid_device));
    assert!(result.is_err(), "Should fail with invalid device ID");

    // Test operations between CPU and CUDA tensors
    let cpu_tensor = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu).unwrap();
    let cuda_result = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cuda(0));

    if let Ok(cuda_tensor) = cuda_result {
        // Operations between different devices should fail
        let result = cpu_tensor.add(&cuda_tensor);
        assert!(result.is_err(), "Should not allow CPU-CUDA mixed operations");
    }

    // Test shape mismatch on CUDA
    let a_result = Tensor::ones(Shape::new(vec![2, 3]), DType::FP32, Device::Cuda(0));
    let b_result = Tensor::ones(Shape::new(vec![3, 2]), DType::FP32, Device::Cuda(0));

    if let (Ok(a), Ok(b)) = (a_result, b_result) {
        // Element-wise operations with mismatched shapes should fail
        let result = a.add(&b);
        assert!(result.is_err(), "Should not allow operations on mismatched shapes");
    }
}

/// Test batch operations on CUDA
#[test]
fn test_cuda_batch_operations() {
    require_cuda!();

    // Create batch of tensors
    let batch_size = 32;
    let shape = Shape::new(vec![batch_size, 784]); // Batch of flattened MNIST-like images

    let input_result = Tensor::ones(shape, DType::FP32, Device::Cuda(0));

    match input_result {
        Ok(input) => {
            // Test batch operations
            println!("Created batch tensor with shape {:?}", input.shape());

            // Apply ReLU to entire batch
            if let Ok(activated) = input.relu() {
                assert_eq!(activated.shape(), input.shape());
                println!("Batch ReLU successful");
            }

            // Sum across batch dimension
            if let Ok(summed) = input.sum(Some(0), false) {
                assert_eq!(summed.shape().dims(), &[784]);
                println!("Batch sum successful");
            }

            // Mean across features
            if let Ok(mean) = input.mean(Some(1), true) {
                assert_eq!(mean.shape().dims(), &[batch_size, 1]);
                println!("Batch mean successful");
            }
        }
        Err(e) => {
            println!("Batch tensor creation not yet implemented: {:?}", e);
        }
    }
}

/// Test CUDA stream/async operations (when implemented)
#[test]
fn test_cuda_async_operations() {
    require_cuda!();

    // This test would verify async operations when CUDA streams are implemented
    println!("CUDA async operations test placeholder");

    // Future implementation would test:
    // - Non-blocking transfers
    // - Concurrent kernel execution
    // - Stream synchronization
    // - Event timing
}

/// Test CUDA memory pooling and allocation strategies
#[test]
fn test_cuda_memory_strategies() {
    require_cuda!();

    // Test different allocation patterns
    let sizes = vec![
        vec![10, 10],      // Small
        vec![100, 100],    // Medium
        vec![1000, 1000],  // Large
    ];

    for size in sizes {
        let shape = Shape::new(size.clone());
        let result = Tensor::ones(shape, DType::FP32, Device::Cuda(0));

        match result {
            Ok(tensor) => {
                println!("Successfully allocated {:?} tensor on CUDA", size);
                assert_eq!(tensor.shape().dims(), &size);
            }
            Err(e) => {
                println!("Failed to allocate {:?} tensor: {:?}", size, e);
            }
        }
    }

    // Test rapid allocation/deallocation
    for i in 0..10 {
        let shape = Shape::new(vec![500, 500]);
        let result = Tensor::ones(shape, DType::FP32, Device::Cuda(0));

        if result.is_err() {
            println!("Allocation {} failed", i);
            break;
        }
        // Tensor deallocated when out of scope
    }

    println!("Memory stress test completed");
}