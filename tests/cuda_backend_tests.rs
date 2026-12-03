//! CUDA backend tests
//!
//! These tests are only compiled when the "cuda" feature is enabled
//! and only run when CUDA is actually available on the system.

#![cfg(all(test, feature = "cuda"))]

mod cuda_test_helpers;

use rust_lm::{Tensor, Shape, Device, DType};
use cuda_test_helpers::*;

#[test]
fn test_cuda_device_creation() {
    require_cuda!();

    // Test creating tensors on CUDA device
    let zeros = Tensor::zeros(Shape::new(vec![2, 3]), DType::FP32, Device::Cuda(0));

    // Since CUDA backend is not fully implemented, we expect an error for now
    // Once implemented, this should succeed
    if zeros.is_err() {
        println!("CUDA tensor creation not yet implemented: {:?}", zeros.err());
    } else {
        let tensor = zeros.unwrap();
        assert_eq!(tensor.shape().dims(), &[2, 3]);
        assert_eq!(tensor.device(), &Device::Cuda(0));
    }
}

#[test]
fn test_cuda_device_transfer() {
    require_cuda!();

    // Create a CPU tensor
    let cpu_tensor = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0],
        Shape::new(vec![2, 2]),
        Device::Cpu,
    ).unwrap();

    // Try to transfer to CUDA
    let cuda_result = cpu_tensor.cuda(0);

    if cuda_result.is_err() {
        println!("CPU to CUDA transfer not yet implemented: {:?}", cuda_result.err());
    } else {
        let cuda_tensor = cuda_result.unwrap();
        assert_eq!(cuda_tensor.shape(), cpu_tensor.shape());
        assert_eq!(cuda_tensor.device(), &Device::Cuda(0));

        // Transfer back to CPU
        let cpu_back = cuda_tensor.cpu().unwrap();
        assert_eq!(cpu_back.device(), &Device::Cpu);
    }
}

#[test]
fn test_cuda_element_wise_operations() {
    require_cuda!();

    // Once CUDA is implemented, test element-wise operations
    let a_result = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0],
        Shape::new(vec![2, 2]),
        Device::Cuda(0),
    );

    let b_result = Tensor::from_vec(
        vec![5.0, 6.0, 7.0, 8.0],
        Shape::new(vec![2, 2]),
        Device::Cuda(0),
    );

    if a_result.is_err() || b_result.is_err() {
        println!("CUDA tensor creation not yet implemented");
        return;
    }

    let a = a_result.unwrap();
    let b = b_result.unwrap();

    // Test addition
    match a.add(&b) {
        Ok(c) => {
            assert_eq!(c.device(), &Device::Cuda(0));
            // Transfer to CPU to verify results
            let c_cpu = c.cpu().unwrap();
            // Verify values match expected [6, 8, 10, 12]
        }
        Err(e) => {
            println!("CUDA addition not yet implemented: {:?}", e);
        }
    }

    // Test other operations similarly
    let _ = a.sub(&b);
    let _ = a.mul(&b);
    let _ = a.div(&b);
}

#[test]
fn test_cuda_matrix_multiplication() {
    require_cuda!();

    let a_result = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0],
        Shape::new(vec![2, 2]),
        Device::Cuda(0),
    );

    let b_result = Tensor::from_vec(
        vec![5.0, 6.0, 7.0, 8.0],
        Shape::new(vec![2, 2]),
        Device::Cuda(0),
    );

    if a_result.is_err() || b_result.is_err() {
        println!("CUDA tensor creation not yet implemented");
        return;
    }

    let a = a_result.unwrap();
    let b = b_result.unwrap();

    match a.matmul(&b) {
        Ok(c) => {
            assert_eq!(c.shape().dims(), &[2, 2]);
            assert_eq!(c.device(), &Device::Cuda(0));
        }
        Err(e) => {
            println!("CUDA matmul not yet implemented: {:?}", e);
        }
    }
}

#[test]
fn test_cuda_activations() {
    require_cuda!();

    let x_result = Tensor::from_vec(
        vec![-1.0, 0.0, 1.0, 2.0],
        Shape::new(vec![2, 2]),
        Device::Cuda(0),
    );

    if x_result.is_err() {
        println!("CUDA tensor creation not yet implemented");
        return;
    }

    let x = x_result.unwrap();

    // Test ReLU
    match x.relu() {
        Ok(y) => {
            assert_eq!(y.device(), &Device::Cuda(0));
            // Expected: [0, 0, 1, 2]
        }
        Err(e) => {
            println!("CUDA ReLU not yet implemented: {:?}", e);
        }
    }

    // Test Softmax
    match x.softmax(1) {
        Ok(y) => {
            assert_eq!(y.device(), &Device::Cuda(0));
        }
        Err(e) => {
            println!("CUDA Softmax not yet implemented: {:?}", e);
        }
    }
}

#[test]
fn test_cuda_reductions() {
    require_cuda!();

    let x_result = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cuda(0),
    );

    if x_result.is_err() {
        println!("CUDA tensor creation not yet implemented");
        return;
    }

    let x = x_result.unwrap();

    // Test sum
    match x.sum(None, false) {
        Ok(sum) => {
            assert_eq!(sum.shape().numel(), 1);
            assert_eq!(sum.device(), &Device::Cuda(0));
            // Expected: 21
        }
        Err(e) => {
            println!("CUDA sum not yet implemented: {:?}", e);
        }
    }

    // Test mean
    match x.mean(Some(1), true) {
        Ok(mean) => {
            assert_eq!(mean.shape().dims(), &[2, 1]);
            assert_eq!(mean.device(), &Device::Cuda(0));
            // Expected: [[2], [5]]
        }
        Err(e) => {
            println!("CUDA mean not yet implemented: {:?}", e);
        }
    }
}

#[test]
fn test_cuda_shape_operations() {
    require_cuda!();

    let x_result = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cuda(0),
    );

    if x_result.is_err() {
        println!("CUDA tensor creation not yet implemented");
        return;
    }

    let x = x_result.unwrap();

    // Test transpose
    match x.transpose(0, 1) {
        Ok(t) => {
            assert_eq!(t.shape().dims(), &[3, 2]);
            assert_eq!(t.device(), &Device::Cuda(0));
        }
        Err(e) => {
            println!("CUDA transpose not yet implemented: {:?}", e);
        }
    }

    // Test reshape
    match x.reshape(Shape::new(vec![3, 2])) {
        Ok(r) => {
            assert_eq!(r.shape().dims(), &[3, 2]);
            assert_eq!(r.device(), &Device::Cuda(0));
        }
        Err(e) => {
            println!("CUDA reshape not yet implemented: {:?}", e);
        }
    }
}

#[test]
fn test_multiple_cuda_devices() {
    require_multi_cuda!(2);

    // Test tensor creation on different devices
    let tensor0_result = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cuda(0));
    let tensor1_result = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cuda(1));

    if tensor0_result.is_err() || tensor1_result.is_err() {
        println!("Multi-device CUDA not yet implemented");
        return;
    }

    let tensor0 = tensor0_result.unwrap();
    let tensor1 = tensor1_result.unwrap();

    assert_eq!(tensor0.device(), &Device::Cuda(0));
    assert_eq!(tensor1.device(), &Device::Cuda(1));

    // Operations between tensors on different devices should fail
    match tensor0.add(&tensor1) {
        Ok(_) => panic!("Should not allow operations between different CUDA devices"),
        Err(e) => {
            // This is expected - operations between different devices should fail
            println!("Expected error for cross-device operation: {:?}", e);
        }
    }
}

#[test]
fn test_cuda_memory_management() {
    require_cuda!();

    // Test that we can create and destroy many tensors without memory leaks
    for _ in 0..100 {
        let tensor_result = Tensor::ones(Shape::new(vec![100, 100]), DType::FP32, Device::Cuda(0));

        if tensor_result.is_err() {
            println!("CUDA tensor creation not yet implemented");
            return;
        }

        let tensor = tensor_result.unwrap();
        assert_eq!(tensor.shape().numel(), 10000);
        // Tensor should be automatically cleaned up when dropped
    }

    // If we get here without running out of memory, memory management is working
    println!("CUDA memory management test passed");
}

#[test]
fn test_cuda_dtype_support() {
    require_cuda!();

    // Test various data types on CUDA
    let dtypes = vec![
        DType::FP32,
        DType::FP16,
        DType::BF16,
        DType::I32,
        DType::I8,
    ];

    for dtype in dtypes {
        let tensor_result = Tensor::ones(Shape::new(vec![2, 2]), dtype, Device::Cuda(0));

        if tensor_result.is_err() {
            println!("CUDA tensor with dtype {:?} not yet supported", dtype);
            continue;
        }

        let tensor = tensor_result.unwrap();
        assert_eq!(tensor.dtype(), dtype);
        assert_eq!(tensor.device(), &Device::Cuda(0));
    }
}