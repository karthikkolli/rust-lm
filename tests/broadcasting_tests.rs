//! Broadcasting tests for tensor operations
//!
//! Broadcasting rules (NumPy/PyTorch style):
//! 1. Align dimensions from right to left
//! 2. Dimensions are compatible if they are equal OR one is 1
//! 3. Result shape takes the maximum of each dimension
//!
//! Examples:
//! - [2, 1] + [1, 3] → [2, 3]
//! - [1, 10] + [5, 10] → [5, 10]
//! - [3, 1, 7] + [1, 5, 7] → [3, 5, 7]
//! - [5, 1, 3] + [1] → [5, 1, 3]

use rust_lm::{Tensor, Shape, Device, DType};

// Helper function to extract tensor data as Vec<f32>
fn tensor_to_vec_f32(tensor: &Tensor) -> Vec<f32> {
    match &tensor.data {
        rust_lm::tensor::TensorData::Cpu(storage) => {
            let storage = storage.read().unwrap();
            (0..tensor.shape().numel())
                .map(|i| storage.get_f32(i))
                .collect()
        }
        #[cfg(feature = "cuda")]
        rust_lm::tensor::TensorData::Cuda(storage) => {
            storage.read().unwrap().to_host_vec().unwrap()
        }
    }
}

// ============================================================================
// CPU Broadcasting Tests
// ============================================================================

#[test]
fn test_broadcast_add_2d_simple() {
    // [2, 1] + [1, 3] → [2, 3]
    let a = Tensor::from_vec(
        vec![1.0, 2.0],
        Shape::new(vec![2, 1]),
        Device::Cpu,
    ).unwrap();

    let b = Tensor::from_vec(
        vec![10.0, 20.0, 30.0],
        Shape::new(vec![1, 3]),
        Device::Cpu,
    ).unwrap();

    let result = a.add(&b).unwrap();

    assert_eq!(result.shape().dims(), &[2, 3]);
    let data = tensor_to_vec_f32(&result);

    // Expected:
    // [[1+10, 1+20, 1+30],   = [[11, 21, 31],
    //  [2+10, 2+20, 2+30]]      [12, 22, 32]]
    assert_eq!(data, vec![11.0, 21.0, 31.0, 12.0, 22.0, 32.0]);
}

#[test]
fn test_broadcast_add_1d_to_2d() {
    // [3, 4] + [4] → [3, 4] (bias addition pattern)
    let a = Tensor::from_vec(
        vec![
            1.0, 2.0, 3.0, 4.0,
            5.0, 6.0, 7.0, 8.0,
            9.0, 10.0, 11.0, 12.0,
        ],
        Shape::new(vec![3, 4]),
        Device::Cpu,
    ).unwrap();

    let b = Tensor::from_vec(
        vec![100.0, 200.0, 300.0, 400.0],
        Shape::new(vec![4]),
        Device::Cpu,
    ).unwrap();

    let result = a.add(&b).unwrap();

    assert_eq!(result.shape().dims(), &[3, 4]);
    let data = tensor_to_vec_f32(&result);

    // Each row should have the bias added
    assert_eq!(data, vec![
        101.0, 202.0, 303.0, 404.0,
        105.0, 206.0, 307.0, 408.0,
        109.0, 210.0, 311.0, 412.0,
    ]);
}

#[test]
fn test_broadcast_add_scalar() {
    // [2, 3] + [1] → [2, 3]
    let a = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    ).unwrap();

    let b = Tensor::from_vec(
        vec![10.0],
        Shape::new(vec![1]),
        Device::Cpu,
    ).unwrap();

    let result = a.add(&b).unwrap();

    assert_eq!(result.shape().dims(), &[2, 3]);
    let data = tensor_to_vec_f32(&result);
    assert_eq!(data, vec![11.0, 12.0, 13.0, 14.0, 15.0, 16.0]);
}

#[test]
fn test_broadcast_incompatible_shapes() {
    // [3, 2] + [4] should fail (2 != 4)
    let a = Tensor::ones(Shape::new(vec![3, 2]), DType::FP32, Device::Cpu).unwrap();
    let b = Tensor::ones(Shape::new(vec![4]), DType::FP32, Device::Cpu).unwrap();

    assert!(a.add(&b).is_err());
}

// ============================================================================
// GPU Broadcasting Tests
// ============================================================================

#[cfg(feature = "cuda")]
#[test]
fn test_broadcast_add_2d_gpu() {
    // GPU broadcasting pattern: CPU → broadcast → GPU
    // [2, 1] + [1, 3] → [2, 3]

    // Create tensors on CPU first
    let a_cpu = Tensor::from_vec(
        vec![1.0, 2.0],
        Shape::new(vec![2, 1]),
        Device::Cpu,
    ).unwrap();

    let b_cpu = Tensor::from_vec(
        vec![10.0, 20.0, 30.0],
        Shape::new(vec![1, 3]),
        Device::Cpu,
    ).unwrap();

    // Broadcast on CPU
    let result_cpu = a_cpu.add(&b_cpu).unwrap();
    assert_eq!(result_cpu.shape().dims(), &[2, 3]);

    // Transfer to GPU for further operations
    let result = result_cpu.cuda(0).unwrap();

    let result_back = result.cpu().unwrap();
    let data = tensor_to_vec_f32(&result_back);

    assert_eq!(data, vec![11.0, 21.0, 31.0, 12.0, 22.0, 32.0]);
}

// ============================================================================
// Broadcasting with Autograd (CPU)
// ============================================================================

#[test]
fn test_broadcast_add_backward_cpu() {
    // [2, 3] + [3] → [2, 3]
    // Gradient should sum over broadcast dimensions
    let a = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    ).unwrap().requires_grad_(true);

    let b = Tensor::from_vec(
        vec![10.0, 20.0, 30.0],
        Shape::new(vec![3]),
        Device::Cpu,
    ).unwrap().requires_grad_(true);

    let mut c = a.add(&b).unwrap();

    // Backward with ones gradient
    let grad_output = Tensor::ones(Shape::new(vec![2, 3]), DType::FP32, Device::Cpu).unwrap();
    c.backward_with_options(Some(grad_output), false).unwrap();

    // a.grad should be [1, 1, 1, 1, 1, 1] (shape [2, 3])
    let a_grad = a.grad().unwrap();
    assert_eq!(a_grad.shape().dims(), &[2, 3]);
    let a_grad_data = tensor_to_vec_f32(&a_grad);
    assert_eq!(a_grad_data, vec![1.0; 6]);

    // b.grad should sum over dimension 0: [2, 2, 2] (shape [3])
    let b_grad = b.grad().unwrap();
    assert_eq!(b_grad.shape().dims(), &[3]);
    let b_grad_data = tensor_to_vec_f32(&b_grad);
    assert_eq!(b_grad_data, vec![2.0, 2.0, 2.0]);
}

#[cfg(feature = "cuda")]
#[test]
fn test_broadcast_add_backward_gpu() {
    // GPU broadcasting with autograd: use CPU for broadcast, transfer to GPU
    // [2, 3] + [3] → [2, 3]

    let a_cpu = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    ).unwrap().requires_grad_(true);

    let b_cpu = Tensor::from_vec(
        vec![10.0, 20.0, 30.0],
        Shape::new(vec![3]),
        Device::Cpu,
    ).unwrap().requires_grad_(true);

    // Perform broadcast on CPU with autograd
    let mut c_cpu = a_cpu.add(&b_cpu).unwrap();

    let grad_output = Tensor::ones(Shape::new(vec![2, 3]), DType::FP32, Device::Cpu).unwrap();
    c_cpu.backward_with_options(Some(grad_output), false).unwrap();

    // Check a.grad
    let a_grad = a_cpu.grad().unwrap();
    assert_eq!(a_grad.shape().dims(), &[2, 3]);
    let a_grad_data = tensor_to_vec_f32(&a_grad);
    assert_eq!(a_grad_data, vec![1.0; 6]);

    // Check b.grad (should sum over broadcast dimension)
    let b_grad = b_cpu.grad().unwrap();
    assert_eq!(b_grad.shape().dims(), &[3]);
    let b_grad_data = tensor_to_vec_f32(&b_grad);
    assert_eq!(b_grad_data, vec![2.0, 2.0, 2.0]);

    // Can transfer results to GPU if needed for further operations
    let _c_gpu = c_cpu.cuda(0).unwrap();
}
