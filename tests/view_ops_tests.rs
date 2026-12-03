//! Tests for view operations (transpose, reshape) and their gradients

use rust_lm::{Tensor, Shape, Device, DType};

// Helper function to extract tensor data as Vec<f32>
// Forces materialization by adding zero (makes tensor contiguous)
fn tensor_to_vec_f32(tensor: &Tensor) -> Vec<f32> {
    // Add zero to force contiguous materialization
    let zero = Tensor::zeros(tensor.shape().clone(), tensor.dtype(), *tensor.device()).unwrap();
    let materialized = tensor.add(&zero).unwrap();

    match &materialized.data {
        rust_lm::tensor::TensorData::Cpu(storage) => {
            let storage = storage.read().unwrap();
            (0..materialized.shape().numel())
                .map(|i| storage.get_f32(i))
                .collect()
        }
        #[cfg(feature = "cuda")]
        rust_lm::tensor::TensorData::Cuda(_) => {
            // Transfer to CPU first
            let cpu_tensor = materialized.cpu().unwrap();
            let storage = match &cpu_tensor.data {
                rust_lm::tensor::TensorData::Cpu(s) => s.read().unwrap(),
                _ => unreachable!(),
            };
            (0..cpu_tensor.shape().numel())
                .map(|i| storage.get_f32(i))
                .collect()
        }
    }
}

// ============================================================================
// Transpose Tests (CPU)
// ============================================================================

#[test]
fn test_transpose_forward_cpu() {
    // Create [2, 3] tensor: [[1, 2, 3], [4, 5, 6]]
    let a = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    ).unwrap();

    let transposed = a.transpose(0, 1).unwrap();

    // Result should be [3, 2]: [[1, 4], [2, 5], [3, 6]]
    assert_eq!(transposed.shape().dims(), &[3, 2]);

    let data = tensor_to_vec_f32(&transposed);
    // Row-major order: [1, 4, 2, 5, 3, 6]
    assert_eq!(data, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

#[test]
fn test_transpose_backward_cpu() {
    // Create [2, 3] tensor with gradients enabled
    let a = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    ).unwrap().requires_grad_(true);

    // Transpose to [3, 2]
    let mut b = a.transpose(0, 1).unwrap();

    // Create gradient [3, 2]: [[10, 40], [20, 50], [30, 60]]
    let grad_output = Tensor::from_vec(
        vec![10.0, 40.0, 20.0, 50.0, 30.0, 60.0],
        Shape::new(vec![3, 2]),
        Device::Cpu,
    ).unwrap();

    // Backward pass
    b.backward_with_options(Some(grad_output), false).unwrap();

    // a.grad should be transpose of grad_output back to [2, 3]
    // [[10, 20, 30], [40, 50, 60]]
    let a_grad = a.grad().unwrap();
    assert_eq!(a_grad.shape().dims(), &[2, 3]);

    let grad_data = tensor_to_vec_f32(&a_grad);
    assert_eq!(grad_data, vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
}

#[test]
fn test_transpose_in_computation_graph() {
    // Test transpose as part of a larger computation
    let a = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0],
        Shape::new(vec![2, 2]),
        Device::Cpu,
    ).unwrap().requires_grad_(true);

    // a^T + a^T = 2 * a^T
    let a_t = a.transpose(0, 1).unwrap();
    let mut result = a_t.add(&a_t).unwrap();

    // Gradient of all 1s
    let grad_output = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu).unwrap();
    result.backward_with_options(Some(grad_output), false).unwrap();

    // Since we add a_t twice, gradient should be 2 * ones transposed back
    // Which is just 2 * ones = [[2, 2], [2, 2]]
    let a_grad = a.grad().unwrap();
    assert_eq!(a_grad.shape().dims(), &[2, 2]);

    let grad_data = tensor_to_vec_f32(&a_grad);
    assert_eq!(grad_data, vec![2.0, 2.0, 2.0, 2.0]);
}

// ============================================================================
// Reshape Tests (CPU)
// ============================================================================

#[test]
fn test_reshape_forward_cpu() {
    // Create [2, 3] tensor
    let a = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    ).unwrap();

    // Reshape to [3, 2]
    let reshaped = a.reshape(Shape::new(vec![3, 2])).unwrap();

    assert_eq!(reshaped.shape().dims(), &[3, 2]);

    let data = tensor_to_vec_f32(&reshaped);
    // Data should be same, just different shape interpretation
    assert_eq!(data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn test_reshape_backward_cpu() {
    // Create [2, 3] tensor with gradients enabled
    let a = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    ).unwrap().requires_grad_(true);

    // Reshape to [3, 2]
    let mut b = a.reshape(Shape::new(vec![3, 2])).unwrap();

    // Create gradient [3, 2]
    let grad_output = Tensor::from_vec(
        vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        Shape::new(vec![3, 2]),
        Device::Cpu,
    ).unwrap();

    // Backward pass
    b.backward_with_options(Some(grad_output), false).unwrap();

    // a.grad should be reshaped back to [2, 3]
    let a_grad = a.grad().unwrap();
    assert_eq!(a_grad.shape().dims(), &[2, 3]);

    let grad_data = tensor_to_vec_f32(&a_grad);
    // Gradient values should be preserved, just reshaped
    assert_eq!(grad_data, vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
}

#[test]
fn test_reshape_to_1d_backward() {
    // Test flattening [2, 3] -> [6]
    let a = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    ).unwrap().requires_grad_(true);

    let mut b = a.reshape(Shape::new(vec![6])).unwrap();

    let grad_output = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![6]),
        Device::Cpu,
    ).unwrap();

    b.backward_with_options(Some(grad_output), false).unwrap();

    let a_grad = a.grad().unwrap();
    assert_eq!(a_grad.shape().dims(), &[2, 3]);

    let grad_data = tensor_to_vec_f32(&a_grad);
    assert_eq!(grad_data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn test_reshape_in_computation_graph() {
    // Test reshape as part of a larger computation
    let a = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0],
        Shape::new(vec![4]),
        Device::Cpu,
    ).unwrap().requires_grad_(true);

    // Reshape to [2, 2], then add to itself
    let reshaped = a.reshape(Shape::new(vec![2, 2])).unwrap();
    let mut result = reshaped.add(&reshaped).unwrap();

    let grad_output = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu).unwrap();
    result.backward_with_options(Some(grad_output), false).unwrap();

    // Gradient should be 2 * ones reshaped back to [4]
    let a_grad = a.grad().unwrap();
    assert_eq!(a_grad.shape().dims(), &[4]);

    let grad_data = tensor_to_vec_f32(&a_grad);
    assert_eq!(grad_data, vec![2.0, 2.0, 2.0, 2.0]);
}

#[cfg(feature = "cuda")]
#[test]
fn test_transpose_backward_gpu() {
    let a = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    ).unwrap().cuda(0).unwrap().requires_grad_(true);

    let mut b = a.transpose(0, 1).unwrap();

    let grad_output = Tensor::from_vec(
        vec![10.0, 40.0, 20.0, 50.0, 30.0, 60.0],
        Shape::new(vec![3, 2]),
        Device::Cpu,
    ).unwrap().cuda(0).unwrap();

    b.backward_with_options(Some(grad_output), false).unwrap();

    let a_grad = a.grad().unwrap();
    assert_eq!(a_grad.shape().dims(), &[2, 3]);

    let grad_cpu = a_grad.cpu().unwrap();
    let grad_data = tensor_to_vec_f32(&grad_cpu);
    assert_eq!(grad_data, vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
}

#[cfg(feature = "cuda")]
#[test]
fn test_reshape_backward_gpu() {
    let a = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    ).unwrap().cuda(0).unwrap().requires_grad_(true);

    let mut b = a.reshape(Shape::new(vec![3, 2])).unwrap();

    let grad_output = Tensor::from_vec(
        vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        Shape::new(vec![3, 2]),
        Device::Cpu,
    ).unwrap().cuda(0).unwrap();

    b.backward_with_options(Some(grad_output), false).unwrap();

    let a_grad = a.grad().unwrap();
    assert_eq!(a_grad.shape().dims(), &[2, 3]);

    let grad_cpu = a_grad.cpu().unwrap();
    let grad_data = tensor_to_vec_f32(&grad_cpu);
    assert_eq!(grad_data, vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
}

// ============================================================================
// Unsqueeze Tests
// ============================================================================

#[test]
fn test_unsqueeze_basic() {
    // Shape: (2, 3) -> (2, 1, 3) at dim=1
    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    ).unwrap();

    let y = x.unsqueeze(1).unwrap();

    assert_eq!(y.shape().dims(), &[2, 1, 3]);
    let data = tensor_to_vec_f32(&y);
    assert_eq!(data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn test_unsqueeze_negative_dim() {
    // Shape: (2, 3) -> (2, 3, 1) at dim=-1
    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    ).unwrap();

    let y = x.unsqueeze(-1).unwrap();

    assert_eq!(y.shape().dims(), &[2, 3, 1]);
}

#[test]
fn test_unsqueeze_at_start() {
    // Shape: (2, 3) -> (1, 2, 3) at dim=0
    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    ).unwrap();

    let y = x.unsqueeze(0).unwrap();

    assert_eq!(y.shape().dims(), &[1, 2, 3]);
}

#[test]
fn test_unsqueeze_autograd() {
    // Test gradient flow through unsqueeze
    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0],
        Shape::new(vec![2, 2]),
        Device::Cpu,
    ).unwrap().requires_grad_(true);

    let y = x.unsqueeze(1).unwrap();
    let mut z = y.sum(None, false).unwrap();

    z.backward();

    let grad = x.grad().unwrap();
    assert_eq!(grad.shape().dims(), &[2, 2]);
    let grad_data = tensor_to_vec_f32(&grad);
    assert_eq!(grad_data, vec![1.0, 1.0, 1.0, 1.0]);
}

// ============================================================================
// Squeeze Tests
// ============================================================================

#[test]
fn test_squeeze_basic() {
    // Shape: (2, 1, 3) -> (2, 3) removing dim=1
    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 1, 3]),
        Device::Cpu,
    ).unwrap();

    let y = x.squeeze(Some(1)).unwrap();

    assert_eq!(y.shape().dims(), &[2, 3]);
    let data = tensor_to_vec_f32(&y);
    assert_eq!(data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn test_squeeze_all_singleton() {
    // Shape: (1, 2, 1, 3, 1) -> (2, 3) removing all singleton dims
    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![1, 2, 1, 3, 1]),
        Device::Cpu,
    ).unwrap();

    let y = x.squeeze(None).unwrap();

    assert_eq!(y.shape().dims(), &[2, 3]);
}

#[test]
fn test_squeeze_non_singleton_error() {
    // Should error when trying to squeeze non-singleton dimension
    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    ).unwrap();

    let result = x.squeeze(Some(0));

    assert!(result.is_err());
}

#[test]
fn test_squeeze_autograd() {
    // Test gradient flow through squeeze
    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0],
        Shape::new(vec![2, 1, 2]),
        Device::Cpu,
    ).unwrap().requires_grad_(true);

    let y = x.squeeze(Some(1)).unwrap();
    let mut z = y.sum(None, false).unwrap();

    z.backward();

    let grad = x.grad().unwrap();
    assert_eq!(grad.shape().dims(), &[2, 1, 2]);
    let grad_data = tensor_to_vec_f32(&grad);
    assert_eq!(grad_data, vec![1.0, 1.0, 1.0, 1.0]);
}

// ============================================================================
// Flatten Tests
// ============================================================================

#[test]
fn test_flatten_basic() {
    // Shape: (2, 3, 4) -> (2, 12) flattening dims 1 and 2
    let data: Vec<f32> = (0..24).map(|i| i as f32).collect();
    let x = Tensor::from_vec(
        data.clone(),
        Shape::new(vec![2, 3, 4]),
        Device::Cpu,
    ).unwrap();

    let y = x.flatten(1, 2).unwrap();

    assert_eq!(y.shape().dims(), &[2, 12]);
    let result = tensor_to_vec_f32(&y);
    assert_eq!(result, data);
}

#[test]
fn test_flatten_all() {
    // Shape: (2, 3, 4) -> (24,) flattening all dims
    let data: Vec<f32> = (0..24).map(|i| i as f32).collect();
    let x = Tensor::from_vec(
        data.clone(),
        Shape::new(vec![2, 3, 4]),
        Device::Cpu,
    ).unwrap();

    let y = x.flatten(0, -1).unwrap();

    assert_eq!(y.shape().dims(), &[24]);
}

#[test]
fn test_flatten_negative_dims() {
    // Shape: (2, 3, 4) -> (6, 4) flattening dims 0 and 1 using negative indexing
    let data: Vec<f32> = (0..24).map(|i| i as f32).collect();
    let x = Tensor::from_vec(
        data.clone(),
        Shape::new(vec![2, 3, 4]),
        Device::Cpu,
    ).unwrap();

    let y = x.flatten(-3, -2).unwrap();

    assert_eq!(y.shape().dims(), &[6, 4]);
}

#[test]
fn test_flatten_autograd() {
    // Test gradient flow through flatten
    let x = Tensor::from_vec(
        (0..8).map(|i| i as f32).collect::<Vec<_>>(),
        Shape::new(vec![2, 2, 2]),
        Device::Cpu,
    ).unwrap().requires_grad_(true);

    let y = x.flatten(1, 2).unwrap();
    let mut z = y.sum(None, false).unwrap();

    z.backward();

    let grad = x.grad().unwrap();
    assert_eq!(grad.shape().dims(), &[2, 2, 2]);
    let grad_data = tensor_to_vec_f32(&grad);
    assert_eq!(grad_data, vec![1.0; 8]);
}

// ============================================================================
// View Tests
// ============================================================================

#[test]
fn test_view_basic() {
    // Shape: (6,) -> (2, 3)
    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![6]),
        Device::Cpu,
    ).unwrap();

    let y = x.view(&[2, 3]).unwrap();

    assert_eq!(y.shape().dims(), &[2, 3]);
    let data = tensor_to_vec_f32(&y);
    assert_eq!(data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn test_view_infer_dimension() {
    // Shape: (12,) -> (3, -1) should infer -1 as 4
    let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
    let x = Tensor::from_vec(
        data.clone(),
        Shape::new(vec![12]),
        Device::Cpu,
    ).unwrap();

    let y = x.view(&[3, -1]).unwrap();

    assert_eq!(y.shape().dims(), &[3, 4]);
}

#[test]
fn test_view_incompatible_size() {
    // Should error when total elements don't match
    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![6]),
        Device::Cpu,
    ).unwrap();

    let result = x.view(&[2, 4]);

    assert!(result.is_err());
}

#[test]
fn test_view_autograd() {
    // Test gradient flow through view operation
    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![6]),
        Device::Cpu,
    ).unwrap().requires_grad_(true);

    let y = x.view(&[2, 3]).unwrap();
    let mut z = y.sum(None, false).unwrap();

    z.backward();

    let grad = x.grad().unwrap();
    assert_eq!(grad.shape().dims(), &[6]);
    let grad_data = tensor_to_vec_f32(&grad);
    assert_eq!(grad_data, vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
}

// ============================================================================
// GPU Tests
// ============================================================================

#[cfg(feature = "cuda")]
#[test]
fn test_unsqueeze_gpu() {
    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    ).unwrap().cuda(0).unwrap();

    let y = x.unsqueeze(1).unwrap();

    assert_eq!(y.shape().dims(), &[2, 1, 3]);
    let y_cpu = y.cpu().unwrap();
    let data = tensor_to_vec_f32(&y_cpu);
    assert_eq!(data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[cfg(feature = "cuda")]
#[test]
fn test_unsqueeze_backward_gpu() {
    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0],
        Shape::new(vec![2, 2]),
        Device::Cpu,
    ).unwrap().cuda(0).unwrap().requires_grad_(true);

    let y = x.unsqueeze(1).unwrap();
    let mut z = y.sum(None, false).unwrap();

    z.backward();

    let grad = x.grad().unwrap();
    assert_eq!(grad.shape().dims(), &[2, 2]);
    let grad_cpu = grad.cpu().unwrap();
    let grad_data = tensor_to_vec_f32(&grad_cpu);
    assert_eq!(grad_data, vec![1.0, 1.0, 1.0, 1.0]);
}

#[cfg(feature = "cuda")]
#[test]
fn test_squeeze_backward_gpu() {
    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0],
        Shape::new(vec![2, 1, 2]),
        Device::Cpu,
    ).unwrap().cuda(0).unwrap().requires_grad_(true);

    let y = x.squeeze(Some(1)).unwrap();
    let mut z = y.sum(None, false).unwrap();

    z.backward();

    let grad = x.grad().unwrap();
    assert_eq!(grad.shape().dims(), &[2, 1, 2]);
    let grad_cpu = grad.cpu().unwrap();
    let grad_data = tensor_to_vec_f32(&grad_cpu);
    assert_eq!(grad_data, vec![1.0, 1.0, 1.0, 1.0]);
}

#[cfg(feature = "cuda")]
#[test]
fn test_flatten_backward_gpu() {
    let x = Tensor::from_vec(
        (0..8).map(|i| i as f32).collect::<Vec<_>>(),
        Shape::new(vec![2, 2, 2]),
        Device::Cpu,
    ).unwrap().cuda(0).unwrap().requires_grad_(true);

    let y = x.flatten(1, 2).unwrap();
    let mut z = y.sum(None, false).unwrap();

    z.backward();

    let grad = x.grad().unwrap();
    assert_eq!(grad.shape().dims(), &[2, 2, 2]);
    let grad_cpu = grad.cpu().unwrap();
    let grad_data = tensor_to_vec_f32(&grad_cpu);
    assert_eq!(grad_data, vec![1.0; 8]);
}

#[cfg(feature = "cuda")]
#[test]
fn test_view_backward_gpu() {
    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![6]),
        Device::Cpu,
    ).unwrap().cuda(0).unwrap().requires_grad_(true);

    let y = x.view(&[2, 3]).unwrap();
    let mut z = y.sum(None, false).unwrap();

    z.backward();

    let grad = x.grad().unwrap();
    assert_eq!(grad.shape().dims(), &[6]);
    let grad_cpu = grad.cpu().unwrap();
    let grad_data = tensor_to_vec_f32(&grad_cpu);
    assert_eq!(grad_data, vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
}
