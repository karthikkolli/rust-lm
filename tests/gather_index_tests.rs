use rust_lm::{Tensor, DType, Device, Shape};

#[cfg(feature = "cuda")]
use rust_lm::Device::Cuda;

// ============================================================================
// Gather Tests
// ============================================================================

#[test]
fn test_gather_1d_basic() {
    // Gather from 1D tensor
    let data = vec![10.0, 20.0, 30.0, 40.0, 50.0];
    let x = Tensor::from_vec(data, Shape::new(vec![5]), Device::Cpu).unwrap();

    // Gather indices [4, 2, 0] along dim 0
    let indices = vec![4i64, 2, 0];
    let idx_tensor = Tensor::from_vec(
        indices.iter().map(|&i| i as f32).collect(),
        Shape::new(vec![3]),
        Device::Cpu
    ).unwrap();

    let result = x.gather(0, &idx_tensor).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![50.0, 30.0, 10.0]);
}

#[test]
fn test_gather_2d_dim0() {
    // Gather along rows (dim 0)
    // Input: [[1, 2, 3],
    //         [4, 5, 6],
    //         [7, 8, 9]]
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3, 3]), Device::Cpu).unwrap();

    // Index: [[2, 0, 1],
    //         [1, 2, 0]]
    // Gather row 2 for col 0, row 0 for col 1, row 1 for col 2, etc.
    let indices_data = vec![2.0, 0.0, 1.0, 1.0, 2.0, 0.0];
    let indices = Tensor::from_vec(indices_data, Shape::new(vec![2, 3]), Device::Cpu).unwrap();

    let result = x.gather(0, &indices).unwrap();

    // Expected: [[7, 2, 6],
    //            [4, 8, 3]]
    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![7.0, 2.0, 6.0, 4.0, 8.0, 3.0]);
}

#[test]
fn test_gather_2d_dim1() {
    // Gather along columns (dim 1)
    // Input: [[1, 2, 3],
    //         [4, 5, 6]]
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let x = Tensor::from_vec(data, Shape::new(vec![2, 3]), Device::Cpu).unwrap();

    // Index: [[2, 0],
    //         [1, 2]]
    let indices_data = vec![2.0, 0.0, 1.0, 2.0];
    let indices = Tensor::from_vec(indices_data, Shape::new(vec![2, 2]), Device::Cpu).unwrap();

    let result = x.gather(1, &indices).unwrap();

    // Expected: [[3, 1],
    //            [5, 6]]
    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![3.0, 1.0, 5.0, 6.0]);
}

#[test]
fn test_gather_3d() {
    // Test 3D gather (useful for batched operations)
    // Shape: (2, 3, 4)
    let mut data = Vec::new();
    for i in 0..24 {
        data.push(i as f32);
    }
    let x = Tensor::from_vec(data, Shape::new(vec![2, 3, 4]), Device::Cpu).unwrap();

    // Gather along dim 2 (last dimension)
    // Index shape: (2, 3, 2) - gather 2 elements from each row
    let indices_data = vec![3.0, 0.0, 2.0, 1.0, 1.0, 3.0, 0.0, 2.0, 3.0, 1.0, 2.0, 0.0];
    let indices = Tensor::from_vec(indices_data, Shape::new(vec![2, 3, 2]), Device::Cpu).unwrap();

    let result = x.gather(2, &indices).unwrap();

    assert_eq!(result.shape().dims(), &[2, 3, 2]);

    let result_data = result.to_vec::<f32>().unwrap();
    // First slice, first row: elements at indices [3, 0] from [0,1,2,3] = [3, 0]
    assert_eq!(result_data[0], 3.0);
    assert_eq!(result_data[1], 0.0);
}

// ============================================================================
// Index Select Tests
// ============================================================================

#[test]
fn test_index_select_1d() {
    // Select specific indices from 1D tensor
    let data = vec![10.0, 20.0, 30.0, 40.0, 50.0];
    let x = Tensor::from_vec(data, Shape::new(vec![5]), Device::Cpu).unwrap();

    let indices = vec![4i64, 2, 0];
    let idx_tensor = Tensor::from_vec(
        indices.iter().map(|&i| i as f32).collect(),
        Shape::new(vec![3]),
        Device::Cpu
    ).unwrap();

    let result = x.index_select(0, &idx_tensor).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![50.0, 30.0, 10.0]);
}

#[test]
fn test_index_select_2d_rows() {
    // Select specific rows
    // Input: [[1, 2, 3],
    //         [4, 5, 6],
    //         [7, 8, 9]]
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3, 3]), Device::Cpu).unwrap();

    // Select rows [2, 0]
    let indices_data = vec![2.0, 0.0];
    let indices = Tensor::from_vec(indices_data, Shape::new(vec![2]), Device::Cpu).unwrap();

    let result = x.index_select(0, &indices).unwrap();

    // Expected: [[7, 8, 9],
    //            [1, 2, 3]]
    assert_eq!(result.shape().dims(), &[2, 3]);
    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![7.0, 8.0, 9.0, 1.0, 2.0, 3.0]);
}

#[test]
fn test_index_select_2d_cols() {
    // Select specific columns
    // Input: [[1, 2, 3],
    //         [4, 5, 6]]
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let x = Tensor::from_vec(data, Shape::new(vec![2, 3]), Device::Cpu).unwrap();

    // Select columns [2, 0]
    let indices_data = vec![2.0, 0.0];
    let indices = Tensor::from_vec(indices_data, Shape::new(vec![2]), Device::Cpu).unwrap();

    let result = x.index_select(1, &indices).unwrap();

    // Expected: [[3, 1],
    //            [6, 4]]
    assert_eq!(result.shape().dims(), &[2, 2]);
    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![3.0, 1.0, 6.0, 4.0]);
}

#[test]
fn test_index_select_with_duplicates() {
    // Select same index multiple times
    let data = vec![10.0, 20.0, 30.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3]), Device::Cpu).unwrap();

    let indices_data = vec![1.0, 1.0, 2.0, 0.0];
    let indices = Tensor::from_vec(indices_data, Shape::new(vec![4]), Device::Cpu).unwrap();

    let result = x.index_select(0, &indices).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![20.0, 20.0, 30.0, 10.0]);
}

#[test]
fn test_index_select_negative_dim() {
    // Test negative dimension
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let x = Tensor::from_vec(data, Shape::new(vec![2, 3]), Device::Cpu).unwrap();

    let indices_data = vec![2.0, 0.0];
    let indices = Tensor::from_vec(indices_data, Shape::new(vec![2]), Device::Cpu).unwrap();

    // dim=-1 should be same as dim=1 for 2D tensor
    let result1 = x.index_select(-1, &indices).unwrap();
    let result2 = x.index_select(1, &indices).unwrap();

    assert_eq!(result1.to_vec::<f32>().unwrap(), result2.to_vec::<f32>().unwrap());
}

// ============================================================================
// Error Handling Tests
// ============================================================================

#[test]
#[should_panic(expected = "out of bounds")]
fn test_gather_out_of_bounds() {
    let data = vec![1.0, 2.0, 3.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3]), Device::Cpu).unwrap();

    // Index 5 is out of bounds
    let indices_data = vec![0.0, 5.0, 1.0];
    let indices = Tensor::from_vec(indices_data, Shape::new(vec![3]), Device::Cpu).unwrap();

    x.gather(0, &indices).unwrap();
}

#[test]
#[should_panic(expected = "out of range")]
fn test_index_select_invalid_dim() {
    let data = vec![1.0, 2.0, 3.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3]), Device::Cpu).unwrap();

    let indices_data = vec![0.0, 1.0];
    let indices = Tensor::from_vec(indices_data, Shape::new(vec![2]), Device::Cpu).unwrap();

    x.index_select(5, &indices).unwrap();
}

// ============================================================================
// Autograd Tests
// ============================================================================

#[test]
fn test_gather_autograd_basic() {
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let x = Tensor::from_vec(data, Shape::new(vec![5]), Device::Cpu).unwrap()
        .with_requires_grad(true);

    let indices_data = vec![4.0, 2.0, 0.0];
    let indices = Tensor::from_vec(indices_data, Shape::new(vec![3]), Device::Cpu).unwrap();

    let result = x.gather(0, &indices).unwrap();

    // Result should require grad
    assert!(result.requires_grad());
    assert!(result.grad_fn().is_some());
}

#[test]
fn test_gather_autograd_backward() {
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let x = Tensor::from_vec(data, Shape::new(vec![5]), Device::Cpu).unwrap()
        .with_requires_grad(true);

    // Gather indices [4, 2, 0] -> values [5, 3, 1]
    let indices_data = vec![4.0, 2.0, 0.0];
    let indices = Tensor::from_vec(indices_data, Shape::new(vec![3]), Device::Cpu).unwrap();

    let result = x.gather(0, &indices).unwrap();

    // Sum and backward
    let mut loss = result.sum(None, false).unwrap();
    loss.backward().unwrap();

    // Check gradient - only gathered positions should have gradient
    let grad = x.grad().unwrap();
    let grad_data = grad.to_vec::<f32>().unwrap();

    assert_eq!(grad_data[0], 1.0); // index 0 was gathered
    assert_eq!(grad_data[1], 0.0); // index 1 was not gathered
    assert_eq!(grad_data[2], 1.0); // index 2 was gathered
    assert_eq!(grad_data[3], 0.0); // index 3 was not gathered
    assert_eq!(grad_data[4], 1.0); // index 4 was gathered
}

#[test]
fn test_index_select_autograd_backward() {
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let x = Tensor::from_vec(data, Shape::new(vec![5]), Device::Cpu).unwrap()
        .with_requires_grad(true);

    let indices_data = vec![4.0, 2.0, 2.0]; // Note: index 2 appears twice
    let indices = Tensor::from_vec(indices_data, Shape::new(vec![3]), Device::Cpu).unwrap();

    let result = x.index_select(0, &indices).unwrap();

    let mut loss = result.sum(None, false).unwrap();
    loss.backward().unwrap();

    let grad = x.grad().unwrap();
    let grad_data = grad.to_vec::<f32>().unwrap();

    assert_eq!(grad_data[0], 0.0); // not selected
    assert_eq!(grad_data[1], 0.0); // not selected
    assert_eq!(grad_data[2], 2.0); // selected twice
    assert_eq!(grad_data[3], 0.0); // not selected
    assert_eq!(grad_data[4], 1.0); // selected once
}

#[test]
fn test_gather_no_grad() {
    use rust_lm::autograd::NoGradGuard;

    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let x = Tensor::from_vec(data, Shape::new(vec![5]), Device::Cpu).unwrap()
        .with_requires_grad(true);

    let indices_data = vec![4.0, 2.0, 0.0];
    let indices = Tensor::from_vec(indices_data, Shape::new(vec![3]), Device::Cpu).unwrap();

    let result = {
        let _guard = NoGradGuard::new();
        x.gather(0, &indices).unwrap()
    };

    // Should not require grad in no-grad context
    assert!(!result.requires_grad());
    assert!(result.grad_fn().is_none());
}

// ============================================================================
// GPU Tests
// ============================================================================

#[cfg(feature = "cuda")]
#[test]
fn test_gather_gpu_basic() {
    // Test explicit CPU operation pattern
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let x_gpu = Tensor::from_vec(data, Shape::new(vec![5]), Cuda(0)).unwrap();

    let indices_data = vec![4.0, 2.0, 0.0];
    let indices_gpu = Tensor::from_vec(indices_data, Shape::new(vec![3]), Cuda(0)).unwrap();

    // Transfer to CPU for operation
    let x_cpu = x_gpu.cpu().unwrap();
    let indices_cpu = indices_gpu.cpu().unwrap();
    let result = x_cpu.gather(0, &indices_cpu).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![5.0, 3.0, 1.0]);
}

#[cfg(feature = "cuda")]
#[test]
fn test_index_select_gpu() {
    // Test explicit CPU operation pattern
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let x_gpu = Tensor::from_vec(data, Shape::new(vec![2, 3]), Cuda(0)).unwrap();

    let indices_data = vec![2.0, 0.0];
    let indices_gpu = Tensor::from_vec(indices_data, Shape::new(vec![2]), Cuda(0)).unwrap();

    // Transfer to CPU for operation
    let x_cpu = x_gpu.cpu().unwrap();
    let indices_cpu = indices_gpu.cpu().unwrap();
    let result = x_cpu.index_select(1, &indices_cpu).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![3.0, 1.0, 6.0, 4.0]);
}

#[cfg(feature = "cuda")]
#[test]
fn test_gather_gpu_autograd() {
    // Test explicit CPU operation pattern with autograd
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let x_gpu = Tensor::from_vec(data, Shape::new(vec![5]), Cuda(0)).unwrap();

    let indices_data = vec![4.0, 2.0, 0.0];
    let indices_gpu = Tensor::from_vec(indices_data, Shape::new(vec![3]), Cuda(0)).unwrap();

    // Transfer to CPU for operation
    let x_cpu = x_gpu.cpu().unwrap().with_requires_grad(true);
    let indices_cpu = indices_gpu.cpu().unwrap();
    let result = x_cpu.gather(0, &indices_cpu).unwrap();

    let mut loss = result.sum(None, false).unwrap();
    loss.backward().unwrap();

    let grad = x_cpu.grad().unwrap();
    let grad_data = grad.to_vec::<f32>().unwrap();

    assert_eq!(grad_data[0], 1.0);
    assert_eq!(grad_data[2], 1.0);
    assert_eq!(grad_data[4], 1.0);
}
