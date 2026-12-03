use rust_lm::{Tensor, DType, Device, Shape};

#[cfg(feature = "cuda")]
use rust_lm::Device::Cuda;

// ============================================================================
// CPU Tests
// ============================================================================

#[test]
fn test_topk_basic_1d() {
    // Test basic topk on 1D tensor
    let data = vec![3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0];
    let x_gpu = Tensor::from_vec(data, Shape::new(vec![8]), Device::Cpu).unwrap();

    let x_cpu = x_gpu.cpu().unwrap();
    let (values, indices) = x_cpu.topk(3, 0, true, true).unwrap();

    // Top 3 largest: [9.0, 6.0, 5.0] at indices [5, 7, 4]
    let values_data = values.to_vec::<f32>().unwrap();
    assert_eq!(values_data, vec![9.0, 6.0, 5.0]);

    let indices_data = indices.to_vec::<i64>().unwrap();
    assert_eq!(indices_data, vec![5, 7, 4]);
}

#[test]
fn test_topk_smallest() {
    // Test smallest k values (largest=false)
    let data = vec![3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0];
    let x = Tensor::from_vec(data, Shape::new(vec![8]), Device::Cpu).unwrap();

    let (values, indices) = x.topk(3, 0, false, true).unwrap();

    // Top 3 smallest: [1.0, 1.0, 2.0] at indices [1, 3, 6] (or [3, 1, 6])
    let values_data = values.to_vec::<f32>().unwrap();
    assert_eq!(values_data[0], 1.0);
    assert_eq!(values_data[1], 1.0);
    assert_eq!(values_data[2], 2.0);
}

#[test]
fn test_topk_2d_dim0() {
    // Test topk along dimension 0 (rows)
    // Shape: (4, 3)
    #[rustfmt::skip]
    let data = vec![
        3.0, 1.0, 4.0,
        1.0, 5.0, 9.0,
        2.0, 6.0, 5.0,
        3.0, 5.0, 8.0,
    ];
    let x = Tensor::from_vec(data, Shape::new(vec![4, 3]), Device::Cpu).unwrap();

    let (values, indices) = x.topk(2, 0, true, true).unwrap();

    // Result shape should be (2, 3)
    assert_eq!(values.shape().dims(), &[2, 3]);
    assert_eq!(indices.shape().dims(), &[2, 3]);

    let values_data = values.to_vec::<f32>().unwrap();
    let indices_data = indices.to_vec::<i64>().unwrap();

    // Column 0: [3.0, 3.0] from rows [0, 3] or [3, 0]
    // Column 1: [6.0, 5.0] from rows [2, 1] or [2, 3]
    // Column 2: [9.0, 8.0] from rows [1, 3]

    // Check column 2 (most deterministic)
    assert_eq!(values_data[2], 9.0);
    assert_eq!(values_data[5], 8.0);
    assert_eq!(indices_data[2], 1);
    assert_eq!(indices_data[5], 3);
}

#[test]
fn test_topk_2d_dim1() {
    // Test topk along dimension 1 (columns)
    // Shape: (3, 5)
    #[rustfmt::skip]
    let data = vec![
        5.0, 2.0, 8.0, 1.0, 3.0,
        9.0, 4.0, 6.0, 7.0, 2.0,
        1.0, 3.0, 5.0, 2.0, 4.0,
    ];
    let x = Tensor::from_vec(data, Shape::new(vec![3, 5]), Device::Cpu).unwrap();

    let (values, indices) = x.topk(3, 1, true, true).unwrap();

    // Result shape should be (3, 3)
    assert_eq!(values.shape().dims(), &[3, 3]);

    let values_data = values.to_vec::<f32>().unwrap();
    let indices_data = indices.to_vec::<i64>().unwrap();

    // Row 0: top 3 are [8.0, 5.0, 3.0] at indices [2, 0, 4]
    assert_eq!(values_data[0], 8.0);
    assert_eq!(values_data[1], 5.0);
    assert_eq!(values_data[2], 3.0);
    assert_eq!(indices_data[0], 2);
    assert_eq!(indices_data[1], 0);
    assert_eq!(indices_data[2], 4);

    // Row 1: top 3 are [9.0, 7.0, 6.0] at indices [0, 3, 2]
    assert_eq!(values_data[3], 9.0);
    assert_eq!(values_data[4], 7.0);
    assert_eq!(values_data[5], 6.0);
    assert_eq!(indices_data[3], 0);
    assert_eq!(indices_data[4], 3);
    assert_eq!(indices_data[5], 2);
}

#[test]
fn test_topk_negative_dim() {
    // Test negative dimension indexing
    let data = vec![3.0, 1.0, 4.0, 5.0, 9.0, 2.0];
    let x = Tensor::from_vec(data, Shape::new(vec![2, 3]), Device::Cpu).unwrap();

    // dim=-1 should be same as dim=1 for 2D tensor
    let (values1, indices1) = x.topk(2, -1, true, true).unwrap();
    let (values2, indices2) = x.topk(2, 1, true, true).unwrap();

    assert_eq!(values1.to_vec::<f32>().unwrap(), values2.to_vec::<f32>().unwrap());
    assert_eq!(indices1.to_vec::<i64>().unwrap(), indices2.to_vec::<i64>().unwrap());
}

#[test]
fn test_topk_k_equals_1() {
    // Test k=1 (should return max along dimension)
    let data = vec![3.0, 1.0, 4.0, 5.0, 9.0, 2.0];
    let x = Tensor::from_vec(data, Shape::new(vec![2, 3]), Device::Cpu).unwrap();

    let (values, indices) = x.topk(1, 1, true, true).unwrap();

    assert_eq!(values.shape().dims(), &[2, 1]);

    let values_data = values.to_vec::<f32>().unwrap();
    assert_eq!(values_data[0], 4.0); // max of row 0
    assert_eq!(values_data[1], 9.0); // max of row 1

    let indices_data = indices.to_vec::<i64>().unwrap();
    assert_eq!(indices_data[0], 2);
    assert_eq!(indices_data[1], 1);
}

#[test]
fn test_topk_k_equals_dim_size() {
    // Test k = dimension size (should return all elements, sorted)
    let data = vec![3.0, 1.0, 4.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3]), Device::Cpu).unwrap();

    let (values, indices) = x.topk(3, 0, true, true).unwrap();

    let values_data = values.to_vec::<f32>().unwrap();
    assert_eq!(values_data, vec![4.0, 3.0, 1.0]);

    let indices_data = indices.to_vec::<i64>().unwrap();
    assert_eq!(indices_data, vec![2, 0, 1]);
}

#[test]
fn test_topk_unsorted() {
    // Test unsorted output (sorted=false)
    let data = vec![3.0, 1.0, 4.0, 1.0, 5.0, 9.0];
    let x = Tensor::from_vec(data, Shape::new(vec![6]), Device::Cpu).unwrap();

    let (values, _indices) = x.topk(3, 0, true, false).unwrap();

    let values_data = values.to_vec::<f32>().unwrap();

    // Should contain [9.0, 5.0, 4.0] but not necessarily in that order
    assert!(values_data.contains(&9.0));
    assert!(values_data.contains(&5.0));
    assert!(values_data.contains(&4.0));
}

#[test]
fn test_topk_with_duplicates() {
    // Test handling of duplicate values
    let data = vec![5.0, 5.0, 3.0, 5.0, 1.0];
    let x = Tensor::from_vec(data, Shape::new(vec![5]), Device::Cpu).unwrap();

    let (values, indices) = x.topk(3, 0, true, true).unwrap();

    let values_data = values.to_vec::<f32>().unwrap();
    assert_eq!(values_data, vec![5.0, 5.0, 5.0]);

    // Indices should be [0, 1, 3] in some order
    let indices_data = indices.to_vec::<i64>().unwrap();
    assert_eq!(indices_data.len(), 3);
    for &idx in &indices_data {
        assert!(idx == 0 || idx == 1 || idx == 3);
    }
}

#[test]
#[should_panic(expected = "k (5) cannot be larger than dimension size (3)")]
fn test_topk_k_too_large() {
    // Test error when k > dimension size
    let data = vec![1.0, 2.0, 3.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3]), Device::Cpu).unwrap();

    x.topk(5, 0, true, true).unwrap();
}

#[test]
#[should_panic(expected = "out of range")]
fn test_topk_invalid_dim() {
    // Test error with invalid dimension
    let data = vec![1.0, 2.0, 3.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3]), Device::Cpu).unwrap();

    x.topk(2, 5, true, true).unwrap();
}

#[test]
fn test_topk_3d_tensor() {
    // Test topk on 3D tensor
    // Shape: (2, 3, 4)
    #[rustfmt::skip]
    let data = vec![
        // First 2D slice
        1.0, 5.0, 3.0, 7.0,
        2.0, 8.0, 4.0, 6.0,
        9.0, 1.0, 2.0, 3.0,
        // Second 2D slice
        4.0, 6.0, 2.0, 8.0,
        3.0, 7.0, 5.0, 9.0,
        1.0, 2.0, 3.0, 4.0,
    ];
    let x = Tensor::from_vec(data, Shape::new(vec![2, 3, 4]), Device::Cpu).unwrap();

    // Top 2 along last dimension (dim=2)
    let (values, indices) = x.topk(2, 2, true, true).unwrap();

    // Result shape should be (2, 3, 2)
    assert_eq!(values.shape().dims(), &[2, 3, 2]);

    let values_data = values.to_vec::<f32>().unwrap();

    // First row of first slice: [1.0, 5.0, 3.0, 7.0] -> top 2 are [7.0, 5.0]
    assert_eq!(values_data[0], 7.0);
    assert_eq!(values_data[1], 5.0);
}

// ============================================================================
// GPU Tests
// ============================================================================

#[cfg(feature = "cuda")]
#[test]
fn test_topk_gpu_basic_1d() {
    let data = vec![3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0];
    let x_gpu = Tensor::from_vec(data, Shape::new(vec![8]), Cuda(0)).unwrap();

    let x_cpu = x_gpu.cpu().unwrap();
    let (values, indices) = x_cpu.topk(3, 0, true, true).unwrap();

    // Top 3 largest: [9.0, 6.0, 5.0]
    let values_cpu = values.cpu().unwrap();
    let values_data = values_cpu.to_vec::<f32>().unwrap();
    assert_eq!(values_data, vec![9.0, 6.0, 5.0]);

    let indices_cpu = indices.cpu().unwrap();
    let indices_data = indices_cpu.to_vec::<i64>().unwrap();
    assert_eq!(indices_data, vec![5, 7, 4]);
}

#[cfg(feature = "cuda")]
#[test]
fn test_topk_gpu_2d_dim1() {
    // Shape: (3, 5)
    #[rustfmt::skip]
    let data = vec![
        5.0, 2.0, 8.0, 1.0, 3.0,
        9.0, 4.0, 6.0, 7.0, 2.0,
        1.0, 3.0, 5.0, 2.0, 4.0,
    ];
    let x_gpu = Tensor::from_vec(data, Shape::new(vec![3, 5]), Cuda(0)).unwrap();

    let x_cpu = x_gpu.cpu().unwrap();
    let (values, indices) = x_cpu.topk(3, 1, true, true).unwrap();

    let values_cpu = values.cpu().unwrap();
    let values_data = values_cpu.to_vec::<f32>().unwrap();

    // Row 0: top 3 are [8.0, 5.0, 3.0]
    assert_eq!(values_data[0], 8.0);
    assert_eq!(values_data[1], 5.0);
    assert_eq!(values_data[2], 3.0);
}

#[cfg(feature = "cuda")]
#[test]
fn test_topk_gpu_smallest() {
    let data = vec![3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0];
    let x_gpu = Tensor::from_vec(data, Shape::new(vec![8]), Cuda(0)).unwrap();

    let (values, _indices) = x_gpu.topk(3, 0, false, true).unwrap();

    let values_cpu = values.cpu().unwrap();
    let values_data = values_cpu.to_vec::<f32>().unwrap();

    // Top 3 smallest
    assert_eq!(values_data[0], 1.0);
    assert_eq!(values_data[1], 1.0);
    assert_eq!(values_data[2], 2.0);
}

#[cfg(feature = "cuda")]
#[test]
fn test_topk_gpu_large_tensor() {
    // Test with larger tensor
    let mut data = Vec::new();
    for i in 0..1000 {
        data.push((i % 100) as f32);
    }

    let x_gpu = Tensor::from_vec(data, Shape::new(vec![1000]), Cuda(0)).unwrap();
    let x_cpu = x_gpu.cpu().unwrap();
    let (values, indices) = x_cpu.topk(10, 0, true, true).unwrap();

    let values_cpu = values.cpu().unwrap();
    let values_data = values_cpu.to_vec::<f32>().unwrap();

    // Should all be 99.0 (the maximum in the pattern)
    for &v in &values_data {
        assert_eq!(v, 99.0);
    }

    assert_eq!(values_data.len(), 10);
}

// ============================================================================
// Autograd Tests
// ============================================================================

#[test]
fn test_topk_autograd_basic() {
    let data = vec![3.0, 1.0, 4.0, 5.0, 9.0, 2.0];
    let x = Tensor::from_vec(data, Shape::new(vec![6]), Device::Cpu).unwrap()
        .with_requires_grad(true);

    let (values, _indices) = x.topk(3, 0, true, true).unwrap();

    // Values should require grad
    assert!(values.requires_grad());

    // Should have grad_fn attached
    assert!(values.grad_fn().is_some());
}

#[test]
fn test_topk_autograd_backward() {
    let data = vec![3.0, 1.0, 4.0, 5.0, 9.0, 2.0];
    let x = Tensor::from_vec(data, Shape::new(vec![6]), Device::Cpu).unwrap()
        .with_requires_grad(true);

    let (values, _indices) = x.topk(3, 0, true, true).unwrap();

    // Sum and backward
    let mut loss = values.sum(None, false).unwrap();
    loss.backward().unwrap();

    // Check gradient
    let grad = x.grad();
    assert!(grad.is_some());

    let grad_data = grad.as_ref().unwrap().to_vec::<f32>().unwrap();

    // Only top-3 positions should have gradient of 1.0
    // Top 3 are at indices [4, 3, 2] (values 9.0, 5.0, 4.0)
    assert_eq!(grad_data[4], 1.0); // 9.0
    assert_eq!(grad_data[3], 1.0); // 5.0
    assert_eq!(grad_data[2], 1.0); // 4.0
    assert_eq!(grad_data[0], 0.0); // 3.0 - not in top-3
    assert_eq!(grad_data[1], 0.0); // 1.0 - not in top-3
    assert_eq!(grad_data[5], 0.0); // 2.0 - not in top-3
}

#[test]
fn test_topk_no_grad() {
    use rust_lm::autograd::NoGradGuard;

    let data = vec![3.0, 1.0, 4.0, 5.0, 9.0, 2.0];
    let x = Tensor::from_vec(data, Shape::new(vec![6]), Device::Cpu).unwrap()
        .with_requires_grad(true);

    let (values, _indices) = {
        let _guard = NoGradGuard::new();
        x.topk(3, 0, true, true).unwrap()
    };

    // Should not require grad in no-grad context
    assert!(!values.requires_grad());
    assert!(values.grad_fn().is_none());
}

#[cfg(feature = "cuda")]
#[test]
fn test_topk_autograd_gpu() {
    let data = vec![3.0, 1.0, 4.0, 5.0, 9.0, 2.0];
    let x_gpu = Tensor::from_vec(data, Shape::new(vec![6]), Cuda(0)).unwrap()
        .with_requires_grad(true);

    let (values, _indices) = x_gpu.topk(3, 0, true, true).unwrap();

    let mut loss = values.sum(None, false).unwrap();
    loss.backward().unwrap();

    // Check gradient on GPU
    let grad = x_gpu.grad();
    assert!(grad.is_some());

    let grad_cpu = grad.as_ref().unwrap().cpu().unwrap();
    let grad_data = grad_cpu.to_vec::<f32>().unwrap();

    // Top 3 positions should have gradient
    assert_eq!(grad_data[4], 1.0);
    assert_eq!(grad_data[3], 1.0);
    assert_eq!(grad_data[2], 1.0);
}
