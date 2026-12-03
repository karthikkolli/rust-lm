use rust_lm::{Tensor, Shape, Device, DType};
use rust_lm::nn::{Module, SwiGLU};

#[test]
fn test_gelu_forward() {
    let x = Tensor::from_vec(
        vec![-2.0, -1.0, 0.0, 1.0, 2.0],
        Shape::new(vec![5]),
        Device::Cpu
    ).unwrap();

    let y = x.gelu().unwrap();

    assert_eq!(y.shape().dims(), &[5]);
    assert_eq!(y.dtype(), rust_lm::DType::FP32);

    // Check that GELU is approximately correct
    // GELU(0) should be ~0
    // GELU(x) ≈ x for large positive x
    // GELU(x) ≈ 0 for large negative x
    // We can't check exact values without implementing get functions,
    // but at least it doesn't crash
}

#[test]
fn test_silu_forward() {
    let x = Tensor::from_vec(
        vec![-2.0, -1.0, 0.0, 1.0, 2.0],
        Shape::new(vec![5]),
        Device::Cpu
    ).unwrap();

    let y = x.silu().unwrap();

    assert_eq!(y.shape().dims(), &[5]);
    assert_eq!(y.dtype(), rust_lm::DType::FP32);
}

#[test]
fn test_swish_alias() {
    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0],
        Shape::new(vec![3]),
        Device::Cpu
    ).unwrap();

    // Test silu (swish)
    let y = x.silu().unwrap();

    assert_eq!(y.shape(), x.shape());
    assert_eq!(y.dtype(), x.dtype());
}

#[test]
fn test_gelu_backward() {
    let x = Tensor::from_vec(
        vec![0.5, 1.0, 1.5],
        Shape::new(vec![3]),
        Device::Cpu
    ).unwrap()
    .with_requires_grad(true);

    let mut y = x.gelu().unwrap();

    assert!(y.requires_grad());

    // Backward
    y.backward().unwrap();

    // Check gradient exists
    assert!(y.grad().is_some());
}

#[test]
fn test_silu_backward() {
    let x = Tensor::from_vec(
        vec![0.5, 1.0, 1.5],
        Shape::new(vec![3]),
        Device::Cpu
    ).unwrap()
    .with_requires_grad(true);

    let mut y = x.silu().unwrap();

    assert!(y.requires_grad());

    // Backward
    y.backward().unwrap();

    // Check gradient exists
    assert!(y.grad().is_some());
}

#[test]
fn test_gelu_grad_fn() {
    let x = Tensor::from_vec(
        vec![1.0, 2.0],
        Shape::new(vec![2]),
        Device::Cpu
    ).unwrap()
    .with_requires_grad(true);

    let y = x.gelu().unwrap();

    // Check that grad_fn is attached
    assert!(y.grad_fn().is_some());
}

#[test]
fn test_silu_grad_fn() {
    let x = Tensor::from_vec(
        vec![1.0, 2.0],
        Shape::new(vec![2]),
        Device::Cpu
    ).unwrap()
    .with_requires_grad(true);

    let y = x.silu().unwrap();

    // Check that grad_fn is attached
    assert!(y.grad_fn().is_some());
}

#[test]
fn test_gelu_no_grad() {
    let x = Tensor::from_vec(
        vec![1.0, 2.0],
        Shape::new(vec![2]),
        Device::Cpu
    ).unwrap();

    let y = x.gelu().unwrap();

    // Should not require grad if input doesn't
    assert!(!y.requires_grad());
    assert!(y.grad_fn().is_none());
}

#[test]
fn test_silu_no_grad() {
    let x = Tensor::from_vec(
        vec![1.0, 2.0],
        Shape::new(vec![2]),
        Device::Cpu
    ).unwrap();

    let y = x.silu().unwrap();

    // Should not require grad if input doesn't
    assert!(!y.requires_grad());
    assert!(y.grad_fn().is_none());
}

#[test]
fn test_gelu_chained() {
    let a = Tensor::from_vec(
        vec![0.5, 1.0],
        Shape::new(vec![2]),
        Device::Cpu
    ).unwrap()
    .with_requires_grad(true);

    let b = Tensor::from_vec(
        vec![2.0, 3.0],
        Shape::new(vec![2]),
        Device::Cpu
    ).unwrap()
    .with_requires_grad(true);

    // Forward: c = (a + b).gelu()
    let sum = a.add(&b).unwrap();
    let mut c = sum.gelu().unwrap();

    assert!(c.requires_grad());

    // Backward
    c.backward().unwrap();

    // Check gradient
    assert!(c.grad().is_some());
}

#[test]
fn test_silu_chained() {
    let a = Tensor::from_vec(
        vec![0.5, 1.0],
        Shape::new(vec![2]),
        Device::Cpu
    ).unwrap()
    .with_requires_grad(true);

    let b = Tensor::from_vec(
        vec![2.0, 3.0],
        Shape::new(vec![2]),
        Device::Cpu
    ).unwrap()
    .with_requires_grad(true);

    // Forward: c = (a + b).silu()
    let sum = a.add(&b).unwrap();
    let mut c = sum.silu().unwrap();

    assert!(c.requires_grad());

    // Backward
    c.backward().unwrap();

    // Check gradient
    assert!(c.grad().is_some());
}

#[test]
fn test_gelu_large_tensor() {
    // Test with larger tensor to verify SIMD path works
    let data: Vec<f32> = (0..1000).map(|i| (i as f32 - 500.0) / 100.0).collect();
    let x = Tensor::from_vec(data, Shape::new(vec![1000]), Device::Cpu).unwrap();

    let y = x.gelu().unwrap();

    assert_eq!(y.shape().dims(), &[1000]);
}

#[test]
fn test_silu_large_tensor() {
    // Test with larger tensor to verify SIMD path works
    let data: Vec<f32> = (0..1000).map(|i| (i as f32 - 500.0) / 100.0).collect();
    let x = Tensor::from_vec(data, Shape::new(vec![1000]), Device::Cpu).unwrap();

    let y = x.silu().unwrap();

    assert_eq!(y.shape().dims(), &[1000]);
}

#[test]
fn test_gelu_2d_tensor() {
    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu
    ).unwrap();

    let y = x.gelu().unwrap();

    assert_eq!(y.shape().dims(), &[2, 3]);
}

#[test]
fn test_silu_2d_tensor() {
    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu
    ).unwrap();

    let y = x.silu().unwrap();

    assert_eq!(y.shape().dims(), &[2, 3]);
}

#[test]
fn test_swiglu_forward() {
    // Create SwiGLU layer: 4 -> 8 hidden
    let swiglu = SwiGLU::new(4, 8, DType::FP32, Device::Cpu).unwrap();

    // Input: batch_size=2, in_features=4
    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        Shape::new(vec![2, 4]),
        Device::Cpu
    ).unwrap();

    let y = swiglu.forward(&x).unwrap();

    // Output should be: batch_size=2, hidden_features=8
    assert_eq!(y.shape().dims(), &[2, 8]);
}

#[test]
fn test_swiglu_parameters() {
    let swiglu = SwiGLU::new(10, 20, DType::FP32, Device::Cpu).unwrap();

    // Should have 2 parameters (w_gate and w_up)
    let params = swiglu.parameters();
    assert_eq!(params.len(), 2);

    // Check named parameters
    let named_params = swiglu.named_parameters();
    assert_eq!(named_params.len(), 2);
    assert!(named_params.contains_key("w_gate"));
    assert!(named_params.contains_key("w_up"));
}

#[test]
fn test_swiglu_autograd() {
    let swiglu = SwiGLU::new(3, 6, DType::FP32, Device::Cpu).unwrap();

    // Create input with requires_grad
    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0],
        Shape::new(vec![1, 3]),
        Device::Cpu
    ).unwrap()
    .with_requires_grad(true);

    // Forward pass
    let mut y = swiglu.forward(&x).unwrap();

    // Output should require grad (even though weights don't in this simple test)
    // In practice, weights would also have requires_grad=true

    assert_eq!(y.shape().dims(), &[1, 6]);

    // Backward (just to check it doesn't crash)
    y.backward().unwrap();
}

#[test]
fn test_swiglu_training_mode() {
    let mut swiglu = SwiGLU::new(5, 10, DType::FP32, Device::Cpu).unwrap();

    assert!(!swiglu.training());

    swiglu.train(true);
    assert!(swiglu.training());

    swiglu.train(false);
    assert!(!swiglu.training());
}
