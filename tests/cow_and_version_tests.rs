use rust_lm::{Tensor, Shape, DType, Device};
use std::sync::Arc;

#[test]
fn test_shallow_clone_shares_version() {
    let a = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu).unwrap();
    let b = a.clone();

    // Initial version should be 0 for both (they share the version Arc initially)
    assert_eq!(a.version(), 0);
    assert_eq!(b.version(), 0);

    // Clones share storage and version initially
    // If neither is mutated, they continue to share
    // This test just verifies initial sharing behavior
}

#[test]
fn test_deep_clone_creates_new_version() {
    let mut a = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu).unwrap();
    let b = a.deep_clone().unwrap();

    // Both should start at version 0
    assert_eq!(a.version(), 0);
    assert_eq!(b.version(), 0);

    // When we mutate a, b's version should NOT increment (separate Arc)
    a.make_unique().unwrap();

    // a should be version 1, but b should still be version 0
    assert_eq!(a.version(), 1);
    assert_eq!(b.version(), 0, "Deep clone has separate version counter");
}

#[test]
fn test_deep_clone_creates_independent_storage() {
    let mut a = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu).unwrap();
    let b = a.deep_clone().unwrap();

    // Modify a in-place
    let c = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu).unwrap();
    a.add_(&c).unwrap();

    // b should still have original values (1.0)
    assert_eq!(b.get_value(0).unwrap(), 1.0);

    // a should have modified values (2.0)
    assert_eq!(a.get_value(0).unwrap(), 2.0);
}

#[test]
fn test_make_unique_increments_version() {
    let mut a = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu).unwrap();

    // Initial version is 0
    assert_eq!(
        a.version(),
        0
    );

    // Call make_unique
    a.make_unique().unwrap();

    // Version should be incremented to 1
    assert_eq!(
        a.version(),
        1
    );
}

#[test]
fn test_make_unique_with_no_sharing() {
    let mut a = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu).unwrap();

    // Get initial storage pointer (as usize to compare across types)
    let initial_ptr = match &a.data {
        rust_lm::tensor::TensorData::Cpu(arc) => Arc::as_ptr(arc) as usize,
        #[cfg(feature = "cuda")]
        rust_lm::tensor::TensorData::Cuda(arc) => Arc::as_ptr(arc) as usize,
    };

    // Call make_unique (should not copy since no sharing)
    a.make_unique().unwrap();

    // Storage pointer should remain the same
    let after_ptr = match &a.data {
        rust_lm::tensor::TensorData::Cpu(arc) => Arc::as_ptr(arc) as usize,
        #[cfg(feature = "cuda")]
        rust_lm::tensor::TensorData::Cuda(arc) => Arc::as_ptr(arc) as usize,
    };

    assert_eq!(initial_ptr, after_ptr, "Storage should not be copied when not shared");
}

#[test]
fn test_make_unique_with_sharing_performs_cow() {
    let a = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu).unwrap();
    let mut b = a.clone(); // Sharing storage

    // Get storage pointer of b (as usize to compare across types)
    let b_initial_ptr = match &b.data {
        rust_lm::tensor::TensorData::Cpu(arc) => Arc::as_ptr(arc) as usize,
        #[cfg(feature = "cuda")]
        rust_lm::tensor::TensorData::Cuda(arc) => Arc::as_ptr(arc) as usize,
    };

    // Call make_unique on b (should copy since sharing with a)
    b.make_unique().unwrap();

    // Storage pointer should be different
    let b_after_ptr = match &b.data {
        rust_lm::tensor::TensorData::Cpu(arc) => Arc::as_ptr(arc) as usize,
        #[cfg(feature = "cuda")]
        rust_lm::tensor::TensorData::Cuda(arc) => Arc::as_ptr(arc) as usize,
    };

    assert_ne!(b_initial_ptr, b_after_ptr, "COW should create new storage");

    // a's storage should remain unchanged
    let a_ptr = match &a.data {
        rust_lm::tensor::TensorData::Cpu(arc) => Arc::as_ptr(arc) as usize,
        #[cfg(feature = "cuda")]
        rust_lm::tensor::TensorData::Cuda(arc) => Arc::as_ptr(arc) as usize,
    };

    assert_eq!(a_ptr, b_initial_ptr, "Original tensor should keep original storage");
}

#[test]
fn test_in_place_add_with_cow() {
    let a = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu).unwrap();
    let mut b = a.clone(); // Sharing storage
    let c = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu).unwrap();

    // b.add_() should trigger COW
    b.add_(&c).unwrap();

    // a should still be 1.0
    assert_eq!(a.get_value(0).unwrap(), 1.0);

    // b should be 2.0
    assert_eq!(b.get_value(0).unwrap(), 2.0);

    // Version should be incremented
    assert_eq!(
        b.version(),
        1
    );
}

#[test]
fn test_in_place_mul_with_cow() {
    let a = Tensor::from_vec(vec![2.0; 4], Shape::new(vec![2, 2]), Device::Cpu).unwrap();
    let mut b = a.clone();
    let c = Tensor::from_vec(vec![3.0; 4], Shape::new(vec![2, 2]), Device::Cpu).unwrap();

    b.mul_(&c).unwrap();

    // a should still be 2.0
    assert_eq!(a.get_value(0).unwrap(), 2.0);

    // b should be 6.0
    assert_eq!(b.get_value(0).unwrap(), 6.0);
}

#[test]
fn test_in_place_sub_with_cow() {
    let a = Tensor::from_vec(vec![5.0; 4], Shape::new(vec![2, 2]), Device::Cpu).unwrap();
    let mut b = a.clone();
    let c = Tensor::from_vec(vec![2.0; 4], Shape::new(vec![2, 2]), Device::Cpu).unwrap();

    b.sub_(&c).unwrap();

    // a should still be 5.0
    assert_eq!(a.get_value(0).unwrap(), 5.0);

    // b should be 3.0
    assert_eq!(b.get_value(0).unwrap(), 3.0);
}

#[test]
fn test_in_place_div_with_cow() {
    let a = Tensor::from_vec(vec![6.0; 4], Shape::new(vec![2, 2]), Device::Cpu).unwrap();
    let mut b = a.clone();
    let c = Tensor::from_vec(vec![2.0; 4], Shape::new(vec![2, 2]), Device::Cpu).unwrap();

    b.div_(&c).unwrap();

    // a should still be 6.0
    assert_eq!(a.get_value(0).unwrap(), 6.0);

    // b should be 3.0
    assert_eq!(b.get_value(0).unwrap(), 3.0);
}

#[test]
fn test_in_place_operations_clear_grad_fn() {
    let mut a = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu).unwrap();
    a.set_requires_grad(true);

    let b = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu).unwrap();
    let c = a.add(&b).unwrap(); // c has grad_fn

    // c's grad_fn should be set
    assert!(c.grad_fn().is_some(), "Out-of-place op should set grad_fn");

    let mut d = c.clone();
    let e = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu).unwrap();

    // In-place operation should clear grad_fn
    d.add_(&e).unwrap();

    assert!(d.grad_fn().is_none(), "In-place op should clear grad_fn");
}

#[test]
fn test_gradient_accumulation_uses_inplace() {
    let mut x = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu).unwrap();
    x.set_requires_grad(true);

    // First gradient
    let grad1 = Tensor::from_vec(vec![1.0; 4], Shape::new(vec![2, 2]), Device::Cpu).unwrap();
    x.accumulate_grad(grad1).unwrap();

    // Second gradient (should use in-place addition)
    let grad2 = Tensor::from_vec(vec![2.0; 4], Shape::new(vec![2, 2]), Device::Cpu).unwrap();
    x.accumulate_grad(grad2).unwrap();

    // Gradient should be 3.0 (1.0 + 2.0)
    let grad = x.grad().unwrap();
    assert_eq!(grad.get_value(0).unwrap(), 3.0);

    // Version of gradient should be incremented (from in-place add)
    assert!(
        grad.version() >= 1,
        "Gradient version should be incremented"
    );
}

#[test]
fn test_version_tracking_multiple_mutations() {
    let mut a = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu).unwrap();

    // Initial version: 0
    assert_eq!(a.version(), 0);

    // First mutation
    a.make_unique().unwrap();
    assert_eq!(a.version(), 1);

    // Second mutation
    a.make_unique().unwrap();
    assert_eq!(a.version(), 2);

    // Third mutation via in-place op
    let b = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu).unwrap();
    a.add_(&b).unwrap();
    assert_eq!(a.version(), 3);
}
