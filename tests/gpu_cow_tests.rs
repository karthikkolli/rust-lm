#[cfg(all(feature = "cuda", feature = "cutlass"))]
mod gpu_cow_tests {
    use rust_lm::{Tensor, Shape, DType, Device};

    const GPU_ID: usize = 0;

    // Helper to get values from GPU tensor
    fn gpu_tensor_to_vec(tensor: &Tensor) -> Vec<f32> {
        let cpu_tensor = tensor.cpu().unwrap();
        (0..cpu_tensor.shape().numel())
            .map(|i| cpu_tensor.get_value(i).unwrap())
            .collect()
    }

    #[test]
    fn test_gpu_shallow_clone_shares_version() {
        let a = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cuda(GPU_ID)).unwrap();
        let b = a.clone();

        // Initial version should be 0 for both
        assert_eq!(a.version(), 0);
        assert_eq!(b.version(), 0);
    }

    #[test]
    fn test_gpu_deep_clone_creates_new_version() {
        let mut a = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cuda(GPU_ID)).unwrap();
        let b = a.deep_clone().unwrap();

        // Both start at version 0
        assert_eq!(a.version(), 0);
        assert_eq!(b.version(), 0);

        // Mutate a
        a.make_unique().unwrap();

        // a increments, b stays at 0 (separate version counters)
        assert_eq!(a.version(), 1);
        assert_eq!(b.version(), 0);
    }

    #[test]
    fn test_gpu_deep_clone_creates_independent_storage() {
        let mut a = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cuda(GPU_ID)).unwrap();
        let b = a.deep_clone().unwrap();

        // Modify a in-place
        let c = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cuda(GPU_ID)).unwrap();
        a.add_(&c).unwrap();

        // b should still have original values (1.0)
        let b_vals = gpu_tensor_to_vec(&b);
        assert_eq!(b_vals[0], 1.0);

        // a should have modified values (2.0)
        let a_vals = gpu_tensor_to_vec(&a);
        assert_eq!(a_vals[0], 2.0);
    }

    #[test]
    fn test_gpu_make_unique_increments_version() {
        let mut a = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cuda(GPU_ID)).unwrap();

        assert_eq!(a.version(), 0);
        a.make_unique().unwrap();
        assert_eq!(a.version(), 1);
    }

    #[test]
    fn test_gpu_make_unique_with_sharing_performs_cow() {
        let a = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cuda(GPU_ID)).unwrap();
        let mut b = a.clone(); // Sharing storage

        // Call make_unique on b (should copy since sharing with a)
        b.make_unique().unwrap();

        // Both should still have value 1.0 but separate storage
        let a_vals = gpu_tensor_to_vec(&a);
        let b_vals = gpu_tensor_to_vec(&b);
        assert_eq!(a_vals[0], 1.0);
        assert_eq!(b_vals[0], 1.0);

        // Versions differ after COW
        assert_eq!(a.version(), 0); // a unchanged
        assert_eq!(b.version(), 1); // b got new version after make_unique
    }

    #[test]
    fn test_gpu_in_place_add_with_cow() {
        let a = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cuda(GPU_ID)).unwrap();
        let mut b = a.clone(); // Sharing storage
        let c = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cuda(GPU_ID)).unwrap();

        // b.add_() should trigger COW
        b.add_(&c).unwrap();

        // a should still be 1.0
        let a_vals = gpu_tensor_to_vec(&a);
        assert_eq!(a_vals[0], 1.0);

        // b should be 2.0
        let b_vals = gpu_tensor_to_vec(&b);
        assert_eq!(b_vals[0], 2.0);

        // Version should be incremented
        assert_eq!(b.version(), 1);
    }

    #[test]
    fn test_gpu_in_place_mul_with_cow() {
        let a = Tensor::from_vec(vec![2.0; 4], Shape::new(vec![2, 2]), Device::Cuda(GPU_ID)).unwrap();
        let mut b = a.clone();
        let c = Tensor::from_vec(vec![3.0; 4], Shape::new(vec![2, 2]), Device::Cuda(GPU_ID)).unwrap();

        b.mul_(&c).unwrap();

        // a should still be 2.0
        let a_vals = gpu_tensor_to_vec(&a);
        assert_eq!(a_vals[0], 2.0);

        // b should be 6.0
        let b_vals = gpu_tensor_to_vec(&b);
        assert_eq!(b_vals[0], 6.0);
    }

    #[test]
    fn test_gpu_in_place_sub_with_cow() {
        let a = Tensor::from_vec(vec![5.0; 4], Shape::new(vec![2, 2]), Device::Cuda(GPU_ID)).unwrap();
        let mut b = a.clone();
        let c = Tensor::from_vec(vec![2.0; 4], Shape::new(vec![2, 2]), Device::Cuda(GPU_ID)).unwrap();

        b.sub_(&c).unwrap();

        // a should still be 5.0
        let a_vals = gpu_tensor_to_vec(&a);
        assert_eq!(a_vals[0], 5.0);

        // b should be 3.0
        let b_vals = gpu_tensor_to_vec(&b);
        assert_eq!(b_vals[0], 3.0);
    }

    #[test]
    fn test_gpu_in_place_div_with_cow() {
        let a = Tensor::from_vec(vec![6.0; 4], Shape::new(vec![2, 2]), Device::Cuda(GPU_ID)).unwrap();
        let mut b = a.clone();
        let c = Tensor::from_vec(vec![2.0; 4], Shape::new(vec![2, 2]), Device::Cuda(GPU_ID)).unwrap();

        b.div_(&c).unwrap();

        // a should still be 6.0
        let a_vals = gpu_tensor_to_vec(&a);
        assert_eq!(a_vals[0], 6.0);

        // b should be 3.0
        let b_vals = gpu_tensor_to_vec(&b);
        assert_eq!(b_vals[0], 3.0);
    }

    #[test]
    fn test_gpu_in_place_operations_clear_grad_fn() {
        let mut a = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cuda(GPU_ID)).unwrap();
        a.set_requires_grad(true);

        let b = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cuda(GPU_ID)).unwrap();
        let c = a.add(&b).unwrap(); // c has grad_fn

        // c's grad_fn should be set
        assert!(c.grad_fn().is_some(), "Out-of-place op should set grad_fn");

        let mut d = c.clone();
        let e = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cuda(GPU_ID)).unwrap();

        // In-place operation should clear grad_fn
        d.add_(&e).unwrap();

        assert!(d.grad_fn().is_none(), "In-place op should clear grad_fn");
    }

    #[test]
    fn test_gpu_gradient_accumulation_uses_inplace() {
        let mut x = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cuda(GPU_ID)).unwrap();
        x.set_requires_grad(true);

        // First gradient
        let grad1 = Tensor::from_vec(vec![1.0; 4], Shape::new(vec![2, 2]), Device::Cuda(GPU_ID)).unwrap();
        x.accumulate_grad(grad1).unwrap();

        // Second gradient (should use in-place addition)
        let grad2 = Tensor::from_vec(vec![2.0; 4], Shape::new(vec![2, 2]), Device::Cuda(GPU_ID)).unwrap();
        x.accumulate_grad(grad2).unwrap();

        // Gradient should be 3.0 (1.0 + 2.0)
        let grad = x.grad().unwrap();
        let grad_vals = gpu_tensor_to_vec(&grad);
        assert_eq!(grad_vals[0], 3.0);

        // Version of gradient should be incremented (from in-place add)
        assert!(grad.version() >= 1, "Gradient version should be incremented");
    }

    #[test]
    fn test_gpu_version_tracking_multiple_mutations() {
        let mut a = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cuda(GPU_ID)).unwrap();

        // Initial version: 0
        assert_eq!(a.version(), 0);

        // First mutation
        a.make_unique().unwrap();
        assert_eq!(a.version(), 1);

        // Second mutation
        a.make_unique().unwrap();
        assert_eq!(a.version(), 2);

        // Third mutation via in-place op
        let b = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cuda(GPU_ID)).unwrap();
        a.add_(&b).unwrap();
        assert_eq!(a.version(), 3);
    }

    #[test]
    fn test_gpu_cpu_cross_device_cow() {
        // Create on GPU
        let gpu_a = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cuda(GPU_ID)).unwrap();
        let mut gpu_b = gpu_a.clone();

        // In-place op on GPU
        let gpu_c = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cuda(GPU_ID)).unwrap();
        gpu_b.add_(&gpu_c).unwrap();

        // Transfer to CPU
        let cpu_a = gpu_a.cpu().unwrap();
        let cpu_b = gpu_b.cpu().unwrap();

        // Verify values
        assert_eq!(cpu_a.get_value(0).unwrap(), 1.0);
        assert_eq!(cpu_b.get_value(0).unwrap(), 2.0);
    }
}
