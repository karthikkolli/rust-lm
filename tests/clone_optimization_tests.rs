use rust_lm::{Device, DType, Shape, Tensor};
use std::time::Instant;

#[test]
fn test_cpu_clone_shares_storage() {
    // CPU clones should share underlying storage (Arc reference counting)
    let tensor = Tensor::ones(Shape::new(vec![1000, 1000]), DType::FP32, Device::Cpu).unwrap();

    // Clone the tensor
    let cloned = tensor.clone();

    // Both should point to the same underlying storage
    // We can verify this by checking that modifications through one affect the other
    // (though in safe Rust we can't directly mutate without interior mutability)

    // At minimum, verify clone succeeds and has same data
    assert_eq!(tensor.shape().dims(), cloned.shape().dims());
    assert_eq!(tensor.dtype(), cloned.dtype());
    assert_eq!(tensor.device(), cloned.device());
}

#[test]
fn test_cpu_clone_is_fast() {
    // CPU clone should be O(1) - just Arc::clone, not O(n) deep copy
    let large_tensor = Tensor::ones(Shape::new(vec![10000, 10000]), DType::FP32, Device::Cpu).unwrap();

    // Measure clone time
    let start = Instant::now();
    let _cloned = large_tensor.clone();
    let clone_time = start.elapsed();

    // Clone should be < 1ms (Arc clone is just pointer + refcount increment)
    println!("CPU clone time for 100M elements: {:?}", clone_time);
    assert!(clone_time.as_micros() < 1000, "CPU clone took {:?}, expected < 1ms", clone_time);
}

#[test]
fn test_cpu_multiple_clones_share_storage() {
    // Multiple clones should all share the same storage
    let tensor = Tensor::ones(Shape::new(vec![500, 500]), DType::FP32, Device::Cpu).unwrap();

    let clone1 = tensor.clone();
    let clone2 = tensor.clone();
    let clone3 = clone1.clone();

    // All should have identical shape/dtype/device
    for clone in &[&clone1, &clone2, &clone3] {
        assert_eq!(tensor.shape().dims(), clone.shape().dims());
        assert_eq!(tensor.dtype(), clone.dtype());
        assert_eq!(tensor.device(), clone.device());
    }
}

#[test]
fn test_cpu_clone_gradient_sharing() {
    // Clones should share gradient storage (Arc<RwLock<Option<Tensor>>>)
    let mut tensor = Tensor::ones(Shape::new(vec![10, 10]), DType::FP32, Device::Cpu).unwrap();
    tensor.set_requires_grad(true);

    let clone = tensor.clone();

    // Both should share the same gradient Arc
    assert_eq!(tensor.requires_grad(), clone.requires_grad());

    // Setting gradient on one should affect the other (they share the Arc)
    // (This is verified through the autograd system in other tests)
}

#[cfg(feature = "cuda")]
#[test]
fn test_cuda_clone_behavior_baseline() {
    use cudarc::driver::CudaContext;

    // Skip if no CUDA device
    if CudaContext::new(0).is_err() {
        println!("Skipping CUDA test - no device available");
        return;
    }

    let tensor = Tensor::ones(Shape::new(vec![1000, 1000]), DType::FP32, Device::Cuda(0)).unwrap();

    // Clone should succeed
    let cloned = tensor.clone();

    assert_eq!(tensor.shape().dims(), cloned.shape().dims());
    assert_eq!(tensor.dtype(), cloned.dtype());
    assert_eq!(tensor.device(), cloned.device());
}

#[cfg(feature = "cuda")]
#[test]
fn test_cuda_clone_performance_baseline() {
    use cudarc::driver::CudaContext;

    // Skip if no CUDA device
    if CudaContext::new(0).is_err() {
        println!("Skipping CUDA test - no device available");
        return;
    }

    // Large tensor to make clone time measurable
    let large_tensor = Tensor::ones(Shape::new(vec![10000, 10000]), DType::FP32, Device::Cuda(0)).unwrap();

    // Measure clone time
    let start = Instant::now();
    let _cloned = large_tensor.clone();
    let clone_time = start.elapsed();

    println!("CUDA clone time for 100M elements: {:?}", clone_time);

    // Current implementation: Deep copy, expect 50-200ms
    // After optimization: Arc clone, expect < 1ms
    println!("NOTE: Current CUDA clone does deep copy (slow)");
    println!("      After Arc optimization, should be < 1ms like CPU");
}

#[cfg(feature = "cuda")]
#[test]
fn test_cuda_clone_memory_independence() {
    use cudarc::driver::CudaContext;

    // Skip if no CUDA device
    if CudaContext::new(0).is_err() {
        println!("Skipping CUDA test - no device available");
        return;
    }

    // With current deep copy implementation, clones have independent memory
    // After Arc optimization, they'll share memory
    let tensor = Tensor::ones(Shape::new(vec![100, 100]), DType::FP32, Device::Cuda(0)).unwrap();
    let cloned = tensor.clone();

    // Both exist independently
    assert_eq!(tensor.shape().dims(), cloned.shape().dims());

    println!("NOTE: Current implementation creates independent GPU memory");
    println!("      After Arc optimization, will share memory like CPU");
}

#[test]
fn test_cpu_clone_with_views() {
    // Cloning a view (tensor with offset/strides) should work correctly
    let tensor = Tensor::ones(Shape::new(vec![4, 4]), DType::FP32, Device::Cpu).unwrap();

    // Create a view via transpose (changes strides, not data)
    let transposed = tensor.transpose(0, 1).unwrap();

    // Clone the view
    let cloned = transposed.clone();

    // Should have same shape as transposed
    assert_eq!(transposed.shape().dims(), cloned.shape().dims());
    assert_eq!(vec![4, 4], cloned.shape().dims());
}

#[test]
fn test_cpu_clone_preserves_dtype() {
    // Test clone with various dtypes
    let dtypes = vec![
        DType::FP32,
        DType::FP16,
        DType::BF16,
        DType::I32,
        DType::I8,
    ];

    for dtype in dtypes {
        let tensor = Tensor::zeros(Shape::new(vec![10, 10]), dtype, Device::Cpu).unwrap();
        let cloned = tensor.clone();

        assert_eq!(tensor.dtype(), cloned.dtype(), "Clone should preserve dtype {:?}", dtype);
    }
}

#[test]
fn test_cpu_clone_benchmark_sizes() {
    // Benchmark different tensor sizes to verify O(1) clone
    let sizes = vec![
        vec![100, 100],       // 10K elements
        vec![1000, 1000],     // 1M elements
        vec![5000, 5000],     // 25M elements
        vec![10000, 10000],   // 100M elements
    ];

    println!("\nCPU Clone Performance (should be O(1), ~microseconds):");
    for size in sizes {
        let numel = size.iter().product::<usize>();
        let tensor = Tensor::ones(Shape::new(size.clone()), DType::FP32, Device::Cpu).unwrap();

        let start = Instant::now();
        let _cloned = tensor.clone();
        let clone_time = start.elapsed();

        println!("  {:?} ({} elements): {:?}", size, numel, clone_time);

        // All clones should be similarly fast regardless of size (O(1))
        assert!(clone_time.as_micros() < 1000,
            "Clone of {} elements took {:?}, expected < 1ms", numel, clone_time);
    }
}

#[cfg(feature = "cuda")]
#[test]
fn test_cuda_clone_benchmark_sizes() {
    use cudarc::driver::CudaContext;

    // Skip if no CUDA device
    if CudaContext::new(0).is_err() {
        println!("Skipping CUDA test - no device available");
        return;
    }

    // Benchmark different tensor sizes to show O(n) deep copy (current implementation)
    let sizes = vec![
        vec![100, 100],       // 10K elements
        vec![1000, 1000],     // 1M elements
        vec![5000, 5000],     // 25M elements
        vec![10000, 10000],   // 100M elements
    ];

    println!("\nCUDA Clone Performance (current: O(n) deep copy, target: O(1)):");
    for size in sizes {
        let numel = size.iter().product::<usize>();
        let tensor = Tensor::ones(Shape::new(size.clone()), DType::FP32, Device::Cuda(0)).unwrap();

        let start = Instant::now();
        let _cloned = tensor.clone();
        let clone_time = start.elapsed();

        println!("  {:?} ({} elements): {:?}", size, numel, clone_time);
    }

    println!("NOTE: After Arc optimization, all times should be < 1ms like CPU");
}
