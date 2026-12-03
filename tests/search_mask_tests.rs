use rust_lm::{Tensor, Shape, Device};

#[cfg(feature = "cuda")]
use rust_lm::Device::Cuda;

// ============================================================================
// Where/Search Tests
// ============================================================================

#[test]
fn test_where_eq_1d_basic() {
    // Find indices where value equals 2.0
    let data = vec![1.0, 2.0, 3.0, 2.0, 5.0, 2.0];
    let x = Tensor::from_vec(data, Shape::new(vec![6]), Device::Cpu).unwrap();

    let indices = x.where_eq(2.0).unwrap();

    let indices_data = indices.to_vec::<f32>().unwrap();
    assert_eq!(indices_data, vec![1.0, 3.0, 5.0]);
}

#[test]
fn test_where_eq_1d_no_matches() {
    let data = vec![1.0, 3.0, 4.0, 5.0];
    let x = Tensor::from_vec(data, Shape::new(vec![4]), Device::Cpu).unwrap();

    let indices = x.where_eq(2.0).unwrap();

    let indices_data = indices.to_vec::<f32>().unwrap();
    assert_eq!(indices_data.len(), 0);
}

#[test]
fn test_where_eq_1d_all_match() {
    let data = vec![2.0, 2.0, 2.0, 2.0];
    let x = Tensor::from_vec(data, Shape::new(vec![4]), Device::Cpu).unwrap();

    let indices = x.where_eq(2.0).unwrap();

    let indices_data = indices.to_vec::<f32>().unwrap();
    assert_eq!(indices_data, vec![0.0, 1.0, 2.0, 3.0]);
}

#[test]
fn test_where_eq_2d() {
    // [[1, 2, 3],
    //  [2, 5, 2],
    //  [7, 2, 9]]
    let data = vec![1.0, 2.0, 3.0, 2.0, 5.0, 2.0, 7.0, 2.0, 9.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3, 3]), Device::Cpu).unwrap();

    let indices = x.where_eq(2.0).unwrap();

    // Indices in flattened order: positions 1, 3, 5, 7
    let indices_data = indices.to_vec::<f32>().unwrap();
    assert_eq!(indices_data, vec![1.0, 3.0, 5.0, 7.0]);
}

// ============================================================================
// Bincount Tests
// ============================================================================

#[test]
fn test_bincount_basic() {
    // Count occurrences of each integer value
    let data = vec![0.0, 1.0, 1.0, 2.0, 2.0, 2.0, 0.0];
    let x = Tensor::from_vec(data, Shape::new(vec![7]), Device::Cpu).unwrap();

    let counts = x.bincount(0).unwrap();

    // 0 appears 2 times, 1 appears 2 times, 2 appears 3 times
    assert_eq!(counts, vec![2, 2, 3]);
}

#[test]
fn test_bincount_with_minlength() {
    let data = vec![0.0, 1.0, 1.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3]), Device::Cpu).unwrap();

    let counts = x.bincount(5).unwrap();

    // Pad with zeros to minlength
    assert_eq!(counts, vec![1, 2, 0, 0, 0]);
}

#[test]
fn test_bincount_sparse() {
    // Sparse values (gaps in the sequence)
    let data = vec![0.0, 5.0, 2.0, 5.0];
    let x = Tensor::from_vec(data, Shape::new(vec![4]), Device::Cpu).unwrap();

    let counts = x.bincount(0).unwrap();

    // 0: 1, 1: 0, 2: 1, 3: 0, 4: 0, 5: 2
    assert_eq!(counts, vec![1, 0, 1, 0, 0, 2]);
}

#[test]
fn test_bincount_empty() {
    let data: Vec<f32> = vec![];
    let x = Tensor::from_vec(data, Shape::new(vec![0]), Device::Cpu).unwrap();

    let counts = x.bincount(3).unwrap();

    assert_eq!(counts, vec![0, 0, 0]);
}

#[test]
#[should_panic(expected = "1D tensor")]
fn test_bincount_multidim_error() {
    let data = vec![1.0, 2.0, 3.0, 4.0];
    let x = Tensor::from_vec(data, Shape::new(vec![2, 2]), Device::Cpu).unwrap();

    x.bincount(0).unwrap();
}

// ============================================================================
// Masked Fill Tests
// ============================================================================

#[test]
fn test_masked_fill_1d() {
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let x = Tensor::from_vec(data, Shape::new(vec![5]), Device::Cpu).unwrap();

    // Mask: fill positions 1 and 3
    let mask_data = vec![0.0, 1.0, 0.0, 1.0, 0.0];
    let mask = Tensor::from_vec(mask_data, Shape::new(vec![5]), Device::Cpu).unwrap();

    let result = x.masked_fill(&mask, -999.0).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![1.0, -999.0, 3.0, -999.0, 5.0]);
}

#[test]
fn test_masked_fill_2d() {
    // [[1, 2, 3],
    //  [4, 5, 6]]
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let x = Tensor::from_vec(data, Shape::new(vec![2, 3]), Device::Cpu).unwrap();

    // Mask: [[0, 1, 0],
    //        [1, 0, 1]]
    let mask_data = vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let mask = Tensor::from_vec(mask_data, Shape::new(vec![2, 3]), Device::Cpu).unwrap();

    let result = x.masked_fill(&mask, 0.0).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![1.0, 0.0, 3.0, 0.0, 5.0, 0.0]);
}

#[test]
fn test_masked_fill_all_masked() {
    let data = vec![1.0, 2.0, 3.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3]), Device::Cpu).unwrap();

    let mask_data = vec![1.0, 1.0, 1.0];
    let mask = Tensor::from_vec(mask_data, Shape::new(vec![3]), Device::Cpu).unwrap();

    let result = x.masked_fill(&mask, 42.0).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![42.0, 42.0, 42.0]);
}

#[test]
fn test_masked_fill_none_masked() {
    let data = vec![1.0, 2.0, 3.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3]), Device::Cpu).unwrap();

    let mask_data = vec![0.0, 0.0, 0.0];
    let mask = Tensor::from_vec(mask_data, Shape::new(vec![3]), Device::Cpu).unwrap();

    let result = x.masked_fill(&mask, 42.0).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![1.0, 2.0, 3.0]);
}

#[test]
fn test_masked_fill_causal_mask() {
    // Common use case: causal attention masking
    // [[1, 2, 3],
    //  [4, 5, 6],
    //  [7, 8, 9]]
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3, 3]), Device::Cpu).unwrap();

    // Upper triangular mask (causal): fill future positions with -inf
    // [[0, 1, 1],
    //  [0, 0, 1],
    //  [0, 0, 0]]
    let mask_data = vec![0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let mask = Tensor::from_vec(mask_data, Shape::new(vec![3, 3]), Device::Cpu).unwrap();

    let result = x.masked_fill(&mask, f32::NEG_INFINITY).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data[0], 1.0);
    assert!(result_data[1].is_infinite() && result_data[1].is_sign_negative());
    assert!(result_data[2].is_infinite() && result_data[2].is_sign_negative());
    assert_eq!(result_data[3], 4.0);
    assert_eq!(result_data[4], 5.0);
    assert!(result_data[5].is_infinite() && result_data[5].is_sign_negative());
}

#[test]
#[should_panic(expected = "shape mismatch")]
fn test_masked_fill_shape_mismatch() {
    let data = vec![1.0, 2.0, 3.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3]), Device::Cpu).unwrap();

    let mask_data = vec![0.0, 1.0];
    let mask = Tensor::from_vec(mask_data, Shape::new(vec![2]), Device::Cpu).unwrap();

    x.masked_fill(&mask, 0.0).unwrap();
}

// ============================================================================
// Expand Tests (Broadcasting without copy)
// ============================================================================

#[test]
fn test_expand_singleton_dim() {
    // Shape (1, 3) -> expand to (4, 3)
    let data = vec![1.0, 2.0, 3.0];
    let x = Tensor::from_vec(data.clone(), Shape::new(vec![1, 3]), Device::Cpu).unwrap();

    let expanded = x.expand(&[4, 3]).unwrap();

    assert_eq!(expanded.shape().dims(), &[4, 3]);

    let result_data = expanded.to_vec::<f32>().unwrap();
    // Should repeat the row 4 times
    assert_eq!(result_data, vec![
        1.0, 2.0, 3.0,
        1.0, 2.0, 3.0,
        1.0, 2.0, 3.0,
        1.0, 2.0, 3.0,
    ]);
}

#[test]
fn test_expand_multiple_dims() {
    // Shape (1, 1, 3) -> expand to (2, 4, 3)
    let data = vec![1.0, 2.0, 3.0];
    let x = Tensor::from_vec(data, Shape::new(vec![1, 1, 3]), Device::Cpu).unwrap();

    let expanded = x.expand(&[2, 4, 3]).unwrap();

    assert_eq!(expanded.shape().dims(), &[2, 4, 3]);
    assert_eq!(expanded.shape().numel(), 24);

    let result_data = expanded.to_vec::<f32>().unwrap();
    // All 24 elements should follow the pattern [1.0, 2.0, 3.0] repeated
    for i in 0..8 {
        assert_eq!(result_data[i * 3], 1.0);
        assert_eq!(result_data[i * 3 + 1], 2.0);
        assert_eq!(result_data[i * 3 + 2], 3.0);
    }
}

#[test]
fn test_expand_no_change() {
    // Expanding to same shape should work
    let data = vec![1.0, 2.0, 3.0, 4.0];
    let x = Tensor::from_vec(data.clone(), Shape::new(vec![2, 2]), Device::Cpu).unwrap();

    let expanded = x.expand(&[2, 2]).unwrap();

    let result_data = expanded.to_vec::<f32>().unwrap();
    assert_eq!(result_data, data);
}

#[test]
fn test_expand_implicit_dims() {
    // Shape (3,) -> expand to (4, 3) by adding dimension
    let data = vec![1.0, 2.0, 3.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3]), Device::Cpu).unwrap();

    let expanded = x.expand(&[4, 3]).unwrap();

    assert_eq!(expanded.shape().dims(), &[4, 3]);

    let result_data = expanded.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![
        1.0, 2.0, 3.0,
        1.0, 2.0, 3.0,
        1.0, 2.0, 3.0,
        1.0, 2.0, 3.0,
    ]);
}

#[test]
#[should_panic(expected = "cannot expand")]
fn test_expand_incompatible_dims() {
    // Can't expand dimension 3 to dimension 5
    let data = vec![1.0, 2.0, 3.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3]), Device::Cpu).unwrap();

    x.expand(&[5]).unwrap();
}

#[test]
#[should_panic(expected = "cannot expand")]
fn test_expand_non_singleton_mismatch() {
    // Can't expand (2, 3) to (2, 5) because 3 != 5 and 3 != 1
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let x = Tensor::from_vec(data, Shape::new(vec![2, 3]), Device::Cpu).unwrap();

    x.expand(&[2, 5]).unwrap();
}

// ============================================================================
// GPU Tests
// ============================================================================

#[cfg(feature = "cuda")]
#[test]
fn test_where_eq_gpu() {
    // Test explicit CPU operation pattern (no hidden fallback)
    let data = vec![1.0, 2.0, 3.0, 2.0, 5.0];
    let x_gpu = Tensor::from_vec(data, Shape::new(vec![5]), Cuda(0)).unwrap();

    // Transfer to CPU for operation
    let x_cpu = x_gpu.cpu().unwrap();
    let indices = x_cpu.where_eq(2.0).unwrap();

    let indices_data = indices.to_vec::<f32>().unwrap();
    assert_eq!(indices_data, vec![1.0, 3.0]);

    // Can transfer result back to GPU if needed
    let _indices_gpu = indices.cuda(0).unwrap();
}

#[cfg(feature = "cuda")]
#[test]
fn test_masked_fill_gpu() {
    // Test explicit CPU operation pattern
    let data = vec![1.0, 2.0, 3.0, 4.0];
    let x_gpu = Tensor::from_vec(data, Shape::new(vec![4]), Cuda(0)).unwrap();

    let mask_data = vec![0.0, 1.0, 0.0, 1.0];
    let mask_gpu = Tensor::from_vec(mask_data, Shape::new(vec![4]), Cuda(0)).unwrap();

    // Transfer to CPU for operation
    let x_cpu = x_gpu.cpu().unwrap();
    let mask_cpu = mask_gpu.cpu().unwrap();
    let result = x_cpu.masked_fill(&mask_cpu, 0.0).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![1.0, 0.0, 3.0, 0.0]);

    // Can transfer back to GPU if needed
    let _result_gpu = result.cuda(0).unwrap();
}

#[cfg(feature = "cuda")]
#[test]
fn test_expand_gpu() {
    // expand is a view operation - works directly on GPU (only manipulates metadata)
    let data = vec![1.0, 2.0, 3.0];
    let x_gpu = Tensor::from_vec(data, Shape::new(vec![1, 3]), Cuda(0)).unwrap();

    // expand works on GPU since it's zero-copy (just changes strides)
    let expanded = x_gpu.expand(&[2, 3]).unwrap();

    let result_cpu = expanded.cpu().unwrap();
    let result_data = result_cpu.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
}
