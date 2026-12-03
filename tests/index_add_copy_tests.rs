use rust_lm::{Tensor, Shape, Device};

#[cfg(feature = "cuda")]
use Device::Cuda;

// ============================================================================
// Index Add Tests
// ============================================================================

#[test]
fn test_index_add_1d_basic() {
    // Basic scatter-add operation on 1D tensor
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let x = Tensor::from_vec(data, Shape::new(vec![5]), Device::Cpu).unwrap();

    let indices = vec![0.0, 2.0, 4.0];
    let idx_tensor = Tensor::from_vec(indices, Shape::new(vec![3]), Device::Cpu).unwrap();

    let source = vec![10.0, 20.0, 30.0];
    let source_tensor = Tensor::from_vec(source, Shape::new(vec![3]), Device::Cpu).unwrap();

    let result = x.index_add(0, &idx_tensor, &source_tensor).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![11.0, 2.0, 23.0, 4.0, 35.0]);
}

#[test]
fn test_index_add_2d_dim0() {
    // Scatter-add along rows (dim 0)
    #[rustfmt::skip]
    let data = vec![
        1.0, 2.0, 3.0,
        4.0, 5.0, 6.0,
        7.0, 8.0, 9.0,
    ];
    let x = Tensor::from_vec(data, Shape::new(vec![3, 3]), Device::Cpu).unwrap();

    let indices = vec![0.0, 2.0];
    let idx_tensor = Tensor::from_vec(indices, Shape::new(vec![2]), Device::Cpu).unwrap();

    #[rustfmt::skip]
    let source = vec![
        10.0, 10.0, 10.0,
        20.0, 20.0, 20.0,
    ];
    let source_tensor = Tensor::from_vec(source, Shape::new(vec![2, 3]), Device::Cpu).unwrap();

    let result = x.index_add(0, &idx_tensor, &source_tensor).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    #[rustfmt::skip]
    assert_eq!(result_data, vec![
        11.0, 12.0, 13.0,  // Row 0: [1,2,3] + [10,10,10]
        4.0, 5.0, 6.0,     // Row 1: unchanged
        27.0, 28.0, 29.0,  // Row 2: [7,8,9] + [20,20,20]
    ]);
}

#[test]
fn test_index_add_2d_dim1() {
    // Scatter-add along columns (dim 1)
    #[rustfmt::skip]
    let data = vec![
        1.0, 2.0, 3.0,
        4.0, 5.0, 6.0,
    ];
    let x = Tensor::from_vec(data, Shape::new(vec![2, 3]), Device::Cpu).unwrap();

    let indices = vec![0.0, 2.0];
    let idx_tensor = Tensor::from_vec(indices, Shape::new(vec![2]), Device::Cpu).unwrap();

    #[rustfmt::skip]
    let source = vec![
        10.0, 20.0,
        30.0, 40.0,
    ];
    let source_tensor = Tensor::from_vec(source, Shape::new(vec![2, 2]), Device::Cpu).unwrap();

    let result = x.index_add(1, &idx_tensor, &source_tensor).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    #[rustfmt::skip]
    assert_eq!(result_data, vec![
        11.0, 2.0, 23.0,  // Row 0: col 0 += 10, col 2 += 20
        34.0, 5.0, 46.0,  // Row 1: col 0 += 30, col 2 += 40
    ]);
}

#[test]
fn test_index_add_duplicate_indices() {
    // Test accumulation with duplicate indices
    let data = vec![0.0, 0.0, 0.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3]), Device::Cpu).unwrap();

    let indices = vec![1.0, 1.0, 1.0];
    let idx_tensor = Tensor::from_vec(indices, Shape::new(vec![3]), Device::Cpu).unwrap();

    let source = vec![10.0, 20.0, 30.0];
    let source_tensor = Tensor::from_vec(source, Shape::new(vec![3]), Device::Cpu).unwrap();

    let result = x.index_add(0, &idx_tensor, &source_tensor).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![0.0, 60.0, 0.0]); // All added to index 1
}

#[test]
fn test_index_add_invalid_index() {
    let data = vec![1.0, 2.0, 3.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3]), Device::Cpu).unwrap();

    let indices = vec![0.0, 5.0]; // Index 5 out of range
    let idx_tensor = Tensor::from_vec(indices, Shape::new(vec![2]), Device::Cpu).unwrap();

    let source = vec![10.0, 20.0];
    let source_tensor = Tensor::from_vec(source, Shape::new(vec![2]), Device::Cpu).unwrap();

    let result = x.index_add(0, &idx_tensor, &source_tensor);
    assert!(result.is_err());
}

#[test]
fn test_index_add_shape_mismatch() {
    let data = vec![1.0, 2.0, 3.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3]), Device::Cpu).unwrap();

    let indices = vec![0.0, 2.0];
    let idx_tensor = Tensor::from_vec(indices, Shape::new(vec![2]), Device::Cpu).unwrap();

    // Source has wrong size (3 instead of 2)
    let source = vec![10.0, 20.0, 30.0];
    let source_tensor = Tensor::from_vec(source, Shape::new(vec![3]), Device::Cpu).unwrap();

    let result = x.index_add(0, &idx_tensor, &source_tensor);
    assert!(result.is_err());
}

// ============================================================================
// Copy Slice Tests (Sequential Slice Updates)
// ============================================================================

#[test]
fn test_copy_slice_1d_basic() {
    // Basic slice copy on 1D tensor
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let x = Tensor::from_vec(data, Shape::new(vec![5]), Device::Cpu).unwrap();

    let source = vec![10.0, 20.0];
    let source_tensor = Tensor::from_vec(source, Shape::new(vec![2]), Device::Cpu).unwrap();

    let result = x.copy_slice(0, 1, &source_tensor).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![1.0, 10.0, 20.0, 4.0, 5.0]);
}

#[test]
fn test_copy_slice_2d_dim0() {
    // Copy rows (dim 0)
    #[rustfmt::skip]
    let data = vec![
        1.0, 2.0, 3.0,
        4.0, 5.0, 6.0,
        7.0, 8.0, 9.0,
    ];
    let x = Tensor::from_vec(data, Shape::new(vec![3, 3]), Device::Cpu).unwrap();

    #[rustfmt::skip]
    let source = vec![
        10.0, 20.0, 30.0,
    ];
    let source_tensor = Tensor::from_vec(source, Shape::new(vec![1, 3]), Device::Cpu).unwrap();

    let result = x.copy_slice(0, 1, &source_tensor).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    #[rustfmt::skip]
    assert_eq!(result_data, vec![
        1.0, 2.0, 3.0,
        10.0, 20.0, 30.0,  // Row 1 replaced
        7.0, 8.0, 9.0,
    ]);
}

#[test]
fn test_copy_slice_2d_dim1() {
    // Copy columns (dim 1)
    #[rustfmt::skip]
    let data = vec![
        1.0, 2.0, 3.0,
        4.0, 5.0, 6.0,
    ];
    let x = Tensor::from_vec(data, Shape::new(vec![2, 3]), Device::Cpu).unwrap();

    #[rustfmt::skip]
    let source = vec![
        10.0, 20.0,
    ];
    let source_tensor = Tensor::from_vec(source, Shape::new(vec![2, 1]), Device::Cpu).unwrap();

    let result = x.copy_slice(1, 1, &source_tensor).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    #[rustfmt::skip]
    assert_eq!(result_data, vec![
        1.0, 10.0, 3.0,  // Col 1 replaced
        4.0, 20.0, 6.0,
    ]);
}

#[test]
fn test_copy_slice_kv_cache_pattern() {
    // Simulate KV cache update pattern
    let batch = 2;
    let max_seq_len = 10;
    let hidden_dim = 4;

    // Initialize cache with zeros
    let cache = Tensor::zeros(
        Shape::new(vec![batch, max_seq_len, hidden_dim]),
        rust_lm::DType::FP32,
        Device::Cpu,
    ).unwrap();

    // New KV for sequence positions 3..5
    #[rustfmt::skip]
    let new_kv = vec![
        // Batch 0
        1.0, 1.0, 1.0, 1.0,
        2.0, 2.0, 2.0, 2.0,
        // Batch 1
        3.0, 3.0, 3.0, 3.0,
        4.0, 4.0, 4.0, 4.0,
    ];
    let new_kv_tensor = Tensor::from_vec(
        new_kv,
        Shape::new(vec![batch, 2, hidden_dim]),
        Device::Cpu
    ).unwrap();

    let result = cache.copy_slice(1, 3, &new_kv_tensor).unwrap();

    // Verify positions 3 and 4 were updated
    let result_data = result.to_vec::<f32>().unwrap();

    // Batch 0, position 3
    assert_eq!(result_data[3 * hidden_dim], 1.0);
    assert_eq!(result_data[3 * hidden_dim + 1], 1.0);

    // Batch 0, position 4
    assert_eq!(result_data[4 * hidden_dim], 2.0);

    // Batch 1, position 3 (offset by batch size)
    let batch1_offset = max_seq_len * hidden_dim;
    assert_eq!(result_data[batch1_offset + 3 * hidden_dim], 3.0);
}

#[test]
fn test_copy_slice_out_of_bounds() {
    let data = vec![1.0, 2.0, 3.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3]), Device::Cpu).unwrap();

    let source = vec![10.0, 20.0];
    let source_tensor = Tensor::from_vec(source, Shape::new(vec![2]), Device::Cpu).unwrap();

    // Start at 2, copy 2 elements -> would go to index 4 (out of bounds)
    let result = x.copy_slice(0, 2, &source_tensor);
    assert!(result.is_err());
}

#[test]
fn test_copy_slice_at_start() {
    let data = vec![1.0, 2.0, 3.0, 4.0];
    let x = Tensor::from_vec(data, Shape::new(vec![4]), Device::Cpu).unwrap();

    let source = vec![10.0, 20.0];
    let source_tensor = Tensor::from_vec(source, Shape::new(vec![2]), Device::Cpu).unwrap();

    let result = x.copy_slice(0, 0, &source_tensor).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![10.0, 20.0, 3.0, 4.0]);
}

#[test]
fn test_copy_slice_at_end() {
    let data = vec![1.0, 2.0, 3.0, 4.0];
    let x = Tensor::from_vec(data, Shape::new(vec![4]), Device::Cpu).unwrap();

    let source = vec![10.0, 20.0];
    let source_tensor = Tensor::from_vec(source, Shape::new(vec![2]), Device::Cpu).unwrap();

    let result = x.copy_slice(0, 2, &source_tensor).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![1.0, 2.0, 10.0, 20.0]);
}

// ============================================================================
// Index Copy Tests (PyTorch-compatible - arbitrary indices)
// ============================================================================

#[test]
fn test_index_copy_1d_basic() {
    // Copy to arbitrary indices
    let data = vec![0.0, 0.0, 0.0, 0.0, 0.0];
    let x = Tensor::from_vec(data, Shape::new(vec![5]), Device::Cpu).unwrap();

    let indices = vec![1.0, 3.0, 0.0];
    let idx_tensor = Tensor::from_vec(indices, Shape::new(vec![3]), Device::Cpu).unwrap();

    let source = vec![10.0, 20.0, 30.0];
    let source_tensor = Tensor::from_vec(source, Shape::new(vec![3]), Device::Cpu).unwrap();

    let result = x.index_copy(0, &idx_tensor, &source_tensor).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![30.0, 10.0, 0.0, 20.0, 0.0]);
    // index[0]=1 -> result[1] = source[0] = 10.0
    // index[1]=3 -> result[3] = source[1] = 20.0
    // index[2]=0 -> result[0] = source[2] = 30.0
}

#[test]
fn test_index_copy_2d_dim0() {
    // Copy rows to arbitrary indices
    #[rustfmt::skip]
    let data = vec![
        0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
    ];
    let x = Tensor::from_vec(data, Shape::new(vec![3, 3]), Device::Cpu).unwrap();

    let indices = vec![2.0, 0.0];
    let idx_tensor = Tensor::from_vec(indices, Shape::new(vec![2]), Device::Cpu).unwrap();

    #[rustfmt::skip]
    let source = vec![
        10.0, 20.0, 30.0,
        40.0, 50.0, 60.0,
    ];
    let source_tensor = Tensor::from_vec(source, Shape::new(vec![2, 3]), Device::Cpu).unwrap();

    let result = x.index_copy(0, &idx_tensor, &source_tensor).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    #[rustfmt::skip]
    assert_eq!(result_data, vec![
        40.0, 50.0, 60.0,  // Row 0: from source[1]
        0.0, 0.0, 0.0,     // Row 1: unchanged
        10.0, 20.0, 30.0,  // Row 2: from source[0]
    ]);
}

#[test]
fn test_index_copy_2d_dim1() {
    // Copy columns to arbitrary indices
    #[rustfmt::skip]
    let data = vec![
        0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
    ];
    let x = Tensor::from_vec(data, Shape::new(vec![2, 3]), Device::Cpu).unwrap();

    let indices = vec![2.0, 0.0];
    let idx_tensor = Tensor::from_vec(indices, Shape::new(vec![2]), Device::Cpu).unwrap();

    #[rustfmt::skip]
    let source = vec![
        10.0, 20.0,
        30.0, 40.0,
    ];
    let source_tensor = Tensor::from_vec(source, Shape::new(vec![2, 2]), Device::Cpu).unwrap();

    let result = x.index_copy(1, &idx_tensor, &source_tensor).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    #[rustfmt::skip]
    assert_eq!(result_data, vec![
        20.0, 0.0, 10.0,  // Row 0: col[0]=20, col[2]=10
        40.0, 0.0, 30.0,  // Row 1: col[0]=40, col[2]=30
    ]);
}

#[test]
fn test_index_copy_duplicate_indices() {
    // Test that last value wins with duplicate indices (PyTorch behavior)
    let data = vec![0.0, 0.0, 0.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3]), Device::Cpu).unwrap();

    let indices = vec![1.0, 1.0, 1.0];
    let idx_tensor = Tensor::from_vec(indices, Shape::new(vec![3]), Device::Cpu).unwrap();

    let source = vec![10.0, 20.0, 30.0];
    let source_tensor = Tensor::from_vec(source, Shape::new(vec![3]), Device::Cpu).unwrap();

    let result = x.index_copy(0, &idx_tensor, &source_tensor).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![0.0, 30.0, 0.0]); // Last value (30.0) wins at index 1
}

#[test]
fn test_index_copy_vs_index_add() {
    // Verify difference: index_copy replaces, index_add accumulates
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let x = Tensor::from_vec(data.clone(), Shape::new(vec![5]), Device::Cpu).unwrap();

    let indices = vec![1.0, 3.0];
    let idx_tensor = Tensor::from_vec(indices, Shape::new(vec![2]), Device::Cpu).unwrap();

    let source = vec![10.0, 20.0];
    let source_tensor = Tensor::from_vec(source, Shape::new(vec![2]), Device::Cpu).unwrap();

    // index_copy: replaces values
    let copy_result = x.index_copy(0, &idx_tensor, &source_tensor).unwrap();
    let copy_data = copy_result.to_vec::<f32>().unwrap();
    assert_eq!(copy_data, vec![1.0, 10.0, 3.0, 20.0, 5.0]);

    // index_add: accumulates values
    let add_result = x.index_add(0, &idx_tensor, &source_tensor).unwrap();
    let add_data = add_result.to_vec::<f32>().unwrap();
    assert_eq!(add_data, vec![1.0, 12.0, 3.0, 24.0, 5.0]);
}

#[test]
fn test_index_copy_invalid_index() {
    let data = vec![1.0, 2.0, 3.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3]), Device::Cpu).unwrap();

    let indices = vec![0.0, 5.0]; // Index 5 out of range
    let idx_tensor = Tensor::from_vec(indices, Shape::new(vec![2]), Device::Cpu).unwrap();

    let source = vec![10.0, 20.0];
    let source_tensor = Tensor::from_vec(source, Shape::new(vec![2]), Device::Cpu).unwrap();

    let result = x.index_copy(0, &idx_tensor, &source_tensor);
    assert!(result.is_err());
}

#[test]
fn test_index_copy_shape_mismatch() {
    let data = vec![1.0, 2.0, 3.0];
    let x = Tensor::from_vec(data, Shape::new(vec![3]), Device::Cpu).unwrap();

    let indices = vec![0.0, 2.0];
    let idx_tensor = Tensor::from_vec(indices, Shape::new(vec![2]), Device::Cpu).unwrap();

    // Source has wrong size (3 instead of 2)
    let source = vec![10.0, 20.0, 30.0];
    let source_tensor = Tensor::from_vec(source, Shape::new(vec![3]), Device::Cpu).unwrap();

    let result = x.index_copy(0, &idx_tensor, &source_tensor);
    assert!(result.is_err());
}

// ============================================================================
// GPU Tests
// ============================================================================

#[cfg(feature = "cuda")]
#[test]
fn test_index_add_gpu_explicit_pattern() {
    // Test explicit CPU operation pattern for GPU tensors
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let x_gpu = Tensor::from_vec(data, Shape::new(vec![5]), Cuda(0)).unwrap();

    let indices = vec![0.0, 2.0, 4.0];
    let idx_gpu = Tensor::from_vec(indices, Shape::new(vec![3]), Cuda(0)).unwrap();

    let source = vec![10.0, 20.0, 30.0];
    let source_gpu = Tensor::from_vec(source, Shape::new(vec![3]), Cuda(0)).unwrap();

    // Transfer to CPU for operation
    let x_cpu = x_gpu.cpu().unwrap();
    let idx_cpu = idx_gpu.cpu().unwrap();
    let source_cpu = source_gpu.cpu().unwrap();

    let result = x_cpu.index_add(0, &idx_cpu, &source_cpu).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![11.0, 2.0, 23.0, 4.0, 35.0]);

    // Can transfer back if needed
    let _result_gpu = result.cuda(0).unwrap();
}

#[cfg(feature = "cuda")]
#[test]
fn test_copy_slice_gpu_explicit_pattern() {
    // Test explicit CPU operation pattern for GPU tensors
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let x_gpu = Tensor::from_vec(data, Shape::new(vec![5]), Cuda(0)).unwrap();

    let source = vec![10.0, 20.0];
    let source_gpu = Tensor::from_vec(source, Shape::new(vec![2]), Cuda(0)).unwrap();

    // Transfer to CPU for operation
    let x_cpu = x_gpu.cpu().unwrap();
    let source_cpu = source_gpu.cpu().unwrap();

    let result = x_cpu.copy_slice(0, 1, &source_cpu).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![1.0, 10.0, 20.0, 4.0, 5.0]);

    // Can transfer back if needed
    let _result_gpu = result.cuda(0).unwrap();
}

#[cfg(feature = "cuda")]
#[test]
fn test_index_copy_gpu_explicit_pattern() {
    // Test explicit CPU operation pattern for GPU tensors
    let data = vec![0.0, 0.0, 0.0, 0.0, 0.0];
    let x_gpu = Tensor::from_vec(data, Shape::new(vec![5]), Cuda(0)).unwrap();

    let indices = vec![1.0, 3.0, 0.0];
    let idx_gpu = Tensor::from_vec(indices, Shape::new(vec![3]), Cuda(0)).unwrap();

    let source = vec![10.0, 20.0, 30.0];
    let source_gpu = Tensor::from_vec(source, Shape::new(vec![3]), Cuda(0)).unwrap();

    // Transfer to CPU for operation
    let x_cpu = x_gpu.cpu().unwrap();
    let idx_cpu = idx_gpu.cpu().unwrap();
    let source_cpu = source_gpu.cpu().unwrap();

    let result = x_cpu.index_copy(0, &idx_cpu, &source_cpu).unwrap();

    let result_data = result.to_vec::<f32>().unwrap();
    assert_eq!(result_data, vec![30.0, 10.0, 0.0, 20.0, 0.0]);

    // Can transfer back if needed
    let _result_gpu = result.cuda(0).unwrap();
}
