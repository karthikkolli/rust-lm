use rust_lm::{Tensor, Shape, Device, DType};

// Helper function to extract tensor data
fn tensor_to_vec_f32(tensor: &Tensor) -> Vec<f32> {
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
// Split Tests
// ============================================================================

#[test]
fn test_split_basic() {
    // Split [0,1,2,3,4,5,6,7,8,9] into chunks of size 3
    let x = Tensor::from_vec(
        (0..10).map(|i| i as f32).collect(),
        Shape::new(vec![10]),
        Device::Cpu,
    ).unwrap();

    let chunks = x.split(3, 0).unwrap();

    assert_eq!(chunks.len(), 4);
    assert_eq!(chunks[0].shape().dims(), &[3]);
    assert_eq!(chunks[1].shape().dims(), &[3]);
    assert_eq!(chunks[2].shape().dims(), &[3]);
    assert_eq!(chunks[3].shape().dims(), &[1]); // Last chunk is smaller

    assert_eq!(tensor_to_vec_f32(&chunks[0]), vec![0.0, 1.0, 2.0]);
    assert_eq!(tensor_to_vec_f32(&chunks[1]), vec![3.0, 4.0, 5.0]);
    assert_eq!(tensor_to_vec_f32(&chunks[2]), vec![6.0, 7.0, 8.0]);
    assert_eq!(tensor_to_vec_f32(&chunks[3]), vec![9.0]);
}

#[test]
fn test_split_multidim() {
    // Split (4, 6) along dim 1 into chunks of size 2
    let x = Tensor::from_vec(
        (0..24).map(|i| i as f32).collect(),
        Shape::new(vec![4, 6]),
        Device::Cpu,
    ).unwrap();

    let chunks = x.split(2, 1).unwrap();

    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks[0].shape().dims(), &[4, 2]);
    assert_eq!(chunks[1].shape().dims(), &[4, 2]);
    assert_eq!(chunks[2].shape().dims(), &[4, 2]);
}

#[test]
fn test_split_negative_dim() {
    // Split along last dimension using -1
    let x = Tensor::from_vec(
        (0..12).map(|i| i as f32).collect(),
        Shape::new(vec![3, 4]),
        Device::Cpu,
    ).unwrap();

    let chunks = x.split(2, -1).unwrap();

    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].shape().dims(), &[3, 2]);
    assert_eq!(chunks[1].shape().dims(), &[3, 2]);
}

#[test]
fn test_split_autograd() {
    let x = Tensor::from_vec(
        (0..9).map(|i| i as f32).collect(),
        Shape::new(vec![9]),
        Device::Cpu,
    ).unwrap().requires_grad_(true);

    let chunks = x.split(3, 0).unwrap();

    // Sum all chunks
    let mut total = chunks[0].sum(None, false).unwrap();
    for chunk in &chunks[1..] {
        total = total.add(&chunk.sum(None, false).unwrap()).unwrap();
    }

    total.backward();

    let grad = x.grad().unwrap();
    assert_eq!(grad.shape().dims(), &[9]);
    assert_eq!(tensor_to_vec_f32(&grad), vec![1.0; 9]);
}

// ============================================================================
// Chunk Tests
// ============================================================================

#[test]
fn test_chunk_even() {
    // Chunk [0,1,2,3,4,5,6,7,8] into 3 equal parts
    let x = Tensor::from_vec(
        (0..9).map(|i| i as f32).collect(),
        Shape::new(vec![9]),
        Device::Cpu,
    ).unwrap();

    let chunks = x.chunk(3, 0).unwrap();

    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks[0].shape().dims(), &[3]);
    assert_eq!(chunks[1].shape().dims(), &[3]);
    assert_eq!(chunks[2].shape().dims(), &[3]);

    assert_eq!(tensor_to_vec_f32(&chunks[0]), vec![0.0, 1.0, 2.0]);
    assert_eq!(tensor_to_vec_f32(&chunks[1]), vec![3.0, 4.0, 5.0]);
    assert_eq!(tensor_to_vec_f32(&chunks[2]), vec![6.0, 7.0, 8.0]);
}

#[test]
fn test_chunk_uneven() {
    // Chunk [0,1,2,3,4,5,6,7,8,9] into 3 parts
    let x = Tensor::from_vec(
        (0..10).map(|i| i as f32).collect(),
        Shape::new(vec![10]),
        Device::Cpu,
    ).unwrap();

    let chunks = x.chunk(3, 0).unwrap();

    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks[0].shape().dims(), &[4]); // ceil(10/3) = 4
    assert_eq!(chunks[1].shape().dims(), &[4]);
    assert_eq!(chunks[2].shape().dims(), &[2]); // Remainder

    assert_eq!(tensor_to_vec_f32(&chunks[0]), vec![0.0, 1.0, 2.0, 3.0]);
    assert_eq!(tensor_to_vec_f32(&chunks[1]), vec![4.0, 5.0, 6.0, 7.0]);
    assert_eq!(tensor_to_vec_f32(&chunks[2]), vec![8.0, 9.0]);
}

#[test]
fn test_chunk_multidim() {
    // Chunk Q/K/V splits for multi-head attention
    // Shape: (batch=2, seq=4, dim=12) -> 3 heads of dim=4
    let x = Tensor::from_vec(
        (0..96).map(|i| i as f32).collect(),
        Shape::new(vec![2, 4, 12]),
        Device::Cpu,
    ).unwrap();

    let chunks = x.chunk(3, 2).unwrap(); // Split along last dim

    assert_eq!(chunks.len(), 3);
    for chunk in &chunks {
        assert_eq!(chunk.shape().dims(), &[2, 4, 4]);
    }
}

#[test]
fn test_chunk_autograd() {
    let x = Tensor::from_vec(
        (0..12).map(|i| i as f32).collect(),
        Shape::new(vec![12]),
        Device::Cpu,
    ).unwrap().requires_grad_(true);

    let chunks = x.chunk(3, 0).unwrap();

    // Sum all chunks
    let mut total = chunks[0].sum(None, false).unwrap();
    for chunk in &chunks[1..] {
        total = total.add(&chunk.sum(None, false).unwrap()).unwrap();
    }

    total.backward();

    let grad = x.grad().unwrap();
    assert_eq!(tensor_to_vec_f32(&grad), vec![1.0; 12]);
}

// ============================================================================
// GPU Tests
// ============================================================================

#[cfg(feature = "cuda")]
#[test]
fn test_split_gpu() {
    let x = Tensor::from_vec(
        (0..10).map(|i| i as f32).collect(),
        Shape::new(vec![10]),
        Device::Cpu,
    ).unwrap().cuda(0).unwrap();

    let chunks = x.split(3, 0).unwrap();

    assert_eq!(chunks.len(), 4);
    assert_eq!(chunks[0].shape().dims(), &[3]);
    assert_eq!(chunks[1].shape().dims(), &[3]);
    assert_eq!(chunks[2].shape().dims(), &[3]);
    assert_eq!(chunks[3].shape().dims(), &[1]);
}

#[cfg(feature = "cuda")]
#[test]
fn test_chunk_gpu() {
    let x = Tensor::from_vec(
        (0..9).map(|i| i as f32).collect(),
        Shape::new(vec![9]),
        Device::Cpu,
    ).unwrap().cuda(0).unwrap();

    let chunks = x.chunk(3, 0).unwrap();

    assert_eq!(chunks.len(), 3);
    for chunk in &chunks {
        assert_eq!(chunk.shape().dims(), &[3]);
    }
}

#[cfg(feature = "cuda")]
#[test]
fn test_split_backward_gpu() {
    let x = Tensor::from_vec(
        (0..9).map(|i| i as f32).collect(),
        Shape::new(vec![9]),
        Device::Cpu,
    ).unwrap().cuda(0).unwrap().requires_grad_(true);

    let chunks = x.split(3, 0).unwrap();

    let mut total = chunks[0].sum(None, false).unwrap();
    for chunk in &chunks[1..] {
        total = total.add(&chunk.sum(None, false).unwrap()).unwrap();
    }

    total.backward();

    let grad = x.grad().unwrap();
    let grad_cpu = grad.cpu().unwrap();
    assert_eq!(tensor_to_vec_f32(&grad_cpu), vec![1.0; 9]);
}
