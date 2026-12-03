use rust_lm::{Tensor, Shape, Device, DType};

// Helper to extract tensor data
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

#[test]
fn test_cpu_transfer_simple() {
    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![6]),
        Device::Cpu,
    ).unwrap();

    let data = tensor_to_vec_f32(&x);
    assert_eq!(data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[cfg(feature = "cuda")]
#[test]
fn test_cpu_to_gpu_simple() {
    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![6]),
        Device::Cpu,
    ).unwrap();

    let x_gpu = x.cuda(0).unwrap();
    let x_cpu = x_gpu.cpu().unwrap();

    let data = tensor_to_vec_f32(&x_cpu);
    assert_eq!(data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[cfg(feature = "cuda")]
#[test]
fn test_cpu_to_gpu_with_narrow() {
    // This is the bug: narrow creates a tensor with offset
    let x = Tensor::from_vec(
        (0..10).map(|i| i as f32).collect(),
        Shape::new(vec![10]),
        Device::Cpu,
    ).unwrap();

    // Split creates narrowed views with offsets
    let chunks = x.split(3, 0).unwrap();

    // chunk[0]: offset=0, shape=[3] -> [0,1,2]
    // chunk[1]: offset=3, shape=[3] -> [3,4,5]
    // chunk[2]: offset=6, shape=[3] -> [6,7,8]
    // chunk[3]: offset=9, shape=[1] -> [9]

    // Transfer chunk[1] to GPU and back
    let chunk1_gpu = chunks[1].cuda(0).unwrap();
    let chunk1_cpu = chunk1_gpu.cpu().unwrap();

    // Should get [3,4,5], not garbage or panic
    let data = tensor_to_vec_f32(&chunk1_cpu);
    assert_eq!(data, vec![3.0, 4.0, 5.0]);
}

#[cfg(feature = "cuda")]
#[test]
fn test_gpu_to_cpu_with_narrow() {
    // Create tensor on GPU, then narrow, then transfer
    let x = Tensor::from_vec(
        (0..10).map(|i| i as f32).collect(),
        Shape::new(vec![10]),
        Device::Cpu,
    ).unwrap().cuda(0).unwrap();

    let chunks = x.split(3, 0).unwrap();

    // Transfer narrowed chunk to CPU
    let chunk2_cpu = chunks[2].cpu().unwrap();

    // Should get [6,7,8]
    let data = tensor_to_vec_f32(&chunk2_cpu);
    assert_eq!(data, vec![6.0, 7.0, 8.0]);
}

#[cfg(feature = "cuda")]
#[test]
fn test_bidirectional_transfer_with_offset() {
    // CPU -> GPU -> narrow -> CPU -> GPU -> CPU
    let x = Tensor::from_vec(
        (0..12).map(|i| i as f32).collect(),
        Shape::new(vec![12]),
        Device::Cpu,
    ).unwrap();

    let x_gpu = x.cuda(0).unwrap();
    let chunks = x_gpu.chunk(3, 0).unwrap(); // 3 chunks of size 4

    // Transfer middle chunk through multiple devices
    let chunk1 = chunks[1].cpu().unwrap();
    let chunk1_gpu = chunk1.cuda(0).unwrap();
    let chunk1_cpu = chunk1_gpu.cpu().unwrap();

    let data = tensor_to_vec_f32(&chunk1_cpu);
    assert_eq!(data, vec![4.0, 5.0, 6.0, 7.0]);
}
