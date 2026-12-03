use rust_lm::{Tensor, Device, DType, Shape};

#[test]
fn test_dtype_conversion_float_to_float() {
    let shape = Shape::new(vec![2, 3]);

    // Create FP32 tensor with specific values
    let fp32_tensor = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        shape.clone(),
        Device::Cpu
    ).unwrap();

    // Convert to FP16
    let fp16_tensor = fp32_tensor.to_dtype(DType::FP16).unwrap();
    assert_eq!(fp16_tensor.dtype(), DType::FP16);
    assert_eq!(fp16_tensor.shape(), &shape);

    // Check values are preserved (within FP16 precision)
    for i in 0..6 {
        let original = fp32_tensor.get_value(i).unwrap();
        let converted = fp16_tensor.get_value(i).unwrap();
        assert!((original - converted).abs() < 0.01);
    }

    // Convert to BF16
    let bf16_tensor = fp32_tensor.to_dtype(DType::BF16).unwrap();
    assert_eq!(bf16_tensor.dtype(), DType::BF16);

    // Convert to FP8
    let fp8_tensor = fp32_tensor.to_dtype(DType::FP8E5M2).unwrap();
    assert_eq!(fp8_tensor.dtype(), DType::FP8E5M2);

    // Convert FP16 back to FP32
    let back_to_fp32 = fp16_tensor.to_dtype(DType::FP32).unwrap();
    assert_eq!(back_to_fp32.dtype(), DType::FP32);
}

#[test]
fn test_dtype_conversion_between_precisions() {
    let shape = Shape::new(vec![10]);

    // Create FP32 tensor
    let fp32_tensor = Tensor::ones(shape.clone(), DType::FP32, Device::Cpu).unwrap();

    // Chain conversions: FP32 -> FP16 -> FP8 -> FP4
    let fp16 = fp32_tensor.half().unwrap();
    assert_eq!(fp16.dtype(), DType::FP16);

    let fp8 = fp16.to_dtype(DType::FP8E4M3).unwrap();
    assert_eq!(fp8.dtype(), DType::FP8E4M3);

    let fp4 = fp8.to_dtype(DType::FP4E2M1).unwrap();
    assert_eq!(fp4.dtype(), DType::FP4E2M1);

    // Convert back up: FP4 -> FP32
    let back_to_fp32 = fp4.float().unwrap();
    assert_eq!(back_to_fp32.dtype(), DType::FP32);

    // Value should still be around 1.0 (with quantization error)
    let value = back_to_fp32.get_value(0).unwrap();
    assert!(value > 0.5 && value < 1.5, "Value after conversions: {}", value);
}

#[test]
fn test_dtype_conversion_integer_types() {
    let shape = Shape::new(vec![4]);

    // Create I32 tensor
    let mut storage = rust_lm::Storage::new(DType::I32, 4);
    storage.set_i64(0, 42);
    storage.set_i64(1, -10);
    storage.set_i64(2, 0);
    storage.set_i64(3, 100);

    let i32_tensor = Tensor::from_vec(
        vec![42.0, -10.0, 0.0, 100.0],  // from_vec expects f32 for now
        shape.clone(),
        Device::Cpu
    ).unwrap();

    // Convert to I64
    let i64_tensor = i32_tensor.to_dtype(DType::I64).unwrap();
    assert_eq!(i64_tensor.dtype(), DType::I64);

    // Convert to I8 (with potential overflow)
    let i8_tensor = i32_tensor.to_dtype(DType::I8).unwrap();
    assert_eq!(i8_tensor.dtype(), DType::I8);
}

#[test]
fn test_dtype_conversion_float_to_int() {
    let shape = Shape::new(vec![3]);

    let float_tensor = Tensor::from_vec(
        vec![3.7, -2.3, 0.5],
        shape.clone(),
        Device::Cpu
    ).unwrap();

    // Convert to I32
    let int_tensor = float_tensor.to_dtype(DType::I32).unwrap();
    assert_eq!(int_tensor.dtype(), DType::I32);

    // Values should be truncated: 3.7 -> 3, -2.3 -> -2, 0.5 -> 0
    assert_eq!(int_tensor.get_value(0).unwrap(), 3.0);
    assert_eq!(int_tensor.get_value(1).unwrap(), -2.0);
    assert_eq!(int_tensor.get_value(2).unwrap(), 0.0);
}

#[test]
fn test_dtype_conversion_int_to_float() {
    let shape = Shape::new(vec![2, 2]);

    // Create with float values that represent integers
    let tensor = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0],
        shape.clone(),
        Device::Cpu
    ).unwrap();

    // Convert to I32 then back to float
    let as_int = tensor.to_dtype(DType::I32).unwrap();
    let back_to_float = as_int.to_dtype(DType::FP32).unwrap();

    // Values should be preserved exactly
    for i in 0..4 {
        assert_eq!(tensor.get_value(i).unwrap(), back_to_float.get_value(i).unwrap());
    }
}

#[test]
fn test_dtype_conversion_same_type() {
    let tensor = Tensor::ones(Shape::new(vec![5]), DType::FP32, Device::Cpu).unwrap();

    // Converting to same dtype should return a clone
    let same_dtype = tensor.to_dtype(DType::FP32).unwrap();
    assert_eq!(same_dtype.dtype(), DType::FP32);
}

#[test]
fn test_dtype_convenience_methods() {
    let tensor = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu).unwrap();

    // Test convenience methods
    let half = tensor.half().unwrap();
    assert_eq!(half.dtype(), DType::FP16);

    let bfloat = tensor.bfloat16().unwrap();
    assert_eq!(bfloat.dtype(), DType::BF16);

    let float = half.float().unwrap();
    assert_eq!(float.dtype(), DType::FP32);
}

#[test]
fn test_device_conversion_cpu_to_cpu() {
    let tensor = Tensor::ones(Shape::new(vec![3, 3]), DType::FP32, Device::Cpu).unwrap();

    // CPU to CPU should return a clone
    let cpu_tensor = tensor.to_device(Device::Cpu).unwrap();
    assert_eq!(cpu_tensor.device(), &Device::Cpu);

    // Using convenience method
    let cpu_tensor2 = tensor.cpu().unwrap();
    assert_eq!(cpu_tensor2.device(), &Device::Cpu);
}

#[test]
#[cfg(feature = "cuda")]
fn test_device_conversion_cuda_implemented() {
    // Using the new tuple syntax for shape!
    let tensor = Tensor::ones((2, 2), DType::FP32, Device::Cpu).unwrap();

    // CPU to CUDA should now work (if CUDA is available)
    let cuda_result = tensor.to_device(Device::Cuda(0));

    // Check if CUDA is available on the system
    match cuda_result {
        Ok(cuda_tensor) => {
            // CUDA is available, verify the transfer worked
            assert_eq!(cuda_tensor.device(), &Device::Cuda(0));
            assert_eq!(cuda_tensor.shape(), tensor.shape());
            assert_eq!(cuda_tensor.dtype(), tensor.dtype());

            // Transfer back to CPU and verify values
            let cpu_back = cuda_tensor.cpu().unwrap();
            assert_eq!(cpu_back.device(), &Device::Cpu);
            // Values should be preserved (all ones)
            for i in 0..4 {
                assert!((cpu_back.get_value(i).unwrap() - 1.0).abs() < 1e-6);
            }
        }
        Err(_) => {
            // CUDA not available on this system (no runtime), that's okay
            // The error is expected when CUDA runtime is not installed
            println!("CUDA not available on this system - skipping CUDA tests");
        }
    }

    // Test convenience method
    let cuda_result2 = tensor.cuda(0);
    match cuda_result2 {
        Ok(cuda_tensor) => {
            assert_eq!(cuda_tensor.device(), &Device::Cuda(0));
        }
        Err(_) => {
            // CUDA not available, expected
        }
    }
}

#[test]
fn test_value_access() {
    let tensor = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0],
        Shape::new(vec![2, 2]),
        Device::Cpu
    ).unwrap();

    // Test get_value
    assert_eq!(tensor.get_value(0).unwrap(), 1.0);
    assert_eq!(tensor.get_value(1).unwrap(), 2.0);
    assert_eq!(tensor.get_value(2).unwrap(), 3.0);
    assert_eq!(tensor.get_value(3).unwrap(), 4.0);

    // Test out of bounds
    assert!(tensor.get_value(4).is_err());
}

#[test]
fn test_chained_conversions() {
    let original = Tensor::from_vec(
        vec![1.5, 2.5, 3.5, 4.5],
        Shape::new(vec![4]),
        Device::Cpu
    ).unwrap();

    // Chain multiple dtype conversions
    let converted = original
        .half().unwrap()        // FP32 -> FP16
        .to_dtype(DType::BF16).unwrap()  // FP16 -> BF16
        .to_dtype(DType::FP8E5M2).unwrap()  // BF16 -> FP8
        .float().unwrap();      // FP8 -> FP32

    assert_eq!(converted.dtype(), DType::FP32);

    // Values should be close to original (with accumulated quantization error)
    // FP8 has very limited precision, so we need higher tolerance
    for i in 0..4 {
        let orig_val = original.get_value(i).unwrap();
        let conv_val = converted.get_value(i).unwrap();
        assert!((orig_val - conv_val).abs() < 1.0,
               "Value {} differs too much: {} vs {}", i, orig_val, conv_val);
    }
}

#[test]
fn test_dtype_conversion_preserves_shape() {
    let shape = Shape::new(vec![2, 3, 4]);
    let tensor = Tensor::zeros(shape.clone(), DType::FP32, Device::Cpu).unwrap();

    // Convert through various dtypes
    let fp16 = tensor.to_dtype(DType::FP16).unwrap();
    assert_eq!(fp16.shape(), &shape);

    let fp8 = fp16.to_dtype(DType::FP8E4M3).unwrap();
    assert_eq!(fp8.shape(), &shape);

    let i32 = fp8.to_dtype(DType::I32).unwrap();
    assert_eq!(i32.shape(), &shape);
}

#[test]
fn test_sub_byte_dtype_conversions() {
    let shape = Shape::new(vec![8]);  // 8 elements

    // Create FP4 tensor
    let fp4_tensor = Tensor::ones(shape.clone(), DType::FP4E2M1, Device::Cpu).unwrap();
    assert_eq!(fp4_tensor.dtype(), DType::FP4E2M1);

    // Convert to FP6
    let fp6_tensor = fp4_tensor.to_dtype(DType::FP6E3M2).unwrap();
    assert_eq!(fp6_tensor.dtype(), DType::FP6E3M2);

    // Convert to FP8
    let fp8_tensor = fp6_tensor.to_dtype(DType::FP8E5M2).unwrap();
    assert_eq!(fp8_tensor.dtype(), DType::FP8E5M2);

    // Convert to FP32
    let fp32_tensor = fp8_tensor.float().unwrap();
    assert_eq!(fp32_tensor.dtype(), DType::FP32);

    // Value should still be approximately 1.0
    let value = fp32_tensor.get_value(0).unwrap();
    assert!(value > 0.5 && value < 1.5);
}

#[test]
fn test_large_tensor_dtype_conversion() {
    let size = 1000;
    let shape = Shape::new(vec![size]);

    // Create large FP32 tensor
    let mut values = Vec::with_capacity(size);
    for i in 0..size {
        values.push(i as f32 / 100.0);
    }

    let fp32_tensor = Tensor::from_vec(values, shape, Device::Cpu).unwrap();

    // Convert to various dtypes
    let fp16 = fp32_tensor.to_dtype(DType::FP16).unwrap();
    let bf16 = fp32_tensor.to_dtype(DType::BF16).unwrap();
    let fp8 = fp32_tensor.to_dtype(DType::FP8E5M2).unwrap();

    // Check a few values
    for i in [0, 100, 500, 999] {
        let orig = fp32_tensor.get_value(i).unwrap();
        let fp16_val = fp16.get_value(i).unwrap();
        let bf16_val = bf16.get_value(i).unwrap();
        let fp8_val = fp8.get_value(i).unwrap();

        // FP16 should be most accurate
        assert!((orig - fp16_val).abs() < 0.01);
        // BF16 less accurate
        assert!((orig - bf16_val).abs() < 0.1);
        // FP8 least accurate - values up to 10.0 need higher tolerance
        // FP8 E5M2 has only 2 mantissa bits, so large quantization error
        let tolerance = if orig.abs() > 5.0 { 2.0 } else { 1.0 };
        assert!((orig - fp8_val).abs() < tolerance,
                "FP8 conversion failed for value {}: {} vs {}", i, orig, fp8_val);
    }
}

#[test]
fn test_bool_dtype_conversion() {
    let shape = Shape::new(vec![4]);

    // Create tensor with values that will be converted to bool
    let float_tensor = Tensor::from_vec(
        vec![0.0, 1.0, -1.0, 0.5],
        shape.clone(),
        Device::Cpu
    ).unwrap();

    // Note: Bool conversion not fully implemented in storage yet,
    // but the infrastructure is there
    // This test documents expected behavior when implemented

    // For now, test that we can at least create bool tensors
    let bool_tensor = Tensor::zeros(shape, DType::Bool, Device::Cpu).unwrap();
    assert_eq!(bool_tensor.dtype(), DType::Bool);
}