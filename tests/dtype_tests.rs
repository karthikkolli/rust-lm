use rust_lm::{DType, FloatFormat, FloatPacker, TypeConverter};

#[test]
fn test_fp16_conversion() {
    let format = FloatFormat::FP16;

    // Test normal values
    let test_values = [0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 100.0, 0.125];

    for &value in &test_values {
        let packed = FloatPacker::pack_f32(value, &format);
        let unpacked = FloatPacker::unpack_to_f32(packed, &format);

        // FP16 has limited precision, so we check within tolerance
        let tolerance = value.abs() * 0.001 + 0.001;
        assert!((value - unpacked).abs() < tolerance,
                "FP16 conversion failed for {}: got {}", value, unpacked);
    }
}

#[test]
fn test_bf16_conversion() {
    let format = FloatFormat::BF16;

    // BF16 has same exponent range as FP32 but less mantissa precision
    let test_values = [0.0, 1.0, -1.0, 1e10, -1e-10, 1234.5];

    for &value in &test_values {
        let packed = FloatPacker::pack_f32(value, &format);
        let unpacked = FloatPacker::unpack_to_f32(packed, &format);

        // BF16 has 7-bit mantissa, so less precision than FP16
        let tolerance = value.abs() * 0.01 + 0.01;
        assert!((value - unpacked).abs() < tolerance,
                "BF16 conversion failed for {}: got {}", value, unpacked);
    }
}

#[test]
fn test_fp8_e5m2_conversion() {
    let format = FloatFormat::FP8_E5M2;

    // FP8 E5M2 has very limited precision
    let test_values = [0.0, 1.0, -1.0, 2.0, 0.5];

    for &value in &test_values {
        let packed = FloatPacker::pack_f32(value, &format);
        let unpacked = FloatPacker::unpack_to_f32(packed, &format);

        // Very coarse precision with only 2 mantissa bits
        let tolerance = value.abs() * 0.3 + 0.3;
        assert!((value - unpacked).abs() < tolerance,
                "FP8 E5M2 conversion failed for {}: got {}", value, unpacked);
    }
}

#[test]
fn test_fp8_e4m3_conversion() {
    let format = FloatFormat::FP8_E4M3;

    // FP8 E4M3 has more mantissa bits but smaller range
    let test_values = [0.0, 1.0, -1.0, 0.5, -0.5];

    for &value in &test_values {
        let packed = FloatPacker::pack_f32(value, &format);
        let unpacked = FloatPacker::unpack_to_f32(packed, &format);

        // Better precision than E5M2 but smaller range
        let tolerance = value.abs() * 0.15 + 0.15;
        assert!((value - unpacked).abs() < tolerance,
                "FP8 E4M3 conversion failed for {}: got {}", value, unpacked);
    }
}

#[test]
fn test_fp4_conversion() {
    let format = FloatFormat::FP4_E2M1;

    // FP4 has extremely limited precision and range
    let test_values = [0.0, 1.0, -1.0, 0.5];

    for &value in &test_values {
        let packed = FloatPacker::pack_f32(value, &format);
        let unpacked = FloatPacker::unpack_to_f32(packed, &format);

        // Verify sign is preserved at minimum
        if value != 0.0 {
            assert_eq!(value.is_sign_positive(), unpacked.is_sign_positive(),
                      "FP4 sign mismatch for {}: got {}", value, unpacked);
        }
    }
}

#[test]
fn test_special_values() {
    // Test infinity handling for formats that support it
    let formats_with_special = [
        FloatFormat::FP32,
        FloatFormat::FP16,
        FloatFormat::BF16,
        FloatFormat::FP8_E5M2,
        FloatFormat::FP8_E4M3,
    ];

    for format in &formats_with_special {
        if format.has_special_values {
            let inf = f32::INFINITY;
            let packed = FloatPacker::pack_f32(inf, format);
            let unpacked = FloatPacker::unpack_to_f32(packed, format);
            assert!(unpacked.is_infinite(), "Infinity not preserved in {:?}", format);

            let neg_inf = f32::NEG_INFINITY;
            let packed = FloatPacker::pack_f32(neg_inf, format);
            let unpacked = FloatPacker::unpack_to_f32(packed, format);
            assert!(unpacked.is_infinite() && unpacked.is_sign_negative(),
                   "Negative infinity not preserved in {:?}", format);
        }
    }
}

#[test]
fn test_dtype_properties() {
    // Test size in bytes
    assert_eq!(DType::FP32.size_in_bytes(), 4);
    assert_eq!(DType::FP16.size_in_bytes(), 2);
    assert_eq!(DType::BF16.size_in_bytes(), 2);
    assert_eq!(DType::FP8E5M2.size_in_bytes(), 1);
    assert_eq!(DType::FP8E4M3.size_in_bytes(), 1);
    assert_eq!(DType::FP6E3M2.size_in_bytes(), 1); // Packed
    assert_eq!(DType::FP4E2M1.size_in_bytes(), 1); // Packed

    // Test bits
    assert_eq!(DType::FP32.bits(), 32);
    assert_eq!(DType::FP16.bits(), 16);
    assert_eq!(DType::BF16.bits(), 16);
    assert_eq!(DType::FP8E5M2.bits(), 8);
    assert_eq!(DType::FP6E3M2.bits(), 6);
    assert_eq!(DType::FP4E2M1.bits(), 4);

    // Test type checks
    assert!(DType::FP32.is_float());
    assert!(DType::FP16.is_float());
    assert!(DType::BF16.is_float());
    assert!(DType::FP8E5M2.is_float());
    assert!(DType::FP6E3M2.is_float());
    assert!(DType::FP4E2M1.is_float());

    assert!(DType::I32.is_integer());
    assert!(DType::U8.is_integer());
    assert!(!DType::FP32.is_integer());

    // Test packing requirements
    assert!(!DType::FP32.needs_packing());
    assert!(!DType::FP16.needs_packing());
    assert!(!DType::FP8E5M2.needs_packing());
    assert!(DType::FP6E3M2.needs_packing());
    assert!(DType::FP4E2M1.needs_packing());
}

#[test]
fn test_quantization() {
    let value = 3.14159;

    // Quantize to FP16
    let fp16_quant = TypeConverter::quantize(value, DType::FP16);
    assert!((value - fp16_quant).abs() < 0.001);

    // Quantize to BF16
    let bf16_quant = TypeConverter::quantize(value, DType::BF16);
    assert!((value - bf16_quant).abs() < 0.01);

    // Quantize to FP8
    let fp8_quant = TypeConverter::quantize(value, DType::FP8E4M3);
    // FP8 will have significant quantization error
    assert!((value - fp8_quant).abs() < 0.5);
}

#[test]
fn test_tensor_with_different_dtypes() {
    use rust_lm::{Tensor, Shape, Device};

    let shape = Shape::new(vec![2, 3]);

    // Create tensors with different dtypes
    let fp32_tensor = Tensor::zeros(shape.clone(), DType::FP32, Device::Cpu).unwrap();
    assert_eq!(fp32_tensor.dtype(), DType::FP32);

    let fp16_tensor = Tensor::ones(shape.clone(), DType::FP16, Device::Cpu).unwrap();
    assert_eq!(fp16_tensor.dtype(), DType::FP16);

    let bf16_tensor = Tensor::zeros(shape.clone(), DType::BF16, Device::Cpu).unwrap();
    assert_eq!(bf16_tensor.dtype(), DType::BF16);

    let fp8_tensor = Tensor::ones(shape.clone(), DType::FP8E5M2, Device::Cpu).unwrap();
    assert_eq!(fp8_tensor.dtype(), DType::FP8E5M2);

    // Sub-byte types
    let fp4_tensor = Tensor::zeros(shape.clone(), DType::FP4E2M1, Device::Cpu).unwrap();
    assert_eq!(fp4_tensor.dtype(), DType::FP4E2M1);
}

#[test]
fn test_storage_with_packed_types() {
    use rust_lm::storage::Storage;

    // Test FP4 storage (2 elements per byte)
    let mut storage = Storage::new(DType::FP4E2M1, 8);

    // Set some values
    storage.set_f32(0, 1.0);
    storage.set_f32(1, -1.0);
    storage.set_f32(2, 0.5);
    storage.set_f32(3, 2.0);

    // FP4 has very limited precision, just check signs
    assert!(storage.get_f32(0) > 0.0);
    assert!(storage.get_f32(1) < 0.0);

    // Test that packing works (8 FP4 values should use 4 bytes)
    assert_eq!(storage.size_bytes(), 4);
}

#[test]
fn test_integer_storage() {
    use rust_lm::storage::Storage;

    let mut storage = Storage::new(DType::I32, 3);

    storage.set_i64(0, 42);
    storage.set_i64(1, -100);
    storage.set_i64(2, 0);

    assert_eq!(storage.get_i64(0), 42);
    assert_eq!(storage.get_i64(1), -100);
    assert_eq!(storage.get_i64(2), 0);

    // Test U8 storage
    let mut u8_storage = Storage::new(DType::U8, 3);
    u8_storage.set_i64(0, 255);
    u8_storage.set_i64(1, 128);
    u8_storage.set_i64(2, 0);

    assert_eq!(u8_storage.get_i64(0), 255);
    assert_eq!(u8_storage.get_i64(1), 128);
    assert_eq!(u8_storage.get_i64(2), 0);
}