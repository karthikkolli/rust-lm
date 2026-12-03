//! Example demonstrating tensor dtype and device conversions

use rust_lm::{Tensor, Shape, Device, DType};

fn main() -> rust_lm::Result<()> {
    println!("=== Tensor Dtype and Device Conversion Demo ===\n");

    // Create initial tensor
    let original = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu,
    )?;
    println!("Original tensor: {:?}", original);
    println!("Values: {:?}\n", (0..6).map(|i| original.get_value(i).unwrap()).collect::<Vec<_>>());

    // ===== Dtype Conversions =====
    println!("--- Dtype Conversions ---");

    // Convert to FP16 (half precision)
    let fp16 = original.half()?;
    println!("FP16 tensor: {:?}", fp16);
    println!("Sample value: {:.4}", fp16.get_value(0)?);

    // Convert to BF16 (brain float)
    let bf16 = original.bfloat16()?;
    println!("BF16 tensor: {:?}", bf16);
    println!("Sample value: {:.4}", bf16.get_value(0)?);

    // Convert to FP8
    let fp8 = original.to_dtype(DType::FP8E5M2)?;
    println!("FP8 tensor: {:?}", fp8);
    println!("Sample value: {:.4} (quantized)", fp8.get_value(0)?);

    // Ultra-low precision: FP4!
    let fp4 = original.to_dtype(DType::FP4E2M1)?;
    println!("FP4 tensor: {:?}", fp4);
    println!("Sample value: {:.4} (heavily quantized)\n", fp4.get_value(0)?);

    // ===== Chained Conversions =====
    println!("--- Chained Conversions ---");
    let chain_result = original
        .half()?                       // FP32 -> FP16
        .to_dtype(DType::FP8E4M3)?     // FP16 -> FP8
        .float()?;                     // FP8 -> FP32
    println!("After FP32->FP16->FP8->FP32: {:?}", chain_result);
    println!("Values after chain: {:?}\n",
             (0..6).map(|i| chain_result.get_value(i).unwrap()).collect::<Vec<_>>());

    // ===== Integer Conversions =====
    println!("--- Integer Conversions ---");
    let float_values = Tensor::from_vec(
        vec![3.7, -2.3, 0.5, 10.9],
        Shape::new(vec![4]),
        Device::Cpu,
    )?;

    let as_int = float_values.to_dtype(DType::I32)?;
    println!("Float to I32 conversion:");
    println!("  Original: [3.7, -2.3, 0.5, 10.9]");
    println!("  As I32:   [{}, {}, {}, {}]\n",
             as_int.get_value(0)?, as_int.get_value(1)?,
             as_int.get_value(2)?, as_int.get_value(3)?);

    // ===== Device Conversions =====
    println!("--- Device Conversions ---");

    // CPU to CPU (returns a clone)
    let cpu_copy = original.cpu()?;
    println!("CPU tensor: {:?}", cpu_copy);

    #[cfg(feature = "cuda")]
    {
        // Try to move to CUDA (not implemented yet, will show error)
        match original.cuda(0) {
            Ok(cuda_tensor) => println!("CUDA tensor: {:?}", cuda_tensor),
            Err(e) => println!("CUDA conversion error (expected): {}", e),
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        println!("CUDA support not enabled (compile with --features cuda)");
    }

    // ===== Precision Analysis =====
    println!("\n--- Precision Analysis ---");
    let test_val = 3.14159265;
    let test_tensor = Tensor::from_vec(vec![test_val], Shape::new(vec![1]), Device::Cpu)?;

    println!("Original value: {:.8}", test_val);

    let fp32_val = test_tensor.get_value(0)?;
    let fp16_val = test_tensor.half()?.get_value(0)?;
    let bf16_val = test_tensor.bfloat16()?.get_value(0)?;
    let fp8_val = test_tensor.to_dtype(DType::FP8E5M2)?.get_value(0)?;
    let fp4_val = test_tensor.to_dtype(DType::FP4E2M1)?.get_value(0)?;

    println!("FP32: {:.8} (error: {:.8})", fp32_val, (test_val - fp32_val).abs());
    println!("FP16: {:.8} (error: {:.8})", fp16_val, (test_val - fp16_val).abs());
    println!("BF16: {:.8} (error: {:.8})", bf16_val, (test_val - bf16_val).abs());
    println!("FP8:  {:.8} (error: {:.8})", fp8_val, (test_val - fp8_val).abs());
    println!("FP4:  {:.8} (error: {:.8})", fp4_val, (test_val - fp4_val).abs());

    println!("\n=== Demo Complete ===");
    Ok(())
}