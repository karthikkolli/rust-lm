//! Example demonstrating various quantization scaling methods

use rust_lm::{Tensor, Shape, Device, DType};
use rust_lm::{Quantizer, ScalingMethod, Granularity};

fn main() -> rust_lm::Result<()> {
    println!("=== Quantization Scaling Methods Demo ===\n");

    // Create a test tensor with varying magnitudes
    let original = Tensor::from_vec(
        vec![
            0.001, 0.002, 0.003,  // Small values
            1.0, 2.0, 3.0,        // Medium values
            10.0, 20.0, 30.0,     // Large values
        ],
        Shape::new(vec![3, 3]),
        Device::Cpu,
    )?;

    println!("Original tensor values:");
    for i in 0..9 {
        print!("{:8.4} ", original.get_value(i)?);
        if (i + 1) % 3 == 0 {
            println!();
        }
    }
    println!();

    // ===== Symmetric (AbsMax) Quantization =====
    println!("--- Symmetric (AbsMax) Quantization ---");

    // Per-tensor scaling
    let (quant_absmax, params_absmax) = original.quantize::<rust_lm::typed_tensor::I8>(
        DType::I8,
        ScalingMethod::AbsMax,
        Granularity::PerTensor,
    )?;

    println!("Per-Tensor AbsMax:");
    println!("  Scale factor: {:.6}", params_absmax.scale[0]);
    println!("  Zero point: {:?}", params_absmax.zero_point);

    let dequant_absmax = Quantizer::dequantize_tensor(
        &quant_absmax,
        &params_absmax,
        DType::FP32,
    )?;

    println!("  Dequantized values:");
    for i in 0..9 {
        print!("{:8.4} ", dequant_absmax.get_value(i)?);
        if (i + 1) % 3 == 0 {
            println!();
        }
    }
    println!();

    // ===== Asymmetric (Min-Max) Quantization =====
    println!("--- Asymmetric (Min-Max) Quantization ---");

    let (quant_minmax, params_minmax) = original.quantize::<rust_lm::typed_tensor::U8>(
        DType::U8,
        ScalingMethod::MinMax,
        Granularity::PerTensor,
    )?;

    println!("Per-Tensor Min-Max:");
    println!("  Scale factor: {:.6}", params_minmax.scale[0]);
    println!("  Zero point: {:?}", params_minmax.zero_point.as_ref().map(|zp| zp[0]));

    let dequant_minmax = Quantizer::dequantize_tensor(
        &quant_minmax,
        &params_minmax,
        DType::FP32,
    )?;

    println!("  Dequantized values:");
    for i in 0..9 {
        print!("{:8.4} ", dequant_minmax.get_value(i)?);
        if (i + 1) % 3 == 0 {
            println!();
        }
    }
    println!();

    // ===== Per-Channel Quantization =====
    println!("--- Per-Channel Quantization ---");

    let (quant_channel, params_channel) = original.quantize::<rust_lm::typed_tensor::I8>(
        DType::I8,
        ScalingMethod::AbsMax,
        Granularity::PerChannel,
    )?;

    println!("Per-Channel AbsMax:");
    for (i, scale) in params_channel.scale.iter().enumerate() {
        println!("  Channel {} scale: {:.6}", i, scale);
    }

    let dequant_channel = Quantizer::dequantize_tensor(
        &quant_channel,
        &params_channel,
        DType::FP32,
    )?;

    println!("  Dequantized values:");
    for i in 0..9 {
        print!("{:8.4} ", dequant_channel.get_value(i)?);
        if (i + 1) % 3 == 0 {
            println!();
        }
    }
    println!();

    // ===== Block-wise Quantization =====
    println!("--- Block-wise Quantization ---");

    let (quant_block, params_block) = original.quantize::<rust_lm::typed_tensor::I8>(
        DType::I8,
        ScalingMethod::AbsMax,
        Granularity::PerBlock(3),  // 3 elements per block
    )?;

    println!("Block-wise AbsMax (block size = 3):");
    for (i, scale) in params_block.scale.iter().enumerate() {
        println!("  Block {} scale: {:.6}", i, scale);
    }

    let dequant_block = Quantizer::dequantize_tensor(
        &quant_block,
        &params_block,
        DType::FP32,
    )?;

    println!("  Dequantized values:");
    for i in 0..9 {
        print!("{:8.4} ", dequant_block.get_value(i)?);
        if (i + 1) % 3 == 0 {
            println!();
        }
    }
    println!();

    // ===== Quantization Error Analysis =====
    println!("--- Quantization Error Analysis ---");

    let methods = vec![
        ("Per-Tensor AbsMax", &dequant_absmax),
        ("Per-Tensor MinMax", &dequant_minmax),
        ("Per-Channel", &dequant_channel),
        ("Per-Block", &dequant_block),
    ];

    for (name, dequant) in methods {
        let mut total_error = 0.0f32;
        let mut max_error = 0.0f32;

        for i in 0..9 {
            let orig = original.get_value(i)?;
            let deq = dequant.get_value(i)?;
            let error = (orig - deq).abs();
            total_error += error;
            max_error = max_error.max(error);
        }

        let avg_error = total_error / 9.0;
        println!("{:20} - Avg error: {:.6}, Max error: {:.6}",
                 name, avg_error, max_error);
    }
    println!();

    // ===== Ultra-Low Precision Quantization =====
    println!("--- Ultra-Low Precision (FP4) ---");

    // Create a tensor with normally distributed values for NF4
    let normal_tensor = Tensor::from_vec(
        vec![-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
        Shape::new(vec![9]),
        Device::Cpu,
    )?;

    let (quant_nf4, params_nf4) = normal_tensor.quantize::<rust_lm::typed_tensor::FP4E2M1>(
        DType::FP4E2M1,
        ScalingMethod::NormalFloat,
        Granularity::PerTensor,
    )?;

    println!("NF4 (Normal Float 4-bit) Quantization:");
    println!("  Scale factor: {:.6}", params_nf4.scale[0]);

    // Note: NF4 dequantization would use special lookup table
    println!("  Input:  [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5]");
    println!("  (NF4 quantizes to 16 optimal levels for normal distributions)");
    println!();

    // ===== Double Quantization (QLoRA-style) =====
    println!("--- Double Quantization (QLoRA-style) ---");

    // Get the scales from block-wise quantization
    let scales = params_block.scale.clone();
    println!("Original block scales: {:?}", scales);

    // Quantize the scales themselves
    let (quantized_scales, second_level_scales) = Quantizer::double_quantize(&scales, 2);

    println!("Double quantization:");
    println!("  Quantized scales (U8): {:?}", quantized_scales);
    println!("  Second-level scales: {:?}", second_level_scales);
    println!("  Memory saved: {} bytes -> {} bytes",
             scales.len() * 4,  // Original f32 scales
             quantized_scales.len() + second_level_scales.len() * 4);  // U8 + f32

    // ===== Impact on Different Value Ranges =====
    println!("\n--- Impact on Different Value Ranges ---");

    // Test with values after ReLU (all positive)
    let relu_tensor = Tensor::from_vec(
        vec![0.0, 0.1, 0.5, 1.0, 2.0, 5.0],
        Shape::new(vec![6]),
        Device::Cpu,
    )?;

    let (quant_sym, params_sym) = relu_tensor.quantize::<rust_lm::typed_tensor::I8>(
        DType::I8,
        ScalingMethod::AbsMax,
        Granularity::PerTensor,
    )?;

    let (quant_asym, params_asym) = relu_tensor.quantize::<rust_lm::typed_tensor::U8>(
        DType::U8,
        ScalingMethod::MinMax,
        Granularity::PerTensor,
    )?;

    println!("ReLU output (all positive values):");
    println!("  Symmetric (I8) scale: {:.6}", params_sym.scale[0]);
    println!("  Asymmetric (U8) scale: {:.6}", params_asym.scale[0]);
    println!("  Note: Asymmetric is better for positive-only values");
    println!("        (symmetric wastes half the range on negatives)");

    println!("\n=== Demo Complete ===");
    Ok(())
}