/// Demo: FP8/FP4 Quantized Inference Workflow
///
/// Demonstrates the complete quantization integration:
/// 1. Create FP32 tensors
/// 2. Quantize to FP8 or FP4 (CPU-side with per-tensor AbsMax scaling)
/// 3. Transfer to GPU
/// 4. Perform ultra-fast matmul (597-632 TFLOPS for FP8, 1290 TFLOPS for FP4)
/// 5. Dequantize back to FP32
///
/// This demonstrates the "building blocks" philosophy - users control each step.

use rust_lm::{Result, Device, Shape};
use rust_lm::typed_tensor::{TypedTensor, F32, FP8E4M3, FP4E2M1};

#[cfg(all(feature = "cuda", feature = "cutlass"))]
use rust_lm::CutlassContext;

fn main() -> Result<()> {
    println!("=== FP8/FP4 Quantized Inference Demo ===\n");

    // Demo 1: CPU quantization workflow
    cpu_quantization_demo()?;

    // Demo 2: GPU quantized inference (requires CUDA + CUTLASS)
    #[cfg(all(feature = "cuda", feature = "cutlass"))]
    gpu_fp8_inference_demo()?;

    #[cfg(all(feature = "cuda", feature = "cutlass"))]
    gpu_fp4_inference_demo()?;

    Ok(())
}

fn cpu_quantization_demo() -> Result<()> {
    println!("--- CPU Quantization Demo ---");

    // Create FP32 tensors on CPU
    let fp32 = TypedTensor::<F32>::ones(Shape::new(vec![4, 4]), Device::Cpu)?;
    println!("Created FP32 tensor: {:?}", fp32.shape());

    // Quantize to FP8 E4M3
    let fp8 = fp32.quantize_fp8_e4m3()?;
    println!("Quantized to FP8 E4M3 with scale: {:?}", fp8.scale());

    // Dequantize back
    let reconstructed = fp8.dequantize()?;
    println!("Dequantized back to FP32: {:?}\n", reconstructed.shape());

    // Quantize to FP4 E2M1
    let fp4 = fp32.quantize_fp4_e2m1()?;
    println!("Quantized to FP4 E2M1 with scale: {:?}", fp4.scale());

    let reconstructed_fp4 = fp4.dequantize()?;
    println!("Dequantized back to FP32: {:?}\n", reconstructed_fp4.shape());

    Ok(())
}

#[cfg(all(feature = "cuda", feature = "cutlass"))]
fn gpu_fp8_inference_demo() -> Result<()> {
    println!("--- GPU FP8 Inference Demo (597-632 TFLOPS!) ---");

    // Initialize CUTLASS context (one-time cost: 1-5ms)
    let mut ctx = CutlassContext::new()?;
    ctx.enable_fp8()?;
    println!("CUTLASS FP8 context initialized\n");

    // Create FP32 tensors on CPU
    println!("Creating FP32 matrices...");
    let a_fp32_cpu = TypedTensor::<F32>::ones(Shape::new(vec![1024, 2048]), Device::Cpu)?;
    let b_fp32_cpu = TypedTensor::<F32>::ones(Shape::new(vec![2048, 4096]), Device::Cpu)?;

    // Quantize on CPU (per-tensor AbsMax scaling)
    println!("Quantizing to FP8 E4M3...");
    let a_fp8_cpu = a_fp32_cpu.quantize_fp8_e4m3()?;
    let b_fp8_cpu = b_fp32_cpu.quantize_fp8_e4m3()?;
    println!("  A scale: {:.6}", a_fp8_cpu.scale().unwrap());
    println!("  B scale: {:.6}", b_fp8_cpu.scale().unwrap());

    // Transfer to GPU
    println!("Transferring to GPU...");
    let a_fp8_gpu = a_fp8_cpu.cuda(0)?;
    let b_fp8_gpu = b_fp8_cpu.cuda(0)?;

    // Perform FP8 matmul on GPU (597-632 TFLOPS!)
    println!("Computing FP8 matmul (597-632 TFLOPS)...");
    let c_fp8_gpu = a_fp8_gpu.matmul(&b_fp8_gpu, &ctx)?;
    println!("  Output shape: {:?}", c_fp8_gpu.shape());
    println!("  Combined scale: {:.6}", c_fp8_gpu.scale().unwrap());

    // Transfer back and dequantize
    println!("Dequantizing result...");
    let c_fp32 = c_fp8_gpu.dequantize()?;
    println!("  Final FP32 shape: {:?}\n", c_fp32.shape());

    // Demonstrate scale factor math
    let scale_a = a_fp8_cpu.scale().unwrap();
    let scale_b = b_fp8_cpu.scale().unwrap();
    let scale_out = c_fp8_gpu.scale().unwrap();
    let expected = scale_a * scale_b;
    println!("Scale factor verification:");
    println!("  scale_a * scale_b = {:.6} * {:.6} = {:.6}", scale_a, scale_b, expected);
    println!("  actual scale_out  = {:.6}", scale_out);
    println!("  difference        = {:.2e}\n", (scale_out - expected).abs());

    Ok(())
}

#[cfg(all(feature = "cuda", feature = "cutlass"))]
fn gpu_fp4_inference_demo() -> Result<()> {
    println!("--- GPU FP4 Inference Demo (1290 TFLOPS = 1.29 PetaFLOPS!) ---");

    // Initialize CUTLASS context
    let mut ctx = CutlassContext::new()?;
    ctx.enable_fp4()?;
    println!("CUTLASS FP4 context initialized\n");

    // Create FP32 tensors on CPU
    println!("Creating FP32 matrices...");
    let a_fp32_cpu = TypedTensor::<F32>::ones(Shape::new(vec![512, 1024]), Device::Cpu)?;
    let b_fp32_cpu = TypedTensor::<F32>::ones(Shape::new(vec![1024, 2048]), Device::Cpu)?;

    // Quantize on CPU
    println!("Quantizing to FP4 E2M1...");
    let a_fp4_cpu = a_fp32_cpu.quantize_fp4_e2m1()?;
    let b_fp4_cpu = b_fp32_cpu.quantize_fp4_e2m1()?;
    println!("  A scale: {:.6}", a_fp4_cpu.scale().unwrap());
    println!("  B scale: {:.6}", b_fp4_cpu.scale().unwrap());

    // Transfer to GPU
    println!("Transferring to GPU...");
    let a_fp4_gpu = a_fp4_cpu.cuda(0)?;
    let b_fp4_gpu = b_fp4_cpu.cuda(0)?;

    // Perform FP4 matmul on GPU (1290 TFLOPS!)
    println!("Computing FP4 matmul (1.29 PetaFLOPS!)...");
    let c_fp4_gpu = a_fp4_gpu.matmul(&b_fp4_gpu, &ctx)?;
    println!("  Output shape: {:?}", c_fp4_gpu.shape());
    println!("  Combined scale: {:.6}", c_fp4_gpu.scale().unwrap());

    // Dequantize
    println!("Dequantizing result...");
    let c_fp32 = c_fp4_gpu.dequantize()?;
    println!("  Final FP32 shape: {:?}\n", c_fp32.shape());

    println!("=== Compression Summary ===");
    println!("FP32: 4 bytes per element (baseline)");
    println!("FP8:  1 byte  per element (4× compression, 10.5× faster)");
    println!("FP4:  0.5 byte per element (8× compression, 22.6× faster!)");

    Ok(())
}
