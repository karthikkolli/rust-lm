/// Demonstrates modern activation functions in rust-lm
///
/// This example showcases:
/// 1. GELU (used in BERT, GPT-2)
/// 2. SiLU/Swish (used in EfficientNet)
/// 3. SwiGLU (used in LLaMA, Mistral, Gemma)
///
/// All with full autograd support!

use rust_lm::{Tensor, Shape, Device, DType};
use rust_lm::nn::{Module, SwiGLU};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Modern Activation Functions Demo ===\n");

    // Example 1: GELU Activation
    println!("Example 1: GELU Activation");
    println!("---------------------------");
    println!("GELU is used in BERT, GPT-2, and many modern transformers");
    {
        let x = Tensor::from_vec(
            vec![-2.0, -1.0, 0.0, 1.0, 2.0],
            Shape::new(vec![5]),
            Device::Cpu
        )?
        .with_requires_grad(true);

        println!("Input x = {:?}", x);

        let mut y = x.gelu()?;

        println!("GELU(x) = {:?}", y);
        println!("Note: GELU(0) ≈ 0, GELU(x) ≈ x for large positive x");

        // Backward pass
        y.backward()?;
        println!("Backward pass complete, gradient computed!\n");
    }

    // Example 2: SiLU/Swish Activation
    println!("Example 2: SiLU/Swish Activation");
    println!("---------------------------------");
    println!("SiLU (Swish) = x * sigmoid(x), smooth alternative to ReLU");
    {
        let x = Tensor::from_vec(
            vec![-2.0, -1.0, 0.0, 1.0, 2.0],
            Shape::new(vec![5]),
            Device::Cpu
        )?
        .with_requires_grad(true);

        println!("Input x = {:?}", x);

        let mut y = x.silu()?;

        println!("SiLU(x) = {:?} (also known as Swish)", y);

        // Backward pass
        y.backward()?;
        println!("Backward pass complete!\n");
    }

    // Example 3: Comparing Activations
    println!("Example 3: Comparing All Activations");
    println!("-------------------------------------");
    {
        let x = Tensor::from_vec(
            vec![0.5, 1.0, 1.5, 2.0],
            Shape::new(vec![4]),
            Device::Cpu
        )?;

        let relu_out = x.relu()?;
        let gelu_out = x.gelu()?;
        let silu_out = x.silu()?;

        println!("Input x = {:?}", x);
        println!("ReLU(x) = {:?}", relu_out);
        println!("GELU(x) = {:?}", gelu_out);
        println!("SiLU(x) = {:?}", silu_out);
        println!();
    }

    // Example 4: SwiGLU - The Modern Standard
    println!("Example 4: SwiGLU (Used in LLaMA, Mistral, Gemma)");
    println!("--------------------------------------------------");
    println!("SwiGLU = SiLU(W_gate·x) ⊗ (W_up·x)");
    println!("This is the gated activation used in all modern LLMs!");
    {
        // Create SwiGLU layer: 4 input features -> 8 hidden features
        let swiglu = SwiGLU::new(4, 8, DType::FP32, Device::Cpu)?;

        // Batch of 2 samples
        let x = Tensor::from_vec(
            vec![
                1.0, 2.0, 3.0, 4.0,  // Sample 1
                0.5, 1.5, 2.5, 3.5,  // Sample 2
            ],
            Shape::new(vec![2, 4]),
            Device::Cpu
        )?
        .with_requires_grad(true);

        println!("Input shape: {:?}", x.shape());

        let mut y = swiglu.forward(&x)?;

        println!("Output shape: {:?}", y.shape());
        println!("SwiGLU has {} parameters (w_gate and w_up)", swiglu.parameters().len());

        // Backward pass
        y.backward()?;
        println!("Backward pass complete through gated activation!\n");
    }

    // Example 5: Chaining Modern Activations
    println!("Example 5: Chaining Operations with Modern Activations");
    println!("-------------------------------------------------------");
    {
        let a = Tensor::from_vec(
            vec![0.5, 1.0, 1.5],
            Shape::new(vec![3]),
            Device::Cpu
        )?
        .with_requires_grad(true);

        let b = Tensor::from_vec(
            vec![0.3, 0.6, 0.9],
            Shape::new(vec![3]),
            Device::Cpu
        )?
        .with_requires_grad(true);

        println!("a = {:?}", a);
        println!("b = {:?}", b);

        // Forward: result = GELU(a + b)
        let sum = a.add(&b)?;
        let mut result = sum.gelu()?;

        println!("GELU(a + b) = {:?}", result);

        // Backward pass propagates through GELU and addition
        result.backward()?;
        println!("Gradients computed through entire chain!\n");
    }

    // Example 6: Building a Simple FFN with SwiGLU
    println!("Example 6: Feed-Forward Network with SwiGLU");
    println!("-------------------------------------------");
    println!("This is how modern transformers use SwiGLU:");
    {
        // FFN architecture: Linear -> SwiGLU -> Linear (simplified, no second linear here)
        let d_model = 6;      // Model dimension
        let d_ff = 16;        // FFN hidden dimension (typically 8/3 * d_model for SwiGLU)

        let swiglu = SwiGLU::new(d_model, d_ff, DType::FP32, Device::Cpu)?;

        // Batch of 3 tokens
        let x = Tensor::from_vec(
            vec![
                1.0, 0.5, 0.3, 0.2, 0.1, 0.0,
                0.9, 0.6, 0.4, 0.3, 0.2, 0.1,
                0.8, 0.7, 0.5, 0.4, 0.3, 0.2,
            ],
            Shape::new(vec![3, d_model]),
            Device::Cpu
        )?
        .with_requires_grad(true);

        println!("Token embeddings shape: {:?}", x.shape());

        let ffn_output = swiglu.forward(&x)?;

        println!("FFN output shape: {:?}", ffn_output.shape());
        println!("In a real transformer, this would go to another Linear layer,");
        println!("then add to residual connection.\n");
    }

    println!("=== All examples completed successfully! ===");
    println!("\nKey Takeaways:");
    println!("✅ GELU: Smooth activation, used in BERT/GPT-2");
    println!("✅ SiLU/Swish: Smooth, unbounded, used in various models");
    println!("✅ SwiGLU: Gated activation, SOTA for LLMs (LLaMA, Mistral, Gemma)");
    println!("✅ All activations have full autograd support");
    println!("✅ Ready for building modern transformers!");

    Ok(())
}
