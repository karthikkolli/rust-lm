/// Demonstrates automatic differentiation (autograd) in rust-lm
///
/// This example shows:
/// 1. Forward pass with gradient tracking
/// 2. Backward pass to compute gradients
/// 3. Gradient accumulation and zeroing

use rust_lm::{Tensor, Shape, Device};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Autograd Demo ===\n");

    // Example 1: Simple addition
    println!("Example 1: Simple Addition Gradient");
    println!("-----------------------------------");
    {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0], Shape::new(vec![3]), Device::Cpu)?
            .with_requires_grad(true);

        let b = Tensor::from_vec(vec![4.0, 5.0, 6.0], Shape::new(vec![3]), Device::Cpu)?
            .with_requires_grad(true);

        // Forward: c = a + b
        let mut c = a.add(&b)?;

        println!("a = {:?}", a);
        println!("b = {:?}", b);
        println!("c = a + b = {:?}", c);
        println!("c requires_grad: {}", c.requires_grad());

        // Backward
        c.backward()?;

        println!("After backward, c.grad() = {:?}\n", c.grad());
    }

    // Example 2: Multiplication gradient
    println!("Example 2: Multiplication Gradient");
    println!("-----------------------------------");
    {
        let a = Tensor::from_vec(vec![2.0, 3.0], Shape::new(vec![2]), Device::Cpu)?
            .with_requires_grad(true);

        let b = Tensor::from_vec(vec![4.0, 5.0], Shape::new(vec![2]), Device::Cpu)?
            .with_requires_grad(true);

        // Forward: c = a * b
        let mut c = a.mul(&b)?;

        println!("a = {:?}", a);
        println!("b = {:?}", b);
        println!("c = a * b = {:?}", c);

        // Backward
        c.backward()?;

        println!("After backward, c.grad() = {:?}\n", c.grad());
    }

    // Example 3: Chained operations
    println!("Example 3: Chained Operations");
    println!("------------------------------");
    {
        let a = Tensor::from_vec(vec![1.0, 2.0], Shape::new(vec![2]), Device::Cpu)?
            .with_requires_grad(true);

        let b = Tensor::from_vec(vec![3.0, 4.0], Shape::new(vec![2]), Device::Cpu)?
            .with_requires_grad(true);

        // Forward: d = (a + b) * b
        let c = a.add(&b)?;
        let mut d = c.mul(&b)?;

        println!("a = {:?}", a);
        println!("b = {:?}", b);
        println!("c = a + b = {:?}", c);
        println!("d = c * b = {:?}", d);

        // Backward
        d.backward()?;

        println!("After backward, d.grad() = {:?}\n", d.grad());
    }

    // Example 4: Matrix multiplication
    println!("Example 4: Matrix Multiplication Gradient");
    println!("-----------------------------------------");
    {
        let a = Tensor::from_vec(
            vec![1.0, 2.0, 3.0, 4.0],
            Shape::new(vec![2, 2]),
            Device::Cpu
        )?
        .with_requires_grad(true);

        let b = Tensor::from_vec(
            vec![5.0, 6.0, 7.0, 8.0],
            Shape::new(vec![2, 2]),
            Device::Cpu
        )?
        .with_requires_grad(true);

        // Forward: c = a @ b
        let mut c = a.matmul(&b)?;

        println!("a (2x2) = {:?}", a);
        println!("b (2x2) = {:?}", b);
        println!("c = a @ b = {:?}", c);

        // Backward
        c.backward()?;

        println!("After backward, c.grad() = {:?}\n", c.grad());
    }

    // Example 5: ReLU activation
    println!("Example 5: ReLU Activation Gradient");
    println!("------------------------------------");
    {
        let a = Tensor::from_vec(
            vec![-1.0, 2.0, -3.0, 4.0],
            Shape::new(vec![4]),
            Device::Cpu
        )?
        .with_requires_grad(true);

        // Forward: b = relu(a)
        let mut b = a.relu()?;

        println!("a = {:?}", a);
        println!("b = relu(a) = {:?}", b);

        // Backward
        b.backward()?;

        println!("After backward, b.grad() = {:?}\n", b.grad());
    }

    // Example 6: Gradient zeroing
    println!("Example 6: Gradient Zeroing");
    println!("---------------------------");
    {
        let a = Tensor::from_vec(vec![1.0, 2.0], Shape::new(vec![2]), Device::Cpu)?
            .with_requires_grad(true);

        let b = Tensor::from_vec(vec![3.0, 4.0], Shape::new(vec![2]), Device::Cpu)?
            .with_requires_grad(true);

        // Forward
        let mut c = a.add(&b)?;

        // Backward
        c.backward()?;
        println!("After backward, c.grad() = {:?}", c.grad());

        // Zero grad
        c.zero_grad();
        println!("After zero_grad, c.grad() = {:?}\n", c.grad());
    }

    println!("=== All examples completed successfully! ===");

    Ok(())
}
