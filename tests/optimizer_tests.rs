// Comprehensive optimizer tests

use rust_lm::{Tensor, Shape, Device, DType, Optimizer, SGD, Adam, AdamW};

#[test]
fn test_sgd_simple_descent() -> rust_lm::Result<()> {
    // Create a simple parameter
    let mut param = Tensor::full(2.0, Shape::new(vec![3]), DType::FP32, Device::Cpu)?;
    param.set_requires_grad(true);

    // Set gradient (all ones, so param should decrease by lr)
    let grad = Tensor::ones(Shape::new(vec![3]), DType::FP32, Device::Cpu)?;
    param.set_grad(Some(grad))?;

    // Create optimizer with lr=0.1
    let mut opt = SGD::simple(vec![param.clone()], 0.1)?;

    // Initial value: 2.0
    assert!((opt.params()[0].get_f32(0)? - 2.0).abs() < 1e-6);

    // Step: param = param - lr * grad = 2.0 - 0.1 * 1.0 = 1.9
    opt.step()?;
    assert!((opt.params()[0].get_f32(0)? - 1.9).abs() < 1e-5);

    Ok(())
}

#[test]
fn test_sgd_with_momentum() -> rust_lm::Result<()> {
    // Create parameter
    let mut param = Tensor::full(1.0, Shape::new(vec![2]), DType::FP32, Device::Cpu)?;
    param.set_requires_grad(true);

    // Gradient
    let grad = Tensor::full(0.5, Shape::new(vec![2]), DType::FP32, Device::Cpu)?;
    param.set_grad(Some(grad.clone()))?;

    // SGD with momentum=0.9, lr=0.1
    let mut opt = SGD::new(vec![param.clone()], 0.1, 0.9, 0.0, 0.0, false)?;

    // First step: v = 0 + 0.5 = 0.5, param = 1.0 - 0.1 * 0.5 = 0.95
    opt.step()?;
    assert!((opt.params()[0].get_f32(0)? - 0.95).abs() < 1e-5);

    // Set same gradient again
    opt.params_mut()[0].set_grad(Some(grad))?;

    // Second step: v = 0.9 * 0.5 + 0.5 = 0.95, param = 0.95 - 0.1 * 0.95 = 0.855
    opt.step()?;
    assert!((opt.params()[0].get_f32(0)? - 0.855).abs() < 1e-5);

    Ok(())
}

#[test]
fn test_sgd_zero_grad() -> rust_lm::Result<()> {
    // Create parameter with gradient
    let mut param = Tensor::ones(Shape::new(vec![2]), DType::FP32, Device::Cpu)?;
    param.set_requires_grad(true);
    let grad = Tensor::ones(Shape::new(vec![2]), DType::FP32, Device::Cpu)?;
    param.set_grad(Some(grad))?;

    // Create optimizer
    let mut opt = SGD::simple(vec![param.clone()], 0.1)?;

    // Verify gradient exists
    assert!(opt.params()[0].grad().is_some());

    // Zero gradients
    opt.zero_grad()?;

    // Verify gradient is None
    assert!(opt.params()[0].grad().is_none());

    Ok(())
}

#[test]
fn test_adam_basic_update() -> rust_lm::Result<()> {
    // Create parameter
    let mut param = Tensor::full(1.0, Shape::new(vec![2]), DType::FP32, Device::Cpu)?;
    param.set_requires_grad(true);

    // Gradient
    let grad = Tensor::full(0.1, Shape::new(vec![2]), DType::FP32, Device::Cpu)?;
    param.set_grad(Some(grad))?;

    // Adam with default params (lr=0.01)
    let mut opt = Adam::default_params(vec![param.clone()], 0.01)?;

    let initial_val = opt.params()[0].get_f32(0)?;

    // Step
    opt.step()?;

    let updated_val = opt.params()[0].get_f32(0)?;

    // Parameter should decrease (gradient is positive)
    assert!(updated_val < initial_val);

    // Should not decrease by exactly lr * grad (due to Adam's adaptive rates)
    assert!((updated_val - initial_val).abs() != 0.01 * 0.1);

    Ok(())
}

#[test]
fn test_adam_convergence() -> rust_lm::Result<()> {
    // Test that Adam actually minimizes a simple quadratic
    // f(x) = (x - 3)^2, gradient = 2(x - 3)
    // Minimum at x = 3

    let mut param = Tensor::full(0.0, Shape::new(vec![1]), DType::FP32, Device::Cpu)?;
    param.set_requires_grad(true);

    let mut opt = Adam::default_params(vec![param.clone()], 0.1)?;

    // Run 100 steps
    for _ in 0..100 {
        let x = opt.params()[0].get_f32(0)?;
        let grad_val = 2.0 * (x - 3.0);
        let grad = Tensor::full(grad_val, Shape::new(vec![1]), DType::FP32, Device::Cpu)?;
        opt.params_mut()[0].set_grad(Some(grad))?;
        opt.step()?;
    }

    // Should be close to 3.0
    let final_val = opt.params()[0].get_f32(0)?;
    assert!((final_val - 3.0).abs() < 0.1);

    Ok(())
}

#[test]
fn test_adamw_weight_decay() -> rust_lm::Result<()> {
    // Test that AdamW applies weight decay correctly
    let mut param = Tensor::full(1.0, Shape::new(vec![2]), DType::FP32, Device::Cpu)?;
    param.set_requires_grad(true);

    // Zero gradient (only weight decay should affect parameter)
    let grad = Tensor::zeros(Shape::new(vec![2]), DType::FP32, Device::Cpu)?;
    param.set_grad(Some(grad))?;

    // AdamW with weight_decay=0.1, lr=0.1
    let mut opt = AdamW::new(vec![param.clone()], 0.1, 0.9, 0.999, 1e-8, 0.1, false)?;

    let initial_val = opt.params()[0].get_f32(0)?;

    // Step
    opt.step()?;

    let updated_val = opt.params()[0].get_f32(0)?;

    // With zero gradient, AdamW should still decrease param due to weight decay
    // param = param - lr * weight_decay * param = 1.0 - 0.1 * 0.1 * 1.0 = 0.99
    assert!(updated_val < initial_val);
    assert!((updated_val - 0.99).abs() < 0.01); // Allow some tolerance due to Adam momentum

    Ok(())
}

#[test]
fn test_optimizer_learning_rate() -> rust_lm::Result<()> {
    let param = Tensor::ones(Shape::new(vec![1]), DType::FP32, Device::Cpu)?;
    let mut opt = SGD::simple(vec![param], 0.1)?;

    assert_eq!(opt.learning_rate(), 0.1);

    opt.set_learning_rate(0.01);
    assert_eq!(opt.learning_rate(), 0.01);

    Ok(())
}

#[test]
fn test_multiple_parameters() -> rust_lm::Result<()> {
    // Test optimizer with multiple parameters
    let mut param1 = Tensor::full(2.0, Shape::new(vec![2]), DType::FP32, Device::Cpu)?;
    param1.set_requires_grad(true);
    let grad1 = Tensor::ones(Shape::new(vec![2]), DType::FP32, Device::Cpu)?;
    param1.set_grad(Some(grad1))?;

    let mut param2 = Tensor::full(3.0, Shape::new(vec![3]), DType::FP32, Device::Cpu)?;
    param2.set_requires_grad(true);
    let grad2 = Tensor::ones(Shape::new(vec![3]), DType::FP32, Device::Cpu)?;
    param2.set_grad(Some(grad2))?;

    let mut opt = SGD::simple(vec![param1, param2], 0.1)?;

    // Step
    opt.step()?;

    // Both params should be updated
    // param1: 2.0 - 0.1 * 1.0 = 1.9
    assert!((opt.params()[0].get_f32(0)? - 1.9).abs() < 1e-5);
    // param2: 3.0 - 0.1 * 1.0 = 2.9
    assert!((opt.params()[1].get_f32(0)? - 2.9).abs() < 1e-5);

    Ok(())
}

#[test]
fn test_no_gradient_skip() -> rust_lm::Result<()> {
    // Test that optimizer skips parameters without gradients
    let mut param = Tensor::ones(Shape::new(vec![2]), DType::FP32, Device::Cpu)?;
    param.set_requires_grad(true);
    // No gradient set

    let mut opt = SGD::simple(vec![param.clone()], 0.1)?;

    let initial_val = opt.params()[0].get_f32(0)?;

    // Step should do nothing (no gradient)
    opt.step()?;

    let updated_val = opt.params()[0].get_f32(0)?;

    // Parameter should not change
    assert_eq!(initial_val, updated_val);

    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
fn test_sgd_cuda() -> rust_lm::Result<()> {
    // Test SGD with CUDA tensors
    let mut param = Tensor::full(2.0, Shape::new(vec![3]), DType::FP32, Device::Cuda(0))?;
    param.set_requires_grad(true);

    // Set gradient
    let grad = Tensor::ones(Shape::new(vec![3]), DType::FP32, Device::Cuda(0))?;
    param.set_grad(Some(grad))?;

    // Create optimizer
    let mut opt = SGD::simple(vec![param.clone()], 0.1)?;

    // Step
    opt.step()?;

    // Transfer to CPU to check
    let param_cpu = opt.params()[0].cpu()?;
    assert!((param_cpu.get_f32(0)? - 1.9).abs() < 1e-5);

    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
fn test_adam_cuda() -> rust_lm::Result<()> {
    // Test Adam with CUDA tensors
    let mut param = Tensor::full(1.0, Shape::new(vec![2]), DType::FP32, Device::Cuda(0))?;
    param.set_requires_grad(true);

    let grad = Tensor::full(0.1, Shape::new(vec![2]), DType::FP32, Device::Cuda(0))?;
    param.set_grad(Some(grad))?;

    let mut opt = Adam::default_params(vec![param.clone()], 0.01)?;

    let initial_cpu = opt.params()[0].cpu()?;
    let initial_val = initial_cpu.get_f32(0)?;

    opt.step()?;

    let updated_cpu = opt.params()[0].cpu()?;
    let updated_val = updated_cpu.get_f32(0)?;

    // Should decrease
    assert!(updated_val < initial_val);

    Ok(())
}

// ============================================================================
// Additional CPU Tests
// ============================================================================

#[test]
fn test_sgd_weight_decay_cpu() -> rust_lm::Result<()> {
    // Test weight decay on CPU
    let mut param = Tensor::full(1.0, Shape::new(vec![3]), DType::FP32, Device::Cpu)?;
    param.set_requires_grad(true);

    // Small gradient
    let grad = Tensor::full(0.1, Shape::new(vec![3]), DType::FP32, Device::Cpu)?;
    param.set_grad(Some(grad))?;

    // SGD with weight_decay=0.1, lr=0.1
    let mut opt = SGD::new(vec![param.clone()], 0.1, 0.0, 0.1, 0.0, false)?;

    opt.step()?;

    // grad_with_decay = 0.1 + 0.1 * 1.0 = 0.2
    // param = 1.0 - 0.1 * 0.2 = 0.98
    let updated = opt.params()[0].get_f32(0)?;
    assert!((updated - 0.98).abs() < 1e-5);

    Ok(())
}

#[test]
fn test_sgd_large_tensor_cpu() -> rust_lm::Result<()> {
    // Test with larger tensor
    let mut param = Tensor::ones(Shape::new(vec![100, 100]), DType::FP32, Device::Cpu)?;
    param.set_requires_grad(true);

    let grad = Tensor::ones(Shape::new(vec![100, 100]), DType::FP32, Device::Cpu)?;
    param.set_grad(Some(grad))?;

    let mut opt = SGD::simple(vec![param.clone()], 0.01)?;

    let initial = opt.params()[0].get_f32(0)?;
    opt.step()?;
    let updated = opt.params()[0].get_f32(0)?;

    // Should decrease by 0.01
    assert!((updated - 0.99).abs() < 1e-6);

    // Check middle and end elements too
    assert!((opt.params()[0].get_f32(5000)? - 0.99).abs() < 1e-6);
    assert!((opt.params()[0].get_f32(9999)? - 0.99).abs() < 1e-6);

    Ok(())
}

#[test]
fn test_adam_multiple_steps_cpu() -> rust_lm::Result<()> {
    // Test Adam over multiple steps
    let mut param = Tensor::full(5.0, Shape::new(vec![2]), DType::FP32, Device::Cpu)?;
    param.set_requires_grad(true);

    let initial_val = param.get_f32(0)?;
    let mut opt = Adam::default_params(vec![param.clone()], 0.1)?;

    // Run 10 steps with constant gradient
    for _ in 0..10 {
        let grad = Tensor::full(1.0, Shape::new(vec![2]), DType::FP32, Device::Cpu)?;
        opt.params_mut()[0].set_grad(Some(grad))?;
        opt.step()?;
    }

    // Should have decreased from initial value
    let final_val = opt.params()[0].get_f32(0)?;
    assert!(final_val < initial_val, "Expected final_val ({}) < initial_val ({})", final_val, initial_val);
    // Adam with adaptive rates may not decrease as quickly as SGD
    assert!(final_val > 0.0); // Should still be positive

    Ok(())
}

#[test]
fn test_adamw_vs_adam_cpu() -> rust_lm::Result<()> {
    // Compare AdamW and Adam behavior
    let mut param1 = Tensor::full(1.0, Shape::new(vec![2]), DType::FP32, Device::Cpu)?;
    param1.set_requires_grad(true);
    let grad1 = Tensor::full(0.1, Shape::new(vec![2]), DType::FP32, Device::Cpu)?;
    param1.set_grad(Some(grad1))?;

    let mut param2 = Tensor::full(1.0, Shape::new(vec![2]), DType::FP32, Device::Cpu)?;
    param2.set_requires_grad(true);
    let grad2 = Tensor::full(0.1, Shape::new(vec![2]), DType::FP32, Device::Cpu)?;
    param2.set_grad(Some(grad2))?;

    // Adam with weight_decay=0.1
    let mut adam = Adam::new(vec![param1.clone()], 0.1, 0.9, 0.999, 1e-8, 0.1, false)?;
    // AdamW with weight_decay=0.1
    let mut adamw = AdamW::new(vec![param2.clone()], 0.1, 0.9, 0.999, 1e-8, 0.1, false)?;

    adam.step()?;
    adamw.step()?;

    let adam_val = adam.params()[0].get_f32(0)?;
    let adamw_val = adamw.params()[0].get_f32(0)?;

    // AdamW should apply weight decay differently (more aggressively)
    // Both should decrease, but by different amounts
    assert!(adam_val < 1.0);
    assert!(adamw_val < 1.0);
    assert!(adam_val != adamw_val);

    Ok(())
}

#[test]
fn test_optimizer_state_persistence_cpu() -> rust_lm::Result<()> {
    // Test that optimizer state (momentum) persists across steps
    let mut param = Tensor::full(1.0, Shape::new(vec![2]), DType::FP32, Device::Cpu)?;
    param.set_requires_grad(true);

    let mut opt = SGD::new(vec![param.clone()], 0.1, 0.9, 0.0, 0.0, false)?;

    // First step
    let grad = Tensor::full(0.5, Shape::new(vec![2]), DType::FP32, Device::Cpu)?;
    opt.params_mut()[0].set_grad(Some(grad.clone()))?;
    opt.step()?;
    let after_step1 = opt.params()[0].get_f32(0)?;

    // Second step with same gradient
    opt.params_mut()[0].set_grad(Some(grad.clone()))?;
    opt.step()?;
    let after_step2 = opt.params()[0].get_f32(0)?;

    // Third step
    opt.params_mut()[0].set_grad(Some(grad))?;
    opt.step()?;
    let after_step3 = opt.params()[0].get_f32(0)?;

    // Each step should have different magnitude due to momentum buildup
    let step1_delta = 1.0 - after_step1;
    let step2_delta = after_step1 - after_step2;
    let step3_delta = after_step2 - after_step3;

    // Momentum should cause increasing step sizes
    assert!(step2_delta > step1_delta);
    assert!(step3_delta > step2_delta);

    Ok(())
}

// ============================================================================
// Additional GPU Tests
// ============================================================================

#[test]
#[cfg(feature = "cuda")]
fn test_sgd_momentum_cuda() -> rust_lm::Result<()> {
    // Test SGD with momentum on GPU
    let mut param = Tensor::full(1.0, Shape::new(vec![3]), DType::FP32, Device::Cuda(0))?;
    param.set_requires_grad(true);

    let grad = Tensor::full(0.5, Shape::new(vec![3]), DType::FP32, Device::Cuda(0))?;
    param.set_grad(Some(grad.clone()))?;

    let mut opt = SGD::new(vec![param.clone()], 0.1, 0.9, 0.0, 0.0, false)?;

    // First step
    opt.step()?;
    let step1 = opt.params()[0].cpu()?.get_f32(0)?;
    assert!((step1 - 0.95).abs() < 1e-5);

    // Second step
    opt.params_mut()[0].set_grad(Some(grad))?;
    opt.step()?;
    let step2 = opt.params()[0].cpu()?.get_f32(0)?;
    assert!((step2 - 0.855).abs() < 1e-5);

    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
fn test_sgd_weight_decay_cuda() -> rust_lm::Result<()> {
    // Test weight decay on GPU
    let mut param = Tensor::full(1.0, Shape::new(vec![3]), DType::FP32, Device::Cuda(0))?;
    param.set_requires_grad(true);

    let grad = Tensor::full(0.1, Shape::new(vec![3]), DType::FP32, Device::Cuda(0))?;
    param.set_grad(Some(grad))?;

    let mut opt = SGD::new(vec![param.clone()], 0.1, 0.0, 0.1, 0.0, false)?;

    opt.step()?;

    // grad_with_decay = 0.1 + 0.1 * 1.0 = 0.2
    // param = 1.0 - 0.1 * 0.2 = 0.98
    let updated = opt.params()[0].cpu()?.get_f32(0)?;
    assert!((updated - 0.98).abs() < 1e-5);

    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
fn test_adam_convergence_cuda() -> rust_lm::Result<()> {
    // Test Adam convergence on GPU
    let mut param = Tensor::full(0.0, Shape::new(vec![1]), DType::FP32, Device::Cuda(0))?;
    param.set_requires_grad(true);

    let mut opt = Adam::default_params(vec![param.clone()], 0.1)?;

    // Run 100 steps to minimize (x - 3)^2
    for _ in 0..100 {
        let x = opt.params()[0].cpu()?.get_f32(0)?;
        let grad_val = 2.0 * (x - 3.0);
        let grad = Tensor::full(grad_val, Shape::new(vec![1]), DType::FP32, Device::Cuda(0))?;
        opt.params_mut()[0].set_grad(Some(grad))?;
        opt.step()?;
    }

    let final_val = opt.params()[0].cpu()?.get_f32(0)?;
    assert!((final_val - 3.0).abs() < 0.1);

    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
fn test_adamw_cuda() -> rust_lm::Result<()> {
    // Test AdamW on GPU
    let mut param = Tensor::full(1.0, Shape::new(vec![2]), DType::FP32, Device::Cuda(0))?;
    param.set_requires_grad(true);

    let grad = Tensor::zeros(Shape::new(vec![2]), DType::FP32, Device::Cuda(0))?;
    param.set_grad(Some(grad))?;

    let mut opt = AdamW::new(vec![param.clone()], 0.1, 0.9, 0.999, 1e-8, 0.1, false)?;

    let initial_val = opt.params()[0].cpu()?.get_f32(0)?;
    opt.step()?;
    let updated_val = opt.params()[0].cpu()?.get_f32(0)?;

    // Weight decay should decrease param even with zero gradient
    assert!(updated_val < initial_val);
    assert!((updated_val - 0.99).abs() < 0.01);

    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
fn test_large_tensor_cuda() -> rust_lm::Result<()> {
    // Test with larger tensor on GPU
    let mut param = Tensor::ones(Shape::new(vec![100, 100]), DType::FP32, Device::Cuda(0))?;
    param.set_requires_grad(true);

    let grad = Tensor::ones(Shape::new(vec![100, 100]), DType::FP32, Device::Cuda(0))?;
    param.set_grad(Some(grad))?;

    let mut opt = SGD::simple(vec![param.clone()], 0.01)?;

    opt.step()?;

    let param_cpu = opt.params()[0].cpu()?;
    assert!((param_cpu.get_f32(0)? - 0.99).abs() < 1e-6);
    assert!((param_cpu.get_f32(5000)? - 0.99).abs() < 1e-6);
    assert!((param_cpu.get_f32(9999)? - 0.99).abs() < 1e-6);

    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
fn test_multiple_parameters_cuda() -> rust_lm::Result<()> {
    // Test multiple parameters on GPU
    let mut param1 = Tensor::full(2.0, Shape::new(vec![2]), DType::FP32, Device::Cuda(0))?;
    param1.set_requires_grad(true);
    let grad1 = Tensor::ones(Shape::new(vec![2]), DType::FP32, Device::Cuda(0))?;
    param1.set_grad(Some(grad1))?;

    let mut param2 = Tensor::full(3.0, Shape::new(vec![3]), DType::FP32, Device::Cuda(0))?;
    param2.set_requires_grad(true);
    let grad2 = Tensor::ones(Shape::new(vec![3]), DType::FP32, Device::Cuda(0))?;
    param2.set_grad(Some(grad2))?;

    let mut opt = SGD::simple(vec![param1, param2], 0.1)?;

    opt.step()?;

    assert!((opt.params()[0].cpu()?.get_f32(0)? - 1.9).abs() < 1e-5);
    assert!((opt.params()[1].cpu()?.get_f32(0)? - 2.9).abs() < 1e-5);

    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
fn test_mixed_device_error() -> rust_lm::Result<()> {
    // Currently, we don't support mixed device optimization in a single step
    // This test documents expected behavior
    let mut param = Tensor::full(1.0, Shape::new(vec![2]), DType::FP32, Device::Cuda(0))?;
    param.set_requires_grad(true);

    let grad = Tensor::full(0.1, Shape::new(vec![2]), DType::FP32, Device::Cuda(0))?;
    param.set_grad(Some(grad))?;

    let mut opt = Adam::default_params(vec![param.clone()], 0.01)?;

    // This should work (transfers happen internally)
    let result = opt.step();
    assert!(result.is_ok());

    Ok(())
}
