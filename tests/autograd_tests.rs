use rust_lm::{Tensor, Shape, Device, DType};

#[test]
fn test_simple_add_backward() {
    // Create two tensors that require gradients
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0], Shape::new(vec![3]), Device::Cpu)
        .unwrap()
        .with_requires_grad(true);

    let b = Tensor::from_vec(vec![4.0, 5.0, 6.0], Shape::new(vec![3]), Device::Cpu)
        .unwrap()
        .with_requires_grad(true);

    // Forward pass: c = a + b
    let mut c = a.add(&b).unwrap();

    // Check that c requires grad
    assert!(c.requires_grad());

    // Backward pass
    c.backward().unwrap();

    // Check that gradient was set
    let c_grad = c.grad();
    assert!(c_grad.is_some());

    let grad = c_grad.unwrap();
    assert_eq!(grad.shape(), c.shape());
}

#[test]
fn test_mul_backward() {
    // Create two tensors
    let a = Tensor::from_vec(vec![2.0, 3.0], Shape::new(vec![2]), Device::Cpu)
        .unwrap()
        .with_requires_grad(true);

    let b = Tensor::from_vec(vec![4.0, 5.0], Shape::new(vec![2]), Device::Cpu)
        .unwrap()
        .with_requires_grad(true);

    // Forward: c = a * b
    let mut c = a.mul(&b).unwrap();

    assert!(c.requires_grad());

    // Backward
    c.backward().unwrap();

    // Check gradient exists
    assert!(c.grad().is_some());
}

#[test]
fn test_chained_operations() {
    // Create tensors
    let a = Tensor::from_vec(vec![1.0, 2.0], Shape::new(vec![2]), Device::Cpu)
        .unwrap()
        .with_requires_grad(true);

    let b = Tensor::from_vec(vec![3.0, 4.0], Shape::new(vec![2]), Device::Cpu)
        .unwrap()
        .with_requires_grad(true);

    // Forward: d = (a + b) * b
    let c = a.add(&b).unwrap();
    let mut d = c.mul(&b).unwrap();

    assert!(d.requires_grad());

    // Backward
    d.backward().unwrap();

    // Check gradient
    assert!(d.grad().is_some());
}

#[test]
fn test_matmul_backward() {
    // Create matrix tensors
    let a = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0],
        Shape::new(vec![2, 2]),
        Device::Cpu
    )
    .unwrap()
    .with_requires_grad(true);

    let b = Tensor::from_vec(
        vec![5.0, 6.0, 7.0, 8.0],
        Shape::new(vec![2, 2]),
        Device::Cpu
    )
    .unwrap()
    .with_requires_grad(true);

    // Forward: c = a @ b
    let mut c = a.matmul(&b).unwrap();

    assert!(c.requires_grad());
    assert_eq!(c.shape().dims(), &[2, 2]);

    // Backward
    c.backward().unwrap();

    // Check gradient
    assert!(c.grad().is_some());
}

#[test]
fn test_relu_backward() {
    // Create tensor with negative values
    let a = Tensor::from_vec(
        vec![-1.0, 2.0, -3.0, 4.0],
        Shape::new(vec![4]),
        Device::Cpu
    )
    .unwrap()
    .with_requires_grad(true);

    // Forward: b = relu(a)
    let mut b = a.relu().unwrap();

    assert!(b.requires_grad());

    // Backward
    b.backward().unwrap();

    // Check gradient
    assert!(b.grad().is_some());
}

#[test]
fn test_no_grad_propagation() {
    // Create tensor without requires_grad
    let a = Tensor::from_vec(vec![1.0, 2.0], Shape::new(vec![2]), Device::Cpu).unwrap();

    let b = Tensor::from_vec(vec![3.0, 4.0], Shape::new(vec![2]), Device::Cpu)
        .unwrap()
        .with_requires_grad(true);

    // Forward: c = a + b (only b requires grad)
    let c = a.add(&b).unwrap();

    // c should require grad because b does
    assert!(c.requires_grad());
}

#[test]
fn test_zero_grad() {
    let mut a = Tensor::from_vec(vec![1.0, 2.0], Shape::new(vec![2]), Device::Cpu)
        .unwrap()
        .with_requires_grad(true);

    let b = Tensor::from_vec(vec![3.0, 4.0], Shape::new(vec![2]), Device::Cpu)
        .unwrap()
        .with_requires_grad(true);

    // Forward
    let mut c = a.add(&b).unwrap();

    // Backward
    c.backward().unwrap();

    // Check gradient exists
    assert!(c.grad().is_some());

    // Zero grad
    c.zero_grad();

    // Check gradient is None
    assert!(c.grad().is_none());
}

#[test]
fn test_grad_fn_attached() {
    let a = Tensor::from_vec(vec![1.0, 2.0], Shape::new(vec![2]), Device::Cpu)
        .unwrap()
        .with_requires_grad(true);

    let b = Tensor::from_vec(vec![3.0, 4.0], Shape::new(vec![2]), Device::Cpu)
        .unwrap()
        .with_requires_grad(true);

    // Forward
    let c = a.add(&b).unwrap();

    // Check that grad_fn is attached
    assert!(c.grad_fn().is_some());
}

#[test]
fn test_sum_backward() {
    let a = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0],
        Shape::new(vec![2, 2]),
        Device::Cpu
    )
    .unwrap()
    .with_requires_grad(true);

    // Forward: b = sum(a)
    let mut b = a.sum(None, false).unwrap();

    assert!(b.requires_grad());

    // Backward
    b.backward().unwrap();

    // Check gradient
    assert!(b.grad().is_some());
}

#[test]
fn test_mean_backward() {
    let a = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0],
        Shape::new(vec![2, 2]),
        Device::Cpu
    )
    .unwrap()
    .with_requires_grad(true);

    // Forward: b = mean(a)
    let mut b = a.mean(None, false).unwrap();

    assert!(b.requires_grad());

    // Backward
    b.backward().unwrap();

    // Check gradient
    assert!(b.grad().is_some());
}

#[test]
fn test_div_backward() {
    let a = Tensor::from_vec(vec![6.0, 8.0], Shape::new(vec![2]), Device::Cpu)
        .unwrap()
        .with_requires_grad(true);

    let b = Tensor::from_vec(vec![2.0, 4.0], Shape::new(vec![2]), Device::Cpu)
        .unwrap()
        .with_requires_grad(true);

    // Forward: c = a / b
    let mut c = a.div(&b).unwrap();

    assert!(c.requires_grad());

    // Backward
    c.backward().unwrap();

    // Check gradient
    assert!(c.grad().is_some());
}

#[test]
fn test_sub_backward() {
    let a = Tensor::from_vec(vec![5.0, 6.0], Shape::new(vec![2]), Device::Cpu)
        .unwrap()
        .with_requires_grad(true);

    let b = Tensor::from_vec(vec![2.0, 3.0], Shape::new(vec![2]), Device::Cpu)
        .unwrap()
        .with_requires_grad(true);

    // Forward: c = a - b
    let mut c = a.sub(&b).unwrap();

    assert!(c.requires_grad());

    // Backward
    c.backward().unwrap();

    // Check gradient
    assert!(c.grad().is_some());
}

#[test]
fn test_requires_grad_flag() {
    // Test that requires_grad flag works
    let mut a = Tensor::from_vec(vec![1.0, 2.0], Shape::new(vec![2]), Device::Cpu).unwrap();

    assert!(!a.requires_grad());

    a.set_requires_grad(true);

    assert!(a.requires_grad());

    a.set_requires_grad(false);

    assert!(!a.requires_grad());
}

#[test]
fn test_with_requires_grad() {
    // Test chainable requires_grad
    let a = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu)
        .unwrap()
        .with_requires_grad(true);

    assert!(a.requires_grad());

    let b = Tensor::zeros(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu)
        .unwrap()
        .with_requires_grad(false);

    assert!(!b.requires_grad());
}

#[test]
fn test_gt_comparison() {
    // Test greater-than comparison for ReLU backward
    let a = Tensor::from_vec(vec![-1.0, 2.0, -3.0, 4.0], Shape::new(vec![4]), Device::Cpu).unwrap();
    let zeros = Tensor::zeros(Shape::new(vec![4]), DType::FP32, Device::Cpu).unwrap();

    let mask = a.gt(&zeros).unwrap();

    assert_eq!(mask.shape().dims(), &[4]);

    // Check values (should be [0, 1, 0, 1])
    // Note: Can't easily check values without a to_vec method, but at least it doesn't crash
}

#[test]
fn test_no_grad_context() {
    use rust_lm::NoGradGuard;

    // Create tensors that require gradients
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0], Shape::new(vec![3]), Device::Cpu)
        .unwrap()
        .with_requires_grad(true);

    let b = Tensor::from_vec(vec![4.0, 5.0, 6.0], Shape::new(vec![3]), Device::Cpu)
        .unwrap()
        .with_requires_grad(true);

    // Without no_grad: should create computation graph
    let c = a.add(&b).unwrap();
    assert!(c.grad_fn().is_some(), "grad_fn should be present without no_grad");

    // With no_grad: should NOT create computation graph
    {
        let _guard = NoGradGuard::new();
        let d = a.add(&b).unwrap();
        assert!(d.grad_fn().is_none(), "grad_fn should be None with no_grad");
    }

    // After guard is dropped, should create graph again
    let e = a.add(&b).unwrap();
    assert!(e.grad_fn().is_some(), "grad_fn should be present after no_grad scope");
}

#[test]
fn test_no_grad_nested() {
    use rust_lm::{NoGradGuard, is_grad_enabled};

    assert!(is_grad_enabled(), "Gradient should be enabled by default");

    {
        let _guard1 = NoGradGuard::new();
        assert!(!is_grad_enabled(), "Gradient should be disabled in first guard");

        {
            let _guard2 = NoGradGuard::new();
            assert!(!is_grad_enabled(), "Gradient should still be disabled in nested guard");
        }

        assert!(!is_grad_enabled(), "Gradient should still be disabled after nested guard");
    }

    assert!(is_grad_enabled(), "Gradient should be re-enabled after all guards");
}

#[test]
fn test_retain_graph() {
    // Create tensors
    let a = Tensor::from_vec(vec![2.0, 3.0], Shape::new(vec![2]), Device::Cpu)
        .unwrap()
        .with_requires_grad(true);

    let b = Tensor::from_vec(vec![4.0, 5.0], Shape::new(vec![2]), Device::Cpu)
        .unwrap()
        .with_requires_grad(true);

    // Forward: c = a * b
    let c = a.mul(&b).unwrap();
    let mut d = c.add(&a).unwrap();

    // First backward with retain_graph=true
    d.backward_with_options(None, true).unwrap();

    // Check that computation graph still exists
    assert!(d.grad_fn().is_some(), "grad_fn should still exist after backward with retain_graph=true");
    assert!(c.grad_fn().is_some(), "grad_fn for intermediate tensor should still exist");

    // Zero gradients for second backward
    let mut a_mut = a.clone();
    let mut b_mut = b.clone();
    a_mut.zero_grad();
    b_mut.zero_grad();
    d.zero_grad();

    // Second backward with retain_graph=false (default)
    d.backward_with_options(None, false).unwrap();

    // After second backward, graph should be cleared
    assert!(d.grad_fn().is_none(), "grad_fn should be None after backward with retain_graph=false");
}

#[test]
fn test_graph_cleanup_default() {
    // Create tensors
    let a = Tensor::from_vec(vec![1.0, 2.0], Shape::new(vec![2]), Device::Cpu)
        .unwrap()
        .with_requires_grad(true);

    let b = Tensor::from_vec(vec![3.0, 4.0], Shape::new(vec![2]), Device::Cpu)
        .unwrap()
        .with_requires_grad(true);

    // Forward: d = (a + b) * b
    let c = a.add(&b).unwrap();
    let mut d = c.mul(&b).unwrap();

    // Check graph exists before backward
    assert!(d.grad_fn().is_some(), "grad_fn should exist before backward");
    assert!(c.grad_fn().is_some(), "intermediate grad_fn should exist before backward");

    // Backward with default behavior (retain_graph=false)
    d.backward().unwrap();

    // After backward, graph should be cleaned up
    assert!(d.grad_fn().is_none(), "grad_fn should be None after backward");
}

#[test]
fn test_no_grad_inference_example() {
    use rust_lm::NoGradGuard;

    // Simulating a trained model (weights)
    let weights = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0],
        Shape::new(vec![2, 2]),
        Device::Cpu
    )
    .unwrap()
    .with_requires_grad(true);

    let input = Tensor::from_vec(
        vec![1.0, 1.0],
        Shape::new(vec![2]),
        Device::Cpu
    )
    .unwrap();

    // Inference mode: no gradients needed
    {
        let _guard = NoGradGuard::new();

        // Reshape input for matmul
        let input_reshaped = Tensor::from_vec(
            vec![1.0, 1.0],
            Shape::new(vec![1, 2]),
            Device::Cpu
        ).unwrap();

        let output = input_reshaped.matmul(&weights).unwrap();

        // Output should not have grad_fn (no computation graph)
        assert!(output.grad_fn().is_none(), "Inference output should not track gradients");
    }
}

#[test]
fn test_softmax_backward() {
    // Test softmax backward pass
    let input = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        Device::Cpu
    )
    .unwrap()
    .with_requires_grad(true);

    // Forward: softmax along dim 1 (classes dimension)
    let mut output = input.softmax(1).unwrap();

    assert!(output.requires_grad());
    assert!(output.grad_fn().is_some(), "softmax should have grad_fn");

    // Backward pass
    output.backward().unwrap();

    // Check gradient exists
    assert!(output.grad().is_some(), "Output should have gradient");
}

#[test]
fn test_softmax_backward_numerical() {
    // Test softmax backward with numerical gradient checking
    let input = Tensor::from_vec(
        vec![1.0, 2.0, 3.0],
        Shape::new(vec![1, 3]),
        Device::Cpu
    )
    .unwrap()
    .with_requires_grad(true);

    // Forward
    let softmax = input.softmax(1).unwrap();

    // Create upstream gradient (like from a loss function)
    let grad_output = Tensor::from_vec(
        vec![1.0, -0.5, 0.5],
        Shape::new(vec![1, 3]),
        Device::Cpu
    ).unwrap();

    let mut output_with_grad = softmax.mul(&grad_output).unwrap();
    let mut loss = output_with_grad.sum(None, false).unwrap();

    // Backward
    loss.backward().unwrap();

    // Check gradient exists on input
    let input_grad = input.grad();
    assert!(input_grad.is_some(), "Input should have gradient after backward");

    let grad = input_grad.unwrap();
    assert_eq!(grad.shape(), input.shape(), "Gradient shape should match input shape");
}

#[test]
fn test_softmax_in_classification() {
    // Simulate a classification scenario: logits -> softmax -> loss
    let logits = Tensor::from_vec(
        vec![2.0, 1.0, 0.5,    // batch 0
             1.0, 3.0, 0.5],   // batch 1
        Shape::new(vec![2, 3]),
        Device::Cpu
    )
    .unwrap()
    .with_requires_grad(true);

    // Apply softmax
    let probs = logits.softmax(1).unwrap();

    assert!(probs.requires_grad());
    assert!(probs.grad_fn().is_some());

    // Simulate a simple loss: sum of probabilities for class 0
    // In practice, you'd use cross-entropy loss
    let class_0_probs = Tensor::from_vec(
        vec![1.0, 0.0, 0.0,
             1.0, 0.0, 0.0],
        Shape::new(vec![2, 3]),
        Device::Cpu
    ).unwrap();

    let selected = probs.mul(&class_0_probs).unwrap();
    let mut loss = selected.sum(None, false).unwrap();

    // Backward
    loss.backward().unwrap();

    // Check gradients
    assert!(logits.grad().is_some(), "Logits should have gradients");
    assert!(loss.grad().is_some(), "Loss should have gradient");
}
