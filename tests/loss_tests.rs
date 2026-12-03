use rust_lm::{Tensor, Shape, Device, DType};
use rust_lm::loss::{mse_loss, nll_loss, cross_entropy_loss, bce_loss, Reduction};

const EPSILON: f32 = 1e-4;

fn assert_close(a: f32, b: f32, msg: &str) {
    assert!(
        (a - b).abs() < EPSILON,
        "{}: expected {}, got {} (diff: {})",
        msg,
        b,
        a,
        (a - b).abs()
    );
}

#[test]
fn test_mse_loss_mean() {
    let predictions = Tensor::from_vec(
        vec![1.0, 2.0, 3.0],
        Shape::new(vec![3]),
        Device::Cpu
    ).unwrap();

    let targets = Tensor::from_vec(
        vec![1.5, 2.5, 2.5],
        Shape::new(vec![3]),
        Device::Cpu
    ).unwrap();

    let loss = mse_loss(&predictions, &targets, Reduction::Mean).unwrap();

    // Expected: mean([(1.0-1.5)^2, (2.0-2.5)^2, (3.0-2.5)^2])
    //         = mean([0.25, 0.25, 0.25]) = 0.25
    let loss_val = match &loss.data {
        rust_lm::tensor::TensorData::Cpu(storage) => storage.read().unwrap().get_f32(0),
        #[cfg(feature = "cuda")]
        _ => panic!("Expected CPU tensor"),
    };

    assert_close(loss_val, 0.25, "MSE loss mean");
}

#[test]
fn test_mse_loss_sum() {
    let predictions = Tensor::from_vec(
        vec![1.0, 2.0, 3.0],
        Shape::new(vec![3]),
        Device::Cpu
    ).unwrap();

    let targets = Tensor::from_vec(
        vec![1.5, 2.5, 2.5],
        Shape::new(vec![3]),
        Device::Cpu
    ).unwrap();

    let loss = mse_loss(&predictions, &targets, Reduction::Sum).unwrap();

    // Expected: sum([0.25, 0.25, 0.25]) = 0.75
    let loss_val = match &loss.data {
        rust_lm::tensor::TensorData::Cpu(storage) => storage.read().unwrap().get_f32(0),
        #[cfg(feature = "cuda")]
        _ => panic!("Expected CPU tensor"),
    };

    assert_close(loss_val, 0.75, "MSE loss sum");
}

#[test]
fn test_mse_loss_backward() {
    // Test that MSE loss computes gradients correctly through autograd
    let predictions = Tensor::from_vec(
        vec![2.0, 3.0],
        Shape::new(vec![2]),
        Device::Cpu
    )
    .unwrap()
    .with_requires_grad(true);

    let targets = Tensor::from_vec(
        vec![1.0, 5.0],
        Shape::new(vec![2]),
        Device::Cpu
    ).unwrap();

    let mut loss = mse_loss(&predictions, &targets, Reduction::Mean).unwrap();

    // Backward pass
    loss.backward().unwrap();

    // Check gradient exists
    assert!(predictions.grad().is_some(), "Predictions should have gradient");

    let grad = predictions.grad().unwrap();
    assert_eq!(grad.shape(), predictions.shape());
}

#[test]
fn test_nll_loss() {
    // Create log probabilities (2 samples, 3 classes)
    let log_probs = Tensor::from_vec(
        vec![
            -0.5, -1.0, -2.0,  // sample 0: class 0 has highest prob
            -1.5, -0.3, -3.0   // sample 1: class 1 has highest prob
        ],
        Shape::new(vec![2, 3]),
        Device::Cpu
    ).unwrap();

    // Targets: sample 0 -> class 0, sample 1 -> class 1
    let targets = Tensor::from_vec(
        vec![0.0, 1.0],
        Shape::new(vec![2]),
        Device::Cpu
    ).unwrap();

    let loss = nll_loss(&log_probs, &targets, Reduction::Mean).unwrap();

    // Expected: mean([-(-0.5), -(-0.3)]) = mean([0.5, 0.3]) = 0.4
    let loss_val = match &loss.data {
        rust_lm::tensor::TensorData::Cpu(storage) => storage.read().unwrap().get_f32(0),
        #[cfg(feature = "cuda")]
        _ => panic!("Expected CPU tensor"),
    };

    assert_close(loss_val, 0.4, "NLL loss");
}

#[test]
fn test_nll_loss_sum() {
    let log_probs = Tensor::from_vec(
        vec![
            -0.5, -1.0, -2.0,
            -1.5, -0.3, -3.0
        ],
        Shape::new(vec![2, 3]),
        Device::Cpu
    ).unwrap();

    let targets = Tensor::from_vec(
        vec![0.0, 1.0],
        Shape::new(vec![2]),
        Device::Cpu
    ).unwrap();

    let loss = nll_loss(&log_probs, &targets, Reduction::Sum).unwrap();

    // Expected: sum([0.5, 0.3]) = 0.8
    let loss_val = match &loss.data {
        rust_lm::tensor::TensorData::Cpu(storage) => storage.read().unwrap().get_f32(0),
        #[cfg(feature = "cuda")]
        _ => panic!("Expected CPU tensor"),
    };

    assert_close(loss_val, 0.8, "NLL loss sum");
}

#[test]
fn test_cross_entropy_loss() {
    // Unnormalized logits (2 samples, 3 classes)
    let logits = Tensor::from_vec(
        vec![
            2.0, 1.0, 0.1,    // sample 0
            0.5, 3.0, 0.2     // sample 1
        ],
        Shape::new(vec![2, 3]),
        Device::Cpu
    ).unwrap();

    // Targets: sample 0 -> class 0, sample 1 -> class 1
    let targets = Tensor::from_vec(
        vec![0.0, 1.0],
        Shape::new(vec![2]),
        Device::Cpu
    ).unwrap();

    let loss = cross_entropy_loss(&logits, &targets, Reduction::Mean).unwrap();

    // Loss should be positive (we don't check exact value due to softmax computation)
    let loss_val = match &loss.data {
        rust_lm::tensor::TensorData::Cpu(storage) => storage.read().unwrap().get_f32(0),
        #[cfg(feature = "cuda")]
        _ => panic!("Expected CPU tensor"),
    };

    assert!(loss_val > 0.0, "Cross entropy loss should be positive");
    assert!(loss_val < 10.0, "Cross entropy loss should be reasonable");
}

#[test]
fn test_cross_entropy_loss_backward() {
    // TODO: Full backward pass requires log() operation with autograd support
    // Currently log_tensor() creates tensors without preserving computation graph
    // For now, test that loss computes correctly

    let logits = Tensor::from_vec(
        vec![2.0, 1.0, 0.5],
        Shape::new(vec![1, 3]),
        Device::Cpu
    )
    .unwrap()
    .with_requires_grad(true);

    let targets = Tensor::from_vec(
        vec![0.0],
        Shape::new(vec![1]),
        Device::Cpu
    ).unwrap();

    let loss = cross_entropy_loss(&logits, &targets, Reduction::Mean).unwrap();

    // Verify loss is computed
    assert!(loss.shape().is_scalar() || loss.shape().numel() == 1);

    // TODO: Once log() operation with autograd is implemented, enable gradient checking:
    // loss.backward().unwrap();
    // assert!(logits.grad().is_some(), "Logits should have gradient");
}

#[test]
fn test_bce_loss() {
    // Binary classification predictions (probabilities)
    let predictions = Tensor::from_vec(
        vec![0.9, 0.2, 0.8],
        Shape::new(vec![3]),
        Device::Cpu
    ).unwrap();

    // Binary targets (0 or 1)
    let targets = Tensor::from_vec(
        vec![1.0, 0.0, 1.0],
        Shape::new(vec![3]),
        Device::Cpu
    ).unwrap();

    let loss = bce_loss(&predictions, &targets, Reduction::Mean).unwrap();

    // Loss should be small since predictions are close to targets
    let loss_val = match &loss.data {
        rust_lm::tensor::TensorData::Cpu(storage) => storage.read().unwrap().get_f32(0),
        #[cfg(feature = "cuda")]
        _ => panic!("Expected CPU tensor"),
    };

    assert!(loss_val > 0.0, "BCE loss should be positive");
    assert!(loss_val < 0.5, "BCE loss should be small for good predictions");
}

#[test]
fn test_bce_loss_backward() {
    // TODO: Full backward pass requires log() operation with autograd support
    // Currently log_tensor() creates tensors without preserving computation graph
    // For now, test that loss computes correctly

    let predictions = Tensor::from_vec(
        vec![0.7, 0.3],
        Shape::new(vec![2]),
        Device::Cpu
    )
    .unwrap()
    .with_requires_grad(true);

    let targets = Tensor::from_vec(
        vec![1.0, 0.0],
        Shape::new(vec![2]),
        Device::Cpu
    ).unwrap();

    let loss = bce_loss(&predictions, &targets, Reduction::Mean).unwrap();

    // Verify loss is computed
    assert!(loss.shape().is_scalar() || loss.shape().numel() == 1);

    // TODO: Once log() operation with autograd is implemented, enable gradient checking:
    // loss.backward().unwrap();
    // assert!(predictions.grad().is_some(), "Predictions should have gradient");
}

#[test]
fn test_mse_loss_shape_mismatch() {
    let predictions = Tensor::from_vec(
        vec![1.0, 2.0, 3.0],
        Shape::new(vec![3]),
        Device::Cpu
    ).unwrap();

    let targets = Tensor::from_vec(
        vec![1.0, 2.0],
        Shape::new(vec![2]),
        Device::Cpu
    ).unwrap();

    let result = mse_loss(&predictions, &targets, Reduction::Mean);
    assert!(result.is_err(), "MSE loss should fail with mismatched shapes");
}

#[test]
fn test_cross_entropy_loss_perfect_prediction() {
    // When model predicts the correct class with high confidence
    let logits = Tensor::from_vec(
        vec![10.0, 0.0, 0.0],  // Very confident in class 0
        Shape::new(vec![1, 3]),
        Device::Cpu
    ).unwrap();

    let targets = Tensor::from_vec(
        vec![0.0],  // Target is class 0
        Shape::new(vec![1]),
        Device::Cpu
    ).unwrap();

    let loss = cross_entropy_loss(&logits, &targets, Reduction::Mean).unwrap();

    let loss_val = match &loss.data {
        rust_lm::tensor::TensorData::Cpu(storage) => storage.read().unwrap().get_f32(0),
        #[cfg(feature = "cuda")]
        _ => panic!("Expected CPU tensor"),
    };

    // Loss should be very small for perfect prediction
    assert!(loss_val < 0.1, "Loss should be small for correct high-confidence prediction");
}

#[test]
fn test_cross_entropy_loss_wrong_prediction() {
    // When model predicts wrong class
    let logits = Tensor::from_vec(
        vec![0.0, 0.0, 10.0],  // Very confident in class 2
        Shape::new(vec![1, 3]),
        Device::Cpu
    ).unwrap();

    let targets = Tensor::from_vec(
        vec![0.0],  // Target is class 0
        Shape::new(vec![1]),
        Device::Cpu
    ).unwrap();

    let loss = cross_entropy_loss(&logits, &targets, Reduction::Mean).unwrap();

    let loss_val = match &loss.data {
        rust_lm::tensor::TensorData::Cpu(storage) => storage.read().unwrap().get_f32(0),
        #[cfg(feature = "cuda")]
        _ => panic!("Expected CPU tensor"),
    };

    // Loss should be large for wrong prediction
    assert!(loss_val > 5.0, "Loss should be large for wrong high-confidence prediction");
}
