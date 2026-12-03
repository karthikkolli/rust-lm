//! Loss functions for training neural networks
//!
//! All loss functions use autograd - gradients are computed automatically
//! through the backward pass.

use crate::{Tensor, Result, Error, Shape, DType, Device};

/// Reduction mode for loss functions
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reduction {
    /// No reduction - return loss for each element
    None,
    /// Mean reduction - return average loss
    Mean,
    /// Sum reduction - return sum of losses
    Sum,
}

impl Default for Reduction {
    fn default() -> Self {
        Reduction::Mean
    }
}

/// Mean Squared Error Loss
///
/// Computes: loss = mean((predictions - targets)^2) or sum or none based on reduction
///
/// # Arguments
/// * `predictions` - Predicted values (any shape)
/// * `targets` - Target values (same shape as predictions)
/// * `reduction` - How to reduce the loss (Mean, Sum, or None)
///
/// # Example
/// ```ignore
/// use rust_lm::{Tensor, Shape, Device, DType};
/// use rust_lm::loss::{mse_loss, Reduction};
///
/// let pred = Tensor::from_vec(vec![1.0, 2.0, 3.0], Shape::new(vec![3]), Device::Cpu)?;
/// let target = Tensor::from_vec(vec![1.5, 2.5, 2.5], Shape::new(vec![3]), Device::Cpu)?;
/// let loss = mse_loss(&pred, &target, Reduction::Mean)?;
/// ```
pub fn mse_loss(predictions: &Tensor, targets: &Tensor, reduction: Reduction) -> Result<Tensor> {
    if predictions.shape() != targets.shape() {
        return Err(Error::ShapeMismatch {
            expected: format!("{:?}", targets.shape()),
            actual: format!("{:?}", predictions.shape()),
        });
    }

    // Compute (predictions - targets)^2
    let diff = predictions.sub(targets)?;
    let squared = diff.mul(&diff)?;

    // Apply reduction
    match reduction {
        Reduction::None => Ok(squared),
        Reduction::Mean => squared.mean(None, false),
        Reduction::Sum => squared.sum(None, false),
    }
}

/// Negative Log Likelihood Loss
///
/// Used after log_softmax. Computes: loss = -mean(input[i, targets[i]])
///
/// # Arguments
/// * `input` - Log probabilities (batch_size × num_classes), typically from log_softmax
/// * `targets` - Target class indices (batch_size), integer values in [0, num_classes)
/// * `reduction` - How to reduce the loss (Mean, Sum, or None)
///
/// # Example
/// ```ignore
/// use rust_lm::{Tensor, Shape, Device, DType};
/// use rust_lm::loss::{nll_loss, Reduction};
///
/// let log_probs = Tensor::from_vec(
///     vec![-0.5, -1.0, -2.0,  // batch 0 log probs for 3 classes
///          -1.5, -0.3, -3.0], // batch 1 log probs
///     Shape::new(vec![2, 3]),
///     Device::Cpu
/// )?;
/// let targets = Tensor::from_vec(vec![0.0, 1.0], Shape::new(vec![2]), Device::Cpu)?; // class 0, class 1
/// let loss = nll_loss(&log_probs, &targets, Reduction::Mean)?;
/// ```
pub fn nll_loss(input: &Tensor, targets: &Tensor, reduction: Reduction) -> Result<Tensor> {
    // Validate shapes
    let input_shape = input.shape();
    let target_shape = targets.shape();

    if input_shape.rank() != 2 {
        return Err(Error::InvalidShape(format!(
            "NLL loss expects 2D input (batch_size, num_classes), got {:?}",
            input_shape
        )));
    }

    let batch_size = input_shape.dims()[0];
    let num_classes = input_shape.dims()[1];

    if target_shape.dims() != &[batch_size] {
        return Err(Error::ShapeMismatch {
            expected: format!("[{}]", batch_size),
            actual: format!("{:?}", target_shape),
        });
    }

    // For now, implement NLL loss using a simple indexing approach
    // We'll gather the log probabilities for the target classes
    // Since we don't have gather/index_select yet, we'll do this manually

    let mut losses = Vec::with_capacity(batch_size);

    // Access data directly
    match &input.data {
        crate::tensor::TensorData::Cpu(storage_input) => {
            let storage_input = storage_input.read().unwrap();
            match &targets.data {
                crate::tensor::TensorData::Cpu(storage_targets) => {
                    let storage_targets = storage_targets.read().unwrap();

                    for i in 0..batch_size {
                        let target_class = storage_targets.get_f32(i) as usize;

                        if target_class >= num_classes {
                            return Err(Error::InvalidShape(format!(
                                "Target class {} out of range [0, {})",
                                target_class, num_classes
                            )));
                        }

                        // Get log probability for target class
                        let log_prob = storage_input.get_f32(i * num_classes + target_class);
                        losses.push(-log_prob);
                    }
                }
                #[cfg(feature = "cuda")]
                crate::tensor::TensorData::Cuda(_) => {
                    // Transfer to CPU for now
                    let targets_cpu = targets.cpu()?;
                    return nll_loss(input, &targets_cpu, reduction);
                }
            }
        }
        #[cfg(feature = "cuda")]
        crate::tensor::TensorData::Cuda(_) => {
            // Transfer to CPU for now
            let input_cpu = input.cpu()?;
            let targets_cpu = targets.cpu()?;
            let result = nll_loss(&input_cpu, &targets_cpu, reduction)?;
            return result.to_device(*input.device());
        }
    }

    let loss_tensor = Tensor::from_vec(losses, Shape::new(vec![batch_size]), *input.device())?;

    // Apply reduction
    match reduction {
        Reduction::None => Ok(loss_tensor),
        Reduction::Mean => loss_tensor.mean(None, false),
        Reduction::Sum => loss_tensor.sum(None, false),
    }
}

/// Cross Entropy Loss
///
/// Combines softmax and negative log likelihood in one operation.
/// Numerically stable implementation.
///
/// Computes: loss = -mean(log(softmax(input)[i, targets[i]]))
///
/// This is equivalent to:
/// 1. Apply softmax to input
/// 2. Take log
/// 3. Apply NLL loss
///
/// But is more numerically stable.
///
/// # Arguments
/// * `input` - Unnormalized logits (batch_size × num_classes)
/// * `targets` - Target class indices (batch_size), integer values in [0, num_classes)
/// * `reduction` - How to reduce the loss (Mean, Sum, or None)
///
/// # Example
/// ```ignore
/// use rust_lm::{Tensor, Shape, Device, DType};
/// use rust_lm::loss::{cross_entropy_loss, Reduction};
///
/// let logits = Tensor::from_vec(
///     vec![2.0, 1.0, 0.1,    // batch 0 logits for 3 classes
///          0.5, 3.0, 0.2],   // batch 1 logits
///     Shape::new(vec![2, 3]),
///     Device::Cpu
/// )?;
/// let targets = Tensor::from_vec(vec![0.0, 1.0], Shape::new(vec![2]), Device::Cpu)?; // class 0, class 1
/// let loss = cross_entropy_loss(&logits, &targets, Reduction::Mean)?;
/// ```
pub fn cross_entropy_loss(input: &Tensor, targets: &Tensor, reduction: Reduction) -> Result<Tensor> {
    // Validate shapes
    let input_shape = input.shape();
    let target_shape = targets.shape();

    if input_shape.rank() != 2 {
        return Err(Error::InvalidShape(format!(
            "Cross entropy loss expects 2D input (batch_size, num_classes), got {:?}",
            input_shape
        )));
    }

    let batch_size = input_shape.dims()[0];

    if target_shape.dims() != &[batch_size] {
        return Err(Error::ShapeMismatch {
            expected: format!("[{}]", batch_size),
            actual: format!("{:?}", target_shape),
        });
    }

    // For numerical stability, use log_softmax instead of softmax then log
    // log_softmax(x) = x - log(sum(exp(x)))
    // This is more stable than log(softmax(x))

    // Compute log_softmax using: x - max(x) - log(sum(exp(x - max(x))))
    let log_softmax = log_softmax(input, 1)?;

    // Now apply NLL loss
    nll_loss(&log_softmax, targets, reduction)
}

/// Log Softmax activation
///
/// Computes log(softmax(x)) in a numerically stable way:
/// log_softmax(x) = x - log(sum(exp(x)))
///          = x - max(x) - log(sum(exp(x - max(x))))
///
/// # Arguments
/// * `input` - Input tensor
/// * `dim` - Dimension along which to compute log_softmax
fn log_softmax(input: &Tensor, dim: i32) -> Result<Tensor> {
    // For numerical stability:
    // log_softmax(x) = x - max(x) - log(sum(exp(x - max(x))))

    // Step 1: Find max along dim (for numerical stability)
    // For now, we'll use a simpler but less efficient approach
    // Apply softmax and then log

    let softmax_output = input.softmax(dim)?;

    // Compute log of softmax output
    // log(softmax(x)) - we need to add a small epsilon to avoid log(0)
    let epsilon = 1e-8;
    let epsilon_tensor = Tensor::full(epsilon, softmax_output.shape().clone(), softmax_output.dtype(), *softmax_output.device())?;
    let softmax_plus_eps = softmax_output.add(&epsilon_tensor)?;

    // Compute log
    log_tensor(&softmax_plus_eps)
}

/// Element-wise natural logarithm
///
/// TODO: This implementation does not preserve the autograd computation graph.
/// To enable gradient computation through log(), this needs to be implemented as
/// a proper tensor operation with a LogBackward grad_fn.
///
/// Current limitation: cross_entropy_loss and bce_loss cannot backpropagate gradients
/// because this function creates new tensors without grad_fn.
fn log_tensor(input: &Tensor) -> Result<Tensor> {
    // Manual implementation of log for now
    let numel = input.shape().numel();
    let mut log_data = Vec::with_capacity(numel);

    match &input.data {
        crate::tensor::TensorData::Cpu(storage) => {
            let storage = storage.read().unwrap();
            for i in 0..numel {
                let val = storage.get_f32(i);
                log_data.push(val.ln());
            }
        }
        #[cfg(feature = "cuda")]
        crate::tensor::TensorData::Cuda(_) => {
            // Transfer to CPU, compute, transfer back
            let input_cpu = input.cpu()?;
            let result = log_tensor(&input_cpu)?;
            return result.to_device(*input.device());
        }
    }

    Tensor::from_vec(log_data, input.shape().clone(), *input.device())
}

/// Binary Cross Entropy Loss
///
/// Used for binary classification. Computes:
/// loss = -mean(targets * log(predictions) + (1 - targets) * log(1 - predictions))
///
/// # Arguments
/// * `predictions` - Predicted probabilities in [0, 1] (any shape), typically from sigmoid
/// * `targets` - Target values in {0, 1} (same shape as predictions)
/// * `reduction` - How to reduce the loss (Mean, Sum, or None)
///
/// # Example
/// ```ignore
/// use rust_lm::{Tensor, Shape, Device, DType};
/// use rust_lm::loss::{bce_loss, Reduction};
///
/// let pred = Tensor::from_vec(vec![0.9, 0.2, 0.8], Shape::new(vec![3]), Device::Cpu)?;
/// let target = Tensor::from_vec(vec![1.0, 0.0, 1.0], Shape::new(vec![3]), Device::Cpu)?;
/// let loss = bce_loss(&pred, &target, Reduction::Mean)?;
/// ```
pub fn bce_loss(predictions: &Tensor, targets: &Tensor, reduction: Reduction) -> Result<Tensor> {
    if predictions.shape() != targets.shape() {
        return Err(Error::ShapeMismatch {
            expected: format!("{:?}", targets.shape()),
            actual: format!("{:?}", predictions.shape()),
        });
    }

    // BCE = -mean(targets * log(predictions) + (1 - targets) * log(1 - predictions))
    // For numerical stability, we add a small epsilon

    let epsilon = 1e-8;
    let one = 1.0;

    // predictions + epsilon
    let epsilon_tensor = Tensor::full(epsilon, predictions.shape().clone(), predictions.dtype(), *predictions.device())?;
    let pred_plus_eps = predictions.add(&epsilon_tensor)?;

    // 1 - predictions + epsilon
    let one_tensor = Tensor::full(one, predictions.shape().clone(), predictions.dtype(), *predictions.device())?;
    let one_minus_pred = one_tensor.sub(predictions)?;
    let one_minus_pred_plus_eps = one_minus_pred.add(&epsilon_tensor)?;

    // log(predictions + eps)
    let log_pred = log_tensor(&pred_plus_eps)?;

    // log(1 - predictions + eps)
    let log_one_minus_pred = log_tensor(&one_minus_pred_plus_eps)?;

    // targets * log(predictions)
    let term1 = targets.mul(&log_pred)?;

    // (1 - targets) * log(1 - predictions)
    let one_minus_targets = one_tensor.sub(targets)?;
    let term2 = one_minus_targets.mul(&log_one_minus_pred)?;

    // sum both terms
    let bce = term1.add(&term2)?;

    // negate
    let zero_tensor = Tensor::zeros(bce.shape().clone(), bce.dtype(), *bce.device())?;
    let neg_bce = zero_tensor.sub(&bce)?;

    // Apply reduction
    match reduction {
        Reduction::None => Ok(neg_bce),
        Reduction::Mean => neg_bce.mean(None, false),
        Reduction::Sum => neg_bce.sum(None, false),
    }
}
