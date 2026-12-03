//! Automatic differentiation module
//!
//! Implements reverse-mode automatic differentiation (backpropagation).
//! Each operation records a gradient function that computes gradients w.r.t. inputs.
//! The backward pass traverses the computation graph in reverse topological order.

use crate::{Tensor, Result, Error, DType};
use std::sync::{Arc, RwLock};
use std::collections::{HashSet, VecDeque};
use std::cell::Cell;

// CUDA kernel FFI bindings for autograd
#[cfg(all(feature = "cuda", feature = "cutlass"))]
unsafe extern "C" {
    fn cuda_gelu_backward_f32(grad_output: *const f32, input: *const f32, grad_input: *mut f32, n: i64, stream: *mut std::ffi::c_void) -> std::os::raw::c_int;
    fn cuda_silu_backward_f32(grad_output: *const f32, input: *const f32, grad_input: *mut f32, n: i64, stream: *mut std::ffi::c_void) -> std::os::raw::c_int;
    fn cuda_elementwise_gt_f32(a: *const f32, b: *const f32, out: *mut f32, n: i64, stream: *mut std::ffi::c_void) -> std::os::raw::c_int;
}

// Thread-local storage for gradient context
thread_local! {
    static GRAD_ENABLED: Cell<bool> = Cell::new(true);
}

/// Check if gradient computation is enabled
pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(|enabled| enabled.get())
}

/// Set gradient computation state
fn set_grad_enabled(enabled: bool) {
    GRAD_ENABLED.with(|grad| grad.set(enabled));
}

/// RAII guard for disabling gradient computation
///
/// When created, disables gradient tracking. When dropped, restores the previous state.
/// This is useful for inference or evaluation where gradients are not needed.
///
/// # Example
/// ```
/// use rust_lm::{Tensor, Shape, Device, DType};
/// use rust_lm::autograd::NoGradGuard;
///
/// let a = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu).unwrap()
///     .with_requires_grad(true);
/// let b = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu).unwrap()
///     .with_requires_grad(true);
///
/// // Without no_grad: creates computation graph
/// let c = a.add(&b).unwrap();
/// assert!(c.grad_fn().is_some());
///
/// // With no_grad: no computation graph
/// {
///     let _guard = NoGradGuard::new();
///     let d = a.add(&b).unwrap();
///     assert!(d.grad_fn().is_none());
/// } // guard dropped here, gradient tracking re-enabled
/// ```
pub struct NoGradGuard {
    prev_state: bool,
}

impl NoGradGuard {
    /// Create a new no-grad guard, disabling gradient computation
    pub fn new() -> Self {
        let prev_state = is_grad_enabled();
        set_grad_enabled(false);
        NoGradGuard { prev_state }
    }
}

impl Drop for NoGradGuard {
    fn drop(&mut self) {
        set_grad_enabled(self.prev_state);
    }
}

impl Default for NoGradGuard {
    fn default() -> Self {
        Self::new()
    }
}

/// Gradient function trait
/// Each operation implements this to compute gradients w.r.t. its inputs
pub trait GradFn {
    /// Compute gradients with respect to inputs
    /// Returns a vector of gradients, one for each input (None if input doesn't require grad)
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>>;

    /// Get input tensors that need gradients (for graph traversal)
    fn inputs(&self) -> &[Tensor];
}

/// Reduce gradient to match input shape (for broadcasting)
/// When forward broadcast happens (e.g., [2, 1] -> [2, 3]), backward needs to sum gradient over broadcast dims
fn reduce_grad_for_broadcast(grad: &Tensor, input_shape: &crate::Shape) -> Result<Tensor> {
    let grad_shape = grad.shape();

    // If shapes already match, no reduction needed
    if grad_shape == input_shape {
        return Ok(grad.clone());
    }

    let grad_rank = grad_shape.rank();
    let input_rank = input_shape.rank();

    let mut result = grad.clone();

    // Case 1: Input has fewer dimensions (e.g., [3] broadcast to [2, 3])
    // Sum over leading dimensions
    if input_rank < grad_rank {
        for _ in 0..(grad_rank - input_rank) {
            result = result.sum(Some(0), false)?;
        }
    }

    // Case 2: Dimensions that are 1 in input but > 1 in grad (e.g., [2, 1] -> [2, 3])
    // Sum over those dimensions
    for i in 0..input_rank {
        let input_dim = input_shape.dims()[i];
        let current_dim = result.shape().dims()[i];

        if input_dim == 1 && current_dim > 1 {
            // Sum over this dimension and keep dim
            result = result.sum(Some(i as i32), true)?;
        }
    }

    Ok(result)
}

/// Addition backward function
/// grad_a = grad_output (sum if broadcast)
/// grad_b = grad_output (sum if broadcast)
pub struct AddBackward {
    input_a: Tensor,
    input_b: Tensor,
    needs_grad: (bool, bool),
    inputs: Vec<Tensor>,
}

impl AddBackward {
    pub fn new(input_a: Tensor, input_b: Tensor, needs_grad: (bool, bool)) -> Self {
        let inputs = vec![input_a.clone(), input_b.clone()];
        Self { input_a, input_b, needs_grad, inputs }
    }
}

impl GradFn for AddBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        let mut grads = Vec::new();

        grads.push(if self.needs_grad.0 {
            Some(reduce_grad_for_broadcast(grad_output, self.input_a.shape())?)
        } else {
            None
        });

        grads.push(if self.needs_grad.1 {
            Some(reduce_grad_for_broadcast(grad_output, self.input_b.shape())?)
        } else {
            None
        });

        Ok(grads)
    }

    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
}

/// Subtraction backward function
/// grad_a = grad_output
/// grad_b = -grad_output
pub struct SubBackward {
    input_a: Tensor,
    input_b: Tensor,
    needs_grad: (bool, bool),
    inputs: Vec<Tensor>,
}

impl SubBackward {
    pub fn new(input_a: Tensor, input_b: Tensor, needs_grad: (bool, bool)) -> Self {
        let inputs = vec![input_a.clone(), input_b.clone()];
        Self { input_a, input_b, needs_grad, inputs }
    }
}

impl GradFn for SubBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        let mut grads = Vec::new();

        grads.push(if self.needs_grad.0 {
            Some(reduce_grad_for_broadcast(grad_output, self.input_a.shape())?)
        } else {
            None
        });

        grads.push(if self.needs_grad.1 {
            // Negate grad_output for second input
            let neg_grad = grad_output.mul(&Tensor::full(-1.0, grad_output.shape().clone(), grad_output.dtype(), *grad_output.device())?)?;
            Some(reduce_grad_for_broadcast(&neg_grad, self.input_b.shape())?)
        } else {
            None
        });

        Ok(grads)
    }

    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
}

/// Multiplication backward function
/// grad_a = grad_output * b
/// grad_b = grad_output * a
pub struct MulBackward {
    input_a: Tensor,
    input_b: Tensor,
    needs_grad: (bool, bool),
    inputs: Vec<Tensor>,
}

impl MulBackward {
    pub fn new(input_a: Tensor, input_b: Tensor, needs_grad: (bool, bool)) -> Self {
        let inputs = vec![input_a.clone(), input_b.clone()];
        Self { input_a, input_b, needs_grad, inputs }
    }
}

impl GradFn for MulBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        let mut grads = Vec::new();

        grads.push(if self.needs_grad.0 {
            let grad_a = grad_output.mul(&self.input_b)?;
            Some(reduce_grad_for_broadcast(&grad_a, self.input_a.shape())?)
        } else {
            None
        });

        grads.push(if self.needs_grad.1 {
            let grad_b = grad_output.mul(&self.input_a)?;
            Some(reduce_grad_for_broadcast(&grad_b, self.input_b.shape())?)
        } else {
            None
        });

        Ok(grads)
    }

    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
}

/// Division backward function
/// grad_a = grad_output / b
/// grad_b = -grad_output * a / (b * b)
pub struct DivBackward {
    input_a: Tensor,
    input_b: Tensor,
    needs_grad: (bool, bool),
    inputs: Vec<Tensor>,
}

impl DivBackward {
    pub fn new(input_a: Tensor, input_b: Tensor, needs_grad: (bool, bool)) -> Self {
        let inputs = vec![input_a.clone(), input_b.clone()];
        Self { input_a, input_b, needs_grad, inputs }
    }
}

impl GradFn for DivBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        let mut grads = Vec::new();

        grads.push(if self.needs_grad.0 {
            let grad_a = grad_output.div(&self.input_b)?;
            Some(reduce_grad_for_broadcast(&grad_a, self.input_a.shape())?)
        } else {
            None
        });

        grads.push(if self.needs_grad.1 {
            // -grad_output * a / (b * b)
            let b_squared = self.input_b.mul(&self.input_b)?;
            let grad_a_b = grad_output.mul(&self.input_a)?;
            let grad_div = grad_a_b.div(&b_squared)?;
            let neg_one = Tensor::full(-1.0, grad_output.shape().clone(), grad_output.dtype(), *grad_output.device())?;
            let grad_b = grad_div.mul(&neg_one)?;
            Some(reduce_grad_for_broadcast(&grad_b, self.input_b.shape())?)
        } else {
            None
        });

        Ok(grads)
    }

    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
}

/// Matrix multiplication backward function
/// grad_a = grad_output @ b^T
/// grad_b = a^T @ grad_output
pub struct MatmulBackward {
    input_a: Tensor,
    input_b: Tensor,
    needs_grad: (bool, bool),
    inputs: Vec<Tensor>,
}

impl MatmulBackward {
    pub fn new(input_a: Tensor, input_b: Tensor, needs_grad: (bool, bool)) -> Self {
        let inputs = vec![input_a.clone(), input_b.clone()];
        Self { input_a, input_b, needs_grad, inputs }
    }
}

impl GradFn for MatmulBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        let mut grads = Vec::new();

        grads.push(if self.needs_grad.0 {
            // grad_a = grad_output @ b^T
            let b_t = self.input_b.transpose(-2, -1)?;
            Some(grad_output.matmul(&b_t)?)
        } else {
            None
        });

        grads.push(if self.needs_grad.1 {
            // grad_b = a^T @ grad_output
            let a_t = self.input_a.transpose(-2, -1)?;
            Some(a_t.matmul(grad_output)?)
        } else {
            None
        });

        Ok(grads)
    }

    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
}

/// ReLU backward function
/// grad = grad_output * (input > 0)
pub struct ReluBackward {
    input: Tensor,
    inputs: Vec<Tensor>,
}

impl ReluBackward {
    pub fn new(input: Tensor) -> Self {
        let inputs = vec![input.clone()];
        Self { input, inputs }
    }
}

impl GradFn for ReluBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        // grad = grad_output where input > 0, else 0
        // For now, we'll create a mask manually
        let mask = self.input.gt(&Tensor::zeros(self.input.shape().clone(), self.input.dtype(), *self.input.device())?)?;
        let grad = grad_output.mul(&mask)?;
        Ok(vec![Some(grad)])
    }

    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
}

/// GELU backward function
/// grad = grad_output * d/dx[GELU(x)]
pub struct GeluBackward {
    input: Tensor,
    inputs: Vec<Tensor>,
}

impl GeluBackward {
    pub fn new(input: Tensor) -> Self {
        let inputs = vec![input.clone()];
        Self { input, inputs }
    }
}

impl GradFn for GeluBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        // Handle CUDA
        #[cfg(feature = "cuda")]
        if matches!(self.input.device(), crate::Device::Cuda(_)) {
            let mut grad_input = Tensor::zeros(self.input.shape().clone(), self.input.dtype(), *self.input.device())?;

            let input_ptr = self.input.device_ptr()
                .ok_or_else(|| Error::BackendError("Expected CUDA tensor".into()))?;
            let grad_out_ptr = grad_output.device_ptr()
                .ok_or_else(|| Error::BackendError("Expected CUDA tensor".into()))?;
            let grad_in_ptr = grad_input.device_ptr_mut()
                .ok_or_else(|| Error::BackendError("Expected CUDA tensor".into()))?;

            let n = self.input.shape().numel() as i64;

            unsafe {
                let result = match self.input.dtype() {
                    crate::DType::FP32 => {
                        #[cfg(feature = "cutlass")]
                        {
                            
                            cuda_gelu_backward_f32(
                                grad_out_ptr as *const f32,
                                input_ptr as *const f32,
                                grad_in_ptr as *mut f32,
                                n,
                                std::ptr::null_mut(),
                            )
                        }
                        #[cfg(not(feature = "cutlass"))]
                        -1
                    }
                    _ => return Err(Error::UnsupportedOperation(
                        format!("GELU backward not implemented for {:?} on CUDA", self.input.dtype())
                    )),
                };

                if result != 0 {
                    return Err(Error::BackendError("CUDA GELU backward kernel failed".into()));
                }
            }

            return Ok(vec![Some(grad_input)]);
        }

        // CPU path
        const SQRT_2_OVER_PI: f32 = 0.7978845608;
        const COEF: f32 = 0.044715;

        let numel = self.input.shape().numel();
        let mut grad_input_data = Vec::with_capacity(numel);

        // Access storage directly
        match &self.input.data {
            crate::tensor::TensorData::Cpu(storage_self) => {
                let storage_self = storage_self.read().unwrap();
                for i in 0..numel {
                    let x = storage_self.get_f32(i);
                    let x_squared = x * x;
                    let x_cubed = x * x_squared;

                    let z = SQRT_2_OVER_PI * (x + COEF * x_cubed);
                    let tanh_z = z.tanh();
                    let sech2_z = 1.0 - tanh_z * tanh_z;
                    let dz_dx = SQRT_2_OVER_PI * (1.0 + 3.0 * COEF * x_squared);

                    let derivative = 0.5 * (1.0 + tanh_z) + 0.5 * x * sech2_z * dz_dx;
                    grad_input_data.push(derivative);
                }
            }
            #[cfg(feature = "cuda")]
            _ => return Err(Error::BackendError("Unexpected tensor type".into())),
        }

        let grad_input = Tensor::from_vec(grad_input_data, self.input.shape().clone(), *self.input.device())?;

        // Element-wise multiply with grad_output
        match &grad_output.data {
            crate::tensor::TensorData::Cpu(storage_grad) => {
                let storage_grad = storage_grad.read().unwrap();
                let mut final_grad_data = Vec::with_capacity(numel);

                match &grad_input.data {
                    crate::tensor::TensorData::Cpu(storage_grad_input) => {
                        let storage_grad_input = storage_grad_input.read().unwrap();
                        for i in 0..numel {
                            final_grad_data.push(storage_grad.get_f32(i) * storage_grad_input.get_f32(i));
                        }
                    }
                    #[cfg(feature = "cuda")]
                    _ => return Err(Error::BackendError("Expected CPU tensor".into())),
                }

                Ok(vec![Some(Tensor::from_vec(final_grad_data, self.input.shape().clone(), *self.input.device())?)])
            }
            #[cfg(feature = "cuda")]
            _ => Err(Error::BackendError("Unexpected tensor type".into())),
        }
    }

    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
}

/// SiLU/Swish backward function
/// grad = grad_output * d/dx[x * sigmoid(x)]
pub struct SiluBackward {
    input: Tensor,
    inputs: Vec<Tensor>,
}

impl SiluBackward {
    pub fn new(input: Tensor) -> Self {
        let inputs = vec![input.clone()];
        Self { input, inputs }
    }
}

impl GradFn for SiluBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        // Handle CUDA
        #[cfg(feature = "cuda")]
        if matches!(self.input.device(), crate::Device::Cuda(_)) {
            let mut grad_input = Tensor::zeros(self.input.shape().clone(), self.input.dtype(), *self.input.device())?;

            let input_ptr = self.input.device_ptr()
                .ok_or_else(|| Error::BackendError("Expected CUDA tensor".into()))?;
            let grad_out_ptr = grad_output.device_ptr()
                .ok_or_else(|| Error::BackendError("Expected CUDA tensor".into()))?;
            let grad_in_ptr = grad_input.device_ptr_mut()
                .ok_or_else(|| Error::BackendError("Expected CUDA tensor".into()))?;

            let n = self.input.shape().numel() as i64;

            unsafe {
                let result = match self.input.dtype() {
                    crate::DType::FP32 => {
                        #[cfg(feature = "cutlass")]
                        {
                            
                            cuda_silu_backward_f32(
                                grad_out_ptr as *const f32,
                                input_ptr as *const f32,
                                grad_in_ptr as *mut f32,
                                n,
                                std::ptr::null_mut(),
                            )
                        }
                        #[cfg(not(feature = "cutlass"))]
                        -1
                    }
                    _ => return Err(Error::UnsupportedOperation(
                        format!("SiLU backward not implemented for {:?} on CUDA", self.input.dtype())
                    )),
                };

                if result != 0 {
                    return Err(Error::BackendError("CUDA SiLU backward kernel failed".into()));
                }
            }

            return Ok(vec![Some(grad_input)]);
        }

        // CPU path
        let numel = self.input.shape().numel();
        let mut grad_input_data = Vec::with_capacity(numel);

        // Access storage directly
        match &self.input.data {
            crate::tensor::TensorData::Cpu(storage_self) => {
                let storage_self = storage_self.read().unwrap();
                for i in 0..numel {
                    let x = storage_self.get_f32(i);
                    let sigmoid = 1.0 / (1.0 + (-x).exp());
                    let derivative = sigmoid * (1.0 + x * (1.0 - sigmoid));
                    grad_input_data.push(derivative);
                }
            }
            #[cfg(feature = "cuda")]
            _ => return Err(Error::BackendError("Unexpected tensor type".into())),
        }

        let grad_input = Tensor::from_vec(grad_input_data, self.input.shape().clone(), *self.input.device())?;

        // Element-wise multiply with grad_output
        match &grad_output.data {
            crate::tensor::TensorData::Cpu(storage_grad) => {
                let storage_grad = storage_grad.read().unwrap();
                let mut final_grad_data = Vec::with_capacity(numel);

                match &grad_input.data {
                    crate::tensor::TensorData::Cpu(storage_grad_input) => {
                        let storage_grad_input = storage_grad_input.read().unwrap();
                        for i in 0..numel {
                            final_grad_data.push(storage_grad.get_f32(i) * storage_grad_input.get_f32(i));
                        }
                    }
                    #[cfg(feature = "cuda")]
                    _ => return Err(Error::BackendError("Expected CPU tensor".into())),
                }

                Ok(vec![Some(Tensor::from_vec(final_grad_data, self.input.shape().clone(), *self.input.device())?)])
            }
            #[cfg(feature = "cuda")]
            _ => Err(Error::BackendError("Unexpected tensor type".into())),
        }
    }

    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
}

/// Sqrt backward function
/// Computes gradient for element-wise square root
/// d/dx sqrt(x) = 1 / (2 * sqrt(x))
pub struct SqrtBackward {
    input: Tensor,
    output: Tensor,  // sqrt(input), saved for efficiency
    inputs: Vec<Tensor>,
}

impl SqrtBackward {
    pub fn new(input: Tensor, output: Tensor) -> Self {
        let inputs = vec![input.clone()];
        Self { input, output, inputs }
    }
}

impl GradFn for SqrtBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        // d/dx sqrt(x) = 1 / (2 * sqrt(x)) = 0.5 / sqrt(x)
        // We already have sqrt(x) as self.output, so: grad = grad_output / (2 * output)

        let two = Tensor::full(
            2.0,
            self.output.shape().clone(),
            self.output.dtype(),
            *self.output.device(),
        )?;

        let denominator = self.output.mul(&two)?;
        let grad = grad_output.div(&denominator)?;

        Ok(vec![Some(grad)])
    }

    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
}

/// Sum reduction backward function
/// Broadcasts gradient back to original shape
pub struct SumBackward {
    input: Tensor,
    input_shape: crate::Shape,
    dim: Option<i32>,
    keepdim: bool,
    inputs: Vec<Tensor>,
}

impl SumBackward {
    pub fn new(input: Tensor, dim: Option<i32>, keepdim: bool) -> Self {
        let input_shape = input.shape().clone();
        let inputs = vec![input.clone()];
        Self { input, input_shape, dim, keepdim, inputs }
    }
}

impl GradFn for SumBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        // Broadcast grad_output back to input_shape
        let grad = if self.dim.is_none() {
            // Sum over all dims: broadcast scalar to full shape
            // grad_output should be a scalar (shape [] or [1])
            // Get the scalar value
            let scalar_val = if grad_output.shape().is_scalar() || grad_output.shape().numel() == 1 {
                // Access the single value
                match &grad_output.data {
                    crate::tensor::TensorData::Cpu(storage) => storage.read().unwrap().get_f32(0),
                    #[cfg(feature = "cuda")]
                    crate::tensor::TensorData::Cuda(storage) => {
                        // Transfer to CPU to get value
                        storage.read().unwrap().to_host_vec()?[0]
                    }
                }
            } else {
                return Err(Error::InvalidShape(format!(
                    "Expected scalar gradient for sum, got shape {:?}",
                    grad_output.shape()
                )));
            };

            // Create tensor filled with the scalar value
            Tensor::full(scalar_val, self.input_shape.clone(), grad_output.dtype(), *grad_output.device())?
        } else {
            // Sum over specific dim: need to expand that dimension
            // TODO: Implement proper unsqueeze and expand
            grad_output.clone()
        };

        Ok(vec![Some(grad)])
    }

    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
}

/// Mean reduction backward function
/// Broadcasts gradient back to original shape and divides by number of elements
pub struct MeanBackward {
    input: Tensor,
    input_shape: crate::Shape,
    dim: Option<i32>,
    keepdim: bool,
    inputs: Vec<Tensor>,
}

impl MeanBackward {
    pub fn new(input: Tensor, dim: Option<i32>, keepdim: bool) -> Self {
        let input_shape = input.shape().clone();
        let inputs = vec![input.clone()];
        Self { input, input_shape, dim, keepdim, inputs }
    }
}

impl GradFn for MeanBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        let numel = self.input_shape.numel() as f32;
        let scale = 1.0 / numel;

        let grad = if self.dim.is_none() {
            // Mean over all dims: broadcast scalar to full shape with scaling
            // Get the scalar gradient value (shape [] or [1])
            let scalar_val = if grad_output.shape().is_scalar() || grad_output.shape().numel() == 1 {
                match &grad_output.data {
                    crate::tensor::TensorData::Cpu(storage) => storage.read().unwrap().get_f32(0),
                    #[cfg(feature = "cuda")]
                    crate::tensor::TensorData::Cuda(storage) => {
                        storage.read().unwrap().to_host_vec()?[0]
                    }
                }
            } else {
                return Err(Error::InvalidShape(format!(
                    "Expected scalar gradient for mean, got shape {:?}",
                    grad_output.shape()
                )));
            };

            // Create tensor filled with scaled value
            Tensor::full(scalar_val * scale, self.input_shape.clone(), grad_output.dtype(), *grad_output.device())?
        } else {
            // Mean over specific dim: scale the gradient
            // TODO: Implement proper unsqueeze and expand
            let scaled = grad_output.mul(&Tensor::full(scale, grad_output.shape().clone(), grad_output.dtype(), *grad_output.device())?)?;
            scaled
        };

        Ok(vec![Some(grad)])
    }

    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
}

/// Transpose backward function
/// grad_input = transpose(grad_output, dim0, dim1)
pub struct TransposeBackward {
    input: Tensor,
    dim0: i32,
    dim1: i32,
    inputs: Vec<Tensor>,
}

impl TransposeBackward {
    pub fn new(input: Tensor, dim0: i32, dim1: i32) -> Self {
        let inputs = vec![input.clone()];
        Self { input, dim0, dim1, inputs }
    }
}

impl GradFn for TransposeBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        // Gradient is just transposed back with the same dimensions
        let grad_input = grad_output.transpose(self.dim0, self.dim1)?;
        Ok(vec![Some(grad_input)])
    }

    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
}

/// Reshape backward function
/// grad_input = reshape(grad_output, input_shape)
pub struct ReshapeBackward {
    input: Tensor,
    input_shape: crate::Shape,
    inputs: Vec<Tensor>,
}

impl ReshapeBackward {
    pub fn new(input: Tensor) -> Self {
        let input_shape = input.shape().clone();
        let inputs = vec![input.clone()];
        Self { input, input_shape, inputs }
    }
}

impl GradFn for ReshapeBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        // Gradient is just reshaped back to input shape
        let grad_input = grad_output.reshape(self.input_shape.clone())?;
        Ok(vec![Some(grad_input)])
    }

    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
}

/// Unsqueeze backward function
/// grad_input = squeeze(grad_output, dim)
pub struct UnsqueezeBackward {
    input: Tensor,
    dim: i32,
    inputs: Vec<Tensor>,
}

impl UnsqueezeBackward {
    pub fn new(input: Tensor, dim: i32) -> Self {
        let inputs = vec![input.clone()];
        Self { input, dim, inputs }
    }
}

impl GradFn for UnsqueezeBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        // Gradient is squeezed back (removing the added dimension)
        let grad_input = grad_output.squeeze(Some(self.dim))?;
        Ok(vec![Some(grad_input)])
    }

    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
}

/// Squeeze backward function
/// grad_input = unsqueeze(grad_output, dim) or reshape to original shape
pub struct SqueezeBackward {
    input: Tensor,
    dim: Option<i32>,
    input_shape: crate::Shape,
    inputs: Vec<Tensor>,
}

impl SqueezeBackward {
    pub fn new(input: Tensor, dim: Option<i32>) -> Self {
        let input_shape = input.shape().clone();
        let inputs = vec![input.clone()];
        Self { input, dim, input_shape, inputs }
    }
}

impl GradFn for SqueezeBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        // Gradient is unsqueezed back or reshaped to original shape
        let grad_input = match self.dim {
            Some(d) => grad_output.unsqueeze(d)?,
            None => grad_output.reshape(self.input_shape.clone())?,
        };
        Ok(vec![Some(grad_input)])
    }

    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
}

/// Flatten backward function
/// grad_input = reshape(grad_output, input_shape)
pub struct FlattenBackward {
    input: Tensor,
    start_dim: i32,
    end_dim: i32,
    input_shape: crate::Shape,
    inputs: Vec<Tensor>,
}

impl FlattenBackward {
    pub fn new(input: Tensor, start_dim: i32, end_dim: i32) -> Self {
        let input_shape = input.shape().clone();
        let inputs = vec![input.clone()];
        Self { input, start_dim, end_dim, input_shape, inputs }
    }
}

impl GradFn for FlattenBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        // Gradient is reshaped back to input shape
        let grad_input = grad_output.reshape(self.input_shape.clone())?;
        Ok(vec![Some(grad_input)])
    }

    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
}

/// View backward function
/// grad_input = reshape(grad_output, input_shape)
pub struct ViewBackward {
    input: Tensor,
    input_shape: crate::Shape,
    inputs: Vec<Tensor>,
}

impl ViewBackward {
    pub fn new(input: Tensor) -> Self {
        let input_shape = input.shape().clone();
        let inputs = vec![input.clone()];
        Self { input, input_shape, inputs }
    }
}

impl GradFn for ViewBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        // Gradient is reshaped back to input shape
        let grad_input = grad_output.reshape(self.input_shape.clone())?;
        Ok(vec![Some(grad_input)])
    }

    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
}

/// Narrow backward function
/// Gradient needs to be scattered back to original shape with zeros elsewhere
pub struct NarrowBackward {
    input: Tensor,
    dim: usize,
    start: usize,
    length: usize,
    inputs: Vec<Tensor>,
}

impl NarrowBackward {
    pub fn new(input: Tensor, dim: usize, start: usize, length: usize) -> Self {
        let inputs = vec![input.clone()];
        Self { input, dim, start, length, inputs }
    }
}

impl GradFn for NarrowBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        // Create a zero tensor with the original input shape
        let mut grad_input = Tensor::zeros(
            self.input.shape().clone(),
            grad_output.dtype(),
            *grad_output.device()
        )?;

        // Calculate indices for the narrowed region
        // We need to add grad_output to the specific slice of grad_input

        // For now, use a simpler approach: create the full gradient by copying data
        // This is not the most efficient but works for autograd
        let grad_data = match &grad_input.data {
            crate::tensor::TensorData::Cpu(storage) => {
                let mut storage_write = storage.write().unwrap();

                // Get grad_output data
                #[cfg(feature = "cuda")]
                let cpu_grad_temp = if !matches!(grad_output.data, crate::tensor::TensorData::Cpu(_)) {
                    Some(grad_output.cpu()?)
                } else {
                    None
                };

                #[cfg(feature = "cuda")]
                let grad_out_ref = cpu_grad_temp.as_ref().unwrap_or(grad_output);

                #[cfg(not(feature = "cuda"))]
                let grad_out_ref = grad_output;

                let grad_out_data = match &grad_out_ref.data {
                    crate::tensor::TensorData::Cpu(s) => s.read().unwrap(),
                    #[cfg(feature = "cuda")]
                    _ => unreachable!(),
                };

                // Calculate strides and copy data to the correct position
                let input_dims = self.input.shape().dims();
                let mut input_strides = vec![1; input_dims.len()];
                for i in (0..input_dims.len().saturating_sub(1)).rev() {
                    input_strides[i] = input_strides[i + 1] * input_dims[i + 1];
                }

                // Copy grad_output into the narrowed region of grad_input
                for i in 0..grad_output.shape().numel() {
                    // Calculate indices in grad_output
                    let mut idx = i;
                    let mut indices = vec![0; grad_output.shape().rank()];
                    for d in (0..grad_output.shape().rank()).rev() {
                        indices[d] = idx % grad_output.shape().dims()[d];
                        idx /= grad_output.shape().dims()[d];
                    }

                    // Adjust index for the narrowed dimension
                    indices[self.dim] += self.start;

                    // Calculate linear index in input
                    let mut input_idx = 0;
                    for d in 0..indices.len() {
                        input_idx += indices[d] * input_strides[d];
                    }

                    // Copy gradient value
                    let val = grad_out_data.get_f32(i);
                    storage_write.set_f32(input_idx, val);
                }

                drop(storage_write);
                Ok(vec![Some(grad_input)])
            }
            #[cfg(feature = "cuda")]
            crate::tensor::TensorData::Cuda(_) => {
                // For CUDA, use CPU fallback for now
                let cpu_input = self.input.cpu()?;
                let cpu_grad_out = grad_output.cpu()?;

                let narrow_back = NarrowBackward::new(cpu_input, self.dim, self.start, self.length);
                let cpu_grad = narrow_back.backward(&cpu_grad_out)?;

                if let Some(g) = &cpu_grad[0] {
                    let gpu_id = match grad_output.device() {
                        crate::Device::Cuda(id) => *id,
                        _ => 0,
                    };
                    let cuda_grad = g.cuda(gpu_id)?;
                    Ok(vec![Some(cuda_grad)])
                } else {
                    Ok(cpu_grad)
                }
            }
        }?;

        Ok(grad_data)
    }

    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
}

/// Softmax backward function
/// grad = softmax_output * (grad_output - (grad_output * softmax_output).sum(dim, keepdim=True))
pub struct SoftmaxBackward {
    input: Tensor,
    output: Tensor,  // Saved softmax output
    dim: i32,
    inputs: Vec<Tensor>,
}

impl SoftmaxBackward {
    pub fn new(input: Tensor, output: Tensor, dim: i32) -> Self {
        let inputs = vec![input.clone()];
        Self { input, output, dim, inputs }
    }
}

impl GradFn for SoftmaxBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        // grad_input = softmax_output * (grad_output - (grad_output * softmax_output).sum(dim, keepdim=True))

        // Compute element-wise product: grad_output * softmax_output
        let grad_times_output = grad_output.mul(&self.output)?;

        // Sum along the softmax dimension, keeping the dimension
        let sum_grad_times_output = grad_times_output.sum(Some(self.dim), true)?;

        // Subtract: grad_output - sum
        let grad_minus_sum = grad_output.sub(&sum_grad_times_output)?;

        // Multiply by softmax output
        let grad_input = self.output.mul(&grad_minus_sum)?;

        Ok(vec![Some(grad_input)])
    }

    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
}

/// Autograd engine for backward pass
pub struct AutogradEngine;

impl AutogradEngine {
    /// Execute backward pass starting from output tensor
    /// Traverses computation graph in reverse topological order
    /// Accumulates gradients in each tensor's .grad field
    ///
    /// # Arguments
    /// * `output` - The output tensor to compute gradients from
    /// * `grad_output` - Optional gradient of the output (defaults to ones)
    /// * `retain_graph` - If false (default), clears the computation graph after backward
    pub fn backward(output: &mut Tensor, grad_output: Option<Tensor>, retain_graph: bool) -> Result<()> {
        if !output.requires_grad() {
            return Ok(());
        }

        // Initialize gradient for output
        let grad = grad_output.unwrap_or_else(|| {
            Tensor::ones(output.shape().clone(), output.dtype(), *output.device())
                .expect("Failed to create ones tensor for gradient")
        });

        // Set gradient for output
        output.set_grad(Some(grad.clone()))?;

        // Traverse computation graph using BFS/DFS
        let mut queue = VecDeque::new();
        queue.push_back(output.clone());

        let mut visited = HashSet::new();
        let mut all_tensors = Vec::new(); // Track all tensors for graph cleanup

        while let Some(tensor) = queue.pop_front() {
            // Skip if already visited
            let tensor_id = Self::tensor_id(&tensor);
            if visited.contains(&tensor_id) {
                continue;
            }
            visited.insert(tensor_id);

            // Track tensor for potential cleanup
            all_tensors.push(tensor.clone());

            // Get gradient for current tensor
            let current_grad = match tensor.grad() {
                Some(g) => g,
                None => continue,
            };

            // Get gradient function
            let grad_fn_opt = tensor.grad_fn.read().unwrap().clone();
            if let Some(grad_fn) = grad_fn_opt {
                // Compute gradients for inputs
                let input_grads = grad_fn.backward(&current_grad)?;

                // Get input tensors
                let inputs = grad_fn.inputs();

                // Propagate gradients to inputs
                for (input_tensor, grad_opt) in inputs.iter().zip(input_grads.iter()) {
                    if let Some(grad) = grad_opt {
                        // Only propagate if input requires gradients
                        if input_tensor.requires_grad() {
                            // Clone tensor and accumulate gradient
                            // Clones share the same ID (like Candle), so visited tracking
                            // ensures we only process each logical tensor once
                            let mut input_mut = input_tensor.clone();
                            input_mut.accumulate_grad(grad.clone())?;

                            // Add to queue for further backward propagation
                            queue.push_back(input_mut);
                        }
                    }
                }
            }
        }

        // Clean up computation graph if not retaining
        if !retain_graph {
            for tensor in all_tensors {
                *tensor.grad_fn.write().unwrap() = None;
            }
        }

        Ok(())
    }

    /// Get the tensor's ID for tracking in the visited set
    fn tensor_id(tensor: &Tensor) -> u64 {
        // Use the tensor's ID field
        // Clones share the same ID, so we only process each logical tensor once
        tensor.id
    }
}

/// Extension methods for Tensor to support autograd
impl Tensor {
    /// Compute gradients via backpropagation
    /// By default, clears the computation graph after backward
    pub fn backward(&mut self) -> Result<()> {
        AutogradEngine::backward(self, None, false)
    }

    /// Compute gradients with a specific gradient output
    pub fn backward_with_grad(&mut self, grad_output: Tensor) -> Result<()> {
        AutogradEngine::backward(self, Some(grad_output), false)
    }

    /// Compute gradients with options for retain_graph
    ///
    /// # Arguments
    /// * `grad_output` - Optional gradient of the output (defaults to ones)
    /// * `retain_graph` - If true, keeps the computation graph for multiple backward passes
    ///
    /// # Example
    /// ```
    /// use rust_lm::{Tensor, Shape, Device, DType};
    ///
    /// let a = Tensor::ones(Shape::new(vec![2, 2]), DType::FP32, Device::Cpu).unwrap()
    ///     .with_requires_grad(true);
    /// let mut b = a.mul(&a).unwrap();
    ///
    /// // First backward pass
    /// b.backward_with_options(None, true).unwrap(); // retain_graph=true
    ///
    /// // Can call backward again
    /// b.backward_with_options(None, false).unwrap(); // retain_graph=false
    /// ```
    pub fn backward_with_options(&mut self, grad_output: Option<Tensor>, retain_graph: bool) -> Result<()> {
        AutogradEngine::backward(self, grad_output, retain_graph)
    }

    /// Get the gradient tensor (if any)
    pub fn grad(&self) -> Option<Tensor> {
        self.grad.read().unwrap().clone()
    }

    /// Set the gradient tensor
    pub fn set_grad(&mut self, grad: Option<Tensor>) -> Result<()> {
        *self.grad.write().unwrap() = grad;
        Ok(())
    }

    /// Accumulate gradient (add to existing gradient)
    pub fn accumulate_grad(&mut self, new_grad: Tensor) -> Result<()> {
        // Ensure new gradient is on the same device as this tensor
        let new_grad = if new_grad.device() != self.device() {
            new_grad.to_device(*self.device())?
        } else {
            new_grad
        };

        let mut grad_mut = self.grad.write().unwrap();
        if let Some(ref mut existing_grad) = *grad_mut {
            // Also ensure existing gradient is on the same device
            // This handles the case where gradient was set from a different device clone
            if existing_grad.device() != self.device() {
                *existing_grad = existing_grad.to_device(*self.device())?;
            }
            // Use in-place addition to avoid allocating new tensors
            // This uses COW (Copy-On-Write) if the gradient is shared
            existing_grad.add_(&new_grad)?;
        } else {
            *grad_mut = Some(new_grad);
        }
        Ok(())
    }

    /// Zero out gradients
    pub fn zero_grad(&mut self) {
        *self.grad.write().unwrap() = None;
    }

    /// Set whether tensor requires gradient
    pub fn set_requires_grad(&mut self, requires_grad: bool) {
        self.requires_grad = requires_grad;
    }

    /// Get gradient function (if any)
    pub fn grad_fn(&self) -> Option<Arc<Box<dyn GradFn + Send + Sync>>> {
        self.grad_fn.read().unwrap().clone()
    }

    /// Set gradient function
    pub fn set_grad_fn(&mut self, grad_fn: Option<Arc<Box<dyn GradFn + Send + Sync>>>) {
        *self.grad_fn.write().unwrap() = grad_fn;
    }

    /// Create tensor with requires_grad=true
    pub fn with_requires_grad(mut self, requires_grad: bool) -> Self {
        self.requires_grad = requires_grad;
        self
    }

    /// Greater-than comparison (for ReLU backward)
    pub fn gt(&self, other: &Tensor) -> Result<Tensor> {
        if self.shape() != other.shape() {
            return Err(Error::ShapeMismatch {
                expected: format!("{:?}", self.shape()),
                actual: format!("{:?}", other.shape()),
            });
        }

        // Handle CUDA
        #[cfg(feature = "cuda")]
        if matches!(self.device(), crate::Device::Cuda(_)) {
            let mut result = Tensor::zeros(self.shape().clone(), DType::FP32, *self.device())?;

            let self_ptr = self.device_ptr()
                .ok_or_else(|| Error::BackendError("Expected CUDA tensor".into()))?;
            let other_ptr = other.device_ptr()
                .ok_or_else(|| Error::BackendError("Expected CUDA tensor".into()))?;
            let result_ptr = result.device_ptr_mut()
                .ok_or_else(|| Error::BackendError("Expected CUDA tensor".into()))?;

            let n = self.shape().numel() as i64;

            unsafe {
                let res = match self.dtype() {
                    DType::FP32 => {
                        #[cfg(feature = "cutlass")]
                        {
                            
                            cuda_elementwise_gt_f32(
                                self_ptr as *const f32,
                                other_ptr as *const f32,
                                result_ptr as *mut f32,
                                n,
                                std::ptr::null_mut(),
                            )
                        }
                        #[cfg(not(feature = "cutlass"))]
                        -1
                    }
                    _ => return Err(Error::UnsupportedOperation(
                        format!("GT not implemented for {:?} on CUDA", self.dtype())
                    )),
                };

                if res != 0 {
                    return Err(Error::BackendError("CUDA gt kernel failed".into()));
                }
            }

            return Ok(result);
        }

        // CPU path
        let numel = self.shape().numel();
        let mut result = Vec::with_capacity(numel);

        // Access storage directly
        match &self.data {
            crate::tensor::TensorData::Cpu(storage_self) => {
                let storage_self = storage_self.read().unwrap();
                match &other.data {
                    crate::tensor::TensorData::Cpu(storage_other) => {
                        let storage_other = storage_other.read().unwrap();
                        for i in 0..numel {
                            let a = storage_self.get_f32(i);
                            let b = storage_other.get_f32(i);
                            result.push(if a > b { 1.0 } else { 0.0 });
                        }
                    }
                    #[cfg(feature = "cuda")]
                    _ => return Err(Error::BackendError("Unexpected tensor type".into())),
                }
            }
            #[cfg(feature = "cuda")]
            _ => return Err(Error::BackendError("Unexpected tensor type".into())),
        }

        Tensor::from_vec(result, self.shape().clone(), *self.device())
    }
}

/// Gradient function for topk operation
pub struct TopKBackward {
    input: Tensor,
    indices: Tensor,
    dim: i32,
    inputs: Vec<Tensor>,
}

impl TopKBackward {
    pub fn new(input: Tensor, indices: Tensor, dim: i32) -> Self {
        let inputs = vec![input.clone()];
        Self { input, indices, dim, inputs }
    }
}

impl GradFn for TopKBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        // For GPU tensors, compute backward on CPU then transfer back
        let device = *grad_output.device();
        #[cfg(feature = "cuda")]
        let grad_output_cpu = if matches!(device, crate::Device::Cuda(_)) {
            grad_output.cpu()?
        } else {
            grad_output.clone()
        };
        #[cfg(not(feature = "cuda"))]
        let grad_output_cpu = grad_output.clone();

        // Create a zero tensor with the original input shape on CPU
        let mut grad_input = Tensor::zeros(
            self.input.shape().clone(),
            grad_output_cpu.dtype(),
            crate::Device::Cpu
        )?;

        // Scatter gradients back to original positions using indices
        // For topk, only the k selected elements get gradients

        let ndim = self.input.shape().rank() as i32;
        let normalized_dim = if self.dim < 0 {
            (ndim + self.dim) as usize
        } else {
            self.dim as usize
        };

        let dims = self.input.shape().dims();
        let k = grad_output_cpu.shape().dims()[normalized_dim];

        // Calculate strides for iteration
        let mut strides = vec![1; self.input.shape().rank()];
        for i in (0..self.input.shape().rank().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * dims[i + 1];
        }

        // Number of slices along the dimension
        let num_slices: usize = dims.iter().enumerate()
            .filter(|(i, _)| *i != normalized_dim)
            .map(|(_, &d)| d)
            .product();

        // Get grad_output and indices data (always from CPU tensors)
        let grad_output_data = grad_output_cpu.to_vec::<f32>()?;
        #[cfg(feature = "cuda")]
        let indices_cpu = if matches!(self.indices.device(), crate::Device::Cuda(_)) {
            self.indices.cpu()?
        } else {
            self.indices.clone()
        };
        #[cfg(not(feature = "cuda"))]
        let indices_cpu = self.indices.clone();
        let indices_data = indices_cpu.to_vec::<i64>()?;

        // For each slice, scatter gradients to the selected indices
        for slice_idx in 0..num_slices {
            // Convert slice index to multi-dimensional coordinates (excluding target dim)
            // Build a shape without the target dimension
            let dims_without_target: Vec<usize> = dims.iter().enumerate()
                .filter(|(i, _)| *i != normalized_dim)
                .map(|(_, &d)| d)
                .collect();

            // Convert slice_idx to coordinates in the reduced shape
            let mut reduced_coords = vec![0; dims_without_target.len()];
            let mut remaining = slice_idx;
            for i in (0..dims_without_target.len()).rev() {
                let stride: usize = dims_without_target.iter().skip(i + 1).product();
                if stride > 0 {
                    reduced_coords[i] = remaining / stride;
                    remaining %= stride;
                } else {
                    reduced_coords[i] = remaining;
                }
            }

            // Expand back to full coordinates by inserting placeholder for target dim
            let mut coords = Vec::new();
            let mut reduced_idx = 0;
            for i in 0..self.input.shape().rank() {
                if i == normalized_dim {
                    coords.push(0); // Placeholder, will be set below
                } else {
                    coords.push(reduced_coords[reduced_idx]);
                    reduced_idx += 1;
                }
            }

            // For each of the k selected elements in this slice
            for k_idx in 0..k {
                // Get the original index
                let flat_idx = slice_idx * k + k_idx;
                let original_idx = indices_data[flat_idx] as usize;

                // Set the coordinate along the target dimension
                coords[normalized_dim] = original_idx;

                // Convert multi-dimensional coordinates to linear index
                let linear_idx: usize = coords.iter().enumerate()
                    .map(|(i, &c)| c * strides[i])
                    .sum();

                // Add gradient at this position
                let grad_val = grad_output_data[flat_idx];
                let current_val = grad_input.get_f32(linear_idx)?;
                grad_input.set_f32(linear_idx, current_val + grad_val)?;
            }
        }

        // Transfer back to GPU if needed
        #[cfg(feature = "cuda")]
        let grad_input_final = if matches!(device, crate::Device::Cuda(_)) {
            grad_input.to_device(device)?
        } else {
            grad_input
        };
        #[cfg(not(feature = "cuda"))]
        let grad_input_final = grad_input;

        Ok(vec![Some(grad_input_final)])
    }

    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
}
/// Gradient function for gather operation
pub struct GatherBackward {
    input: Tensor,
    index: Tensor,
    dim: i32,
    inputs: Vec<Tensor>,
}

impl GatherBackward {
    pub fn new(input: Tensor, index: Tensor, dim: i32) -> Self {
        let inputs = vec![input.clone()];
        Self { input, index, dim, inputs }
    }
}

impl GradFn for GatherBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        // Create a zero tensor with the original input shape
        let mut grad_input = Tensor::zeros(
            self.input.shape().clone(),
            grad_output.dtype(),
            *grad_output.device()
        )?;

        // Scatter gradients back to original positions using indices
        let ndim = self.input.shape().rank() as i32;
        let normalized_dim = if self.dim < 0 {
            (ndim + self.dim) as usize
        } else {
            self.dim as usize
        };

        let dims = self.input.shape().dims();
        let index_shape = self.index.shape();

        // Calculate strides for input
        let mut strides = vec![1; self.input.shape().rank()];
        for i in (0..self.input.shape().rank().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * dims[i + 1];
        }

        // Get grad_output and indices data
        let grad_output_data = grad_output.to_vec::<f32>()?;
        let indices_data = self.index.to_vec::<f32>()?;

        // For each element in grad_output (which has same shape as index)
        for output_idx in 0..grad_output_data.len() {
            // Convert to multi-dimensional coordinates in index tensor
            let mut coords = vec![0; index_shape.rank()];
            let mut remaining = output_idx;

            // Compute strides for index
            let index_dims = index_shape.dims();
            let mut index_strides = vec![1; index_shape.rank()];
            for i in (0..index_shape.rank().saturating_sub(1)).rev() {
                index_strides[i] = index_strides[i + 1] * index_dims[i];
            }

            for i in 0..index_shape.rank() {
                coords[i] = remaining / index_strides[i];
                remaining %= index_strides[i];
            }

            // Get the index value at this position
            let gather_idx = indices_data[output_idx] as usize;

            // Build coordinates for grad_input tensor
            let mut input_coords = coords.clone();
            input_coords[normalized_dim] = gather_idx;

            // Convert to linear index in grad_input
            let linear_idx: usize = input_coords.iter().enumerate()
                .map(|(i, &c)| c * strides[i])
                .sum();

            // Add gradient at this position (accumulate for duplicate indices)
            let grad_val = grad_output_data[output_idx];
            let current_val = grad_input.get_f32(linear_idx)?;
            grad_input.set_f32(linear_idx, current_val + grad_val)?;
        }

        Ok(vec![Some(grad_input)])
    }

    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
}

/// Gradient function for index_select operation
pub struct IndexSelectBackward {
    input: Tensor,
    index: Tensor,
    dim: i32,
    inputs: Vec<Tensor>,
}

impl IndexSelectBackward {
    pub fn new(input: Tensor, index: Tensor, dim: i32) -> Self {
        let inputs = vec![input.clone()];
        Self { input, index, dim, inputs }
    }
}

impl GradFn for IndexSelectBackward {
    fn backward(&self, grad_output: &Tensor) -> Result<Vec<Option<Tensor>>> {
        // Create a zero tensor with the original input shape
        let mut grad_input = Tensor::zeros(
            self.input.shape().clone(),
            grad_output.dtype(),
            *grad_output.device()
        )?;

        // Scatter gradients back to selected positions
        let ndim = self.input.shape().rank() as i32;
        let normalized_dim = if self.dim < 0 {
            (ndim + self.dim) as usize
        } else {
            self.dim as usize
        };

        let dims = self.input.shape().dims();
        let output_shape = grad_output.shape();
        let output_dims = output_shape.dims();

        // Calculate strides
        let mut input_strides = vec![1; self.input.shape().rank()];
        for i in (0..self.input.shape().rank().saturating_sub(1)).rev() {
            input_strides[i] = input_strides[i + 1] * dims[i + 1];
        }

        let mut output_strides = vec![1; output_shape.rank()];
        for i in (0..output_shape.rank().saturating_sub(1)).rev() {
            output_strides[i] = output_strides[i + 1] * output_dims[i];
        }

        // Get grad_output and indices data
        let grad_output_data = grad_output.to_vec::<f32>()?;
        let indices_data = self.index.to_vec::<f32>()?;

        // For each element in grad_output
        for output_idx in 0..grad_output_data.len() {
            // Convert to coordinates in output tensor
            let mut coords = vec![0; output_shape.rank()];
            let mut remaining = output_idx;
            for i in 0..output_shape.rank() {
                coords[i] = remaining / output_strides[i];
                remaining %= output_strides[i];
            }

            // Get the selected index at dimension 'dim'
            let idx_at_dim = coords[normalized_dim];
            let select_idx = indices_data[idx_at_dim] as usize;

            // Replace coordinate at dim with selected index
            coords[normalized_dim] = select_idx;

            // Convert to linear index in grad_input
            let linear_idx: usize = coords.iter().enumerate()
                .map(|(i, &c)| c * input_strides[i])
                .sum();

            // Add gradient at this position (accumulate for duplicate indices)
            let grad_val = grad_output_data[output_idx];
            let current_val = grad_input.get_f32(linear_idx)?;
            grad_input.set_f32(linear_idx, current_val + grad_val)?;
        }

        Ok(vec![Some(grad_input)])
    }

    fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
}
