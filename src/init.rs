//! Weight initialization methods for neural networks
//!
//! Implements common initialization strategies including Xavier/Glorot and Kaiming/He.

use crate::{Tensor, Shape, Device, DType, Result};
use rand::Rng;
use rand_distr::{Distribution, Uniform, Normal};

/// Initialization method for neural network parameters
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Init {
    /// Xavier/Glorot uniform initialization
    /// Uniform distribution: U(-sqrt(6/(fan_in + fan_out)), sqrt(6/(fan_in + fan_out)))
    /// Good for: Sigmoid, Tanh activations
    XavierUniform,

    /// Xavier/Glorot normal initialization
    /// Normal distribution: N(0, sqrt(2/(fan_in + fan_out)))
    /// Good for: Sigmoid, Tanh activations
    XavierNormal,

    /// Kaiming/He uniform initialization
    /// Uniform distribution: U(-sqrt(6/fan_in), sqrt(6/fan_in))
    /// Good for: ReLU, LeakyReLU activations
    KaimingUniform,

    /// Kaiming/He normal initialization
    /// Normal distribution: N(0, sqrt(2/fan_in))
    /// Good for: ReLU, LeakyReLU activations (most common for modern networks)
    KaimingNormal,

    /// Constant initialization (all values same)
    Constant(f32),

    /// Zeros initialization
    Zeros,

    /// Ones initialization
    Ones,

    /// Uniform random initialization
    Uniform { low: f32, high: f32 },

    /// Normal/Gaussian random initialization
    Normal { mean: f32, std: f32 },
}

impl Default for Init {
    fn default() -> Self {
        // Default to Kaiming Normal (most common for ReLU networks)
        Init::KaimingNormal
    }
}

/// Calculate fan_in and fan_out for a weight tensor
///
/// For 2D tensors (Linear layers): [out_features, in_features]
/// - fan_in = in_features
/// - fan_out = out_features
///
/// For 4D tensors (Conv layers): [out_channels, in_channels, kernel_h, kernel_w]
/// - fan_in = in_channels * kernel_h * kernel_w
/// - fan_out = out_channels * kernel_h * kernel_w
fn calculate_fan(shape: &Shape) -> (usize, usize) {
    let dims = shape.dims();

    match dims.len() {
        1 => {
            // 1D tensor: both fan_in and fan_out are the size
            let fan = dims[0];
            (fan, fan)
        }
        2 => {
            // 2D tensor (Linear layer): [out_features, in_features]
            let fan_out = dims[0];
            let fan_in = dims[1];
            (fan_in, fan_out)
        }
        3 | 4 => {
            // Conv layer: [out_channels, in_channels, ...]
            let out_channels = dims[0];
            let in_channels = dims[1];
            let receptive_field_size: usize = dims[2..].iter().product();

            let fan_in = in_channels * receptive_field_size;
            let fan_out = out_channels * receptive_field_size;
            (fan_in, fan_out)
        }
        _ => {
            // For other cases, use total size
            let numel = shape.numel();
            (numel, numel)
        }
    }
}

impl Init {
    /// Initialize a tensor according to the initialization method
    ///
    /// # Arguments
    /// * `shape` - Shape of the tensor to initialize
    /// * `dtype` - Data type of the tensor
    /// * `device` - Device to create the tensor on
    ///
    /// # Example
    /// ```ignore
    /// use rust_lm::{Shape, Device, DType};
    /// use rust_lm::init::Init;
    ///
    /// // Create a weight tensor with Kaiming initialization for ReLU
    /// let weights = Init::KaimingNormal.init(
    ///     Shape::new(vec![512, 256]),
    ///     DType::FP32,
    ///     Device::Cpu
    /// )?;
    /// ```
    pub fn init(&self, shape: Shape, dtype: DType, device: Device) -> Result<Tensor> {
        match self {
            Init::XavierUniform => {
                let (fan_in, fan_out) = calculate_fan(&shape);
                let bound = (6.0 / (fan_in + fan_out) as f32).sqrt();
                Self::uniform_init(shape, -bound, bound, dtype, device)
            }

            Init::XavierNormal => {
                let (fan_in, fan_out) = calculate_fan(&shape);
                let std = (2.0 / (fan_in + fan_out) as f32).sqrt();
                Self::normal_init(shape, 0.0, std, dtype, device)
            }

            Init::KaimingUniform => {
                let (fan_in, _) = calculate_fan(&shape);
                let bound = (6.0 / fan_in as f32).sqrt();
                Self::uniform_init(shape, -bound, bound, dtype, device)
            }

            Init::KaimingNormal => {
                let (fan_in, _) = calculate_fan(&shape);
                let std = (2.0 / fan_in as f32).sqrt();
                Self::normal_init(shape, 0.0, std, dtype, device)
            }

            Init::Constant(value) => {
                Tensor::full(*value, shape, dtype, device)
            }

            Init::Zeros => {
                Tensor::zeros(shape, dtype, device)
            }

            Init::Ones => {
                Tensor::ones(shape, dtype, device)
            }

            Init::Uniform { low, high } => {
                Self::uniform_init(shape, *low, *high, dtype, device)
            }

            Init::Normal { mean, std } => {
                Self::normal_init(shape, *mean, *std, dtype, device)
            }
        }
    }

    /// Create a tensor with uniform random initialization
    fn uniform_init(
        shape: Shape,
        low: f32,
        high: f32,
        dtype: DType,
        device: Device,
    ) -> Result<Tensor> {
        let numel = shape.numel();
        let mut rng = rand::thread_rng();
        let uniform = Uniform::new(low, high);

        let data: Vec<f32> = (0..numel)
            .map(|_| uniform.sample(&mut rng))
            .collect();

        Tensor::from_vec(data, shape, device)?.to_dtype(dtype)
    }

    /// Create a tensor with normal/Gaussian random initialization
    fn normal_init(
        shape: Shape,
        mean: f32,
        std: f32,
        dtype: DType,
        device: Device,
    ) -> Result<Tensor> {
        let numel = shape.numel();
        let mut rng = rand::thread_rng();
        let normal = Normal::new(mean, std).unwrap();

        let data: Vec<f32> = (0..numel)
            .map(|_| normal.sample(&mut rng))
            .collect();

        Tensor::from_vec(data, shape, device)?.to_dtype(dtype)
    }
}

/// Helper trait for tensors to support initialization
pub trait InitExt {
    /// Initialize tensor in-place with the given initialization method
    fn init_(&mut self, init: Init) -> Result<()>;

    /// Create a new initialized tensor
    fn init_with(shape: Shape, init: Init, dtype: DType, device: Device) -> Result<Tensor>;
}

impl InitExt for Tensor {
    fn init_(&mut self, init: Init) -> Result<()> {
        let new_tensor = init.init(self.shape().clone(), self.dtype(), *self.device())?;

        // Replace data
        self.data = new_tensor.data;

        Ok(())
    }

    fn init_with(shape: Shape, init: Init, dtype: DType, device: Device) -> Result<Tensor> {
        init.init(shape, dtype, device)
    }
}

/// Create a random uniform tensor
///
/// # Example
/// ```ignore
/// use rust_lm::{Shape, Device, DType};
/// use rust_lm::init::randn;
///
/// let tensor = randn(Shape::new(vec![3, 3]), DType::FP32, Device::Cpu)?;
/// ```
pub fn randn(shape: Shape, dtype: DType, device: Device) -> Result<Tensor> {
    Init::Normal { mean: 0.0, std: 1.0 }.init(shape, dtype, device)
}

/// Create a random uniform tensor in [0, 1)
///
/// # Example
/// ```ignore
/// use rust_lm::{Shape, Device, DType};
/// use rust_lm::init::rand;
///
/// let tensor = rand(Shape::new(vec![3, 3]), DType::FP32, Device::Cpu)?;
/// ```
pub fn rand(shape: Shape, dtype: DType, device: Device) -> Result<Tensor> {
    Init::Uniform { low: 0.0, high: 1.0 }.init(shape, dtype, device)
}

/// Create a random uniform tensor in [low, high)
pub fn uniform(shape: Shape, low: f32, high: f32, dtype: DType, device: Device) -> Result<Tensor> {
    Init::Uniform { low, high }.init(shape, dtype, device)
}

/// Create a random normal tensor with given mean and std
pub fn normal(shape: Shape, mean: f32, std: f32, dtype: DType, device: Device) -> Result<Tensor> {
    Init::Normal { mean, std }.init(shape, dtype, device)
}
