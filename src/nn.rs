//! Neural network module with layers and modules

use crate::{Tensor, Shape, Device, DType};
use crate::init::Init;
use std::collections::HashMap;

/// Base trait for neural network modules
pub trait Module {
    /// Forward pass
    fn forward(&self, input: &Tensor) -> crate::Result<Tensor>;

    /// Get all parameters
    fn parameters(&self) -> Vec<&Tensor>;

    /// Get all named parameters
    fn named_parameters(&self) -> HashMap<String, &Tensor>;

    /// Set training mode
    fn train(&mut self, mode: bool);

    /// Check if in training mode
    fn training(&self) -> bool;
}

/// Linear (fully connected) layer
pub struct Linear {
    weight: Tensor,
    bias: Option<Tensor>,
    in_features: usize,
    out_features: usize,
    training: bool,
}

impl Linear {
    /// Create a new linear layer with default Kaiming initialization
    ///
    /// # Arguments
    /// * `in_features` - Input dimension
    /// * `out_features` - Output dimension
    /// * `bias` - Whether to include a bias term
    /// * `dtype` - Data type for weights (FP32, FP16, BF16, etc.)
    /// * `device` - Device to create weights on
    ///
    /// This uses Kaiming Normal initialization for weights (good for ReLU activations)
    /// and zeros for biases.
    pub fn new(
        in_features: usize,
        out_features: usize,
        bias: bool,
        dtype: DType,
        device: Device,
    ) -> crate::Result<Self> {
        Self::new_with_init(in_features, out_features, bias, Init::KaimingNormal, dtype, device)
    }

    /// Create a new linear layer with custom initialization
    ///
    /// # Arguments
    /// * `in_features` - Input dimension
    /// * `out_features` - Output dimension
    /// * `bias` - Whether to include a bias term
    /// * `init` - Initialization method for weights
    /// * `dtype` - Data type for weights (FP32, FP16, BF16, etc.)
    /// * `device` - Device to create weights on
    ///
    /// # Example
    /// ```ignore
    /// use rust_lm::nn::Linear;
    /// use rust_lm::init::Init;
    /// use rust_lm::{Device, DType};
    ///
    /// let layer = Linear::new_with_init(784, 512, true, Init::XavierNormal, DType::FP32, Device::Cpu)?;
    /// ```
    pub fn new_with_init(
        in_features: usize,
        out_features: usize,
        bias: bool,
        init: Init,
        dtype: DType,
        device: Device,
    ) -> crate::Result<Self> {
        // Initialize weights with the specified initialization method
        let weight = init.init(
            Shape::new(vec![out_features, in_features]),
            dtype,
            device,
        )?;

        // Bias is typically initialized to zeros
        let bias = if bias {
            Some(Tensor::zeros(
                Shape::new(vec![out_features]),
                dtype,
                device,
            )?)
        } else {
            None
        };

        Ok(Linear {
            weight,
            bias,
            in_features,
            out_features,
            training: false,
        })
    }
}

impl Module for Linear {
    fn forward(&self, input: &Tensor) -> crate::Result<Tensor> {
        // Compute: output = input @ weight.T + bias
        let output = input.matmul(&self.weight.transpose(0, 1)?)?;

        if let Some(ref bias) = self.bias {
            // Add bias (with broadcasting)
            output.add(bias)
        } else {
            Ok(output)
        }
    }

    fn parameters(&self) -> Vec<&Tensor> {
        let mut params = vec![&self.weight];
        if let Some(ref bias) = self.bias {
            params.push(bias);
        }
        params
    }

    fn named_parameters(&self) -> HashMap<String, &Tensor> {
        let mut params = HashMap::new();
        params.insert("weight".to_string(), &self.weight);
        if let Some(ref bias) = self.bias {
            params.insert("bias".to_string(), bias);
        }
        params
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn training(&self) -> bool {
        self.training
    }
}

/// ReLU activation module
pub struct ReLU {
    training: bool,
}

impl ReLU {
    pub fn new() -> Self {
        ReLU { training: false }
    }
}

impl Module for ReLU {
    fn forward(&self, input: &Tensor) -> crate::Result<Tensor> {
        input.relu()
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![]
    }

    fn named_parameters(&self) -> HashMap<String, &Tensor> {
        HashMap::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn training(&self) -> bool {
        self.training
    }
}

/// GELU activation module
pub struct GELU {
    training: bool,
}

impl GELU {
    pub fn new() -> Self {
        GELU { training: false }
    }
}

impl Module for GELU {
    fn forward(&self, input: &Tensor) -> crate::Result<Tensor> {
        input.gelu()
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![]
    }

    fn named_parameters(&self) -> HashMap<String, &Tensor> {
        HashMap::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn training(&self) -> bool {
        self.training
    }
}

/// SiLU/Swish activation module
pub struct SiLU {
    training: bool,
}

impl SiLU {
    pub fn new() -> Self {
        SiLU { training: false }
    }
}

impl Module for SiLU {
    fn forward(&self, input: &Tensor) -> crate::Result<Tensor> {
        input.silu()
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![]
    }

    fn named_parameters(&self) -> HashMap<String, &Tensor> {
        HashMap::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn training(&self) -> bool {
        self.training
    }
}

/// SwiGLU activation module (Gated Linear Unit with SiLU)
/// Used in modern transformers (LLaMA, Mistral, Gemma)
///
/// SwiGLU(x) = SiLU(W_gate · x) ⊗ (W_up · x)
///
/// This requires 2 linear projections and is more expensive than regular activations,
/// but provides better performance in practice.
pub struct SwiGLU {
    w_gate: Tensor,  // Gate projection
    w_up: Tensor,    // Up projection
    in_features: usize,
    hidden_features: usize,
    training: bool,
}

impl SwiGLU {
    /// Create a new SwiGLU layer with default Kaiming initialization
    ///
    /// # Arguments
    /// * `in_features` - Input dimension
    /// * `hidden_features` - Hidden dimension (typically in_features * 8/3 for standard FFN)
    /// * `dtype` - Data type for weights (FP32, FP16, BF16, etc.)
    /// * `device` - Device to create weights on
    pub fn new(
        in_features: usize,
        hidden_features: usize,
        dtype: DType,
        device: Device,
    ) -> crate::Result<Self> {
        Self::new_with_init(in_features, hidden_features, Init::KaimingNormal, dtype, device)
    }

    /// Create a new SwiGLU layer with custom initialization
    ///
    /// # Arguments
    /// * `in_features` - Input dimension
    /// * `hidden_features` - Hidden dimension
    /// * `init` - Initialization method for weights
    /// * `dtype` - Data type for weights (FP32, FP16, BF16, etc.)
    /// * `device` - Device to create weights on
    pub fn new_with_init(
        in_features: usize,
        hidden_features: usize,
        init: Init,
        dtype: DType,
        device: Device,
    ) -> crate::Result<Self> {
        // Initialize with the specified method
        let w_gate = init.init(
            Shape::new(vec![hidden_features, in_features]),
            dtype,
            device,
        )?;

        let w_up = init.init(
            Shape::new(vec![hidden_features, in_features]),
            dtype,
            device,
        )?;

        Ok(SwiGLU {
            w_gate,
            w_up,
            in_features,
            hidden_features,
            training: false,
        })
    }
}

impl Module for SwiGLU {
    fn forward(&self, input: &Tensor) -> crate::Result<Tensor> {
        // SwiGLU(x) = SiLU(W_gate · x) ⊗ (W_up · x)

        // Gate path: SiLU(W_gate · x)
        let gate = input.matmul(&self.w_gate.transpose(0, 1)?)?;
        let gate_activated = gate.silu()?;

        // Up path: W_up · x
        let up = input.matmul(&self.w_up.transpose(0, 1)?)?;

        // Element-wise multiply (gating)
        gate_activated.mul(&up)
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![&self.w_gate, &self.w_up]
    }

    fn named_parameters(&self) -> HashMap<String, &Tensor> {
        let mut params = HashMap::new();
        params.insert("w_gate".to_string(), &self.w_gate);
        params.insert("w_up".to_string(), &self.w_up);
        params
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn training(&self) -> bool {
        self.training
    }
}

/// Softmax activation module
pub struct Softmax {
    dim: i32,
    training: bool,
}

impl Softmax {
    pub fn new(dim: i32) -> Self {
        Softmax { dim, training: false }
    }
}

impl Module for Softmax {
    fn forward(&self, input: &Tensor) -> crate::Result<Tensor> {
        input.softmax(self.dim)
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![]
    }

    fn named_parameters(&self) -> HashMap<String, &Tensor> {
        HashMap::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn training(&self) -> bool {
        self.training
    }
}

/// RMSNorm (Root Mean Square Layer Normalization)
/// Used in modern transformers (LLaMA, Mistral, DeepSeek-V3) as pre-normalization
///
/// RMSNorm(x) = x / sqrt(mean(x^2) + eps) * weight
///
/// Always upcasts to FP32 internally for numerical stability, then casts back to input dtype.
pub struct RMSNorm {
    weight: Tensor,
    normalized_shape: Vec<usize>,
    eps: f32,
    training: bool,
}

impl RMSNorm {
    /// Create a new RMSNorm layer
    ///
    /// # Arguments
    /// * `normalized_shape` - Shape of the normalized axes (typically [hidden_dim])
    /// * `eps` - Epsilon for numerical stability (default 1e-6)
    /// * `dtype` - Data type for weight parameter
    /// * `device` - Device to create weight on
    ///
    /// # Example
    /// ```ignore
    /// use rust_lm::nn::RMSNorm;
    /// use rust_lm::{Device, DType};
    ///
    /// let norm = RMSNorm::new(vec![768], 1e-6, DType::FP32, Device::Cpu)?;
    /// ```
    pub fn new(
        normalized_shape: Vec<usize>,
        eps: f32,
        dtype: DType,
        device: Device,
    ) -> crate::Result<Self> {
        // Weight is initialized to ones (no scaling by default)
        let weight = Tensor::ones(
            Shape::new(normalized_shape.clone()),
            dtype,
            device,
        )?;

        Ok(RMSNorm {
            weight,
            normalized_shape,
            eps,
            training: false,
        })
    }
}

impl Module for RMSNorm {
    fn forward(&self, input: &Tensor) -> crate::Result<Tensor> {
        // RMSNorm(x) = x / sqrt(mean(x^2) + eps) * weight

        // Store original dtype to cast back at the end
        let original_dtype = input.dtype();

        // Upcast to FP32 for stability
        let x = if original_dtype != DType::FP32 {
            input.float()?
        } else {
            input.clone()
        };

        // Compute x^2
        let x_squared = x.mul(&x)?;

        // Compute mean(x^2) over the last dimensions
        // For input shape (..., normalized_shape), we compute mean over normalized_shape axes
        let num_dims = x.shape().dims().len();
        let num_normalized_dims = self.normalized_shape.len();

        // Compute mean over the normalized dimensions
        let mut rms = x_squared;
        for i in 0..num_normalized_dims {
            let dim = (num_dims - num_normalized_dims + i) as i32;
            rms = rms.mean(Some(dim), true)?;
        }

        // Add epsilon and sqrt
        let eps_tensor = Tensor::full(
            self.eps,
            rms.shape().clone(),
            DType::FP32,
            *rms.device(),
        )?;
        let rms = rms.add(&eps_tensor)?.sqrt()?;

        // Normalize: x / rms
        let normalized = x.div(&rms)?;

        // Scale by weight
        let weight_fp32 = if self.weight.dtype() != DType::FP32 {
            self.weight.float()?
        } else {
            self.weight.clone()
        };
        let output = normalized.mul(&weight_fp32)?;

        // Cast back to original dtype
        if original_dtype != DType::FP32 {
            match original_dtype {
                DType::FP16 => output.half(),
                DType::BF16 => output.bfloat16(),
                _ => Ok(output), // For other types, keep as FP32
            }
        } else {
            Ok(output)
        }
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![&self.weight]
    }

    fn named_parameters(&self) -> HashMap<String, &Tensor> {
        let mut params = HashMap::new();
        params.insert("weight".to_string(), &self.weight);
        params
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn training(&self) -> bool {
        self.training
    }
}

/// Embedding layer
/// Maps token IDs to dense vectors
pub struct Embedding {
    weight: Tensor,  // (vocab_size, embedding_dim)
    vocab_size: usize,
    embedding_dim: usize,
    training: bool,
}

impl Embedding {
    /// Create a new embedding layer
    ///
    /// # Arguments
    /// * `vocab_size` - Size of vocabulary (number of unique tokens)
    /// * `embedding_dim` - Dimension of embedding vectors
    /// * `dtype` - Data type for embeddings
    /// * `device` - Device to create embeddings on
    ///
    /// Weights are initialized with N(0, 1) (standard normal distribution)
    pub fn new(
        vocab_size: usize,
        embedding_dim: usize,
        dtype: DType,
        device: Device,
    ) -> crate::Result<Self> {
        // Initialize embeddings with standard normal distribution N(0, 1)
        use crate::init::Init;
        let weight = Init::Normal { mean: 0.0, std: 1.0 }.init(
            Shape::new(vec![vocab_size, embedding_dim]),
            dtype,
            device,
        )?;

        Ok(Embedding {
            weight,
            vocab_size,
            embedding_dim,
            training: false,
        })
    }

    /// Forward pass: look up embeddings for input token IDs
    ///
    /// # Arguments
    /// * `input` - Tensor of token IDs with shape (..., seq_len) containing integer indices
    ///
    /// # Returns
    /// Tensor of shape (..., seq_len, embedding_dim) with embeddings for each token
    ///
    /// Note: Input tensor should contain integer values in range [0, vocab_size)
    /// The current implementation extracts indices as f32 and casts to usize.
    pub fn forward_impl(&self, input: &Tensor) -> crate::Result<Tensor> {
        // Input shape: (..., seq_len)
        // Output shape: (..., seq_len, embedding_dim)

        let input_shape = input.shape().dims();
        let batch_dims = &input_shape[..input_shape.len()];
        let seq_len = *batch_dims.last().unwrap();

        // Flatten input to 1D to get all indices
        let flat_input = input.view(&[-1])?;
        let num_indices = flat_input.shape().numel();

        // Extract indices from the tensor
        // For now, we'll use gather operation along dimension 0
        // Create index tensor by converting input to i64
        let indices = flat_input; // Already contains the indices

        // Use index_select to gather embeddings
        // weight shape: (vocab_size, embedding_dim)
        // indices shape: (num_indices,)
        // result shape: (num_indices, embedding_dim)
        let embeddings = self.weight.index_select(0, &indices)?;

        // Reshape to (..., seq_len, embedding_dim)
        let mut output_shape = batch_dims.to_vec();
        output_shape.push(self.embedding_dim);
        let result = embeddings.view(&output_shape.iter().map(|&d| d as i32).collect::<Vec<_>>())?;

        Ok(result)
    }
}

impl Module for Embedding {
    fn forward(&self, input: &Tensor) -> crate::Result<Tensor> {
        self.forward_impl(input)
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![&self.weight]
    }

    fn named_parameters(&self) -> HashMap<String, &Tensor> {
        let mut params = HashMap::new();
        params.insert("weight".to_string(), &self.weight);
        params
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn training(&self) -> bool {
        self.training
    }
}

/// Sequential container for modules
pub struct Sequential {
    modules: Vec<Box<dyn Module>>,
    training: bool,
}

impl Sequential {
    pub fn new() -> Self {
        Sequential {
            modules: vec![],
            training: false,
        }
    }

    pub fn add<M: Module + 'static>(mut self, module: M) -> Self {
        self.modules.push(Box::new(module));
        self
    }
}

impl Module for Sequential {
    fn forward(&self, input: &Tensor) -> crate::Result<Tensor> {
        let mut output = input.clone();
        for module in &self.modules {
            output = module.forward(&output)?;
        }
        Ok(output)
    }

    fn parameters(&self) -> Vec<&Tensor> {
        self.modules
            .iter()
            .flat_map(|m| m.parameters())
            .collect()
    }

    fn named_parameters(&self) -> HashMap<String, &Tensor> {
        let mut params = HashMap::new();
        for (i, module) in self.modules.iter().enumerate() {
            for (name, param) in module.named_parameters() {
                params.insert(format!("{}.{}", i, name), param);
            }
        }
        params
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        for module in &mut self.modules {
            module.train(mode);
        }
    }

    fn training(&self) -> bool {
        self.training
    }
}