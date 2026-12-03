//! Tensor operations module

use crate::{Tensor, Backend, CpuBackend, Device};
use crate::autograd::{AddBackward, SubBackward, MulBackward, DivBackward, MatmulBackward, ReluBackward, GeluBackward, SiluBackward, SqrtBackward, SumBackward, MeanBackward, TransposeBackward, ReshapeBackward, UnsqueezeBackward, SqueezeBackward, FlattenBackward, ViewBackward, NarrowBackward, SoftmaxBackward, TopKBackward, GatherBackward, IndexSelectBackward};
use std::sync::{Arc, RwLock};

#[cfg(feature = "cuda")]
use crate::CudaBackend;

/// High-level tensor operations
impl Tensor {
    /// Add two tensors
    pub fn add(&self, other: &Tensor) -> crate::Result<Tensor> {
        // Compute result using backend
        let mut result = match self.device() {
            Device::Cpu => CpuBackend::new().add(self, other),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.add(self, other),
        }?;

        // Attach gradient function if any input requires grad and grad is enabled
        if crate::autograd::is_grad_enabled() && (self.requires_grad() || other.requires_grad()) {
            let needs_grad = (self.requires_grad(), other.requires_grad());
            let grad_fn = AddBackward::new(self.clone(), other.clone(), needs_grad);
            *result.grad_fn.write().unwrap() = Some(Arc::new(Box::new(grad_fn)));
            result.requires_grad = true;
        }

        Ok(result)
    }

    /// Subtract two tensors
    pub fn sub(&self, other: &Tensor) -> crate::Result<Tensor> {
        let mut result = match self.device() {
            Device::Cpu => CpuBackend::new().sub(self, other),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.sub(self, other),
        }?;

        if crate::autograd::is_grad_enabled() && (self.requires_grad() || other.requires_grad()) {
            let needs_grad = (self.requires_grad(), other.requires_grad());
            let grad_fn = SubBackward::new(self.clone(), other.clone(), needs_grad);
            *result.grad_fn.write().unwrap() = Some(Arc::new(Box::new(grad_fn)));
            result.requires_grad = true;
        }

        Ok(result)
    }

    /// Multiply two tensors element-wise
    pub fn mul(&self, other: &Tensor) -> crate::Result<Tensor> {
        let mut result = match self.device() {
            Device::Cpu => CpuBackend::new().mul(self, other),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.mul(self, other),
        }?;

        if crate::autograd::is_grad_enabled() && (self.requires_grad() || other.requires_grad()) {
            let needs_grad = (self.requires_grad(), other.requires_grad());
            let grad_fn = MulBackward::new(self.clone(), other.clone(), needs_grad);
            *result.grad_fn.write().unwrap() = Some(Arc::new(Box::new(grad_fn)));
            result.requires_grad = true;
        }

        Ok(result)
    }

    /// Divide two tensors element-wise
    pub fn div(&self, other: &Tensor) -> crate::Result<Tensor> {
        let mut result = match self.device() {
            Device::Cpu => CpuBackend::new().div(self, other),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.div(self, other),
        }?;

        if crate::autograd::is_grad_enabled() && (self.requires_grad() || other.requires_grad()) {
            let needs_grad = (self.requires_grad(), other.requires_grad());
            let grad_fn = DivBackward::new(self.clone(), other.clone(), needs_grad);
            *result.grad_fn.write().unwrap() = Some(Arc::new(Box::new(grad_fn)));
            result.requires_grad = true;
        }

        Ok(result)
    }

    /// Matrix multiplication
    pub fn matmul(&self, other: &Tensor) -> crate::Result<Tensor> {
        let mut result = match self.device() {
            Device::Cpu => CpuBackend::new().matmul(self, other),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.matmul(self, other),
        }?;

        if crate::autograd::is_grad_enabled() && (self.requires_grad() || other.requires_grad()) {
            let needs_grad = (self.requires_grad(), other.requires_grad());
            let grad_fn = MatmulBackward::new(self.clone(), other.clone(), needs_grad);
            *result.grad_fn.write().unwrap() = Some(Arc::new(Box::new(grad_fn)));
            result.requires_grad = true;
        }

        Ok(result)
    }

    /// ReLU activation
    pub fn relu(&self) -> crate::Result<Tensor> {
        let mut result = match self.device() {
            Device::Cpu => CpuBackend::new().relu(self),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.relu(self),
        }?;

        if crate::autograd::is_grad_enabled() && self.requires_grad() {
            let grad_fn = ReluBackward::new(self.clone());
            *result.grad_fn.write().unwrap() = Some(Arc::new(Box::new(grad_fn)));
            result.requires_grad = true;
        }

        Ok(result)
    }

    /// GELU activation (Gaussian Error Linear Unit)
    /// GELU(x) = 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
    pub fn gelu(&self) -> crate::Result<Tensor> {
        let mut result = match self.device() {
            Device::Cpu => CpuBackend::new().gelu(self),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.gelu(self),
        }?;

        if crate::autograd::is_grad_enabled() && self.requires_grad() {
            let grad_fn = GeluBackward::new(self.clone());
            *result.grad_fn.write().unwrap() = Some(Arc::new(Box::new(grad_fn)));
            result.requires_grad = true;
        }

        Ok(result)
    }

    /// SiLU/Swish activation
    /// SiLU(x) = x * sigmoid(x)
    pub fn silu(&self) -> crate::Result<Tensor> {
        let mut result = match self.device() {
            Device::Cpu => CpuBackend::new().silu(self),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.silu(self),
        }?;

        if crate::autograd::is_grad_enabled() && self.requires_grad() {
            let grad_fn = SiluBackward::new(self.clone());
            *result.grad_fn.write().unwrap() = Some(Arc::new(Box::new(grad_fn)));
            result.requires_grad = true;
        }

        Ok(result)
    }

    /// Softmax activation
    pub fn softmax(&self, dim: i32) -> crate::Result<Tensor> {
        let mut result = match self.device() {
            Device::Cpu => CpuBackend::new().softmax(self, dim),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.softmax(self, dim),
        }?;

        if crate::autograd::is_grad_enabled() && self.requires_grad() {
            let grad_fn = SoftmaxBackward::new(self.clone(), result.clone(), dim);
            *result.grad_fn.write().unwrap() = Some(Arc::new(Box::new(grad_fn)));
            result.requires_grad = true;
        }

        Ok(result)
    }

    /// Sum reduction
    pub fn sum(&self, dim: Option<i32>, keepdim: bool) -> crate::Result<Tensor> {
        let mut result = match self.device() {
            Device::Cpu => CpuBackend::new().sum(self, dim, keepdim),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.sum(self, dim, keepdim),
        }?;

        if crate::autograd::is_grad_enabled() && self.requires_grad() {
            let grad_fn = SumBackward::new(self.clone(), dim, keepdim);
            *result.grad_fn.write().unwrap() = Some(Arc::new(Box::new(grad_fn)));
            result.requires_grad = true;
        }

        Ok(result)
    }

    /// Mean reduction
    pub fn mean(&self, dim: Option<i32>, keepdim: bool) -> crate::Result<Tensor> {
        let mut result = match self.device() {
            Device::Cpu => CpuBackend::new().mean(self, dim, keepdim),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.mean(self, dim, keepdim),
        }?;

        if crate::autograd::is_grad_enabled() && self.requires_grad() {
            let grad_fn = MeanBackward::new(self.clone(), dim, keepdim);
            *result.grad_fn.write().unwrap() = Some(Arc::new(Box::new(grad_fn)));
            result.requires_grad = true;
        }

        Ok(result)
    }

    /// Transpose
    pub fn transpose(&self, dim0: i32, dim1: i32) -> crate::Result<Tensor> {
        let mut result = match self.device() {
            Device::Cpu => CpuBackend::new().transpose(self, dim0, dim1),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.transpose(self, dim0, dim1),
        }?;

        // Attach gradient function if grad is enabled
        if crate::autograd::is_grad_enabled() && self.requires_grad() {
            let grad_fn = TransposeBackward::new(self.clone(), dim0, dim1);
            *result.grad_fn.write().unwrap() = Some(Arc::new(Box::new(grad_fn)));
            result.requires_grad = true;
        }

        Ok(result)
    }

    /// Reshape
    pub fn reshape(&self, shape: crate::Shape) -> crate::Result<Tensor> {
        let mut result = match self.device() {
            Device::Cpu => CpuBackend::new().reshape(self, shape),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.reshape(self, shape),
        }?;

        // Attach gradient function if grad is enabled
        if crate::autograd::is_grad_enabled() && self.requires_grad() {
            let grad_fn = ReshapeBackward::new(self.clone());
            *result.grad_fn.write().unwrap() = Some(Arc::new(Box::new(grad_fn)));
            result.requires_grad = true;
        }

        Ok(result)
    }

    /// Add a singleton dimension at the specified position
    /// Negative dimensions are supported (e.g., -1 means last dimension)
    pub fn unsqueeze(&self, dim: i32) -> crate::Result<Tensor> {
        let ndim = self.shape().rank() as i32;
        // Allow dim in range [-ndim-1, ndim]
        let normalized_dim = if dim < 0 {
            (ndim + 1 + dim) as usize
        } else {
            dim as usize
        };

        if normalized_dim > self.shape().rank() {
            return Err(crate::Error::InvalidShape(format!(
                "Dimension {} out of range for tensor with {} dimensions",
                dim, ndim
            )));
        }

        // Create new shape with singleton dimension inserted
        let mut new_shape = self.shape().dims().to_vec();
        new_shape.insert(normalized_dim, 1);

        let mut result = self.reshape(crate::Shape::new(new_shape))?;

        // Attach gradient function if grad is enabled
        if crate::autograd::is_grad_enabled() && self.requires_grad() {
            let grad_fn = UnsqueezeBackward::new(self.clone(), dim);
            *result.grad_fn.write().unwrap() = Some(Arc::new(Box::new(grad_fn)));
            result.requires_grad = true;
        }

        Ok(result)
    }

    /// Remove singleton dimensions
    /// If dim is None, removes all singleton dimensions
    /// If dim is Some(d), removes only dimension d if it has size 1
    pub fn squeeze(&self, dim: Option<i32>) -> crate::Result<Tensor> {
        let new_shape = match dim {
            Some(d) => {
                let ndim = self.shape().rank() as i32;
                let normalized_dim = if d < 0 {
                    (ndim + d) as usize
                } else {
                    d as usize
                };

                if normalized_dim >= self.shape().rank() {
                    return Err(crate::Error::InvalidShape(format!(
                        "Dimension {} out of range for tensor with {} dimensions",
                        d, ndim
                    )));
                }

                if self.shape().dims()[normalized_dim] != 1 {
                    return Err(crate::Error::InvalidShape(format!(
                        "Cannot squeeze dimension {} with size {}",
                        d, self.shape().dims()[normalized_dim]
                    )));
                }

                let mut new_shape = self.shape().dims().to_vec();
                new_shape.remove(normalized_dim);
                new_shape
            }
            None => {
                // Remove all singleton dimensions
                self.shape()
                    .dims()
                    .iter()
                    .filter(|&&d| d != 1)
                    .copied()
                    .collect()
            }
        };

        let mut result = self.reshape(crate::Shape::new(new_shape))?;

        // Attach gradient function if grad is enabled
        if crate::autograd::is_grad_enabled() && self.requires_grad() {
            let grad_fn = SqueezeBackward::new(self.clone(), dim);
            *result.grad_fn.write().unwrap() = Some(Arc::new(Box::new(grad_fn)));
            result.requires_grad = true;
        }

        Ok(result)
    }

    /// Flatten dimensions from start_dim to end_dim (inclusive)
    /// Negative dimensions are supported
    pub fn flatten(&self, start_dim: i32, end_dim: i32) -> crate::Result<Tensor> {
        let ndim = self.shape().rank() as i32;

        let start = if start_dim < 0 {
            (ndim + start_dim) as usize
        } else {
            start_dim as usize
        };

        let end = if end_dim < 0 {
            (ndim + end_dim) as usize
        } else {
            end_dim as usize
        };

        if start > end || end >= self.shape().rank() {
            return Err(crate::Error::InvalidShape(format!(
                "Invalid flatten range [{}, {}] for tensor with {} dimensions",
                start_dim, end_dim, ndim
            )));
        }

        // Calculate flattened size
        let flatten_size: usize = self.shape().dims()[start..=end].iter().product();

        // Build new shape
        let mut new_shape = Vec::new();
        new_shape.extend_from_slice(&self.shape().dims()[..start]);
        new_shape.push(flatten_size);
        new_shape.extend_from_slice(&self.shape().dims()[end + 1..]);

        let mut result = self.reshape(crate::Shape::new(new_shape))?;

        // Attach gradient function if grad is enabled
        if crate::autograd::is_grad_enabled() && self.requires_grad() {
            let grad_fn = FlattenBackward::new(self.clone(), start_dim, end_dim);
            *result.grad_fn.write().unwrap() = Some(Arc::new(Box::new(grad_fn)));
            result.requires_grad = true;
        }

        Ok(result)
    }

    /// Reshape to a new shape with optional dimension inference
    /// Use -1 for one dimension to infer its size
    pub fn view(&self, shape: &[i32]) -> crate::Result<Tensor> {
        let total_elements = self.shape().numel();

        // Check for -1 (infer dimension)
        let infer_dim = shape.iter().position(|&d| d == -1);

        let new_shape = if let Some(infer_idx) = infer_dim {
            // Calculate inferred dimension
            let known_size: usize = shape
                .iter()
                .filter(|&&d| d != -1)
                .map(|&d| d as usize)
                .product();

            if known_size == 0 || total_elements % known_size != 0 {
                return Err(crate::Error::InvalidShape(format!(
                    "Cannot infer dimension: total elements {} not divisible by {}",
                    total_elements, known_size
                )));
            }

            let inferred_size = total_elements / known_size;
            let mut new_shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            new_shape[infer_idx] = inferred_size;
            new_shape
        } else {
            let new_shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            let new_size: usize = new_shape.iter().product();

            if new_size != total_elements {
                return Err(crate::Error::InvalidShape(format!(
                    "Shape {:?} incompatible with tensor of {} elements",
                    shape, total_elements
                )));
            }

            new_shape
        };

        let mut result = self.reshape(crate::Shape::new(new_shape))?;

        // Attach gradient function if grad is enabled
        if crate::autograd::is_grad_enabled() && self.requires_grad() {
            let grad_fn = ViewBackward::new(self.clone());
            *result.grad_fn.write().unwrap() = Some(Arc::new(Box::new(grad_fn)));
            result.requires_grad = true;
        }

        Ok(result)
    }

    /// Split tensor into chunks of specified size along a dimension
    /// Returns a vector of tensors
    pub fn split(&self, split_size: usize, dim: i32) -> crate::Result<Vec<Tensor>> {
        let ndim = self.shape().rank() as i32;
        let normalized_dim = if dim < 0 {
            (ndim + dim) as usize
        } else {
            dim as usize
        };

        if normalized_dim >= self.shape().rank() {
            return Err(crate::Error::InvalidShape(format!(
                "Dimension {} out of range for tensor with {} dimensions",
                dim, ndim
            )));
        }

        let dim_size = self.shape().dims()[normalized_dim];
        let num_chunks = (dim_size + split_size - 1) / split_size; // Ceiling division

        let mut chunks = Vec::with_capacity(num_chunks);

        for i in 0..num_chunks {
            let start = i * split_size;
            let end = std::cmp::min(start + split_size, dim_size);

            // Use narrow/slice operation
            let chunk = self.narrow(normalized_dim, start, end - start)?;
            chunks.push(chunk);
        }

        Ok(chunks)
    }

    /// Split tensor into specified number of chunks along a dimension
    /// Each chunk will have size ceil(dim_size / chunks)
    pub fn chunk(&self, chunks: usize, dim: i32) -> crate::Result<Vec<Tensor>> {
        if chunks == 0 {
            return Err(crate::Error::InvalidShape("Cannot chunk into 0 pieces".into()));
        }

        let ndim = self.shape().rank() as i32;
        let normalized_dim = if dim < 0 {
            (ndim + dim) as usize
        } else {
            dim as usize
        };

        if normalized_dim >= self.shape().rank() {
            return Err(crate::Error::InvalidShape(format!(
                "Dimension {} out of range for tensor with {} dimensions",
                dim, ndim
            )));
        }

        let dim_size = self.shape().dims()[normalized_dim];
        let chunk_size = (dim_size + chunks - 1) / chunks; // Ceiling division

        self.split(chunk_size, dim as i32)
    }

    /// Narrow operation - extract a slice along a dimension
    /// This is a helper for split/chunk
    fn narrow(&self, dim: usize, start: usize, length: usize) -> crate::Result<Tensor> {
        if dim >= self.shape().rank() {
            return Err(crate::Error::InvalidShape(format!(
                "Dimension {} out of range", dim
            )));
        }

        if start + length > self.shape().dims()[dim] {
            return Err(crate::Error::InvalidShape(format!(
                "Slice {}..{} out of range for dimension of size {}",
                start, start + length, self.shape().dims()[dim]
            )));
        }

        // Create new shape with narrowed dimension
        let mut new_shape = self.shape().dims().to_vec();
        new_shape[dim] = length;

        // Calculate offset in the original data
        let stride_at_dim = if dim < self.strides.len() {
            self.strides[dim]
        } else {
            1
        };
        let new_offset = self.offset + start * stride_at_dim;

        // Create tensor with same storage but different offset and shape
        let mut result = Tensor {
            id: crate::tensor::TENSOR_ID_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            data: self.data.clone(),
            shape: crate::Shape::new(new_shape),
            dtype: self.dtype,
            device: self.device,
            offset: new_offset,
            strides: self.strides.clone(),
            grad: Arc::new(RwLock::new(None)),
            grad_fn: Arc::new(RwLock::new(None)),
            requires_grad: false,
            version: self.version.clone(),
        };

        // Attach gradient function if grad is enabled
        if crate::autograd::is_grad_enabled() && self.requires_grad() {
            let grad_fn = NarrowBackward::new(self.clone(), dim, start, length);
            *result.grad_fn.write().unwrap() = Some(Arc::new(Box::new(grad_fn)));
            result.requires_grad = true;
        }

        Ok(result)
    }

    /// Return the k largest (or smallest) elements along a dimension
    ///
    /// # Arguments
    /// * `k` - Number of elements to select
    /// * `dim` - Dimension along which to find top-k
    /// * `largest` - If true, return largest k elements; if false, return smallest k
    /// * `sorted` - If true, return elements in sorted order (descending for largest, ascending for smallest)
    ///
    /// # Returns
    /// A tuple of (values, indices) where:
    /// * `values` - Top-k values with same dtype as input
    /// * `indices` - Indices of top-k values with dtype i64
    ///
    /// # Example
    /// ```ignore
    /// let x = Tensor::from_vec(vec![3.0, 1.0, 4.0, 5.0, 9.0], Shape::new(vec![5]), Device::Cpu)?;
    /// let (values, indices) = x.topk(3, 0, true, true)?;
    /// // values: [9.0, 5.0, 4.0], indices: [4, 3, 2]
    /// ```
    pub fn topk(&self, k: usize, dim: i32, largest: bool, sorted: bool) -> crate::Result<(Tensor, Tensor)> {
        let ndim = self.shape().rank() as i32;
        let normalized_dim = if dim < 0 {
            (ndim + dim) as usize
        } else {
            dim as usize
        };

        if normalized_dim >= self.shape().rank() {
            return Err(crate::Error::InvalidShape(format!(
                "Dimension {} out of range for tensor with {} dimensions",
                dim, ndim
            )));
        }

        let dim_size = self.shape().dims()[normalized_dim];
        if k > dim_size {
            return Err(crate::Error::InvalidShape(format!(
                "k ({}) cannot be larger than dimension size ({})",
                k, dim_size
            )));
        }

        let (mut values, indices) = match self.device() {
            Device::Cpu => CpuBackend::new().topk(self, k, dim, largest, sorted),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.topk(self, k, dim, largest, sorted),
        }?;

        // Attach gradient function if grad is enabled
        if crate::autograd::is_grad_enabled() && self.requires_grad() {
            let grad_fn = TopKBackward::new(self.clone(), indices.clone(), dim);
            *values.grad_fn.write().unwrap() = Some(Arc::new(Box::new(grad_fn)));
            values.requires_grad = true;
        }

        Ok((values, indices))
    }

    /// Gather values along a dimension using indices
    ///
    /// # Arguments
    /// * `dim` - Dimension along which to gather
    /// * `index` - Tensor of indices to gather (must have integer values, but stored as f32)
    ///
    /// # Returns
    /// A tensor with the same shape as `index`, containing values gathered from `self`
    ///
    /// # Example
    /// ```ignore
    /// let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0], Shape::new(vec![5]), Device::Cpu)?;
    /// let indices = Tensor::from_vec(vec![4.0, 2.0, 0.0], Shape::new(vec![3]), Device::Cpu)?;
    /// let result = x.gather(0, &indices)?; // [5.0, 3.0, 1.0]
    /// ```
    pub fn gather(&self, dim: i32, index: &Tensor) -> crate::Result<Tensor> {
        let ndim = self.shape().rank() as i32;
        let normalized_dim = if dim < 0 {
            (ndim + dim) as usize
        } else {
            dim as usize
        };

        if normalized_dim >= self.shape().rank() {
            return Err(crate::Error::InvalidShape(format!(
                "Dimension {} out of range for tensor with {} dimensions",
                dim, ndim
            )));
        }

        let mut result = match self.device() {
            Device::Cpu => CpuBackend::new().gather(self, normalized_dim, index),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.gather(self, normalized_dim, index),
        }?;

        // Attach gradient function if grad is enabled
        if crate::autograd::is_grad_enabled() && self.requires_grad() {
            let grad_fn = GatherBackward::new(self.clone(), index.clone(), dim);
            *result.grad_fn.write().unwrap() = Some(Arc::new(Box::new(grad_fn)));
            result.requires_grad = true;
        }

        Ok(result)
    }

    /// Select indices along a dimension
    ///
    /// # Arguments
    /// * `dim` - Dimension along which to select
    /// * `index` - 1D tensor of indices to select (must have integer values, but stored as f32)
    ///
    /// # Returns
    /// A tensor where the dimension `dim` has size equal to `index.numel()`
    ///
    /// # Example
    /// ```ignore
    /// let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0], Shape::new(vec![5]), Device::Cpu)?;
    /// let indices = Tensor::from_vec(vec![4.0, 2.0, 0.0], Shape::new(vec![3]), Device::Cpu)?;
    /// let result = x.index_select(0, &indices)?; // [5.0, 3.0, 1.0]
    /// ```
    pub fn index_select(&self, dim: i32, index: &Tensor) -> crate::Result<Tensor> {
        let ndim = self.shape().rank() as i32;
        let normalized_dim = if dim < 0 {
            (ndim + dim) as usize
        } else {
            dim as usize
        };

        if normalized_dim >= self.shape().rank() {
            return Err(crate::Error::InvalidShape(format!(
                "Dimension {} out of range for tensor with {} dimensions",
                dim, ndim
            )));
        }

        // index_select requires index to be 1D
        if index.shape().rank() != 1 {
            return Err(crate::Error::InvalidShape(
                "index_select requires index to be 1D".into()
            ));
        }

        let mut result = match self.device() {
            Device::Cpu => CpuBackend::new().index_select(self, normalized_dim, index),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.index_select(self, normalized_dim, index),
        }?;

        // Attach gradient function if grad is enabled
        if crate::autograd::is_grad_enabled() && self.requires_grad() {
            let grad_fn = IndexSelectBackward::new(self.clone(), index.clone(), dim);
            *result.grad_fn.write().unwrap() = Some(Arc::new(Box::new(grad_fn)));
            result.requires_grad = true;
        }

        Ok(result)
    }

    // ========================================================================
    // Scalar Operations
    // ========================================================================

    /// Multiply tensor by scalar
    pub fn mul_scalar(&self, scalar: f32) -> crate::Result<Tensor> {
        let scalar_tensor = Tensor::full(scalar, self.shape().clone(), self.dtype(), *self.device())?;
        self.mul(&scalar_tensor)
    }

    /// Add scalar to tensor
    pub fn add_scalar(&self, scalar: f32) -> crate::Result<Tensor> {
        let scalar_tensor = Tensor::full(scalar, self.shape().clone(), self.dtype(), *self.device())?;
        self.add(&scalar_tensor)
    }

    /// Element-wise square root
    pub fn sqrt(&self) -> crate::Result<Tensor> {
        let mut result = match self.device() {
            Device::Cpu => CpuBackend::new().sqrt(self),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.sqrt(self),
        }?;

        if crate::autograd::is_grad_enabled() && self.requires_grad() {
            let grad_fn = SqrtBackward::new(self.clone(), result.clone());
            *result.grad_fn.write().unwrap() = Some(Arc::new(Box::new(grad_fn)));
            result.requires_grad = true;
        }

        Ok(result)
    }

    /// In-place multiply by scalar
    pub fn mul_scalar_(&mut self, scalar: f32) -> crate::Result<()> {
        let scalar_tensor = Tensor::full(scalar, self.shape().clone(), self.dtype(), *self.device())?;
        self.mul_(&scalar_tensor)
    }

    /// In-place add scalar
    pub fn add_scalar_(&mut self, scalar: f32) -> crate::Result<()> {
        let scalar_tensor = Tensor::full(scalar, self.shape().clone(), self.dtype(), *self.device())?;
        self.add_(&scalar_tensor)
    }

    // ========================================================================
    // In-Place Operations (with COW - Copy-On-Write)
    // ========================================================================

    /// In-place addition with COW semantics
    ///
    /// Performs `self = self + other` in-place.
    /// - Calls `.make_unique()` first (performs COW if storage is shared)
    /// - Modifies storage directly without allocation (if not shared)
    /// - Clears gradient function (in-place ops don't participate in autograd)
    /// - Increments version counter to detect invalid backward passes
    ///
    /// # Example
    /// ```ignore
    /// let mut a = Tensor::ones((2, 2), DType::FP32, Device::Cpu)?;
    /// let b = Tensor::ones((2, 2), DType::FP32, Device::Cpu)?;
    /// a.add_(&b)?;  // a is now 2.0 everywhere
    /// ```
    pub fn add_(&mut self, other: &Tensor) -> crate::Result<()> {
        // Ensure exclusive ownership (COW if needed)
        self.make_unique()?;

        // Compute result using backend
        let result = match self.device() {
            Device::Cpu => CpuBackend::new().add(self, other),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.add(self, other),
        }?;

        // Replace self's data with result
        self.data = result.data;
        self.shape = result.shape;
        self.strides = result.strides;

        // Clear gradient function (in-place ops break autograd)
        *self.grad_fn.write().unwrap() = None;

        Ok(())
    }

    /// In-place subtraction with COW semantics
    pub fn sub_(&mut self, other: &Tensor) -> crate::Result<()> {
        self.make_unique()?;

        let result = match self.device() {
            Device::Cpu => CpuBackend::new().sub(self, other),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.sub(self, other),
        }?;

        self.data = result.data;
        self.shape = result.shape;
        self.strides = result.strides;
        *self.grad_fn.write().unwrap() = None;

        Ok(())
    }

    /// In-place multiplication with COW semantics
    pub fn mul_(&mut self, other: &Tensor) -> crate::Result<()> {
        self.make_unique()?;

        let result = match self.device() {
            Device::Cpu => CpuBackend::new().mul(self, other),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.mul(self, other),
        }?;

        self.data = result.data;
        self.shape = result.shape;
        self.strides = result.strides;
        *self.grad_fn.write().unwrap() = None;

        Ok(())
    }

    /// In-place division with COW semantics
    pub fn div_(&mut self, other: &Tensor) -> crate::Result<()> {
        self.make_unique()?;

        let result = match self.device() {
            Device::Cpu => CpuBackend::new().div(self, other),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.div(self, other),
        }?;

        self.data = result.data;
        self.shape = result.shape;
        self.strides = result.strides;
        *self.grad_fn.write().unwrap() = None;

        Ok(())
    }

    // ========================================================================
    // Search and Mask Operations
    // ========================================================================

    /// Find linear indices where tensor equals a value
    /// Returns a 1D tensor containing the flattened indices
    pub fn where_eq(&self, value: f32) -> crate::Result<Tensor> {
        match self.device() {
            Device::Cpu => CpuBackend::new().where_eq(self, value),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.where_eq(self, value),
        }
    }

    /// Count occurrences of each integer value (0 to max)
    /// Returns Vec<usize> with counts, padded to minlength
    /// Input must be 1D tensor with non-negative integer values
    pub fn bincount(&self, minlength: usize) -> crate::Result<Vec<usize>> {
        match self.device() {
            Device::Cpu => CpuBackend::new().bincount(self, minlength),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.bincount(self, minlength),
        }
    }

    /// Fill positions where mask is non-zero with a value
    /// mask must have same shape as self
    pub fn masked_fill(&self, mask: &Tensor, value: f32) -> crate::Result<Tensor> {
        match self.device() {
            Device::Cpu => CpuBackend::new().masked_fill(self, mask, value),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.masked_fill(self, mask, value),
        }
    }

    /// Broadcast tensor to new shape without copying data (view only)
    /// New shape dimensions must be compatible (1 can expand to any size)
    pub fn expand(&self, shape: &[i64]) -> crate::Result<Tensor> {
        match self.device() {
            Device::Cpu => CpuBackend::new().expand(self, shape),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.expand(self, shape),
        }
    }

    /// Add values from source tensor at specified indices along dimension (in-place scatter-add)
    /// For each index i: self[index[i]] += source[i]
    ///
    /// # Arguments
    /// * `dim` - Dimension along which to scatter
    /// * `index` - 1D tensor of indices (must be valid for dimension `dim`)
    /// * `source` - Tensor with same shape as self except at `dim` (must have size equal to index length)
    ///
    /// # Returns
    /// New tensor with scattered additions
    ///
    /// # Example (MoE expert dispatch)
    /// ```ignore
    /// let expert_output = zeros(&[num_tokens, hidden_dim]);
    /// let expert_indices = topk_indices; // [num_tokens] with values 0..num_experts
    /// expert_output.index_add(0, &expert_indices, &expert_result)?;
    /// ```
    pub fn index_add(&self, dim: i32, index: &Tensor, source: &Tensor) -> crate::Result<Tensor> {
        // Handle negative dim
        let rank = self.shape().rank();
        let dim_usize = if dim < 0 {
            ((rank as i32) + dim) as usize
        } else {
            dim as usize
        };

        match self.device() {
            Device::Cpu => CpuBackend::new().index_add(self, dim_usize, index, source),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.index_add(self, dim_usize, index, source),
        }
    }

    /// Copy contiguous slice from source to destination at specified position along dimension
    /// self[dim, start:start+source.dim(dim)] = source
    ///
    /// # Arguments
    /// * `dim` - Dimension along which to copy
    /// * `start` - Starting index in dimension `dim`
    /// * `source` - Tensor to copy (must match self's shape except possibly at `dim`)
    ///
    /// # Returns
    /// New tensor with copied slice
    ///
    /// # Example (KV cache update)
    /// ```ignore
    /// let kv_cache = zeros(&[batch, max_seq_len, hidden_dim]);
    /// let new_kv = compute_kv(&input); // [batch, seq_len, hidden_dim]
    /// kv_cache.copy_slice(1, start_pos, &new_kv)?;
    /// ```
    ///
    /// # Note
    /// This is optimized for sequential slice updates. For arbitrary index-based copying,
    /// use `index_copy()` which accepts an index tensor (PyTorch-compatible).
    pub fn copy_slice(&self, dim: i32, start: usize, source: &Tensor) -> crate::Result<Tensor> {
        // Handle negative dim
        let rank = self.shape().rank();
        let dim_usize = if dim < 0 {
            ((rank as i32) + dim) as usize
        } else {
            dim as usize
        };

        match self.device() {
            Device::Cpu => CpuBackend::new().copy_slice(self, dim_usize, start, source),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.copy_slice(self, dim_usize, start, source),
        }
    }

    /// Copy values from source tensor at specified indices along dimension (PyTorch-compatible)
    /// For each index i: self[index[i]] = source[i]
    ///
    /// # Arguments
    /// * `dim` - Dimension along which to scatter
    /// * `index` - 1D tensor of indices (must be valid for dimension `dim`)
    /// * `source` - Tensor with same shape as self except at `dim` (must have size equal to index length)
    ///
    /// # Returns
    /// New tensor with scattered values (replaces, unlike index_add which adds)
    ///
    /// # Example (Arbitrary index scatter)
    /// ```ignore
    /// let x = zeros(&[5, 3]);
    /// let indices = tensor([1, 3, 0]); // Arbitrary indices
    /// let source = tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]);
    /// let result = x.index_copy(0, &indices, &source)?;
    /// // result[1] = source[0], result[3] = source[1], result[0] = source[2]
    /// ```
    ///
    /// # Behavior with Duplicate Indices
    /// If the same index appears multiple times, the last value wins (overwrites previous).
    /// This matches PyTorch's behavior.
    ///
    /// # Note
    /// For contiguous slice updates (KV cache), use `copy_slice()` which is optimized for
    /// sequential positions and doesn't require building an index tensor.
    pub fn index_copy(&self, dim: i32, index: &Tensor, source: &Tensor) -> crate::Result<Tensor> {
        // Handle negative dim
        let rank = self.shape().rank();
        let dim_usize = if dim < 0 {
            ((rank as i32) + dim) as usize
        } else {
            dim as usize
        };

        match self.device() {
            Device::Cpu => CpuBackend::new().index_copy(self, dim_usize, index, source),
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => CudaBackend::new(*gpu_id)?.index_copy(self, dim_usize, index, source),
        }
    }
}

/// Operator overloading for more natural syntax
impl std::ops::Add for &Tensor {
    type Output = crate::Result<Tensor>;

    fn add(self, rhs: Self) -> Self::Output {
        self.add(rhs)
    }
}

impl std::ops::Sub for &Tensor {
    type Output = crate::Result<Tensor>;

    fn sub(self, rhs: Self) -> Self::Output {
        self.sub(rhs)
    }
}

impl std::ops::Mul for &Tensor {
    type Output = crate::Result<Tensor>;

    fn mul(self, rhs: Self) -> Self::Output {
        self.mul(rhs)
    }
}

impl std::ops::Div for &Tensor {
    type Output = crate::Result<Tensor>;

    fn div(self, rhs: Self) -> Self::Output {
        self.div(rhs)
    }
}