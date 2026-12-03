//! Backend implementations for different compute devices

#[cfg(feature = "cpu")]
pub mod cpu;

#[cfg(feature = "cuda")]
pub mod cuda;

use crate::tensor::Tensor;

/// Device enumeration
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda(usize), // Device ID
}

impl Default for Device {
    fn default() -> Self {
        Device::Cpu
    }
}

/// Backend trait for tensor operations
pub trait Backend {
    /// Add two tensors
    fn add(&self, a: &Tensor, b: &Tensor) -> crate::Result<Tensor>;

    /// Subtract two tensors
    fn sub(&self, a: &Tensor, b: &Tensor) -> crate::Result<Tensor>;

    /// Multiply two tensors element-wise
    fn mul(&self, a: &Tensor, b: &Tensor) -> crate::Result<Tensor>;

    /// Divide two tensors element-wise
    fn div(&self, a: &Tensor, b: &Tensor) -> crate::Result<Tensor>;

    /// Matrix multiplication
    fn matmul(&self, a: &Tensor, b: &Tensor) -> crate::Result<Tensor>;

    /// Apply ReLU activation
    fn relu(&self, x: &Tensor) -> crate::Result<Tensor>;

    /// Apply GELU activation (Gaussian Error Linear Unit)
    /// GELU(x) = 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
    fn gelu(&self, x: &Tensor) -> crate::Result<Tensor>;

    /// Apply SiLU/Swish activation
    /// SiLU(x) = x * sigmoid(x)
    fn silu(&self, x: &Tensor) -> crate::Result<Tensor>;

    /// Apply softmax activation
    fn softmax(&self, x: &Tensor, dim: i32) -> crate::Result<Tensor>;

    /// Reduce sum along dimension
    fn sum(&self, x: &Tensor, dim: Option<i32>, keepdim: bool) -> crate::Result<Tensor>;

    /// Reduce mean along dimension
    fn mean(&self, x: &Tensor, dim: Option<i32>, keepdim: bool) -> crate::Result<Tensor>;

    /// Transpose tensor
    fn transpose(&self, x: &Tensor, dim0: i32, dim1: i32) -> crate::Result<Tensor>;

    /// Reshape tensor
    fn reshape(&self, x: &Tensor, shape: crate::Shape) -> crate::Result<Tensor>;

    /// Element-wise square root
    fn sqrt(&self, x: &Tensor) -> crate::Result<Tensor>;

    /// Return the k largest elements along a dimension
    /// Returns (values, indices) where indices are of dtype i64
    fn topk(&self, x: &Tensor, k: usize, dim: i32, largest: bool, sorted: bool) -> crate::Result<(Tensor, Tensor)>;

    /// Gather values along a dimension using indices
    fn gather(&self, x: &Tensor, dim: usize, index: &Tensor) -> crate::Result<Tensor>;

    /// Select indices along a dimension
    fn index_select(&self, x: &Tensor, dim: usize, index: &Tensor) -> crate::Result<Tensor>;

    /// Find linear indices where tensor equals a value
    fn where_eq(&self, x: &Tensor, value: f32) -> crate::Result<Tensor>;

    /// Count occurrences of each integer value
    fn bincount(&self, x: &Tensor, minlength: usize) -> crate::Result<Vec<usize>>;

    /// Fill positions where mask is non-zero
    fn masked_fill(&self, x: &Tensor, mask: &Tensor, value: f32) -> crate::Result<Tensor>;

    /// Broadcast tensor to new shape (view only)
    fn expand(&self, x: &Tensor, shape: &[i64]) -> crate::Result<Tensor>;

    /// Add values from source tensor at specified indices along dimension (in-place scatter-add)
    /// x[index[i]] += source[i] for each i
    fn index_add(&self, x: &Tensor, dim: usize, index: &Tensor, source: &Tensor) -> crate::Result<Tensor>;

    /// Copy slice from source to destination at specified range along dimension (in-place)
    /// x[dim, start:start+source.dim(dim)] = source
    fn copy_slice(&self, x: &Tensor, dim: usize, start: usize, source: &Tensor) -> crate::Result<Tensor>;

    /// Copy values from source tensor to arbitrary indices (PyTorch-compatible)
    /// For each index i: x[index[i]] = source[i]
    /// Unlike index_add which accumulates, this replaces values
    fn index_copy(&self, x: &Tensor, dim: usize, index: &Tensor, source: &Tensor) -> crate::Result<Tensor>;
}