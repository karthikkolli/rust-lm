//! rust-lm: A minimal deep learning library in Rust
//!
//! Inspired by tinygrad, this library provides a simple and efficient
//! interface for tensor operations and automatic differentiation.

pub mod dtype;
pub mod storage;
pub mod tensor;
pub mod typed_tensor;
pub mod memory_pool;
pub mod aligned_alloc;
pub mod quantization;
pub mod simd;
pub mod backend;
pub mod ops;
pub mod autograd;
pub mod nn;
pub mod optimizer;
pub mod loss;
pub mod init;
pub mod fp8_utils;

#[cfg(feature = "cutlass")]
pub mod cutlass_context;

// Re-exports
pub use dtype::{DType, FloatFormat, FloatPacker, PackedStorage, TypeConverter};
pub use storage::Storage;
pub use tensor::{Tensor, Shape};
pub use typed_tensor::TypedTensor;
pub use quantization::{Quantizer, QuantizationParams, ScalingMethod, Granularity};
pub use backend::{Backend, Device};
pub use autograd::{NoGradGuard, is_grad_enabled};
pub use optimizer::{Optimizer, SGD, Adam, AdamW};

#[cfg(feature = "cutlass")]
pub use cutlass_context::CutlassContext;

#[cfg(feature = "cpu")]
pub use backend::cpu::CpuBackend;

#[cfg(feature = "cuda")]
pub use backend::cuda::CudaBackend;

/// Error types for the library
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Invalid shape: {0}")]
    InvalidShape(String),

    #[error("Backend error: {0}")]
    BackendError(String),

    #[error("Operation not supported: {0}")]
    UnsupportedOperation(String),

    #[error("Device error: {0}")]
    DeviceError(String),

    #[error("CUDA error: {0}")]
    #[cfg(feature = "cuda")]
    CudaError(String),

    #[error("CUDA not available (feature not enabled)")]
    CudaNotAvailable,

    #[error("DType mismatch: expected {expected}, got {actual}")]
    DTypeMismatch {
        expected: String,
        actual: String,
    },

    #[error("Shape mismatch: expected {expected}, got {actual}")]
    ShapeMismatch {
        expected: String,
        actual: String,
    },

    #[error("Device mismatch: expected {expected}, got {actual}")]
    DeviceMismatch {
        expected: String,
        actual: String,
    },

    #[error("Invalid operation: {0}")]
    InvalidOperation(String),

    #[error("Operation error: {0}")]
    OpError(String),
}

pub type Result<T> = std::result::Result<T, Error>;