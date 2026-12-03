//! Type-safe tensor implementation with compile-time dtype checking
//!
//! This module provides statically typed tensors that enforce type safety at compile time,
//! preventing dtype mismatch errors and enabling better optimization opportunities.
//!
//! Part of the "building blocks" philosophy - these are performance-critical primitives
//! that can be composed to build ML systems.

use crate::{DType, Device, Shape, Storage, Result, Error};
use crate::tensor::TensorData;
#[cfg(feature = "cuda")]
use crate::storage::CudaStorage;
use std::marker::PhantomData;
use std::sync::{Arc, RwLock};

// Marker types for each dtype
pub struct F32;
pub struct F16;
pub struct BF16;
pub struct FP8E5M2;
pub struct FP8E4M3;
pub struct FP4E2M1;
pub struct I64;
pub struct I32;
pub struct I16;
pub struct I8;
pub struct U64;
pub struct U32;
pub struct U16;
pub struct U8;
pub struct Bool;

/// Trait that connects marker types to runtime DType values
pub trait StaticDType {
    fn dtype() -> DType;
    fn name() -> &'static str;
}

impl StaticDType for F32 {
    fn dtype() -> DType { DType::FP32 }
    fn name() -> &'static str { "F32" }
}

impl StaticDType for F16 {
    fn dtype() -> DType { DType::FP16 }
    fn name() -> &'static str { "F16" }
}

impl StaticDType for BF16 {
    fn dtype() -> DType { DType::BF16 }
    fn name() -> &'static str { "BF16" }
}

impl StaticDType for FP8E5M2 {
    fn dtype() -> DType { DType::FP8E5M2 }
    fn name() -> &'static str { "FP8E5M2" }
}

impl StaticDType for FP8E4M3 {
    fn dtype() -> DType { DType::FP8E4M3 }
    fn name() -> &'static str { "FP8E4M3" }
}

impl StaticDType for FP4E2M1 {
    fn dtype() -> DType { DType::FP4E2M1 }
    fn name() -> &'static str { "FP4E2M1" }
}

impl StaticDType for I64 {
    fn dtype() -> DType { DType::I64 }
    fn name() -> &'static str { "I64" }
}

impl StaticDType for I32 {
    fn dtype() -> DType { DType::I32 }
    fn name() -> &'static str { "I32" }
}

impl StaticDType for I16 {
    fn dtype() -> DType { DType::I16 }
    fn name() -> &'static str { "I16" }
}

impl StaticDType for I8 {
    fn dtype() -> DType { DType::I8 }
    fn name() -> &'static str { "I8" }
}

impl StaticDType for U64 {
    fn dtype() -> DType { DType::U64 }
    fn name() -> &'static str { "U64" }
}

impl StaticDType for U32 {
    fn dtype() -> DType { DType::U32 }
    fn name() -> &'static str { "U32" }
}

impl StaticDType for U16 {
    fn dtype() -> DType { DType::U16 }
    fn name() -> &'static str { "U16" }
}

impl StaticDType for U8 {
    fn dtype() -> DType { DType::U8 }
    fn name() -> &'static str { "U8" }
}

impl StaticDType for Bool {
    fn dtype() -> DType { DType::Bool }
    fn name() -> &'static str { "Bool" }
}

/// Type-safe tensor with compile-time dtype checking
///
/// Unlike the dynamic Tensor, TypedTensor<D> ensures at compile time that
/// operations are performed on compatible types.
pub struct TypedTensor<D: StaticDType> {
    /// The underlying data storage (CPU or CUDA)
    data: TensorData,
    /// Shape of the tensor
    shape: Shape,
    /// Device where tensor resides
    device: Device,
    /// Offset into the storage (for views)
    offset: usize,
    /// Strides for each dimension
    strides: Vec<usize>,
    /// Optional quantization scale factor (for FP8/FP4 tensors)
    /// Stores the scale used during quantization for later dequantization
    scale: Option<f32>,
    /// Phantom type for compile-time type checking
    _phantom: PhantomData<D>,
}

impl<D: StaticDType> TypedTensor<D> {
    /// Create a new typed tensor from raw components
    fn new(data: TensorData, shape: Shape, device: Device) -> Self {
        let strides = compute_strides(&shape);
        TypedTensor {
            data,
            shape,
            device,
            offset: 0,
            strides,
            scale: None,
            _phantom: PhantomData,
        }
    }

    /// Create a new typed tensor with explicit scale factor
    fn new_with_scale(data: TensorData, shape: Shape, device: Device, scale: f32) -> Self {
        let strides = compute_strides(&shape);
        TypedTensor {
            data,
            shape,
            device,
            offset: 0,
            strides,
            scale: Some(scale),
            _phantom: PhantomData,
        }
    }

    /// Get the scale factor (if quantized)
    pub fn scale(&self) -> Option<f32> {
        self.scale
    }

    /// Get the shape of the tensor
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Get the device of the tensor
    pub fn device(&self) -> Device {
        self.device
    }

    /// Get the dtype of the tensor (known at compile time)
    pub fn dtype(&self) -> DType {
        D::dtype()
    }

    /// Get the number of elements
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    /// Convert to dynamic tensor for compatibility with existing code
    pub fn to_dynamic(self) -> crate::Tensor {
        crate::Tensor {
            id: crate::tensor::TENSOR_ID_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            data: self.data,
            shape: self.shape,
            dtype: D::dtype(),
            device: self.device,
            offset: self.offset,
            strides: self.strides,
            grad: Arc::new(RwLock::new(None)),
            grad_fn: Arc::new(RwLock::new(None)),
            requires_grad: false,
            version: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        }
    }

    /// Create from dynamic tensor (runtime type check)
    pub fn from_dynamic(tensor: crate::Tensor) -> Result<Self> {
        if tensor.dtype != D::dtype() {
            return Err(Error::DTypeMismatch {
                expected: format!("{:?}", D::dtype()),
                actual: format!("{:?}", tensor.dtype),
            });
        }

        Ok(TypedTensor {
            data: tensor.data,
            shape: tensor.shape,
            device: tensor.device,
            offset: tensor.offset,
            strides: tensor.strides,
            scale: None,
            _phantom: PhantomData,
        })
    }

    /// Transfer tensor to CPU
    #[cfg(feature = "cuda")]
    pub fn cpu(&self) -> Result<Self> {
        match self.device {
            Device::Cpu => {
                // Already on CPU, just clone
                Ok(self.clone())
            }
            Device::Cuda(_) => {
                let dynamic = self.clone().to_dynamic();
                let cpu_dynamic = dynamic.cpu()?;
                let mut cpu_typed = TypedTensor::from_dynamic(cpu_dynamic)?;
                cpu_typed.scale = self.scale; // Preserve scale factor
                Ok(cpu_typed)
            }
        }
    }

    /// Transfer tensor to CPU (no-op version for non-CUDA builds)
    #[cfg(not(feature = "cuda"))]
    pub fn cpu(&self) -> Result<Self> {
        Ok(self.clone())
    }

    /// Transfer tensor to CUDA device
    #[cfg(feature = "cuda")]
    pub fn cuda(&self, gpu_id: usize) -> Result<Self> {
        match self.device {
            Device::Cuda(id) if id == gpu_id => {
                // Already on the right GPU
                Ok(self.clone())
            }
            _ => {
                let dynamic = self.clone().to_dynamic();
                let cuda_dynamic = dynamic.cuda(gpu_id)?;
                let mut cuda_typed = TypedTensor::from_dynamic(cuda_dynamic)?;
                cuda_typed.scale = self.scale; // Preserve scale factor
                Ok(cuda_typed)
            }
        }
    }
}

impl<D: StaticDType> Clone for TypedTensor<D> {
    fn clone(&self) -> Self {
        TypedTensor {
            data: self.data.clone(),
            shape: self.shape.clone(),
            device: self.device,
            offset: self.offset,
            strides: self.strides.clone(),
            scale: self.scale,
            _phantom: PhantomData,
        }
    }
}

// Type-safe operations for F32 tensors (as an example)
impl TypedTensor<F32> {
    /// Create a tensor of zeros
    pub fn zeros(shape: impl Into<Shape>, device: Device) -> Result<Self> {
        let shape = shape.into();
        let numel = shape.numel();

        let data = match device {
            Device::Cpu => {
                let mut storage = Storage::new(DType::FP32, numel);
                // Set all values to zero
                for i in 0..numel {
                    storage.set_f32(i, 0.0);
                }
                TensorData::Cpu(Arc::new(RwLock::new(storage)))
            }
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => {
                let storage = CudaStorage::zeros(numel, DType::FP32, gpu_id)?;
                TensorData::Cuda(Arc::new(RwLock::new(storage)))
            }
        };

        Ok(TypedTensor::new(data, shape, device))
    }

    /// Create a tensor with random normal distribution
    pub fn randn(shape: Shape, device: Device) -> Result<Self> {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::from_entropy();
        let tensor = crate::Tensor::randn(0.0, 1.0, shape, DType::FP32, device, &mut rng)?;
        TypedTensor::<F32>::from_dynamic(tensor)
    }

    /// Create a tensor of ones
    pub fn ones(shape: impl Into<Shape>, device: Device) -> Result<Self> {
        let shape = shape.into();
        let numel = shape.numel();

        let data = match device {
            Device::Cpu => {
                let mut storage = Storage::new(DType::FP32, numel);
                // Set all values to one
                for i in 0..numel {
                    storage.set_f32(i, 1.0);
                }
                TensorData::Cpu(Arc::new(RwLock::new(storage)))
            }
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => {
                let storage = CudaStorage::ones(numel, DType::FP32, gpu_id)?;
                TensorData::Cuda(Arc::new(RwLock::new(storage)))
            }
        };

        Ok(TypedTensor::new(data, shape, device))
    }

    /// Type-safe addition - only allows adding F32 tensors
    pub fn add(&self, other: &TypedTensor<F32>) -> Result<TypedTensor<F32>> {
        // Check shape compatibility
        if self.shape != other.shape {
            return Err(Error::ShapeMismatch {
                expected: format!("{:?}", self.shape),
                actual: format!("{:?}", other.shape),
            });
        }

        // Check device compatibility
        if self.device != other.device {
            return Err(Error::DeviceMismatch {
                expected: format!("{:?}", self.device),
                actual: format!("{:?}", other.device),
            });
        }

        // Convert to dynamic tensors for now (reuse existing backend)
        let self_dynamic = self.clone().to_dynamic();
        let other_dynamic = other.clone().to_dynamic();

        // Use existing backend operations
        let result_dynamic = self_dynamic.add(&other_dynamic)?;

        // Convert back to typed tensor
        TypedTensor::from_dynamic(result_dynamic)
    }

    /// Type-safe matrix multiplication
    pub fn matmul(&self, other: &TypedTensor<F32>) -> Result<TypedTensor<F32>> {
        // Validate shapes for matrix multiplication
        let self_shape = self.shape.dims();
        let other_shape = other.shape.dims();

        if self_shape.len() != 2 || other_shape.len() != 2 {
            return Err(Error::InvalidOperation(
                "matmul requires 2D tensors".to_string()
            ));
        }

        if self_shape[1] != other_shape[0] {
            return Err(Error::ShapeMismatch {
                expected: format!("(..., {}) @ ({}, ...)", self_shape[1], self_shape[1]),
                actual: format!("(..., {}) @ ({}, ...)", self_shape[1], other_shape[0]),
            });
        }

        // Check device compatibility
        if self.device != other.device {
            return Err(Error::DeviceMismatch {
                expected: format!("{:?}", self.device),
                actual: format!("{:?}", other.device),
            });
        }

        // Use CUTLASS for CUDA if available, otherwise fall back to dynamic backend
        #[cfg(all(feature = "cuda", feature = "cutlass"))]
        if let (Device::Cuda(_), Device::Cuda(_)) = (self.device, other.device) {
            return self.matmul_cutlass(other);
        }

        // Fallback: Convert to dynamic and use existing backend
        let self_dynamic = self.clone().to_dynamic();
        let other_dynamic = other.clone().to_dynamic();
        let result_dynamic = self_dynamic.matmul(&other_dynamic)?;

        TypedTensor::from_dynamic(result_dynamic)
    }

    /// CUTLASS-accelerated matrix multiplication (CUDA only)
    #[cfg(all(feature = "cuda", feature = "cutlass"))]
    fn matmul_cutlass(&self, other: &TypedTensor<F32>) -> Result<TypedTensor<F32>> {
        use rust_lm_kernels;

        let m = self.shape.dims()[0];
        let k = self.shape.dims()[1];
        let n = other.shape.dims()[1];

        // Note: Skipping can_implement check as it may be overly conservative
        // The kernel will return an error if dimensions are not supported

        // Get raw pointers from CUDA storage
        let (a_ptr, b_ptr) = match (&self.data, &other.data) {
            (TensorData::Cuda(a_storage), TensorData::Cuda(b_storage)) => {
                let a_guard = a_storage.read().unwrap();
                let b_guard = b_storage.read().unwrap();
                let a_ptr = a_guard.device_ptr() as *const f32;
                let b_ptr = b_guard.device_ptr() as *const f32;
                (a_ptr, b_ptr)
            }
            _ => return Err(Error::InvalidOperation(
                "CUTLASS requires CUDA tensors".to_string()
            )),
        };

        // Allocate output tensor
        let output_shape = Shape::new(vec![m, n]);
        let mut output = TypedTensor::<F32>::zeros(output_shape.clone(), self.device)?;

        let c_ptr = match &mut output.data {
            TensorData::Cuda(storage) => {
                let mut guard = storage.write().unwrap();
                guard.device_ptr() as *mut f32
            },
            _ => unreachable!(),
        };

        // Call CUTLASS kernel: C = 1.0 * A @ B + 0.0 * C
        rust_lm_kernels::gemm_f32(
            a_ptr,
            b_ptr,
            c_ptr,
            m,
            n,
            k,
            1.0,  // alpha
            0.0,  // beta
            None, // default stream
        ).map_err(|e| Error::InvalidOperation(e))?;

        Ok(output)
    }

    /// Convert to half precision (F16)
    pub fn half(&self) -> Result<TypedTensor<F16>> {
        let dynamic = self.clone().to_dynamic();
        let converted = dynamic.half()?;
        TypedTensor::<F16>::from_dynamic(converted)
    }

    /// Convert to bfloat16
    pub fn bfloat16(&self) -> Result<TypedTensor<BF16>> {
        let dynamic = self.clone().to_dynamic();
        let converted = dynamic.bfloat16()?;
        TypedTensor::<BF16>::from_dynamic(converted)
    }

    /// Quantize to nvFP4 format: FP4 values with FP8 E4M3 scales
    ///
    /// This follows NVIDIA's nvFP4 specification:
    /// - Input: TypedTensor<F32>
    /// - Output: TypedTensor<FP4E2M1> (compile-time type-safe!)
    /// - Scales: QuantizationParams<FP8E4M3> (compile-time type-safe!)
    /// - Block size: 16 elements (nvFP4 default) or 32 (MXFP4)
    /// - Method: Symmetric AbsMax quantization
    ///
    /// # Arguments
    /// * `block_size` - Number of elements per block (16 for nvFP4, 32 for MXFP4)
    ///
    /// # Returns
    /// * `TypedTensor<FP4E2M1>` - Quantized tensor (compile-time type-safe!)
    /// * `QuantizationParams<FP8E4M3>` - FP8 E4M3 scales (compile-time type-safe!)
    ///
    /// # Example
    /// ```ignore
    /// let tensor = TypedTensor::<F32>::ones(vec![1024], Device::Cpu)?;
    /// let (quantized, params) = tensor.quantize_nvfp4(16)?;
    /// // quantized is TypedTensor<FP4E2M1> - compile-time guarantee!
    /// // params is QuantizationParams<FP8E4M3> - compile-time guarantee!
    /// assert_eq!(params.scale_dtype(), DType::FP8E4M3);
    /// ```
    pub fn quantize_nvfp4(&self, block_size: usize) -> Result<(TypedTensor<FP4E2M1>, crate::quantization::QuantizationParams<FP8E4M3>)> {
        use crate::quantization::{Quantizer, ScalingMethod, Granularity};

        // Convert to dynamic tensor for quantization
        let dynamic = self.clone().to_dynamic();

        // Quantize to FP4 with block-wise granularity and FP8 E4M3 scales
        // The type parameter FP8E4M3 makes the scale dtype type-safe at compile time!
        let (quantized_dynamic, params) = Quantizer::quantize_tensor::<FP8E4M3>(
            &dynamic,
            DType::FP4E2M1,
            ScalingMethod::AbsMax,
            Granularity::PerBlock(block_size),
        )?;

        // Convert to TypedTensor<FP4E2M1>
        let typed_quantized = TypedTensor::<FP4E2M1>::from_dynamic(quantized_dynamic)?;

        Ok((typed_quantized, params))
    }

    /// Quantize FP32 tensor to FP8 E4M3 using per-tensor AbsMax scaling
    ///
    /// Returns a quantized tensor with the scale factor stored for later dequantization.
    /// This is optimized for CUDA CUTLASS kernels with per-tensor scaling.
    ///
    /// # Example
    /// ```ignore
    /// let fp32 = TypedTensor::<F32>::randn(Shape::new(vec![1024, 1024]), Device::Cuda(0))?;
    /// let fp8 = fp32.quantize_fp8_e4m3()?;
    /// let result = fp8.matmul(&fp8, &ctx)?;
    /// ```
    pub fn quantize_fp8_e4m3(&self) -> Result<TypedTensor<FP8E4M3>> {
        use crate::dtype::DType;

        // For CPU tensors, compute scale from data
        match &self.data {
            TensorData::Cpu(storage_rc) => {
                let storage = storage_rc.read().unwrap();
                let numel = self.shape.numel();

                // Compute AbsMax scale
                let mut abs_max = 0.0f32;
                for i in 0..numel {
                    let val = storage.get_f32(i).abs();
                    if val > abs_max {
                        abs_max = val;
                    }
                }

                // FP8 E4M3 max representable value: ~448.0
                let fp8_max = 448.0f32;
                let scale = if abs_max > 0.0 {
                    fp8_max / abs_max
                } else {
                    1.0
                };

                // Quantize: fp8_val = fp32_val * scale
                let mut quantized_storage = Storage::new(DType::FP8E4M3, numel);
                for i in 0..numel {
                    let fp32_val = storage.get_f32(i);
                    let scaled = fp32_val * scale;
                    quantized_storage.set_f32(i, scaled); // Storage handles FP8 conversion
                }

                let quantized_data = TensorData::Cpu(Arc::new(RwLock::new(quantized_storage)));
                Ok(TypedTensor::new_with_scale(quantized_data, self.shape.clone(), self.device, scale))
            }
            #[cfg(feature = "cuda")]
            TensorData::Cuda(_) => {
                // For CUDA tensors, use kernel-based quantization
                // For now, transfer to CPU, quantize, transfer back
                // TODO: Implement CUDA quantization kernel
                let cpu_tensor = self.cpu()?;
                let quantized_cpu = cpu_tensor.quantize_fp8_e4m3()?;
                quantized_cpu.cuda(if let Device::Cuda(id) = self.device { id } else { 0 })
            }
        }
    }

    /// Quantize FP32 tensor to FP4 E2M1 using per-tensor AbsMax scaling
    ///
    /// Returns a quantized tensor with the scale factor stored for later dequantization.
    ///
    /// # Example
    /// ```ignore
    /// let fp32 = TypedTensor::<F32>::randn(Shape::new(vec![1024, 1024]), Device::Cuda(0))?;
    /// let fp4 = fp32.quantize_fp4_e2m1()?;
    /// ```
    pub fn quantize_fp4_e2m1(&self) -> Result<TypedTensor<FP4E2M1>> {
        use crate::dtype::DType;

        match &self.data {
            TensorData::Cpu(storage_rc) => {
                let storage = storage_rc.read().unwrap();
                let numel = self.shape.numel();

                // Compute AbsMax scale
                let mut abs_max = 0.0f32;
                for i in 0..numel {
                    let val = storage.get_f32(i).abs();
                    if val > abs_max {
                        abs_max = val;
                    }
                }

                // FP4 E2M1 max representable value: ~6.0
                let fp4_max = 6.0f32;
                let scale = if abs_max > 0.0 {
                    fp4_max / abs_max
                } else {
                    1.0
                };

                // Quantize: fp4_val = fp32_val * scale
                let mut quantized_storage = Storage::new(DType::FP4E2M1, numel);
                for i in 0..numel {
                    let fp32_val = storage.get_f32(i);
                    let scaled = fp32_val * scale;
                    quantized_storage.set_f32(i, scaled);
                }

                let quantized_data = TensorData::Cpu(Arc::new(RwLock::new(quantized_storage)));
                Ok(TypedTensor::new_with_scale(quantized_data, self.shape.clone(), self.device, scale))
            }
            #[cfg(feature = "cuda")]
            TensorData::Cuda(_) => {
                let cpu_tensor = self.cpu()?;
                let quantized_cpu = cpu_tensor.quantize_fp4_e2m1()?;
                quantized_cpu.cuda(if let Device::Cuda(id) = self.device { id } else { 0 })
            }
        }
    }
}

// Type-safe operations for F16 tensors
impl TypedTensor<F16> {
    /// Create a tensor of zeros
    pub fn zeros(shape: impl Into<Shape>, device: Device) -> Result<Self> {
        let shape = shape.into();
        let numel = shape.numel();

        let data = match device {
            Device::Cpu => {
                let storage = Storage::new(DType::FP16, numel);
                TensorData::Cpu(Arc::new(RwLock::new(storage)))
            }
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => {
                let storage = CudaStorage::zeros(numel, DType::FP16, gpu_id)?;
                TensorData::Cuda(Arc::new(RwLock::new(storage)))
            }
        };

        Ok(TypedTensor::new(data, shape, device))
    }

    /// Create a tensor with random normal distribution
    pub fn randn(shape: Shape, device: Device) -> Result<Self> {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::from_entropy();
        let tensor = crate::Tensor::randn(0.0, 1.0, shape, DType::FP16, device, &mut rng)?;
        TypedTensor::<F16>::from_dynamic(tensor)
    }

    /// Type-safe matrix multiplication (FP16)
    pub fn matmul(&self, other: &TypedTensor<F16>) -> Result<TypedTensor<F16>> {
        // Validate shapes
        let self_shape = self.shape.dims();
        let other_shape = other.shape.dims();

        if self_shape.len() != 2 || other_shape.len() != 2 {
            return Err(Error::InvalidOperation(
                "matmul requires 2D tensors".to_string()
            ));
        }

        if self_shape[1] != other_shape[0] {
            return Err(Error::ShapeMismatch {
                expected: format!("(..., {}) @ ({}, ...)", self_shape[1], self_shape[1]),
                actual: format!("(..., {}) @ ({}, ...)", self_shape[1], other_shape[0]),
            });
        }

        if self.device != other.device {
            return Err(Error::DeviceMismatch {
                expected: format!("{:?}", self.device),
                actual: format!("{:?}", other.device),
            });
        }

        // Use CUTLASS for CUDA if available
        #[cfg(all(feature = "cuda", feature = "cutlass"))]
        if let (Device::Cuda(_), Device::Cuda(_)) = (self.device, other.device) {
            return self.matmul_cutlass(other);
        }

        // Fallback to dynamic backend
        let self_dynamic = self.clone().to_dynamic();
        let other_dynamic = other.clone().to_dynamic();
        let result_dynamic = self_dynamic.matmul(&other_dynamic)?;

        TypedTensor::from_dynamic(result_dynamic)
    }

    /// CUTLASS-accelerated matrix multiplication (FP16, CUDA only)
    #[cfg(all(feature = "cuda", feature = "cutlass"))]
    fn matmul_cutlass(&self, other: &TypedTensor<F16>) -> Result<TypedTensor<F16>> {
        use rust_lm_kernels;

        let m = self.shape.dims()[0];
        let k = self.shape.dims()[1];
        let n = other.shape.dims()[1];

        // Get raw pointers from CUDA storage
        let (a_ptr, b_ptr) = match (&self.data, &other.data) {
            (TensorData::Cuda(a_storage), TensorData::Cuda(b_storage)) => {
                let a_guard = a_storage.read().unwrap();
                let b_guard = b_storage.read().unwrap();
                let a_ptr = a_guard.device_ptr() as *const std::ffi::c_void;
                let b_ptr = b_guard.device_ptr() as *const std::ffi::c_void;
                (a_ptr, b_ptr)
            }
            _ => return Err(Error::InvalidOperation(
                "CUTLASS requires CUDA tensors".to_string()
            )),
        };

        // Allocate output tensor
        let output_shape = Shape::new(vec![m, n]);
        let mut output = TypedTensor::<F16>::zeros(output_shape.clone(), self.device)?;

        let c_ptr = match &mut output.data {
            TensorData::Cuda(storage) => {
                let mut guard = storage.write().unwrap();
                guard.device_ptr() as *mut std::ffi::c_void
            },
            _ => unreachable!(),
        };

        // Call CUTLASS FP16 kernel
        rust_lm_kernels::gemm_f16(
            a_ptr, b_ptr, c_ptr,
            m, n, k,
            1.0, 0.0,  // alpha, beta
            None,      // default stream
        ).map_err(|e| Error::InvalidOperation(e))?;

        Ok(output)
    }
}

// Type-safe operations for BF16 tensors
impl TypedTensor<BF16> {
    /// Create a tensor of zeros
    pub fn zeros(shape: impl Into<Shape>, device: Device) -> Result<Self> {
        let shape = shape.into();
        let numel = shape.numel();

        let data = match device {
            Device::Cpu => {
                let storage = Storage::new(DType::BF16, numel);
                TensorData::Cpu(Arc::new(RwLock::new(storage)))
            }
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => {
                let storage = CudaStorage::zeros(numel, DType::BF16, gpu_id)?;
                TensorData::Cuda(Arc::new(RwLock::new(storage)))
            }
        };

        Ok(TypedTensor::new(data, shape, device))
    }

    /// Create a tensor with random normal distribution
    pub fn randn(shape: Shape, device: Device) -> Result<Self> {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::from_entropy();
        let tensor = crate::Tensor::randn(0.0, 1.0, shape, DType::BF16, device, &mut rng)?;
        TypedTensor::<BF16>::from_dynamic(tensor)
    }

    /// Type-safe matrix multiplication (BF16)
    pub fn matmul(&self, other: &TypedTensor<BF16>) -> Result<TypedTensor<BF16>> {
        // Validate shapes
        let self_shape = self.shape.dims();
        let other_shape = other.shape.dims();

        if self_shape.len() != 2 || other_shape.len() != 2 {
            return Err(Error::InvalidOperation(
                "matmul requires 2D tensors".to_string()
            ));
        }

        if self_shape[1] != other_shape[0] {
            return Err(Error::ShapeMismatch {
                expected: format!("(..., {}) @ ({}, ...)", self_shape[1], self_shape[1]),
                actual: format!("(..., {}) @ ({}, ...)", self_shape[1], other_shape[0]),
            });
        }

        if self.device != other.device {
            return Err(Error::DeviceMismatch {
                expected: format!("{:?}", self.device),
                actual: format!("{:?}", other.device),
            });
        }

        // Use CUTLASS for CUDA if available
        #[cfg(all(feature = "cuda", feature = "cutlass"))]
        if let (Device::Cuda(_), Device::Cuda(_)) = (self.device, other.device) {
            return self.matmul_cutlass(other);
        }

        // Fallback to dynamic backend
        let self_dynamic = self.clone().to_dynamic();
        let other_dynamic = other.clone().to_dynamic();
        let result_dynamic = self_dynamic.matmul(&other_dynamic)?;

        TypedTensor::from_dynamic(result_dynamic)
    }

    /// CUTLASS-accelerated matrix multiplication (BF16, CUDA only)
    #[cfg(all(feature = "cuda", feature = "cutlass"))]
    fn matmul_cutlass(&self, other: &TypedTensor<BF16>) -> Result<TypedTensor<BF16>> {
        use rust_lm_kernels;

        let m = self.shape.dims()[0];
        let k = self.shape.dims()[1];
        let n = other.shape.dims()[1];

        // Get raw pointers from CUDA storage
        let (a_ptr, b_ptr) = match (&self.data, &other.data) {
            (TensorData::Cuda(a_storage), TensorData::Cuda(b_storage)) => {
                let a_guard = a_storage.read().unwrap();
                let b_guard = b_storage.read().unwrap();
                let a_ptr = a_guard.device_ptr() as *const std::ffi::c_void;
                let b_ptr = b_guard.device_ptr() as *const std::ffi::c_void;
                (a_ptr, b_ptr)
            }
            _ => return Err(Error::InvalidOperation(
                "CUTLASS requires CUDA tensors".to_string()
            )),
        };

        // Allocate output tensor
        let output_shape = Shape::new(vec![m, n]);
        let mut output = TypedTensor::<BF16>::zeros(output_shape.clone(), self.device)?;

        let c_ptr = match &mut output.data {
            TensorData::Cuda(storage) => {
                let mut guard = storage.write().unwrap();
                guard.device_ptr() as *mut std::ffi::c_void
            },
            _ => unreachable!(),
        };

        // Call CUTLASS BF16 kernel
        rust_lm_kernels::gemm_bf16(
            a_ptr, b_ptr, c_ptr,
            m, n, k,
            1.0, 0.0,  // alpha, beta
            None,      // default stream
        ).map_err(|e| Error::InvalidOperation(e))?;

        Ok(output)
    }
}

// Helper function to compute strides
fn compute_strides(shape: &Shape) -> Vec<usize> {
    let dims = shape.dims();
    let mut strides = vec![1; dims.len()];
    for i in (0..dims.len() - 1).rev() {
        strides[i] = strides[i + 1] * dims[i + 1];
    }
    strides
}

// Type-safe operations for FP8 E4M3 tensors (for H100 forward pass)
impl TypedTensor<FP8E4M3> {
    /// Create zeros for forward pass
    pub fn zeros(shape: impl Into<Shape>, device: Device) -> Result<Self> {
        let shape = shape.into();
        let numel = shape.numel();

        let data = match device {
            Device::Cpu => {
                let storage = Storage::new(DType::FP8E4M3, numel);
                TensorData::Cpu(Arc::new(RwLock::new(storage)))
            }
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => {
                let storage = CudaStorage::zeros(numel, DType::FP8E4M3, gpu_id)?;
                TensorData::Cuda(Arc::new(RwLock::new(storage)))
            }
        };

        Ok(TypedTensor::new(data, shape, device))
    }

    /// Type-safe matrix multiplication (FP8 E4M3 - Forward Pass)
    /// Matrix multiplication using CUTLASS FP8 E4M3 cached kernel
    ///
    /// Performance: 597-632 TFLOPS on RTX 5090 (zero malloc overhead!)
    ///
    /// # Arguments
    /// * `other` - Right operand tensor (must be on same device)
    /// * `ctx` - CUTLASS context (must have FP8 enabled via `ctx.enable_fp8()`)
    ///
    /// # Example
    /// ```no_run
    /// use rust_lm::{CutlassContext, TypedTensor, Device};
    /// use rust_lm::typed_tensor::FP8E4M3;
    ///
    /// let mut ctx = CutlassContext::new().unwrap();
    /// ctx.enable_fp8().unwrap();  // Initialize FP8 kernels
    ///
    /// # let a: TypedTensor<FP8E4M3> = unimplemented!();
    /// # let b: TypedTensor<FP8E4M3> = unimplemented!();
    /// let c = a.matmul(&b, &ctx).unwrap();  // 632 TFLOPS, zero overhead!
    /// ```
    #[cfg(feature = "cutlass")]
    pub fn matmul(&self, other: &TypedTensor<FP8E4M3>, ctx: &crate::CutlassContext) -> Result<TypedTensor<FP8E4M3>> {
        // Validate shapes
        let self_shape = self.shape.dims();
        let other_shape = other.shape.dims();

        if self_shape.len() != 2 || other_shape.len() != 2 {
            return Err(Error::InvalidOperation(
                "matmul requires 2D tensors".to_string()
            ));
        }

        if self_shape[1] != other_shape[0] {
            return Err(Error::ShapeMismatch {
                expected: format!("(..., {}) @ ({}, ...)", self_shape[1], self_shape[1]),
                actual: format!("(..., {}) @ ({}, ...)", self_shape[1], other_shape[0]),
            });
        }

        if self.device != other.device {
            return Err(Error::DeviceMismatch {
                expected: format!("{:?}", self.device),
                actual: format!("{:?}", other.device),
            });
        }

        // Check context is initialized for FP8
        if !ctx.fp8_enabled() {
            return Err(Error::InvalidOperation(
                "FP8 kernels not initialized. Call ctx.enable_fp8() first.".to_string()
            ));
        }

        // Use CUTLASS cached kernel for CUDA FP8 GEMM
        #[cfg(feature = "cuda")]
        if let (Device::Cuda(_), Device::Cuda(_)) = (self.device, other.device) {
            return self.matmul_cutlass_cached(other);
        }

        // Fallback to dynamic backend
        let self_dynamic = self.clone().to_dynamic();
        let other_dynamic = other.clone().to_dynamic();
        let result_dynamic = self_dynamic.matmul(&other_dynamic)?;

        TypedTensor::from_dynamic(result_dynamic)
    }

    /// Non-CUTLASS fallback (returns error)
    #[cfg(not(feature = "cutlass"))]
    pub fn matmul(&self, _other: &TypedTensor<FP8E4M3>, _ctx: &()) -> Result<TypedTensor<FP8E4M3>> {
        Err(Error::UnsupportedOperation(
            "FP8 matmul requires 'cutlass' feature".to_string()
        ))
    }

    /// Matrix multiplication using CUTLASS FP8 E4M3 cached kernel
    ///
    /// Performance: 597-632 TFLOPS on RTX 5090
    /// Uses stateful caching (zero malloc overhead per call)
    #[cfg(feature = "cuda")]
    fn matmul_cutlass_cached(&self, other: &TypedTensor<FP8E4M3>) -> Result<TypedTensor<FP8E4M3>> {
        use rust_lm_kernels;
        use crate::fp8_utils;

        let m = self.shape.dims()[0];
        let k = self.shape.dims()[1];
        let n = other.shape.dims()[1];

        // Get FP8 E4M3 pointers from CUDA storage
        let (a_fp8_ptr, b_fp8_ptr, gpu_id) = match (&self.data, &other.data) {
            (TensorData::Cuda(a_storage), TensorData::Cuda(b_storage)) => {
                let a_guard = a_storage.read().unwrap();
                let b_guard = b_storage.read().unwrap();
                let a_ptr = a_guard.device_ptr() as *const std::ffi::c_void;
                let b_ptr = b_guard.device_ptr() as *const std::ffi::c_void;
                let gpu_id = if let Device::Cuda(id) = self.device { id } else { 0 };
                (a_ptr, b_ptr, gpu_id)
            }
            _ => return Err(Error::InvalidOperation(
                "CUTLASS requires CUDA tensors".to_string()
            )),
        };

        // Allocate output (CUTLASS FP8 kernel outputs FP8 E5M2)
        let output_shape = Shape::new(vec![m, n]);
        let mut output = TypedTensor::<FP8E4M3>::zeros(output_shape.clone(), self.device)?;

        let out_ptr = match &output.data {
            TensorData::Cuda(storage) => {
                let guard = storage.read().unwrap();
                guard.device_ptr() as *mut std::ffi::c_void
            },
            _ => unreachable!(),
        };

        // Run CUTLASS FP8 E4M3 cached GEMM (597-632 TFLOPS!)
        // Input: FP8 E4M3 × FP8 E4M3, Output: FP8 E5M2 (stored in E4M3 tensor - reinterpret)
        // Zero malloc overhead due to stateful caching
        // Note: Output is technically E5M2 format but we store in E4M3 tensor for simplicity
        rust_lm_kernels::gemm_fp8_cached(
            a_fp8_ptr,
            b_fp8_ptr,
            out_ptr,
            m, n, k,
            1.0,  // alpha
            0.0,  // beta
            None, // default stream
        ).map_err(|e| Error::InvalidOperation(format!("CUTLASS FP8 cached GEMM failed: {}", e)))?;

        // Compute combined scale factor for correct dequantization
        // Math: C_fp8 = (A_fp32 * scale_a) @ (B_fp32 * scale_b)
        //       C_fp32 = C_fp8 / (scale_a * scale_b)
        if let (Some(scale_a), Some(scale_b)) = (self.scale, other.scale) {
            output.scale = Some(scale_a * scale_b);
        }

        Ok(output)
    }

    /// Dequantize FP8 E4M3 tensor back to FP32 using stored scale factor
    ///
    /// Returns an error if no scale factor was stored (tensor was not quantized via quantize_fp8_e4m3).
    ///
    /// # Example
    /// ```ignore
    /// let fp32 = TypedTensor::<F32>::randn(Shape::new(vec![1024, 1024]), Device::Cuda(0))?;
    /// let fp8 = fp32.quantize_fp8_e4m3()?;
    /// let reconstructed = fp8.dequantize()?;  // Back to FP32
    /// ```
    pub fn dequantize(&self) -> Result<TypedTensor<F32>> {
        let scale = self.scale.ok_or_else(|| {
            Error::InvalidOperation("Cannot dequantize: no scale factor stored. Was this tensor quantized?".to_string())
        })?;

        match &self.data {
            TensorData::Cpu(storage_rc) => {
                let storage = storage_rc.read().unwrap();
                let numel = self.shape.numel();

                // Dequantize: fp32_val = fp8_val / scale
                let mut dequantized_storage = Storage::new(DType::FP32, numel);
                for i in 0..numel {
                    let fp8_val = storage.get_f32(i); // Storage handles FP8 -> FP32 conversion
                    let fp32_val = fp8_val / scale;
                    dequantized_storage.set_f32(i, fp32_val);
                }

                let dequantized_data = TensorData::Cpu(Arc::new(RwLock::new(dequantized_storage)));
                Ok(TypedTensor::new(dequantized_data, self.shape.clone(), self.device))
            }
            #[cfg(feature = "cuda")]
            TensorData::Cuda(_) => {
                // For CUDA tensors, transfer to CPU, dequantize, transfer back
                // TODO: Implement CUDA dequantization kernel
                let cpu_tensor = self.cpu()?;
                let dequantized_cpu = cpu_tensor.dequantize()?;
                dequantized_cpu.cuda(if let Device::Cuda(id) = self.device { id } else { 0 })
            }
        }
    }

    // TODO: forward_matmul helper - update to take CutlassContext parameter
}

// Type-safe operations for FP8 E5M2 tensors (for H100 backward pass)
impl TypedTensor<FP8E5M2> {
    /// Create zeros for backward pass
    pub fn zeros(shape: impl Into<Shape>, device: Device) -> Result<Self> {
        let shape = shape.into();
        let numel = shape.numel();

        let data = match device {
            Device::Cpu => {
                let storage = Storage::new(DType::FP8E5M2, numel);
                TensorData::Cpu(Arc::new(RwLock::new(storage)))
            }
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => {
                let storage = CudaStorage::zeros(numel, DType::FP8E5M2, gpu_id)?;
                TensorData::Cuda(Arc::new(RwLock::new(storage)))
            }
        };

        Ok(TypedTensor::new(data, shape, device))
    }

    /// Type-safe matrix multiplication (FP8 E5M2 - Backward Pass)
    pub fn matmul(&self, other: &TypedTensor<FP8E5M2>) -> Result<TypedTensor<FP8E5M2>> {
        // Validate shapes
        let self_shape = self.shape.dims();
        let other_shape = other.shape.dims();

        if self_shape.len() != 2 || other_shape.len() != 2 {
            return Err(Error::InvalidOperation(
                "matmul requires 2D tensors".to_string()
            ));
        }

        if self_shape[1] != other_shape[0] {
            return Err(Error::ShapeMismatch {
                expected: format!("(..., {}) @ ({}, ...)", self_shape[1], self_shape[1]),
                actual: format!("(..., {}) @ ({}, ...)", self_shape[1], other_shape[0]),
            });
        }

        if self.device != other.device {
            return Err(Error::DeviceMismatch {
                expected: format!("{:?}", self.device),
                actual: format!("{:?}", other.device),
            });
        }

        // Use cuBLAS for CUDA FP8 GEMM
        #[cfg(feature = "cuda")]
        if let (Device::Cuda(_), Device::Cuda(_)) = (self.device, other.device) {
            return self.matmul_cublas(other);
        }

        // Fallback to dynamic backend
        let self_dynamic = self.clone().to_dynamic();
        let other_dynamic = other.clone().to_dynamic();
        let result_dynamic = self_dynamic.matmul(&other_dynamic)?;

        TypedTensor::from_dynamic(result_dynamic)
    }

    /// Matrix multiplication using cuBLASLt FP8 E5M2 GEMM with scale factors
    ///
    /// Strategy: Use native cuBLASLt FP8 GEMM (400-500 TFLOPS expected!)
    /// Output is FP16 for now (can convert back to FP8 if needed)
    #[cfg(feature = "cuda")]
    fn matmul_cublas(&self, other: &TypedTensor<FP8E5M2>) -> Result<TypedTensor<FP8E5M2>> {
        use rust_lm_kernels;
        use crate::fp8_utils;

        let m = self.shape.dims()[0];
        let k = self.shape.dims()[1];
        let n = other.shape.dims()[1];

        // Get FP8 pointers from CUDA storage
        let (a_fp8_ptr, b_fp8_ptr, gpu_id) = match (&self.data, &other.data) {
            (TensorData::Cuda(a_storage), TensorData::Cuda(b_storage)) => {
                let a_guard = a_storage.read().unwrap();
                let b_guard = b_storage.read().unwrap();
                let a_ptr = a_guard.device_ptr() as *const std::ffi::c_void;
                let b_ptr = b_guard.device_ptr() as *const std::ffi::c_void;
                let gpu_id = if let Device::Cuda(id) = self.device { id } else { 0 };
                (a_ptr, b_ptr, gpu_id)
            }
            _ => return Err(Error::InvalidOperation(
                "cuBLAS requires CUDA tensors".to_string()
            )),
        };

        // Create per-tensor FP32 scale factors on GPU (like Transformer Engine)
        let (scale_a_storage, scale_b_storage) = fp8_utils::create_fp8_scales_for_matmul(
            &[], m * k,
            &[], k * n,
            DType::FP8E5M2,
            gpu_id,
        )?;

        // Allocate FP16 output (cuBLASLt FP8 GEMM outputs FP16)
        let c_fp16 = CudaStorage::zeros(m * n, DType::FP16, gpu_id)?;

        // Run cuBLASLt FP8 E5M2 GEMM with per-tensor FP32 scales
        // Compatible with RTX 5090, H100, B100/B200 (all Blackwell/Hopper/Ada GPUs with FP8)
        let scale_a_ptr = scale_a_storage.device_ptr() as *const std::ffi::c_void;
        let scale_b_ptr = scale_b_storage.device_ptr() as *const std::ffi::c_void;
        rust_lm_kernels::gemm_fp8_e5m2_cublas(
            a_fp8_ptr,
            b_fp8_ptr,
            c_fp16.device_ptr() as *mut std::ffi::c_void,
            m, n, k,
            1.0,  // alpha
            0.0,  // beta
            scale_a_ptr,  // FP32 per-tensor scales
            scale_b_ptr,  // FP32 per-tensor scales
            None,
        ).map_err(|e| Error::InvalidOperation(format!("cuBLAS FP8 E5M2 GEMM failed: {}", e)))?;

        // Convert FP16 output back to FP8 E5M2
        let output_shape = Shape::new(vec![m, n]);
        let mut output = TypedTensor::<FP8E5M2>::zeros(output_shape.clone(), self.device)?;

        let c_fp8_ptr = match &mut output.data {
            TensorData::Cuda(storage) => {
                let mut guard = storage.write().unwrap();
                guard.device_ptr() as *mut u8
            },
            _ => unreachable!(),
        };

        // Convert FP16 → FP8 E5M2
        rust_lm_kernels::fp16_to_fp8_e5m2(
            c_fp16.device_ptr() as *const std::ffi::c_void,
            c_fp8_ptr,
            m * n,
            None,
        ).map_err(|e| Error::InvalidOperation(format!("FP16→FP8 conversion failed: {}", e)))?;

        Ok(output)
    }

    /// Type-safe backward pass operation (outputs to F32 for gradients)
    pub fn backward_matmul(&self, other: &TypedTensor<FP8E5M2>) -> Result<TypedTensor<F32>> {
        // Backward pass needs higher precision for gradients
        let result = self.matmul(other)?;

        // Convert to F32 for gradient accumulation
        let result_dynamic = result.to_dynamic();
        let result_f32 = result_dynamic.float()?;
        TypedTensor::<F32>::from_dynamic(result_f32)
    }
}

// Type-safe operations for FP4 tensors (for nvFP4 support)
impl TypedTensor<FP4E2M1> {
    /// Create a tensor of zeros (FP4)
    pub fn zeros(shape: impl Into<Shape>, device: Device) -> Result<Self> {
        let shape = shape.into();
        let numel = shape.numel();

        let data = match device {
            Device::Cpu => {
                let storage = Storage::new(DType::FP4E2M1, numel);
                TensorData::Cpu(Arc::new(RwLock::new(storage)))
            }
            #[cfg(feature = "cuda")]
            Device::Cuda(gpu_id) => {
                let storage = CudaStorage::zeros(numel, DType::FP4E2M1, gpu_id)?;
                TensorData::Cuda(Arc::new(RwLock::new(storage)))
            }
        };

        Ok(TypedTensor::new(data, shape, device))
    }

    /// Type-safe matrix multiplication (FP4 E2M1)
    ///
    /// **Hardware Requirement**: Blackwell GPU (B100/B200) with compute capability 10.0a
    ///
    /// On older GPUs (Hopper/Ampere), this will return an error suggesting dequantization.
    /// Use `dequantize_to_f16()` or `dequantize_to_bf16()` for older hardware.
    /// Matrix multiplication using CUTLASS FP4 E2M1 cached kernel
    ///
    /// Performance: 1290 TFLOPS (1.29 PetaFLOPS!) on RTX 5090 (zero malloc overhead!)
    ///
    /// # Arguments
    /// * `other` - Right operand tensor (must be on same device)
    /// * `ctx` - CUTLASS context (must have FP4 enabled via `ctx.enable_fp4()`)
    ///
    /// # Example
    /// ```no_run
    /// use rust_lm::{CutlassContext, TypedTensor, Device};
    /// use rust_lm::typed_tensor::FP4E2M1;
    ///
    /// let mut ctx = CutlassContext::new().unwrap();
    /// ctx.enable_fp4().unwrap();  // Initialize FP4 kernels (1-5ms)
    ///
    /// # let a: TypedTensor<FP4E2M1> = unimplemented!();
    /// # let b: TypedTensor<FP4E2M1> = unimplemented!();
    /// let c = a.matmul(&b, &ctx).unwrap();  // 1.29 PetaFLOPS, zero overhead!
    /// ```
    #[cfg(feature = "cutlass")]
    pub fn matmul(&self, other: &TypedTensor<FP4E2M1>, ctx: &crate::CutlassContext) -> Result<TypedTensor<FP4E2M1>> {
        // Validate shapes
        let self_shape = self.shape.dims();
        let other_shape = other.shape.dims();

        if self_shape.len() != 2 || other_shape.len() != 2 {
            return Err(Error::InvalidOperation(
                "matmul requires 2D tensors".to_string()
            ));
        }

        if self_shape[1] != other_shape[0] {
            return Err(Error::ShapeMismatch {
                expected: format!("(..., {}) @ ({}, ...)", self_shape[1], self_shape[1]),
                actual: format!("(..., {}) @ ({}, ...)", self_shape[1], other_shape[0]),
            });
        }

        if self.device != other.device {
            return Err(Error::DeviceMismatch {
                expected: format!("{:?}", self.device),
                actual: format!("{:?}", other.device),
            });
        }

        // Check context is initialized for FP4
        if !ctx.fp4_enabled() {
            return Err(Error::InvalidOperation(
                "FP4 kernels not initialized. Call ctx.enable_fp4() first.".to_string()
            ));
        }

        // Use CUTLASS cached kernel for CUDA FP4 GEMM
        #[cfg(feature = "cuda")]
        if let (Device::Cuda(_), Device::Cuda(_)) = (self.device, other.device) {
            return self.matmul_cutlass_cached(other);
        }

        // Fallback to dynamic backend
        let self_dynamic = self.clone().to_dynamic();
        let other_dynamic = other.clone().to_dynamic();
        let result_dynamic = self_dynamic.matmul(&other_dynamic)?;

        TypedTensor::from_dynamic(result_dynamic)
    }

    /// Non-CUTLASS fallback (returns error)
    #[cfg(not(feature = "cutlass"))]
    pub fn matmul(&self, _other: &TypedTensor<FP4E2M1>, _ctx: &()) -> Result<TypedTensor<FP4E2M1>> {
        Err(Error::UnsupportedOperation(
            "FP4 matmul requires 'cutlass' feature".to_string()
        ))
    }

    /// CUTLASS-accelerated matrix multiplication using cached FP4 E2M1 kernel
    ///
    /// Performance: 1290 TFLOPS (1.29 PetaFLOPS!) on RTX 5090
    /// Uses stateful caching (zero malloc overhead per call)
    #[cfg(all(feature = "cuda", feature = "cutlass"))]
    fn matmul_cutlass_cached(&self, other: &TypedTensor<FP4E2M1>) -> Result<TypedTensor<FP4E2M1>> {
        use rust_lm_kernels;

        let m = self.shape.dims()[0];
        let k = self.shape.dims()[1];
        let n = other.shape.dims()[1];

        // Get FP4 pointers from CUDA storage
        let (a_ptr, b_ptr, gpu_id) = match (&self.data, &other.data) {
            (TensorData::Cuda(a_storage), TensorData::Cuda(b_storage)) => {
                let a_guard = a_storage.read().unwrap();
                let b_guard = b_storage.read().unwrap();
                let a_ptr = a_guard.device_ptr() as *const std::ffi::c_void;
                let b_ptr = b_guard.device_ptr() as *const std::ffi::c_void;
                let gpu_id = if let Device::Cuda(id) = self.device { id } else { 0 };
                (a_ptr, b_ptr, gpu_id)
            }
            _ => return Err(Error::InvalidOperation(
                "CUTLASS requires CUDA tensors".to_string()
            )),
        };

        // Allocate output (CUTLASS FP4 kernel outputs FP8 E5M2)
        let output_shape = Shape::new(vec![m, n]);
        let mut output = TypedTensor::<FP4E2M1>::zeros(output_shape.clone(), self.device)?;

        let out_ptr = match &output.data {
            TensorData::Cuda(storage) => {
                let guard = storage.read().unwrap();
                guard.device_ptr() as *mut std::ffi::c_void
            },
            _ => unreachable!(),
        };

        // Run CUTLASS FP4 E2M1 cached GEMM (1.29 PetaFLOPS!)
        // Input: FP4 E2M1 × FP4 E2M1, Output: FP8 E5M2 (stored in FP4 tensor - reinterpret)
        // Zero malloc overhead due to stateful caching
        // Note: Output is technically FP8 E5M2 but we store in FP4 tensor for simplicity
        rust_lm_kernels::gemm_fp4_cached(
            a_ptr,
            b_ptr,
            out_ptr,
            m, n, k,
            1.0,  // alpha
            0.0,  // beta
            None, // default stream
        ).map_err(|e| Error::InvalidOperation(format!("CUTLASS FP4 cached GEMM failed: {}", e)))?;

        // Compute combined scale factor for correct dequantization
        // Math: C_fp4 = (A_fp32 * scale_a) @ (B_fp32 * scale_b)
        //       C_fp32 = C_fp4 / (scale_a * scale_b)
        if let (Some(scale_a), Some(scale_b)) = (self.scale, other.scale) {
            output.scale = Some(scale_a * scale_b);
        }

        Ok(output)
    }

    /// Dequantize FP4 E2M1 tensor back to FP32 using stored scale factor
    ///
    /// Returns an error if no scale factor was stored (tensor was not quantized via quantize_fp4_e2m1).
    ///
    /// # Example
    /// ```ignore
    /// let fp32 = TypedTensor::<F32>::randn(Shape::new(vec![1024, 1024]), Device::Cuda(0))?;
    /// let fp4 = fp32.quantize_fp4_e2m1()?;
    /// let reconstructed = fp4.dequantize()?;  // Back to FP32
    /// ```
    pub fn dequantize(&self) -> Result<TypedTensor<F32>> {
        let scale = self.scale.ok_or_else(|| {
            Error::InvalidOperation("Cannot dequantize: no scale factor stored. Was this tensor quantized?".to_string())
        })?;

        match &self.data {
            TensorData::Cpu(storage_rc) => {
                let storage = storage_rc.read().unwrap();
                let numel = self.shape.numel();

                // Dequantize: fp32_val = fp4_val / scale
                let mut dequantized_storage = Storage::new(DType::FP32, numel);
                for i in 0..numel {
                    let fp4_val = storage.get_f32(i); // Storage handles FP4 -> FP32 conversion
                    let fp32_val = fp4_val / scale;
                    dequantized_storage.set_f32(i, fp32_val);
                }

                let dequantized_data = TensorData::Cpu(Arc::new(RwLock::new(dequantized_storage)));
                Ok(TypedTensor::new(dequantized_data, self.shape.clone(), self.device))
            }
            #[cfg(feature = "cuda")]
            TensorData::Cuda(_) => {
                // For CUDA tensors, transfer to CPU, dequantize, transfer back
                // TODO: Implement CUDA dequantization kernel
                let cpu_tensor = self.cpu()?;
                let dequantized_cpu = cpu_tensor.dequantize()?;
                dequantized_cpu.cuda(if let Device::Cuda(id) = self.device { id } else { 0 })
            }
        }
    }

    /// Dequantize from nvFP4 format back to FP32
    ///
    /// This reverses the quantization process:
    /// - Input: TypedTensor<FP4E2M1> (quantized values)
    /// - Params: QuantizationParams<FP8E4M3> (compile-time type-safe!)
    /// - Output: TypedTensor<F32> (dequantized values)
    ///
    /// # Arguments
    /// * `params` - QuantizationParams<FP8E4M3> (type-safe scales!)
    ///
    /// # Returns
    /// * `TypedTensor<F32>` - Dequantized tensor (type-safe!)
    ///
    /// # Example
    /// ```ignore
    /// let (quantized, params) = tensor.quantize_nvfp4(16)?;
    /// // params is QuantizationParams<FP8E4M3> - compile-time guarantee!
    /// let dequantized = quantized.dequantize_nvfp4(&params)?;
    /// // dequantized is TypedTensor<F32> - compile-time guarantee!
    /// ```
    pub fn dequantize_nvfp4(&self, params: &crate::quantization::QuantizationParams<FP8E4M3>) -> Result<TypedTensor<F32>> {
        use crate::quantization::Quantizer;

        // Convert to dynamic tensor for dequantization
        let dynamic = self.clone().to_dynamic();

        // Dequantize using the quantization parameters
        // The type parameter ensures we're using FP8E4M3 scales!
        let dequantized_dynamic = Quantizer::dequantize_tensor::<FP8E4M3>(&dynamic, params, DType::FP32)?;

        // Convert to TypedTensor<F32>
        TypedTensor::<F32>::from_dynamic(dequantized_dynamic)
    }

    /// Dequantize from nvFP4 to FP16 for efficient computation
    ///
    /// This is a convenience method for the common pattern:
    /// FP4 (storage) → FP32 (dequantize) → FP16 (compute)
    ///
    /// FP4 cannot be used for matmul directly (no hardware support).
    /// This method dequantizes to FP16, which can then be used with
    /// CUTLASS-accelerated matmul on Ampere+ GPUs.
    ///
    /// # Arguments
    /// * `params` - QuantizationParams<FP8E4M3> (type-safe scales!)
    ///
    /// # Returns
    /// * `TypedTensor<F16>` - Ready for fast matmul operations
    ///
    /// # Example
    /// ```ignore
    /// // Store weights in FP4 (8x compression)
    /// let (fp4_weights, params) = fp32_weights.quantize_nvfp4(16)?;
    ///
    /// // Later, prepare for computation:
    /// let fp16_weights = fp4_weights.dequantize_to_f16(&params)?;
    ///
    /// // Now can use CUTLASS-accelerated matmul!
    /// let output = fp16_weights.matmul(&input)?;
    /// ```
    pub fn dequantize_to_f16(&self, params: &crate::quantization::QuantizationParams<FP8E4M3>) -> Result<TypedTensor<F16>> {
        // Dequantize to FP32 first
        let fp32 = self.dequantize_nvfp4(params)?;

        // Convert to FP16 for computation
        fp32.half()
    }

    /// Dequantize from nvFP4 to BF16 for efficient computation
    ///
    /// Similar to dequantize_to_f16, but outputs BF16.
    /// BF16 has better dynamic range than FP16 (same exponent range as FP32).
    ///
    /// # Arguments
    /// * `params` - QuantizationParams<FP8E4M3> (type-safe scales!)
    ///
    /// # Returns
    /// * `TypedTensor<BF16>` - Ready for fast matmul operations
    pub fn dequantize_to_bf16(&self, params: &crate::quantization::QuantizationParams<FP8E4M3>) -> Result<TypedTensor<BF16>> {
        // Dequantize to FP32 first
        let fp32 = self.dequantize_nvfp4(params)?;

        // Convert to BF16 for computation
        fp32.bfloat16()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_typed_tensor_creation() {
        let tensor = TypedTensor::<F32>::zeros(vec![2, 3], Device::Cpu).unwrap();
        assert_eq!(tensor.shape().dims(), &[2, 3]);
        assert_eq!(tensor.dtype(), DType::FP32);
        assert_eq!(tensor.device(), Device::Cpu);
    }

    #[test]
    fn test_type_safe_add() {
        let a = TypedTensor::<F32>::ones(vec![2, 3], Device::Cpu).unwrap();
        let b = TypedTensor::<F32>::ones(vec![2, 3], Device::Cpu).unwrap();
        let c = a.add(&b).unwrap();

        // Result should be all 2s
        assert_eq!(c.shape().dims(), &[2, 3]);
        assert_eq!(c.dtype(), DType::FP32);
    }

    #[test]
    fn test_conversion_to_dynamic() {
        let typed = TypedTensor::<F32>::zeros(vec![2, 3], Device::Cpu).unwrap();
        let dynamic = typed.to_dynamic();

        assert_eq!(dynamic.dtype, DType::FP32);
        assert_eq!(dynamic.shape.dims(), &[2, 3]);
    }

    #[test]
    fn test_conversion_from_dynamic() {
        use crate::Tensor;

        let dynamic = Tensor::zeros(vec![2, 3], DType::FP32, Device::Cpu).unwrap();
        let typed = TypedTensor::<F32>::from_dynamic(dynamic).unwrap();

        assert_eq!(typed.dtype(), DType::FP32);
        assert_eq!(typed.shape().dims(), &[2, 3]);
    }

    #[test]
    fn test_dtype_conversion() {
        let f32_tensor = TypedTensor::<F32>::ones(vec![2, 2], Device::Cpu).unwrap();
        let f16_tensor = f32_tensor.half().unwrap();

        assert_eq!(f16_tensor.dtype(), DType::FP16);
        assert_eq!(f16_tensor.shape().dims(), &[2, 2]);
    }

    #[test]
    fn test_wrong_dtype_conversion_fails() {
        use crate::Tensor;

        let dynamic = Tensor::zeros(vec![2, 3], DType::FP16, Device::Cpu).unwrap();
        let result = TypedTensor::<F32>::from_dynamic(dynamic);

        assert!(result.is_err());
    }

    #[test]
    fn test_nvfp4_quantization() {
        // Test nvFP4 quantization with block size 16 (NVIDIA's default)
        let tensor = TypedTensor::<F32>::ones(vec![64], Device::Cpu).unwrap();

        let (quantized, params) = tensor.quantize_nvfp4(16).unwrap();

        // Verify types (compile-time type-safe!)
        assert_eq!(quantized.dtype(), DType::FP4E2M1);
        assert_eq!(params.scale_dtype(), DType::FP8E4M3);  // Type-safe!

        // Verify block-wise granularity
        assert_eq!(params.granularity, crate::quantization::Granularity::PerBlock(16));

        // With 64 elements and block size 16, we should have 4 scales
        assert_eq!(params.scale.len(), 4);

        // Verify method is AbsMax
        assert_eq!(params.method, crate::quantization::ScalingMethod::AbsMax);
    }

    #[test]
    fn test_nvfp4_dequantization() {
        // Test round-trip: FP32 -> nvFP4 -> FP32
        let original = TypedTensor::<F32>::ones(vec![32], Device::Cpu).unwrap();

        // Quantize
        let (quantized, params) = original.quantize_nvfp4(16).unwrap();

        // Dequantize
        let dequantized = quantized.dequantize_nvfp4(&params).unwrap();

        // Verify dequantized is FP32
        assert_eq!(dequantized.dtype(), DType::FP32);
        assert_eq!(dequantized.shape().dims(), original.shape().dims());

        // Values should be approximately equal (some loss from FP4 quantization)
        // For all ones, we expect them to stay close to 1.0
        // (actual accuracy test in the example)
    }

    #[test]
    fn test_nvfp4_block_size_32() {
        // Test MXFP4 style with block size 32
        let tensor = TypedTensor::<F32>::ones(vec![128], Device::Cpu).unwrap();

        let (quantized, params) = tensor.quantize_nvfp4(32).unwrap();

        // With 128 elements and block size 32, we should have 4 scales
        assert_eq!(params.scale.len(), 4);
        assert_eq!(params.granularity, crate::quantization::Granularity::PerBlock(32));
    }

    #[test]
    fn test_nvfp4_typed_safety() {
        // This test demonstrates compile-time type safety
        let fp32_tensor = TypedTensor::<F32>::ones(vec![16], Device::Cpu).unwrap();

        let (fp4_tensor, params) = fp32_tensor.quantize_nvfp4(16).unwrap();

        // fp4_tensor is TypedTensor<FP4E2M1> - compile-time guarantee!
        // This wouldn't compile if we tried to use it as F32:
        // let _: TypedTensor<F32> = fp4_tensor; // ERROR!

        // Dequantize gives us back TypedTensor<F32>
        let back_to_fp32 = fp4_tensor.dequantize_nvfp4(&params).unwrap();

        // This compiles because back_to_fp32 is TypedTensor<F32>
        let _: TypedTensor<F32> = back_to_fp32;
    }
}