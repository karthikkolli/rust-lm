//! CPU backend implementation

use crate::{Backend, Tensor, Shape, Device};
use crate::storage::Storage;
use crate::tensor::{TensorData, TENSOR_ID_COUNTER};
use std::sync::{Arc, RwLock};
use std::sync::atomic::{AtomicU64, Ordering};

pub struct CpuBackend;

impl CpuBackend {
    pub fn new() -> Self {
        CpuBackend
    }

    /// Map linear index in output tensor to indices in input tensor with broadcasting
    fn broadcast_index(output_idx: usize, output_shape: &crate::Shape, input_shape: &crate::Shape) -> usize {
        let output_dims = output_shape.dims();
        let input_dims = input_shape.dims();
        let output_rank = output_shape.rank();
        let input_rank = input_shape.rank();

        // Convert linear index to multi-dimensional indices for output
        let mut output_indices = vec![0; output_rank];
        let mut remaining = output_idx;
        for i in (0..output_rank).rev() {
            output_indices[i] = remaining % output_dims[i];
            remaining /= output_dims[i];
        }

        // Map to input indices (broadcasting from right)
        let mut input_indices = vec![0; input_rank];
        for i in 0..input_rank {
            let output_i = output_rank - input_rank + i;
            if output_i < output_rank {
                let output_dim_val = output_indices[output_i];
                // If input dim is 1, use index 0 (broadcasting)
                input_indices[i] = if input_dims[i] == 1 { 0 } else { output_dim_val };
            }
        }

        // Convert multi-dimensional indices back to linear index for input
        let mut input_idx = 0;
        let mut stride = 1;
        for i in (0..input_rank).rev() {
            input_idx += input_indices[i] * stride;
            stride *= input_dims[i];
        }

        input_idx
    }

    fn get_cpu_data_f32(tensor: &Tensor) -> crate::Result<Vec<f32>> {
        if tensor.device() != &Device::Cpu {
            return Err(crate::Error::BackendError(
                "Cannot access non-CPU tensor from CPU backend".into()
            ));
        }

        let storage = match &tensor.data {
            crate::tensor::TensorData::Cpu(storage) => storage.read().unwrap(),
            #[cfg(feature = "cuda")]
            crate::tensor::TensorData::Cuda(_) => {
                return Err(crate::Error::BackendError(
                    "Cannot access CUDA tensor from CPU backend".into()
                ));
            }
        };

        let shape = tensor.shape();
        let numel = shape.numel();
        let mut data = Vec::with_capacity(numel);

        // Stride-aware access for lazy operations
        if shape.rank() == 0 {
            // Scalar
            data.push(storage.get_f32(tensor.offset));
        } else if shape.rank() == 1 {
            // 1D tensor
            for i in 0..shape.dims()[0] {
                let idx = tensor.offset + i * tensor.strides[0];
                data.push(storage.get_f32(idx));
            }
        } else if shape.rank() == 2 {
            // 2D tensor (most common case)
            for i in 0..shape.dims()[0] {
                for j in 0..shape.dims()[1] {
                    let idx = tensor.offset + i * tensor.strides[0] + j * tensor.strides[1];
                    data.push(storage.get_f32(idx));
                }
            }
        } else {
            // General N-D case
            let mut indices = vec![0; shape.rank()];
            for _ in 0..numel {
                let mut idx = tensor.offset;
                for (i, &dim_idx) in indices.iter().enumerate() {
                    idx += dim_idx * tensor.strides[i];
                }
                data.push(storage.get_f32(idx));

                // Increment indices (odometer style)
                for i in (0..shape.rank()).rev() {
                    indices[i] += 1;
                    if indices[i] < shape.dims()[i] {
                        break;
                    }
                    indices[i] = 0;
                }
            }
        }

        Ok(data)
    }
}

impl Backend for CpuBackend {
    fn add(&self, a: &Tensor, b: &Tensor) -> crate::Result<Tensor> {
        // Compute broadcast shape
        let output_shape = a.shape().broadcast_shape(b.shape())?;

        // Fast path: same shape, contiguous FP32 tensors - zero-copy SIMD
        if a.shape() == b.shape() && a.is_contiguous() && b.is_contiguous() && a.dtype() == crate::DType::FP32 && b.dtype() == crate::DType::FP32 {
            let a_storage = match &a.data {
                crate::tensor::TensorData::Cpu(storage) => storage.read().unwrap(),
                #[cfg(feature = "cuda")]
                _ => return Err(crate::Error::BackendError("Expected CPU tensor".into())),
            };
            let b_storage = match &b.data {
                crate::tensor::TensorData::Cpu(storage) => storage.read().unwrap(),
                #[cfg(feature = "cuda")]
                _ => return Err(crate::Error::BackendError("Expected CPU tensor".into())),
            };

            let numel = a.shape().numel();
            // Use uninit storage - we're writing to every element with SIMD anyway
            let mut result_storage = crate::storage::Storage::new_uninit(crate::DType::FP32, numel);

            // Cast byte slices to f32 slices (zero-copy!)
            let a_slice = unsafe {
                std::slice::from_raw_parts(
                    a_storage.as_bytes().as_ptr() as *const f32,
                    numel
                )
            };
            let b_slice = unsafe {
                std::slice::from_raw_parts(
                    b_storage.as_bytes().as_ptr() as *const f32,
                    numel
                )
            };
            let result_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    result_storage.as_bytes_mut().as_mut_ptr() as *mut f32,
                    numel
                )
            };

            // SIMD add directly on slices
            // Note: Parallelization not beneficial for memory-bound operations
            crate::simd::add_f32_simd(a_slice, b_slice, result_slice)?;

            return Ok(Tensor {
                id: crate::tensor::TENSOR_ID_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                data: crate::tensor::TensorData::Cpu(std::sync::Arc::new(std::sync::RwLock::new(result_storage))),
                shape: output_shape.clone(),
                dtype: crate::DType::FP32,
                device: Device::Cpu,
                offset: 0,
                strides: Tensor::compute_strides(&output_shape),
                grad: Arc::new(RwLock::new(None)),
                grad_fn: Arc::new(RwLock::new(None)),
                requires_grad: false,
                version: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            });
        }

        // General path: with broadcasting support
        let a_data = Self::get_cpu_data_f32(a)?;
        let b_data = Self::get_cpu_data_f32(b)?;
        let output_numel = output_shape.numel();
        let mut result_data = Vec::with_capacity(output_numel);

        for i in 0..output_numel {
            let a_idx = Self::broadcast_index(i, &output_shape, a.shape());
            let b_idx = Self::broadcast_index(i, &output_shape, b.shape());
            result_data.push(a_data[a_idx] + b_data[b_idx]);
        }

        Tensor::from_vec(result_data, output_shape, Device::Cpu)
    }

    fn sub(&self, a: &Tensor, b: &Tensor) -> crate::Result<Tensor> {
        // Compute broadcast shape
        let output_shape = a.shape().broadcast_shape(b.shape())?;

        // Fast path: same shape, contiguous FP32 tensors - zero-copy SIMD
        if a.shape() == b.shape() && a.is_contiguous() && b.is_contiguous() && a.dtype() == crate::DType::FP32 && b.dtype() == crate::DType::FP32 {
            let a_storage = match &a.data {
                crate::tensor::TensorData::Cpu(storage) => storage.read().unwrap(),
                #[cfg(feature = "cuda")]
                _ => return Err(crate::Error::BackendError("Expected CPU tensor".into())),
            };
            let b_storage = match &b.data {
                crate::tensor::TensorData::Cpu(storage) => storage.read().unwrap(),
                #[cfg(feature = "cuda")]
                _ => return Err(crate::Error::BackendError("Expected CPU tensor".into())),
            };

            let numel = a.shape().numel();
            // Use uninit storage - we're writing to every element with SIMD anyway
            let mut result_storage = crate::storage::Storage::new_uninit(crate::DType::FP32, numel);

            let a_slice = unsafe {
                std::slice::from_raw_parts(
                    a_storage.as_bytes().as_ptr() as *const f32,
                    numel
                )
            };
            let b_slice = unsafe {
                std::slice::from_raw_parts(
                    b_storage.as_bytes().as_ptr() as *const f32,
                    numel
                )
            };
            let result_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    result_storage.as_bytes_mut().as_mut_ptr() as *mut f32,
                    numel
                )
            };

            crate::simd::sub_f32_simd(a_slice, b_slice, result_slice)?;

            return Ok(Tensor {
                id: crate::tensor::TENSOR_ID_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                data: crate::tensor::TensorData::Cpu(std::sync::Arc::new(std::sync::RwLock::new(result_storage))),
                shape: output_shape.clone(),
                dtype: crate::DType::FP32,
                device: Device::Cpu,
                offset: 0,
                strides: Tensor::compute_strides(&output_shape),
                grad: Arc::new(RwLock::new(None)),
                grad_fn: Arc::new(RwLock::new(None)),
                requires_grad: false,
                version: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            });
        }

        // General path: with broadcasting support
        let a_data = Self::get_cpu_data_f32(a)?;
        let b_data = Self::get_cpu_data_f32(b)?;
        let output_numel = output_shape.numel();
        let mut result_data = Vec::with_capacity(output_numel);

        for i in 0..output_numel {
            let a_idx = Self::broadcast_index(i, &output_shape, a.shape());
            let b_idx = Self::broadcast_index(i, &output_shape, b.shape());
            result_data.push(a_data[a_idx] - b_data[b_idx]);
        }

        Tensor::from_vec(result_data, output_shape, Device::Cpu)
    }

    fn mul(&self, a: &Tensor, b: &Tensor) -> crate::Result<Tensor> {
        // Compute broadcast shape
        let output_shape = a.shape().broadcast_shape(b.shape())?;

        // Fast path: same shape, contiguous FP32 tensors - zero-copy SIMD
        if a.shape() == b.shape() && a.is_contiguous() && b.is_contiguous() && a.dtype() == crate::DType::FP32 && b.dtype() == crate::DType::FP32 {
            let a_storage = match &a.data {
                crate::tensor::TensorData::Cpu(storage) => storage.read().unwrap(),
                #[cfg(feature = "cuda")]
                _ => return Err(crate::Error::BackendError("Expected CPU tensor".into())),
            };
            let b_storage = match &b.data {
                crate::tensor::TensorData::Cpu(storage) => storage.read().unwrap(),
                #[cfg(feature = "cuda")]
                _ => return Err(crate::Error::BackendError("Expected CPU tensor".into())),
            };

            let numel = a.shape().numel();
            // Use uninit storage - we're writing to every element with SIMD anyway
            let mut result_storage = crate::storage::Storage::new_uninit(crate::DType::FP32, numel);

            let a_slice = unsafe {
                std::slice::from_raw_parts(
                    a_storage.as_bytes().as_ptr() as *const f32,
                    numel
                )
            };
            let b_slice = unsafe {
                std::slice::from_raw_parts(
                    b_storage.as_bytes().as_ptr() as *const f32,
                    numel
                )
            };
            let result_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    result_storage.as_bytes_mut().as_mut_ptr() as *mut f32,
                    numel
                )
            };

            // SIMD mul directly on slices
            // Note: Parallelization not beneficial for memory-bound operations
            crate::simd::mul_f32_simd(a_slice, b_slice, result_slice)?;

            return Ok(Tensor {
                id: crate::tensor::TENSOR_ID_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                data: crate::tensor::TensorData::Cpu(std::sync::Arc::new(std::sync::RwLock::new(result_storage))),
                shape: output_shape.clone(),
                dtype: crate::DType::FP32,
                device: Device::Cpu,
                offset: 0,
                strides: Tensor::compute_strides(&output_shape),
                grad: Arc::new(RwLock::new(None)),
                grad_fn: Arc::new(RwLock::new(None)),
                requires_grad: false,
                version: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            });
        }

        // General path: with broadcasting support
        let a_data = Self::get_cpu_data_f32(a)?;
        let b_data = Self::get_cpu_data_f32(b)?;
        let output_numel = output_shape.numel();
        let mut result_data = Vec::with_capacity(output_numel);

        for i in 0..output_numel {
            let a_idx = Self::broadcast_index(i, &output_shape, a.shape());
            let b_idx = Self::broadcast_index(i, &output_shape, b.shape());
            result_data.push(a_data[a_idx] * b_data[b_idx]);
        }

        Tensor::from_vec(result_data, output_shape, Device::Cpu)
    }

    fn div(&self, a: &Tensor, b: &Tensor) -> crate::Result<Tensor> {
        // Compute broadcast shape
        let output_shape = a.shape().broadcast_shape(b.shape())?;

        // Fast path: same shape, contiguous FP32 tensors - zero-copy SIMD
        if a.shape() == b.shape() && a.is_contiguous() && b.is_contiguous() && a.dtype() == crate::DType::FP32 && b.dtype() == crate::DType::FP32 {
            let a_storage = match &a.data {
                crate::tensor::TensorData::Cpu(storage) => storage.read().unwrap(),
                #[cfg(feature = "cuda")]
                _ => return Err(crate::Error::BackendError("Expected CPU tensor".into())),
            };
            let b_storage = match &b.data {
                crate::tensor::TensorData::Cpu(storage) => storage.read().unwrap(),
                #[cfg(feature = "cuda")]
                _ => return Err(crate::Error::BackendError("Expected CPU tensor".into())),
            };

            let numel = a.shape().numel();
            // Use uninit storage - we're writing to every element with SIMD anyway
            let mut result_storage = crate::storage::Storage::new_uninit(crate::DType::FP32, numel);

            let a_slice = unsafe {
                std::slice::from_raw_parts(
                    a_storage.as_bytes().as_ptr() as *const f32,
                    numel
                )
            };
            let b_slice = unsafe {
                std::slice::from_raw_parts(
                    b_storage.as_bytes().as_ptr() as *const f32,
                    numel
                )
            };
            let result_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    result_storage.as_bytes_mut().as_mut_ptr() as *mut f32,
                    numel
                )
            };

            crate::simd::div_f32_simd(a_slice, b_slice, result_slice)?;

            return Ok(Tensor {
                id: crate::tensor::TENSOR_ID_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                data: crate::tensor::TensorData::Cpu(std::sync::Arc::new(std::sync::RwLock::new(result_storage))),
                shape: output_shape.clone(),
                dtype: crate::DType::FP32,
                device: Device::Cpu,
                offset: 0,
                strides: Tensor::compute_strides(&output_shape),
                grad: Arc::new(RwLock::new(None)),
                grad_fn: Arc::new(RwLock::new(None)),
                requires_grad: false,
                version: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            });
        }

        // General path: with broadcasting support
        let a_data = Self::get_cpu_data_f32(a)?;
        let b_data = Self::get_cpu_data_f32(b)?;
        let output_numel = output_shape.numel();
        let mut result_data = Vec::with_capacity(output_numel);

        for i in 0..output_numel {
            let a_idx = Self::broadcast_index(i, &output_shape, a.shape());
            let b_idx = Self::broadcast_index(i, &output_shape, b.shape());
            result_data.push(a_data[a_idx] / b_data[b_idx]);
        }

        Tensor::from_vec(result_data, output_shape, Device::Cpu)
    }

    fn matmul(&self, a: &Tensor, b: &Tensor) -> crate::Result<Tensor> {
        let a_shape = a.shape();
        let b_shape = b.shape();

        // Simple 2D matrix multiplication for now
        if a_shape.dims().len() != 2 || b_shape.dims().len() != 2 {
            return Err(crate::Error::InvalidShape(
                "Matrix multiplication currently only supports 2D tensors".into()
            ));
        }

        let m = a_shape.dims()[0];
        let k = a_shape.dims()[1];
        let n = b_shape.dims()[1];

        if k != b_shape.dims()[0] {
            return Err(crate::Error::InvalidShape(
                format!("Inner dimensions must match for matmul: {} vs {}", k, b_shape.dims()[0])
            ));
        }

        let a_data = Self::get_cpu_data_f32(a)?;
        let b_data = Self::get_cpu_data_f32(b)?;

        let mut result = vec![0.0; m * n];

        #[cfg(feature = "blas")]
        {
            // Use BLAS (OpenBLAS/MKL) for maximum performance
            // C = alpha * A * B + beta * C
            // Note: blas crate uses column-major, so we swap A and B
            unsafe {
                blas::sgemm(
                    b'N',             // No transpose of B
                    b'N',             // No transpose of A
                    n as i32,         // cols of result
                    m as i32,         // rows of result
                    k as i32,         // inner dimension
                    1.0,              // alpha
                    &b_data,          // B matrix
                    n as i32,         // leading dimension of B
                    &a_data,          // A matrix
                    k as i32,         // leading dimension of A
                    0.0,              // beta
                    &mut result,      // result matrix
                    n as i32,         // leading dimension of result
                );
            }
        }

        #[cfg(not(feature = "blas"))]
        {
            // Use optimized matrixmultiply library (pure Rust)
            unsafe {
                matrixmultiply::sgemm(
                    m,
                    k,
                    n,
                    1.0,              // alpha
                    a_data.as_ptr(),
                    k as isize,       // row stride for A
                    1,                // col stride for A
                    b_data.as_ptr(),
                    n as isize,       // row stride for B
                    1,                // col stride for B
                    0.0,              // beta
                    result.as_mut_ptr(),
                    n as isize,       // row stride for C
                    1,                // col stride for C
                );
            }
        }

        Tensor::from_vec(result, Shape::new(vec![m, n]), Device::Cpu)
    }

    fn relu(&self, x: &Tensor) -> crate::Result<Tensor> {
        // Fast path: contiguous FP32 tensor - zero-copy SIMD
        if x.is_contiguous() && x.dtype() == crate::DType::FP32 {
            let x_storage = match &x.data {
                crate::tensor::TensorData::Cpu(storage) => storage.read().unwrap(),
                #[cfg(feature = "cuda")]
                _ => return Err(crate::Error::BackendError("Expected CPU tensor".into())),
            };

            let numel = x.shape().numel();
            // Use uninit storage - we're writing to every element with SIMD anyway
            let mut result_storage = crate::storage::Storage::new_uninit(crate::DType::FP32, numel);

            let x_slice = unsafe {
                std::slice::from_raw_parts(
                    x_storage.as_bytes().as_ptr() as *const f32,
                    numel
                )
            };
            let result_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    result_storage.as_bytes_mut().as_mut_ptr() as *mut f32,
                    numel
                )
            };

            crate::simd::relu_f32_simd(x_slice, result_slice)?;

            return Ok(Tensor {
                id: crate::tensor::TENSOR_ID_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                data: crate::tensor::TensorData::Cpu(std::sync::Arc::new(std::sync::RwLock::new(result_storage))),
                shape: x.shape().clone(),
                dtype: crate::DType::FP32,
                device: Device::Cpu,
                offset: 0,
                strides: Tensor::compute_strides(x.shape()),
                grad: Arc::new(RwLock::new(None)),
                grad_fn: Arc::new(RwLock::new(None)),
                requires_grad: false,
                version: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            });
        }

        // Slow path
        let data = Self::get_cpu_data_f32(x)?;
        let mut result_data = vec![0.0f32; data.len()];
        crate::simd::relu_f32_simd(&data, &mut result_data)?;
        Tensor::from_vec(result_data, x.shape().clone(), Device::Cpu)
    }

    fn gelu(&self, x: &Tensor) -> crate::Result<Tensor> {
        // Fast path: contiguous FP32 tensor - zero-copy SIMD
        if x.is_contiguous() && x.dtype() == crate::DType::FP32 {
            let x_storage = match &x.data {
                crate::tensor::TensorData::Cpu(storage) => storage.read().unwrap(),
                #[cfg(feature = "cuda")]
                _ => return Err(crate::Error::BackendError("Expected CPU tensor".into())),
            };

            let numel = x.shape().numel();
            let mut result_storage = crate::storage::Storage::new_uninit(crate::DType::FP32, numel);

            let x_slice = unsafe {
                std::slice::from_raw_parts(
                    x_storage.as_bytes().as_ptr() as *const f32,
                    numel
                )
            };
            let result_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    result_storage.as_bytes_mut().as_mut_ptr() as *mut f32,
                    numel
                )
            };

            crate::simd::gelu_f32_simd(x_slice, result_slice)?;

            return Ok(Tensor {
                id: crate::tensor::TENSOR_ID_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                data: crate::tensor::TensorData::Cpu(std::sync::Arc::new(std::sync::RwLock::new(result_storage))),
                shape: x.shape().clone(),
                dtype: crate::DType::FP32,
                device: Device::Cpu,
                offset: 0,
                strides: Tensor::compute_strides(x.shape()),
                grad: Arc::new(RwLock::new(None)),
                grad_fn: Arc::new(RwLock::new(None)),
                requires_grad: false,
                version: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            });
        }

        // Slow path
        let data = Self::get_cpu_data_f32(x)?;
        let mut result_data = vec![0.0f32; data.len()];
        crate::simd::gelu_f32_simd(&data, &mut result_data)?;
        Tensor::from_vec(result_data, x.shape().clone(), Device::Cpu)
    }

    fn silu(&self, x: &Tensor) -> crate::Result<Tensor> {
        // Fast path: contiguous FP32 tensor - zero-copy SIMD
        if x.is_contiguous() && x.dtype() == crate::DType::FP32 {
            let x_storage = match &x.data {
                crate::tensor::TensorData::Cpu(storage) => storage.read().unwrap(),
                #[cfg(feature = "cuda")]
                _ => return Err(crate::Error::BackendError("Expected CPU tensor".into())),
            };

            let numel = x.shape().numel();
            let mut result_storage = crate::storage::Storage::new_uninit(crate::DType::FP32, numel);

            let x_slice = unsafe {
                std::slice::from_raw_parts(
                    x_storage.as_bytes().as_ptr() as *const f32,
                    numel
                )
            };
            let result_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    result_storage.as_bytes_mut().as_mut_ptr() as *mut f32,
                    numel
                )
            };

            crate::simd::silu_f32_simd(x_slice, result_slice)?;

            return Ok(Tensor {
                id: crate::tensor::TENSOR_ID_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                data: crate::tensor::TensorData::Cpu(std::sync::Arc::new(std::sync::RwLock::new(result_storage))),
                shape: x.shape().clone(),
                dtype: crate::DType::FP32,
                device: Device::Cpu,
                offset: 0,
                strides: Tensor::compute_strides(x.shape()),
                grad: Arc::new(RwLock::new(None)),
                grad_fn: Arc::new(RwLock::new(None)),
                requires_grad: false,
                version: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            });
        }

        // Slow path
        let data = Self::get_cpu_data_f32(x)?;
        let mut result_data = vec![0.0f32; data.len()];
        crate::simd::silu_f32_simd(&data, &mut result_data)?;
        Tensor::from_vec(result_data, x.shape().clone(), Device::Cpu)
    }

    fn softmax(&self, x: &Tensor, dim: i32) -> crate::Result<Tensor> {
        // Simplified implementation for last dimension
        let data = Self::get_cpu_data_f32(x)?;
        let shape = x.shape();

        if shape.dims().is_empty() {
            return Err(crate::Error::InvalidShape("Cannot apply softmax to scalar".into()));
        }

        // For now, only support softmax on last dimension
        let last_dim = shape.dims().last().unwrap();
        let batch_size = shape.numel() / last_dim;

        let mut result = vec![0.0; data.len()];

        for batch in 0..batch_size {
            let offset = batch * last_dim;

            // Find max for numerical stability
            let max_val = data[offset..offset + last_dim]
                .iter()
                .fold(f32::NEG_INFINITY, |a, &b| a.max(b));

            // Compute exp and sum
            let mut sum = 0.0;
            for i in 0..*last_dim {
                let exp_val = (data[offset + i] - max_val).exp();
                result[offset + i] = exp_val;
                sum += exp_val;
            }

            // Normalize
            for i in 0..*last_dim {
                result[offset + i] /= sum;
            }
        }

        Tensor::from_vec(result, x.shape().clone(), Device::Cpu)
    }

    fn sum(&self, x: &Tensor, dim: Option<i32>, keepdim: bool) -> crate::Result<Tensor> {
        let data = Self::get_cpu_data_f32(x)?;
        let shape = x.shape();

        if dim.is_none() {
            // Sum all elements
            let sum: f32 = data.iter().sum();
            let shape = if keepdim {
                Shape::new(vec![1; shape.rank()])
            } else {
                Shape::new(vec![])
            };
            return Tensor::from_vec(vec![sum], shape, Device::Cpu);
        }

        // Handle dimension-specific sum
        let dim = dim.unwrap();
        let rank = shape.rank() as i32;

        // Handle negative dimensions
        let dim = if dim < 0 { rank + dim } else { dim };

        if dim < 0 || dim >= rank {
            return Err(crate::Error::InvalidShape(
                format!("Dimension {} out of range for tensor with rank {}", dim, rank)
            ));
        }

        let dim = dim as usize;
        let dims = shape.dims();

        // Compute output shape
        let mut output_dims = Vec::new();
        for (i, &d) in dims.iter().enumerate() {
            if i == dim {
                if keepdim {
                    output_dims.push(1);
                }
            } else {
                output_dims.push(d);
            }
        }
        let output_shape = Shape::new(output_dims);
        let output_numel = output_shape.numel();

        // Allocate output
        let mut result = vec![0.0f32; output_numel];

        // Compute strides for input
        let mut input_strides = vec![1; rank as usize];
        for i in (0..rank as usize - 1).rev() {
            input_strides[i] = input_strides[i + 1] * dims[i + 1];
        }

        // Iterate over all input elements and accumulate to output
        for input_idx in 0..data.len() {
            // Convert linear index to multi-dimensional indices
            let mut indices = vec![0; rank as usize];
            let mut remaining = input_idx;
            for i in 0..rank as usize {
                indices[i] = remaining / input_strides[i];
                remaining %= input_strides[i];
            }

            // Compute output index (remove or set to 0 the summed dimension)
            let mut output_indices = Vec::new();
            for (i, &idx) in indices.iter().enumerate() {
                if i == dim {
                    if keepdim {
                        output_indices.push(0);
                    }
                } else {
                    output_indices.push(idx);
                }
            }

            // Convert output multi-dimensional indices to linear index
            let mut output_idx = 0;
            let mut stride = 1;
            for i in (0..output_indices.len()).rev() {
                output_idx += output_indices[i] * stride;
                stride *= output_shape.dims()[i];
            }

            result[output_idx] += data[input_idx];
        }

        Tensor::from_vec(result, output_shape, Device::Cpu)
    }

    fn mean(&self, x: &Tensor, dim: Option<i32>, keepdim: bool) -> crate::Result<Tensor> {
        let shape = x.shape();

        if dim.is_none() {
            // Mean of all elements
            let data = Self::get_cpu_data_f32(x)?;
            let sum: f32 = data.iter().sum();
            let mean = sum / data.len() as f32;
            let shape = if keepdim {
                Shape::new(vec![1; shape.rank()])
            } else {
                Shape::new(vec![])
            };
            return Tensor::from_vec(vec![mean], shape, Device::Cpu);
        }

        // Handle dimension-specific mean: compute sum first, then divide
        let sum_tensor = self.sum(x, dim, keepdim)?;

        // Get the dimension size to divide by
        let dim = dim.unwrap();
        let rank = shape.rank() as i32;
        let dim = if dim < 0 { rank + dim } else { dim };
        let dim_size = shape.dims()[dim as usize] as f32;

        // Divide the sum by the dimension size to get mean
        let sum_data = Self::get_cpu_data_f32(&sum_tensor)?;
        let mean_data: Vec<f32> = sum_data.iter().map(|&v| v / dim_size).collect();

        Tensor::from_vec(mean_data, sum_tensor.shape().clone(), Device::Cpu)
    }

    fn transpose(&self, x: &Tensor, _dim0: i32, _dim1: i32) -> crate::Result<Tensor> {
        let shape = x.shape();
        if shape.dims().len() != 2 {
            return Err(crate::Error::UnsupportedOperation(
                "Transpose currently only supports 2D tensors".into()
            ));
        }

        // Lazy transpose: just swap shape dimensions and strides (no data copy!)
        let rows = shape.dims()[0];
        let cols = shape.dims()[1];

        let new_shape = Shape::new(vec![cols, rows]);
        let new_strides = vec![x.strides[1], x.strides[0]];

        Ok(Tensor {
            id: crate::tensor::TENSOR_ID_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            data: x.data.clone(),
            shape: new_shape,
            dtype: x.dtype,
            device: x.device,
            offset: x.offset,
            strides: new_strides,
            grad: Arc::new(RwLock::new(None)),
            grad_fn: Arc::new(RwLock::new(None)),
            requires_grad: false,
            version: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        })
    }

    fn reshape(&self, x: &Tensor, new_shape: Shape) -> crate::Result<Tensor> {
        if x.shape().numel() != new_shape.numel() {
            return Err(crate::Error::InvalidShape(
                format!("Cannot reshape from {:?} to {:?}", x.shape(), new_shape)
            ));
        }

        // Lazy reshape: just change shape and compute new strides (no data copy!)
        // Compute new strides assuming row-major layout
        let mut new_strides = vec![1; new_shape.rank()];
        for i in (0..new_shape.rank().saturating_sub(1)).rev() {
            new_strides[i] = new_strides[i + 1] * new_shape.dims()[i + 1];
        }

        Ok(Tensor {
            id: crate::tensor::TENSOR_ID_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            data: x.data.clone(),
            shape: new_shape,
            dtype: x.dtype,
            device: x.device,
            offset: x.offset,
            strides: new_strides,
            grad: Arc::new(RwLock::new(None)),
            grad_fn: Arc::new(RwLock::new(None)),
            requires_grad: false,
            version: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        })
    }

    fn sqrt(&self, x: &Tensor) -> crate::Result<Tensor> {
        let mut result_data = Storage::new(x.dtype, x.numel());

        // Element-wise square root
        for i in 0..x.numel() {
            let val = x.get_f32(i)?;
            if val < 0.0 {
                return Err(crate::Error::InvalidOperation(
                    "Square root of negative number".into(),
                ));
            }
            result_data.set_f32(i, val.sqrt());
        }

        Ok(Tensor {
            id: TENSOR_ID_COUNTER.fetch_add(1, Ordering::Relaxed),
            data: TensorData::Cpu(Arc::new(RwLock::new(result_data))),
            shape: x.shape.clone(),
            dtype: x.dtype,
            device: x.device.clone(),
            offset: 0,
            strides: Tensor::compute_strides(&x.shape),
            grad: Arc::new(RwLock::new(None)),
            grad_fn: Arc::new(RwLock::new(None)),
            requires_grad: false,
            version: Arc::new(AtomicU64::new(0)),
        })
    }

    fn topk(&self, x: &Tensor, k: usize, dim: i32, largest: bool, sorted: bool) -> crate::Result<(Tensor, Tensor)> {
        let data = Self::get_cpu_data_f32(x)?;
        let shape = x.shape();
        let rank = shape.rank();

        let ndim = rank as i32;
        let normalized_dim = if dim < 0 {
            (ndim + dim) as usize
        } else {
            dim as usize
        };

        let dims = shape.dims();
        let dim_size = dims[normalized_dim];

        // Calculate output shape (same as input but dimension 'dim' becomes k)
        let mut output_dims = dims.to_vec();
        output_dims[normalized_dim] = k;

        // Calculate strides for iteration
        let mut strides = vec![1; rank];
        for i in (0..rank.saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * dims[i + 1];
        }

        // Calculate number of slices (product of all dimensions except the target dimension)
        let num_slices: usize = dims.iter().enumerate()
            .filter(|(i, _)| *i != normalized_dim)
            .map(|(_, &d)| d)
            .product();

        // Allocate output vectors
        let total_elements = num_slices * k;
        let mut values_vec = vec![0.0f32; total_elements];
        let mut indices_vec = vec![0i64; total_elements];

        // Compute output strides
        let output_strides = {
            let mut s = vec![1; rank];
            for i in (0..rank.saturating_sub(1)).rev() {
                s[i] = s[i + 1] * output_dims[i + 1];
            }
            s
        };

        let output_shape = Shape::new(output_dims);

        // Process each slice along the target dimension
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
            for i in 0..rank {
                if i == normalized_dim {
                    coords.push(0); // Placeholder, will be set in inner loop
                } else {
                    coords.push(reduced_coords[reduced_idx]);
                    reduced_idx += 1;
                }
            }

            // Extract values and indices for this slice
            let mut slice_data: Vec<(f32, usize)> = Vec::with_capacity(dim_size);
            for j in 0..dim_size {
                coords[normalized_dim] = j;

                // Convert multi-dimensional coordinates to linear index
                let linear_idx: usize = coords.iter().enumerate()
                    .map(|(i, &c)| c * strides[i])
                    .sum();

                slice_data.push((data[linear_idx], j));
            }

            // Sort or partial_sort based on requirements
            if sorted {
                if largest {
                    // Sort descending by value
                    slice_data.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                } else {
                    // Sort ascending by value
                    slice_data.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                }
            } else {
                // Use partial_sort for better performance when sorted order not needed
                if largest {
                    slice_data.select_nth_unstable_by(k - 1, |a, b| {
                        b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
                    });
                } else {
                    slice_data.select_nth_unstable_by(k - 1, |a, b| {
                        a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
                    });
                }
            }

            // Store top k elements at correct positions in output
            for k_idx in 0..k {
                // Set the coordinate at normalized_dim to k_idx (position in top-k)
                coords[normalized_dim] = k_idx;

                // Compute linear index in output tensor
                let output_linear_idx: usize = coords.iter().enumerate()
                    .map(|(i, &c)| c * output_strides[i])
                    .sum();

                values_vec[output_linear_idx] = slice_data[k_idx].0;
                indices_vec[output_linear_idx] = slice_data[k_idx].1 as i64;
            }
        }

        // Create output tensors
        let values_tensor = Tensor::from_vec(values_vec, output_shape.clone(), Device::Cpu)?;

        // Create indices tensor with i64 dtype
        let mut indices_storage = Storage::new(crate::DType::I64, num_slices * k);
        for (i, &idx) in indices_vec.iter().enumerate() {
            indices_storage.set_i64(i, idx);
        }

        let indices_strides = Tensor::compute_strides(&output_shape);

        let indices_tensor = Tensor {
            id: TENSOR_ID_COUNTER.fetch_add(1, Ordering::Relaxed),
            data: TensorData::Cpu(Arc::new(RwLock::new(indices_storage))),
            shape: output_shape,
            dtype: crate::DType::I64,
            device: Device::Cpu,
            offset: 0,
            strides: indices_strides,
            grad: Arc::new(RwLock::new(None)),
            grad_fn: Arc::new(RwLock::new(None)),
            requires_grad: false,
            version: Arc::new(AtomicU64::new(0)),
        };

        Ok((values_tensor, indices_tensor))
    }

    fn gather(&self, x: &Tensor, dim: usize, index: &Tensor) -> crate::Result<Tensor> {
        let data = Self::get_cpu_data_f32(x)?;
        let index_data = Self::get_cpu_data_f32(index)?;

        let x_shape = x.shape();
        let index_shape = index.shape();
        let rank = x_shape.rank();

        // Output has same shape as index
        let output_shape = index_shape.clone();
        let output_numel = output_shape.numel();

        // Compute strides for x
        let x_dims = x_shape.dims();
        let mut x_strides = vec![1; rank];
        for i in (0..rank.saturating_sub(1)).rev() {
            x_strides[i] = x_strides[i + 1] * x_dims[i + 1];
        }

        // Compute strides for index
        let index_dims = index_shape.dims();
        let mut index_strides = vec![1; index_shape.rank()];
        for i in (0..index_shape.rank().saturating_sub(1)).rev() {
            index_strides[i] = index_strides[i + 1] * index_dims[i + 1];
        }

        let mut output_data = Vec::with_capacity(output_numel);

        // For each element in the output
        for output_idx in 0..output_numel {
            // Convert linear index to multi-dimensional coordinates in index tensor
            let mut index_coords = vec![0; index_shape.rank()];
            let mut remaining = output_idx;
            for i in 0..index_shape.rank() {
                index_coords[i] = remaining / index_strides[i];
                remaining %= index_strides[i];
            }

            // For gather, output and index have same shape
            // We need to convert index_coords to x_coords by replacing the dim coordinate
            // with the value from the index tensor

            // First, check that shapes match except possibly at dim
            if index_shape.rank() != rank {
                return Err(crate::Error::InvalidShape(format!(
                    "Index shape rank {} must match input rank {}",
                    index_shape.rank(), rank
                )));
            }

            // Get the index value at this position
            let index_linear = index_coords.iter().enumerate()
                .map(|(i, &c)| c * index_strides[i])
                .sum::<usize>();
            let gather_idx = index_data[index_linear] as usize;

            // Check bounds
            if gather_idx >= x_dims[dim] {
                return Err(crate::Error::InvalidOperation(format!(
                    "Index {} out of bounds for dimension {} with size {}",
                    gather_idx, dim, x_dims[dim]
                )));
            }

            // Build coordinates for x tensor
            let mut x_coords = index_coords.clone();
            x_coords[dim] = gather_idx;

            // Convert x_coords to linear index
            let x_linear = x_coords.iter().enumerate()
                .map(|(i, &c)| c * x_strides[i])
                .sum::<usize>();

            output_data.push(data[x_linear]);
        }

        Tensor::from_vec(output_data, output_shape, Device::Cpu)
    }

    fn index_select(&self, x: &Tensor, dim: usize, index: &Tensor) -> crate::Result<Tensor> {
        let data = Self::get_cpu_data_f32(x)?;
        let index_data = Self::get_cpu_data_f32(index)?;

        let x_shape = x.shape();
        let x_dims = x_shape.dims();
        let rank = x_shape.rank();

        // index must be 1D
        if index.shape().rank() != 1 {
            return Err(crate::Error::InvalidShape(
                "index must be 1D for index_select".into()
            ));
        }

        let num_indices = index.shape().dims()[0];

        // Output shape: same as x, but dimension 'dim' replaced with num_indices
        let mut output_dims = x_dims.to_vec();
        output_dims[dim] = num_indices;
        let output_shape = Shape::new(output_dims.clone());

        // Compute strides
        let mut x_strides = vec![1; rank];
        for i in (0..rank.saturating_sub(1)).rev() {
            x_strides[i] = x_strides[i + 1] * x_dims[i + 1];
        }

        let mut output_strides = vec![1; rank];
        for i in (0..rank.saturating_sub(1)).rev() {
            output_strides[i] = output_strides[i + 1] * output_dims[i + 1];
        }

        let output_numel = output_shape.numel();
        let mut output_data = Vec::with_capacity(output_numel);

        // For each element in output
        for output_idx in 0..output_numel {
            // Convert to coordinates
            let mut coords = vec![0; rank];
            let mut remaining = output_idx;
            for i in 0..rank {
                coords[i] = remaining / output_strides[i];
                remaining %= output_strides[i];
            }

            // Get the index value at dimension 'dim'
            let idx_at_dim = coords[dim];
            let select_idx = index_data[idx_at_dim] as usize;

            // Check bounds
            if select_idx >= x_dims[dim] {
                return Err(crate::Error::InvalidOperation(format!(
                    "Index {} out of bounds for dimension {} with size {}",
                    select_idx, dim, x_dims[dim]
                )));
            }

            // Replace coordinate at dim with selected index
            coords[dim] = select_idx;

            // Convert to linear index in x
            let x_linear = coords.iter().enumerate()
                .map(|(i, &c)| c * x_strides[i])
                .sum::<usize>();

            output_data.push(data[x_linear]);
        }

        Tensor::from_vec(output_data, output_shape, Device::Cpu)
    }

    fn where_eq(&self, x: &Tensor, value: f32) -> crate::Result<Tensor> {
        let data = Self::get_cpu_data_f32(x)?;

        // Find all indices where data equals value
        let mut indices = Vec::new();
        for (i, &v) in data.iter().enumerate() {
            if (v - value).abs() < f32::EPSILON {
                indices.push(i as f32);
            }
        }

        let len = indices.len();
        Tensor::from_vec(indices, Shape::new(vec![len]), Device::Cpu)
    }

    fn bincount(&self, x: &Tensor, minlength: usize) -> crate::Result<Vec<usize>> {
        let data = Self::get_cpu_data_f32(x)?;

        // Input must be 1D
        if x.shape().rank() != 1 {
            return Err(crate::Error::InvalidShape(
                "bincount requires 1D tensor".into()
            ));
        }

        // Find max value to determine output size
        let max_val = data.iter()
            .map(|&v| v as usize)
            .max()
            .unwrap_or(0);

        let output_len = std::cmp::max(max_val + 1, minlength);
        let mut counts = vec![0usize; output_len];

        // Count occurrences
        for &v in data.iter() {
            let idx = v as usize;
            if idx < output_len {
                counts[idx] += 1;
            }
        }

        Ok(counts)
    }

    fn masked_fill(&self, x: &Tensor, mask: &Tensor, value: f32) -> crate::Result<Tensor> {
        let data = Self::get_cpu_data_f32(x)?;
        let mask_data = Self::get_cpu_data_f32(mask)?;

        // Shapes must match
        if x.shape().dims() != mask.shape().dims() {
            return Err(crate::Error::InvalidShape(
                format!("masked_fill: shape mismatch - x: {:?}, mask: {:?}",
                    x.shape().dims(), mask.shape().dims())
            ));
        }

        // Apply mask
        let mut output_data = Vec::with_capacity(data.len());
        for (i, &v) in data.iter().enumerate() {
            if mask_data[i].abs() > f32::EPSILON {
                output_data.push(value);
            } else {
                output_data.push(v);
            }
        }

        Tensor::from_vec(output_data, x.shape().clone(), Device::Cpu)
    }

    fn expand(&self, x: &Tensor, shape: &[i64]) -> crate::Result<Tensor> {
        let x_shape = x.shape();
        let x_dims = x_shape.dims();
        let x_rank = x_shape.rank();
        let new_rank = shape.len();

        // Convert i64 to usize
        let new_dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();

        // Check compatibility
        // New shape must have >= dimensions than original
        if new_rank < x_rank {
            return Err(crate::Error::InvalidShape(format!(
                "expand: new shape rank {} must be >= original rank {}",
                new_rank, x_rank
            )));
        }

        // Check dimension compatibility
        // Original dimensions are aligned to the right
        let dim_offset = new_rank - x_rank;
        for i in 0..x_rank {
            let old_dim = x_dims[i];
            let new_dim = new_dims[dim_offset + i];

            // Dimension must either match or be 1 (expandable)
            if old_dim != new_dim && old_dim != 1 {
                return Err(crate::Error::InvalidShape(format!(
                    "expand: cannot expand dimension {} from {} to {}",
                    i, old_dim, new_dim
                )));
            }
        }

        // Compute new strides (zero stride for expanded dimensions)
        let mut new_strides = vec![0; new_rank];
        let old_strides = &x.strides;

        // Calculate stride for new leading dimensions (they broadcast, so stride=0)
        // But we need to know what the stride would be if they didn't broadcast
        // For leading dimensions, calculate based on total size of trailing dimensions
        let trailing_size: usize = if x_rank > 0 {
            new_dims[dim_offset..].iter().product()
        } else {
            1
        };

        for i in 0..dim_offset {
            // New leading dimensions always broadcast (stride=0)
            // But calculate what the "real" stride would be
            let elements_after: usize = new_dims[(i+1)..].iter().product();
            new_strides[i] = if elements_after > 0 { 0 } else { 0 };
        }

        for i in 0..x_rank {
            let old_dim = x_dims[i];
            let new_idx = dim_offset + i;

            // If dimension is 1, use zero stride (broadcasts)
            // Otherwise, use original stride
            if old_dim == 1 {
                new_strides[new_idx] = 0;
            } else {
                new_strides[new_idx] = old_strides[i];
            }
        }

        let new_shape = Shape::new(new_dims);

        // Create view with new shape and strides
        Ok(Tensor {
            id: x.id, // Share same ID since it's a view
            data: x.data.clone(),
            shape: new_shape,
            dtype: x.dtype,
            device: x.device,
            offset: x.offset,
            strides: new_strides,
            grad: x.grad.clone(),
            grad_fn: x.grad_fn.clone(),
            requires_grad: x.requires_grad,
            version: x.version.clone(),
        })
    }

    fn index_add(&self, x: &Tensor, dim: usize, index: &Tensor, source: &Tensor) -> crate::Result<Tensor> {
        let x_data = Self::get_cpu_data_f32(x)?;
        let index_data = Self::get_cpu_data_f32(index)?;
        let source_data = Self::get_cpu_data_f32(source)?;

        let x_shape = x.shape();
        let x_dims = x_shape.dims();
        let x_rank = x_shape.rank();

        // Validate dimension
        if dim >= x_rank {
            return Err(crate::Error::InvalidShape(format!(
                "index_add: dimension {} out of range for tensor with {} dimensions",
                dim, x_rank
            )));
        }

        // Validate index tensor is 1D
        if index.shape().rank() != 1 {
            return Err(crate::Error::InvalidShape(
                "index_add: index tensor must be 1D".into()
            ));
        }

        let num_indices = index.shape().dims()[0];

        // Validate source shape matches x except at dim
        let source_dims = source.shape().dims();
        if source.shape().rank() != x_rank {
            return Err(crate::Error::InvalidShape(format!(
                "index_add: source rank {} must match target rank {}",
                source.shape().rank(), x_rank
            )));
        }

        for i in 0..x_rank {
            if i == dim {
                if source_dims[i] != num_indices {
                    return Err(crate::Error::InvalidShape(format!(
                        "index_add: source dimension {} at dim {} must match index length {}",
                        source_dims[i], dim, num_indices
                    )));
                }
            } else if source_dims[i] != x_dims[i] {
                return Err(crate::Error::InvalidShape(format!(
                    "index_add: source dimension {} at position {} must match target dimension {}",
                    source_dims[i], i, x_dims[i]
                )));
            }
        }

        // Extract indices
        let indices: Vec<usize> = index_data.iter().map(|&v| v as usize).collect();

        // Validate indices
        for &idx in &indices {
            if idx >= x_dims[dim] {
                return Err(crate::Error::InvalidShape(format!(
                    "index_add: index {} out of range for dimension {} with size {}",
                    idx, dim, x_dims[dim]
                )));
            }
        }

        // Create output as copy of x
        let mut result_data = x_data.to_vec();

        // Compute strides for x (result)
        let x_strides: Vec<usize> = {
            let mut s = vec![1; x_rank];
            for i in (0..x_rank.saturating_sub(1)).rev() {
                s[i] = s[i+1] * x_dims[i+1];
            }
            s
        };

        // Compute strides for source
        let source_strides: Vec<usize> = {
            let mut s = vec![1; x_rank];
            for i in (0..x_rank.saturating_sub(1)).rev() {
                s[i] = s[i+1] * source_dims[i+1];
            }
            s
        };

        // Perform scatter-add operation
        // Iterate through all elements in source
        let source_total_elements = source.shape().numel();
        for elem_idx in 0..source_total_elements {
            // Convert linear index to multi-dimensional coordinates in source
            let mut source_coords = vec![0; x_rank];
            let mut remaining = elem_idx;
            for i in 0..x_rank {
                source_coords[i] = remaining / source_strides[i];
                remaining %= source_strides[i];
            }

            // Map source coordinates to result coordinates
            // At dimension 'dim', use the index tensor to get the target position
            let mut result_coords = source_coords.clone();
            let source_dim_coord = source_coords[dim];
            result_coords[dim] = indices[source_dim_coord];

            // Convert result coordinates to linear index
            let result_linear_idx: usize = result_coords.iter().zip(&x_strides).map(|(c, s)| c * s).sum();

            // Add source value to result
            result_data[result_linear_idx] += source_data[elem_idx];
        }

        Tensor::from_vec(result_data, x_shape.clone(), Device::Cpu)
    }

    fn copy_slice(&self, x: &Tensor, dim: usize, start: usize, source: &Tensor) -> crate::Result<Tensor> {
        let x_data = Self::get_cpu_data_f32(x)?;
        let source_data = Self::get_cpu_data_f32(source)?;

        let x_shape = x.shape();
        let x_dims = x_shape.dims();
        let x_rank = x_shape.rank();

        // Validate dimension
        if dim >= x_rank {
            return Err(crate::Error::InvalidShape(format!(
                "copy_slice: dimension {} out of range for tensor with {} dimensions",
                dim, x_rank
            )));
        }

        // Validate source shape matches x except at dim
        let source_dims = source.shape().dims();
        if source.shape().rank() != x_rank {
            return Err(crate::Error::InvalidShape(format!(
                "copy_slice: source rank {} must match target rank {}",
                source.shape().rank(), x_rank
            )));
        }

        for i in 0..x_rank {
            if i != dim && source_dims[i] != x_dims[i] {
                return Err(crate::Error::InvalidShape(format!(
                    "copy_slice: source dimension {} at position {} must match target dimension {}",
                    source_dims[i], i, x_dims[i]
                )));
            }
        }

        // Validate range
        let source_dim_size = source_dims[dim];
        if start + source_dim_size > x_dims[dim] {
            return Err(crate::Error::InvalidShape(format!(
                "copy_slice: range {}..{} out of bounds for dimension {} with size {}",
                start, start + source_dim_size, dim, x_dims[dim]
            )));
        }

        // Create output as copy of x
        let mut result_data = x_data.to_vec();

        // Compute strides for x (result)
        let x_strides: Vec<usize> = {
            let mut s = vec![1; x_rank];
            for i in (0..x_rank.saturating_sub(1)).rev() {
                s[i] = s[i+1] * x_dims[i+1];
            }
            s
        };

        // Compute strides for source
        let source_strides: Vec<usize> = {
            let mut s = vec![1; x_rank];
            for i in (0..x_rank.saturating_sub(1)).rev() {
                s[i] = s[i+1] * source_dims[i+1];
            }
            s
        };

        // Perform copy operation
        // Iterate over all positions in source
        let total_elements = source.shape().numel();
        for elem_idx in 0..total_elements {
            // Convert linear index to coordinates in source
            let mut source_coords = vec![0; x_rank];
            let mut remaining = elem_idx;
            for i in 0..x_rank {
                source_coords[i] = remaining / source_strides[i];
                remaining %= source_strides[i];
            }

            // Compute target coordinates (offset dim by start)
            let mut target_coords = source_coords.clone();
            target_coords[dim] += start;

            // Convert target coordinates to linear index in result
            let target_linear_idx: usize = target_coords.iter().zip(&x_strides).map(|(c, s)| c * s).sum();

            // Copy value
            result_data[target_linear_idx] = source_data[elem_idx];
        }

        Tensor::from_vec(result_data, x_shape.clone(), Device::Cpu)
    }

    fn index_copy(&self, x: &Tensor, dim: usize, index: &Tensor, source: &Tensor) -> crate::Result<Tensor> {
        let x_data = Self::get_cpu_data_f32(x)?;
        let index_data = Self::get_cpu_data_f32(index)?;
        let source_data = Self::get_cpu_data_f32(source)?;

        let x_shape = x.shape();
        let x_dims = x_shape.dims();
        let x_rank = x_shape.rank();

        // Validate dimension
        if dim >= x_rank {
            return Err(crate::Error::InvalidShape(format!(
                "index_copy: dimension {} out of range for tensor with {} dimensions",
                dim, x_rank
            )));
        }

        // Validate index tensor is 1D
        if index.shape().rank() != 1 {
            return Err(crate::Error::InvalidShape(
                "index_copy: index tensor must be 1D".into()
            ));
        }

        let num_indices = index.shape().dims()[0];

        // Validate source shape matches x except at dim
        let source_dims = source.shape().dims();
        if source.shape().rank() != x_rank {
            return Err(crate::Error::InvalidShape(format!(
                "index_copy: source rank {} must match target rank {}",
                source.shape().rank(), x_rank
            )));
        }

        for i in 0..x_rank {
            if i == dim {
                if source_dims[i] != num_indices {
                    return Err(crate::Error::InvalidShape(format!(
                        "index_copy: source dimension {} at dim {} must match index length {}",
                        source_dims[i], dim, num_indices
                    )));
                }
            } else if source_dims[i] != x_dims[i] {
                return Err(crate::Error::InvalidShape(format!(
                    "index_copy: source dimension {} at position {} must match target dimension {}",
                    source_dims[i], i, x_dims[i]
                )));
            }
        }

        // Extract indices
        let indices: Vec<usize> = index_data.iter().map(|&v| v as usize).collect();

        // Validate indices
        for &idx in &indices {
            if idx >= x_dims[dim] {
                return Err(crate::Error::InvalidShape(format!(
                    "index_copy: index {} out of range for dimension {} with size {}",
                    idx, dim, x_dims[dim]
                )));
            }
        }

        // Create output as copy of x
        let mut result_data = x_data.to_vec();

        // Compute strides for x (result)
        let x_strides: Vec<usize> = {
            let mut s = vec![1; x_rank];
            for i in (0..x_rank.saturating_sub(1)).rev() {
                s[i] = s[i+1] * x_dims[i+1];
            }
            s
        };

        // Compute strides for source
        let source_strides: Vec<usize> = {
            let mut s = vec![1; x_rank];
            for i in (0..x_rank.saturating_sub(1)).rev() {
                s[i] = s[i+1] * source_dims[i+1];
            }
            s
        };

        // Perform scatter-copy operation (replaces values unlike index_add which adds)
        // Iterate through all elements in source
        let source_total_elements = source.shape().numel();
        for elem_idx in 0..source_total_elements {
            // Convert linear index to multi-dimensional coordinates in source
            let mut source_coords = vec![0; x_rank];
            let mut remaining = elem_idx;
            for i in 0..x_rank {
                source_coords[i] = remaining / source_strides[i];
                remaining %= source_strides[i];
            }

            // Map source coordinates to result coordinates
            // At dimension 'dim', use the index tensor to get the target position
            let mut result_coords = source_coords.clone();
            let source_dim_coord = source_coords[dim];
            result_coords[dim] = indices[source_dim_coord];

            // Convert result coordinates to linear index
            let result_linear_idx: usize = result_coords.iter().zip(&x_strides).map(|(c, s)| c * s).sum();

            // Copy source value to result (replace, not add)
            result_data[result_linear_idx] = source_data[elem_idx];
        }

        Tensor::from_vec(result_data, x_shape.clone(), Device::Cpu)
    }
}