//! CUDA backend implementation

use crate::{Backend, Tensor, Shape, Device, DType};
use crate::backend::cpu::CpuBackend;
use crate::storage::CudaStorage;
use std::sync::{Arc, RwLock};
use cudarc::driver::CudaContext;

// Import kernel FFI bindings
#[cfg(feature = "cutlass")]
unsafe extern "C" {
    fn cuda_elementwise_add_f32(a: *const f32, b: *const f32, out: *mut f32, n: i64, stream: *mut std::ffi::c_void) -> std::os::raw::c_int;
    fn cuda_elementwise_add_f16(a: *const std::ffi::c_void, b: *const std::ffi::c_void, out: *mut std::ffi::c_void, n: i64, stream: *mut std::ffi::c_void) -> std::os::raw::c_int;
    fn cuda_elementwise_sub_f32(a: *const f32, b: *const f32, out: *mut f32, n: i64, stream: *mut std::ffi::c_void) -> std::os::raw::c_int;
    fn cuda_elementwise_sub_f16(a: *const std::ffi::c_void, b: *const std::ffi::c_void, out: *mut std::ffi::c_void, n: i64, stream: *mut std::ffi::c_void) -> std::os::raw::c_int;
    fn cuda_elementwise_mul_f32(a: *const f32, b: *const f32, out: *mut f32, n: i64, stream: *mut std::ffi::c_void) -> std::os::raw::c_int;
    fn cuda_elementwise_mul_f16(a: *const std::ffi::c_void, b: *const std::ffi::c_void, out: *mut std::ffi::c_void, n: i64, stream: *mut std::ffi::c_void) -> std::os::raw::c_int;
    fn cuda_elementwise_div_f32(a: *const f32, b: *const f32, out: *mut f32, n: i64, stream: *mut std::ffi::c_void) -> std::os::raw::c_int;
    fn cuda_elementwise_div_f16(a: *const std::ffi::c_void, b: *const std::ffi::c_void, out: *mut std::ffi::c_void, n: i64, stream: *mut std::ffi::c_void) -> std::os::raw::c_int;
    fn cuda_elementwise_gt_f32(a: *const f32, b: *const f32, out: *mut f32, n: i64, stream: *mut std::ffi::c_void) -> std::os::raw::c_int;
    fn cuda_relu_forward_f32(input: *const f32, output: *mut f32, n: i64, stream: *mut std::ffi::c_void) -> std::os::raw::c_int;
    fn cuda_gelu_forward_f32(input: *const f32, output: *mut f32, n: i64, stream: *mut std::ffi::c_void) -> std::os::raw::c_int;
    fn cuda_silu_forward_f32(input: *const f32, output: *mut f32, n: i64, stream: *mut std::ffi::c_void) -> std::os::raw::c_int;
    fn cuda_sum_f32(input: *const f32, output: *mut f32, n: i64, stream: *mut std::ffi::c_void) -> std::os::raw::c_int;
    fn cuda_mean_f32(input: *const f32, output: *mut f32, n: i64, stream: *mut std::ffi::c_void) -> std::os::raw::c_int;
    fn cuda_topk_f32_1d(
        input: *const f32,
        values_output: *mut f32,
        indices_output: *mut i64,
        n: i64,
        k: i64,
        largest: bool,
        sorted: bool,
        stream: *mut std::ffi::c_void
    ) -> std::os::raw::c_int;
}

pub struct CudaBackend {
    device_id: usize,
    context: Arc<CudaContext>,
}

impl CudaBackend {
    pub fn new(device_id: usize) -> crate::Result<Self> {
        // Initialize CUDA context
        let context = CudaContext::new(device_id)
            .map_err(|e| crate::Error::DeviceError(format!("Failed to initialize CUDA: {}", e)))?;

        Ok(CudaBackend {
            device_id,
            context,
        })
    }

    pub fn device_id(&self) -> usize {
        self.device_id
    }

    pub fn context(&self) -> &CudaContext {
        &self.context
    }

    /// Create a tensor with zeros on CUDA
    pub fn zeros(shape: Shape, dtype: DType, device_id: usize) -> crate::Result<Tensor> {
        let num_elements = shape.numel();
        let storage = CudaStorage::new(dtype, num_elements, device_id)?;

        let strides = Tensor::compute_strides(&shape);

        Ok(Tensor {
            id: crate::tensor::TENSOR_ID_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            data: crate::tensor::TensorData::Cuda(Arc::new(RwLock::new(storage))),
            shape,
            dtype,
            device: Device::Cuda(device_id),
            requires_grad: false,
            grad_fn: Arc::new(RwLock::new(None)),
            offset: 0,
            strides,
            grad: Arc::new(RwLock::new(None)),
            version: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        })
    }

    /// Create a tensor with ones on CUDA
    pub fn ones(shape: Shape, dtype: DType, device_id: usize) -> crate::Result<Tensor> {
        use cudarc::driver::CudaContext;
        let num_elements = shape.numel();

        // Create CPU storage with ones, respecting dtype
        let mut cpu_storage = crate::storage::Storage::new(dtype, num_elements);
        if dtype.is_float() {
            for i in 0..num_elements {
                cpu_storage.set_f32(i, 1.0);
            }
        } else if dtype.is_integer() {
            for i in 0..num_elements {
                cpu_storage.set_i64(i, 1);
            }
        }

        // Transfer to CUDA by copying bytes directly
        let bytes = cpu_storage.as_bytes();
        let ctx = CudaContext::new(device_id)
            .map_err(|e| crate::Error::DeviceError(format!("Failed to create CUDA context: {}", e)))?;
        let stream = ctx.default_stream();
        let buffer = stream.memcpy_stod(bytes)
            .map_err(|e| crate::Error::DeviceError(format!("Failed to copy to CUDA: {}", e)))?;

        let storage = CudaStorage {
            buffer,
            dtype,
            num_elements,
            device_id,
        };

        let strides = Tensor::compute_strides(&shape);

        Ok(Tensor {
            id: crate::tensor::TENSOR_ID_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            data: crate::tensor::TensorData::Cuda(Arc::new(RwLock::new(storage))),
            shape,
            dtype,
            device: Device::Cuda(device_id),
            requires_grad: false,
            grad_fn: Arc::new(RwLock::new(None)),
            offset: 0,
            strides,
            grad: Arc::new(RwLock::new(None)),
            version: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        })
    }

    /// Create a tensor from data on CUDA
    pub fn from_vec(data: Vec<f32>, shape: Shape, dtype: DType, device_id: usize) -> crate::Result<Tensor> {
        if data.len() != shape.numel() {
            return Err(crate::Error::InvalidShape(
                format!("Data length {} doesn't match shape {:?}", data.len(), shape)
            ));
        }

        let storage = CudaStorage::from_host_slice(&data, dtype, device_id)?;

        let strides = Tensor::compute_strides(&shape);

        Ok(Tensor {
            id: crate::tensor::TENSOR_ID_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            data: crate::tensor::TensorData::Cuda(Arc::new(RwLock::new(storage))),
            shape,
            dtype,
            device: Device::Cuda(device_id),
            requires_grad: false,
            grad_fn: Arc::new(RwLock::new(None)),
            offset: 0,
            strides,
            grad: Arc::new(RwLock::new(None)),
            version: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        })
    }
}

impl Backend for CudaBackend {
    fn add(&self, a: &Tensor, b: &Tensor) -> crate::Result<Tensor> {
        // Validate shapes match
        if a.shape() != b.shape() {
            return Err(crate::Error::ShapeMismatch {
                expected: format!("{:?}", a.shape()),
                actual: format!("{:?}", b.shape()),
            });
        }

        // Create output tensor
        let mut output = Tensor::zeros(a.shape().clone(), a.dtype(), *a.device())?;

        // Get pointers from storage
        let a_ptr = a.device_ptr()
            .ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;
        let b_ptr = b.device_ptr()
            .ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;
        let out_ptr = output.device_ptr_mut()
            .ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;

        let n = a.shape().numel() as i64;

        // Call CUDA kernel
        unsafe {
            let result = match a.dtype() {
                DType::FP32 => cuda_elementwise_add_f32(
                    a_ptr as *const f32,
                    b_ptr as *const f32,
                    out_ptr as *mut f32,
                    n,
                    std::ptr::null_mut(),
                ),
                DType::FP16 => cuda_elementwise_add_f16(
                    a_ptr, b_ptr, out_ptr, n, std::ptr::null_mut()
                ),
                _ => return Err(crate::Error::UnsupportedOperation(
                    format!("Add not implemented for {:?} on CUDA", a.dtype())
                )),
            };

            if result != 0 {
                return Err(crate::Error::DeviceError("CUDA add kernel failed".into()));
            }
        }

        Ok(output)
    }

    fn sub(&self, a: &Tensor, b: &Tensor) -> crate::Result<Tensor> {
        if a.shape() != b.shape() {
            return Err(crate::Error::ShapeMismatch {
                expected: format!("{:?}", a.shape()),
                actual: format!("{:?}", b.shape()),
            });
        }

        let mut output = Tensor::zeros(a.shape().clone(), a.dtype(), *a.device())?;
        let a_ptr = a.device_ptr().ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;
        let b_ptr = b.device_ptr().ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;
        let out_ptr = output.device_ptr_mut().ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;
        let n = a.shape().numel() as i64;

        unsafe {
            let result = match a.dtype() {
                DType::FP32 => cuda_elementwise_sub_f32(
                    a_ptr as *const f32, b_ptr as *const f32, out_ptr as *mut f32, n, std::ptr::null_mut()
                ),
                DType::FP16 => cuda_elementwise_sub_f16(
                    a_ptr, b_ptr, out_ptr, n, std::ptr::null_mut()
                ),
                _ => return Err(crate::Error::UnsupportedOperation(
                    format!("Sub not implemented for {:?} on CUDA", a.dtype())
                )),
            };
            if result != 0 {
                return Err(crate::Error::DeviceError("CUDA sub kernel failed".into()));
            }
        }

        Ok(output)
    }

    fn mul(&self, a: &Tensor, b: &Tensor) -> crate::Result<Tensor> {
        if a.shape() != b.shape() {
            return Err(crate::Error::ShapeMismatch {
                expected: format!("{:?}", a.shape()),
                actual: format!("{:?}", b.shape()),
            });
        }

        let mut output = Tensor::zeros(a.shape().clone(), a.dtype(), *a.device())?;
        let a_ptr = a.device_ptr().ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;
        let b_ptr = b.device_ptr().ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;
        let out_ptr = output.device_ptr_mut().ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;
        let n = a.shape().numel() as i64;

        unsafe {
            let result = match a.dtype() {
                DType::FP32 => cuda_elementwise_mul_f32(
                    a_ptr as *const f32, b_ptr as *const f32, out_ptr as *mut f32, n, std::ptr::null_mut()
                ),
                DType::FP16 => cuda_elementwise_mul_f16(
                    a_ptr, b_ptr, out_ptr, n, std::ptr::null_mut()
                ),
                _ => return Err(crate::Error::UnsupportedOperation(
                    format!("Mul not implemented for {:?} on CUDA", a.dtype())
                )),
            };
            if result != 0 {
                return Err(crate::Error::DeviceError("CUDA mul kernel failed".into()));
            }
        }

        Ok(output)
    }

    fn div(&self, a: &Tensor, b: &Tensor) -> crate::Result<Tensor> {
        if a.shape() != b.shape() {
            return Err(crate::Error::ShapeMismatch {
                expected: format!("{:?}", a.shape()),
                actual: format!("{:?}", b.shape()),
            });
        }

        let mut output = Tensor::zeros(a.shape().clone(), a.dtype(), *a.device())?;
        let a_ptr = a.device_ptr().ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;
        let b_ptr = b.device_ptr().ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;
        let out_ptr = output.device_ptr_mut().ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;
        let n = a.shape().numel() as i64;

        unsafe {
            let result = match a.dtype() {
                DType::FP32 => cuda_elementwise_div_f32(
                    a_ptr as *const f32, b_ptr as *const f32, out_ptr as *mut f32, n, std::ptr::null_mut()
                ),
                DType::FP16 => cuda_elementwise_div_f16(
                    a_ptr, b_ptr, out_ptr, n, std::ptr::null_mut()
                ),
                _ => return Err(crate::Error::UnsupportedOperation(
                    format!("Div not implemented for {:?} on CUDA", a.dtype())
                )),
            };
            if result != 0 {
                return Err(crate::Error::DeviceError("CUDA div kernel failed".into()));
            }
        }

        Ok(output)
    }

    fn matmul(&self, _a: &Tensor, _b: &Tensor) -> crate::Result<Tensor> {
        Err(crate::Error::UnsupportedOperation(
            "CUDA matmul not yet implemented in dynamic backend (use TypedTensor)".into()
        ))
    }

    fn relu(&self, x: &Tensor) -> crate::Result<Tensor> {
        let mut output = Tensor::zeros(x.shape().clone(), x.dtype(), *x.device())?;
        let x_ptr = x.device_ptr().ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;
        let out_ptr = output.device_ptr_mut().ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;
        let n = x.shape().numel() as i64;

        unsafe {
            let result = match x.dtype() {
                DType::FP32 => cuda_relu_forward_f32(
                    x_ptr as *const f32, out_ptr as *mut f32, n, std::ptr::null_mut()
                ),
                _ => return Err(crate::Error::UnsupportedOperation(
                    format!("ReLU not implemented for {:?} on CUDA", x.dtype())
                )),
            };
            if result != 0 {
                return Err(crate::Error::DeviceError("CUDA relu kernel failed".into()));
            }
        }

        Ok(output)
    }

    fn gelu(&self, x: &Tensor) -> crate::Result<Tensor> {
        let mut output = Tensor::zeros(x.shape().clone(), x.dtype(), *x.device())?;
        let x_ptr = x.device_ptr().ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;
        let out_ptr = output.device_ptr_mut().ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;
        let n = x.shape().numel() as i64;

        unsafe {
            let result = match x.dtype() {
                DType::FP32 => cuda_gelu_forward_f32(
                    x_ptr as *const f32, out_ptr as *mut f32, n, std::ptr::null_mut()
                ),
                _ => return Err(crate::Error::UnsupportedOperation(
                    format!("GELU not implemented for {:?} on CUDA", x.dtype())
                )),
            };
            if result != 0 {
                return Err(crate::Error::DeviceError("CUDA gelu kernel failed".into()));
            }
        }

        Ok(output)
    }

    fn silu(&self, x: &Tensor) -> crate::Result<Tensor> {
        let mut output = Tensor::zeros(x.shape().clone(), x.dtype(), *x.device())?;
        let x_ptr = x.device_ptr().ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;
        let out_ptr = output.device_ptr_mut().ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;
        let n = x.shape().numel() as i64;

        unsafe {
            let result = match x.dtype() {
                DType::FP32 => cuda_silu_forward_f32(
                    x_ptr as *const f32, out_ptr as *mut f32, n, std::ptr::null_mut()
                ),
                _ => return Err(crate::Error::UnsupportedOperation(
                    format!("SiLU not implemented for {:?} on CUDA", x.dtype())
                )),
            };
            if result != 0 {
                return Err(crate::Error::DeviceError("CUDA silu kernel failed".into()));
            }
        }

        Ok(output)
    }

    fn softmax(&self, _x: &Tensor, _dim: i32) -> crate::Result<Tensor> {
        Err(crate::Error::UnsupportedOperation(
            "CUDA softmax not yet implemented".into()
        ))
    }

    fn sum(&self, x: &Tensor, dim: Option<i32>, _keepdim: bool) -> crate::Result<Tensor> {
        // Only support full tensor sum for now
        if dim.is_some() {
            return Err(crate::Error::UnsupportedOperation(
                "CUDA sum over specific dim not yet implemented".into()
            ));
        }

        // Create scalar output tensor (shape [] to match CPU backend)
        let mut output = Tensor::zeros(Shape::new(vec![]), x.dtype(), *x.device())?;
        let x_ptr = x.device_ptr().ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;
        let out_ptr = output.device_ptr_mut().ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;
        let n = x.shape().numel() as i64;

        unsafe {
            let result = match x.dtype() {
                DType::FP32 => cuda_sum_f32(
                    x_ptr as *const f32, out_ptr as *mut f32, n, std::ptr::null_mut()
                ),
                _ => return Err(crate::Error::UnsupportedOperation(
                    format!("Sum not implemented for {:?} on CUDA", x.dtype())
                )),
            };
            if result != 0 {
                return Err(crate::Error::DeviceError("CUDA sum kernel failed".into()));
            }
        }

        Ok(output)
    }

    fn mean(&self, x: &Tensor, dim: Option<i32>, _keepdim: bool) -> crate::Result<Tensor> {
        // Only support full tensor mean for now
        if dim.is_some() {
            return Err(crate::Error::UnsupportedOperation(
                "CUDA mean over specific dim not yet implemented".into()
            ));
        }

        // Create scalar output tensor (shape [] to match CPU backend)
        let mut output = Tensor::zeros(Shape::new(vec![]), x.dtype(), *x.device())?;
        let x_ptr = x.device_ptr().ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;
        let out_ptr = output.device_ptr_mut().ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;
        let n = x.shape().numel() as i64;

        unsafe {
            let result = match x.dtype() {
                DType::FP32 => cuda_mean_f32(
                    x_ptr as *const f32, out_ptr as *mut f32, n, std::ptr::null_mut()
                ),
                _ => return Err(crate::Error::UnsupportedOperation(
                    format!("Mean not implemented for {:?} on CUDA", x.dtype())
                )),
            };
            if result != 0 {
                return Err(crate::Error::DeviceError("CUDA mean kernel failed".into()));
            }
        }

        Ok(output)
    }

    fn transpose(&self, _x: &Tensor, _dim0: i32, _dim1: i32) -> crate::Result<Tensor> {
        Err(crate::Error::UnsupportedOperation(
            "CUDA transpose not yet implemented".into()
        ))
    }

    fn reshape(&self, _x: &Tensor, _shape: Shape) -> crate::Result<Tensor> {
        Err(crate::Error::UnsupportedOperation(
            "CUDA reshape not yet implemented".into()
        ))
    }

    // TopK using CUB DeviceRadixSort (1D only for now)
    fn topk(&self, x: &Tensor, k: usize, dim: i32, largest: bool, sorted: bool) -> crate::Result<(Tensor, Tensor)> {
        // Only support 1D tensors for now
        if x.shape().rank() != 1 {
            return Err(crate::Error::UnsupportedOperation(
                "GPU TopK currently only supports 1D tensors. Use .cpu() first for multi-dimensional tensors.".into()
            ));
        }

        let n = x.shape().numel();
        if k > n {
            return Err(crate::Error::InvalidShape(format!(
                "k ({}) cannot be larger than tensor size ({})",
                k, n
            )));
        }

        // Get input pointer
        let x_ptr = x.device_ptr()
            .ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;

        // Create output tensors on GPU
        let output_shape = Shape::new(vec![k]);
        let mut values_tensor = Tensor::zeros(output_shape.clone(), DType::FP32, *x.device())?;
        let mut indices_tensor = Tensor::zeros(output_shape, DType::I64, *x.device())?;

        let values_ptr = values_tensor.device_ptr_mut()
            .ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;
        let indices_ptr = indices_tensor.device_ptr_mut()
            .ok_or_else(|| crate::Error::DeviceError("Expected CUDA tensor".into()))?;

        // Call CUDA kernel
        unsafe {
            let result = cuda_topk_f32_1d(
                x_ptr as *const f32,
                values_ptr as *mut f32,
                indices_ptr as *mut i64,
                n as i64,
                k as i64,
                largest,
                sorted,
                std::ptr::null_mut(),
            );

            if result != 0 {
                return Err(crate::Error::DeviceError("CUDA topk kernel failed".into()));
            }
        }

        Ok((values_tensor, indices_tensor))
    }

    fn gather(&self, _x: &Tensor, _dim: usize, _index: &Tensor) -> crate::Result<Tensor> {
        Err(crate::Error::UnsupportedOperation(
            "gather not yet implemented for CUDA tensors. Use .cpu() first, then .cuda() after.\n\
             Native CUDA kernel available in kernels/cuda/scatter_gather_ops.cu (integration TODO)".into()
        ))
    }

    fn index_select(&self, _x: &Tensor, _dim: usize, _index: &Tensor) -> crate::Result<Tensor> {
        Err(crate::Error::UnsupportedOperation(
            "index_select not yet implemented for CUDA tensors. Use .cpu() first, then .cuda() after.\n\
             Native CUDA kernel available in kernels/cuda/scatter_gather_ops.cu (integration TODO)".into()
        ))
    }

    fn where_eq(&self, _x: &Tensor, _value: f32) -> crate::Result<Tensor> {
        Err(crate::Error::UnsupportedOperation(
            "where_eq not yet implemented for CUDA tensors. Use .cpu() first, then .cuda() after.\n\
             Native CUDA kernel available in kernels/cuda/scatter_gather_ops.cu (integration TODO)".into()
        ))
    }

    fn bincount(&self, _x: &Tensor, _minlength: usize) -> crate::Result<Vec<usize>> {
        Err(crate::Error::UnsupportedOperation(
            "bincount not yet implemented for CUDA tensors. Use .cpu() first.\n\
             This operation returns CPU data (Vec<usize>), so keeping tensor on CPU is more efficient.".into()
        ))
    }

    fn masked_fill(&self, _x: &Tensor, _mask: &Tensor, _value: f32) -> crate::Result<Tensor> {
        Err(crate::Error::UnsupportedOperation(
            "masked_fill not yet implemented for CUDA tensors. Use .cpu() first, then .cuda() after.\n\
             Native CUDA kernel available in kernels/cuda/scatter_gather_ops.cu (integration TODO)".into()
        ))
    }

    fn expand(&self, x: &Tensor, shape: &[i64]) -> crate::Result<Tensor> {
        // expand is a view operation - just manipulates strides/shape metadata, works on GPU
        CpuBackend::new().expand(x, shape)
    }

    fn sqrt(&self, x: &Tensor) -> crate::Result<Tensor> {
        // For now, fallback to CPU for sqrt (used in RMSNorm, not performance critical)
        Err(crate::Error::UnsupportedOperation(
            "sqrt not yet implemented for CUDA tensors. Use .cpu() first, then .cuda() after.".into()
        ))
    }

    fn index_add(&self, _x: &Tensor, _dim: usize, _index: &Tensor, _source: &Tensor) -> crate::Result<Tensor> {
        Err(crate::Error::UnsupportedOperation(
            "index_add not yet implemented for CUDA tensors. Use .cpu() first, then .cuda() after.\n\
             Native CUDA kernel can be added to kernels/cuda/scatter_gather_ops.cu (integration TODO)".into()
        ))
    }

    fn copy_slice(&self, _x: &Tensor, _dim: usize, _start: usize, _source: &Tensor) -> crate::Result<Tensor> {
        Err(crate::Error::UnsupportedOperation(
            "copy_slice not yet implemented for CUDA tensors. Use .cpu() first, then .cuda() after.\n\
             Native CUDA kernel can be added to kernels/cuda/scatter_gather_ops.cu (integration TODO)".into()
        ))
    }

    fn index_copy(&self, _x: &Tensor, _dim: usize, _index: &Tensor, _source: &Tensor) -> crate::Result<Tensor> {
        Err(crate::Error::UnsupportedOperation(
            "index_copy not yet implemented for CUDA tensors. Use .cpu() first, then .cuda() after.\n\
             Native CUDA kernel can be added to kernels/cuda/scatter_gather_ops.cu (integration TODO)".into()
        ))
    }
}

// NOTE: Scatter/Gather/Mask operations are NOT implemented for GPU tensors yet.
// Users should:
//   1. Transfer to CPU: let x_cpu = x.cpu()?
//   2. Perform operation: let result = x_cpu.operation()?
//   3. Transfer back to GPU if needed: let result_gpu = result.cuda(0)?
//
// This is more efficient than hidden GPU→CPU→GPU transfers.
// Native CUDA kernels are written in kernels/cuda/scatter_gather_ops.cu
// Integration with cudarc requires build system work (see build.rs)