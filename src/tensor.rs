//! Core tensor data structure

use crate::dtype::DType;
use crate::storage::Storage;
use std::fmt;
use std::sync::{Arc, RwLock};
use std::sync::atomic::{AtomicU64, Ordering};

/// Global tensor ID counter for autograd graph tracking
pub(crate) static TENSOR_ID_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Shape of a tensor
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shape {
    dims: Vec<usize>,
}

/// Trait for types that can be converted into a Shape
pub trait IntoShape {
    fn into_shape(self) -> Shape;
}

impl IntoShape for Shape {
    fn into_shape(self) -> Shape {
        self
    }
}

impl IntoShape for Vec<usize> {
    fn into_shape(self) -> Shape {
        Shape::new(self)
    }
}

impl From<Vec<usize>> for Shape {
    fn from(dims: Vec<usize>) -> Self {
        Shape::new(dims)
    }
}

impl IntoShape for &[usize] {
    fn into_shape(self) -> Shape {
        Shape::new(self.to_vec())
    }
}

// Implement for common tuple sizes
impl IntoShape for () {
    fn into_shape(self) -> Shape {
        Shape::new(vec![])
    }
}

impl IntoShape for usize {
    fn into_shape(self) -> Shape {
        Shape::new(vec![self])
    }
}

impl IntoShape for (usize,) {
    fn into_shape(self) -> Shape {
        Shape::new(vec![self.0])
    }
}

impl IntoShape for (usize, usize) {
    fn into_shape(self) -> Shape {
        Shape::new(vec![self.0, self.1])
    }
}

impl IntoShape for (usize, usize, usize) {
    fn into_shape(self) -> Shape {
        Shape::new(vec![self.0, self.1, self.2])
    }
}

impl IntoShape for (usize, usize, usize, usize) {
    fn into_shape(self) -> Shape {
        Shape::new(vec![self.0, self.1, self.2, self.3])
    }
}

impl IntoShape for (usize, usize, usize, usize, usize) {
    fn into_shape(self) -> Shape {
        Shape::new(vec![self.0, self.1, self.2, self.3, self.4])
    }
}

impl IntoShape for (usize, usize, usize, usize, usize, usize) {
    fn into_shape(self) -> Shape {
        Shape::new(vec![self.0, self.1, self.2, self.3, self.4, self.5])
    }
}

impl Shape {
    pub fn new(dims: Vec<usize>) -> Self {
        Shape { dims }
    }

    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    pub fn numel(&self) -> usize {
        self.dims.iter().product()
    }

    pub fn is_scalar(&self) -> bool {
        self.dims.is_empty()
    }

    /// Compute the broadcast shape of two shapes
    /// Returns the output shape if shapes are broadcastable, error otherwise
    pub fn broadcast_shape(&self, other: &Shape) -> crate::Result<Shape> {
        let ndim1 = self.rank();
        let ndim2 = other.rank();
        let max_ndim = ndim1.max(ndim2);

        let mut result_dims = Vec::with_capacity(max_ndim);

        // Iterate from right to left
        for i in 0..max_ndim {
            let dim1 = if i < ndim1 {
                self.dims[ndim1 - 1 - i]
            } else {
                1
            };

            let dim2 = if i < ndim2 {
                other.dims[ndim2 - 1 - i]
            } else {
                1
            };

            if dim1 == dim2 {
                result_dims.push(dim1);
            } else if dim1 == 1 {
                result_dims.push(dim2);
            } else if dim2 == 1 {
                result_dims.push(dim1);
            } else {
                return Err(crate::Error::InvalidShape(format!(
                    "Cannot broadcast shapes {:?} and {:?}: dimension {} mismatch ({} vs {})",
                    self.dims, other.dims, max_ndim - 1 - i, dim1, dim2
                )));
            }
        }

        // Reverse to get left-to-right order
        result_dims.reverse();
        Ok(Shape::new(result_dims))
    }

    /// Check if this shape can broadcast to target shape
    pub fn can_broadcast_to(&self, target: &Shape) -> bool {
        let ndim1 = self.rank();
        let ndim2 = target.rank();

        if ndim1 > ndim2 {
            return false;
        }

        for i in 0..ndim1 {
            let dim1 = self.dims[ndim1 - 1 - i];
            let dim2 = target.dims[ndim2 - 1 - i];

            if dim1 != dim2 && dim1 != 1 {
                return false;
            }
        }

        true
    }
}

/// Enum to hold either CPU or CUDA storage
pub enum TensorData {
    Cpu(Arc<RwLock<Storage>>),
    #[cfg(feature = "cuda")]
    Cuda(Arc<RwLock<crate::storage::CudaStorage>>),
}

impl Clone for TensorData {
    fn clone(&self) -> Self {
        match self {
            TensorData::Cpu(storage) => TensorData::Cpu(storage.clone()),
            #[cfg(feature = "cuda")]
            TensorData::Cuda(storage) => {
                // Clone the Arc, not the data - O(1) reference counting
                TensorData::Cuda(storage.clone())
            }
        }
    }
}

/// Core tensor structure
pub struct Tensor {
    /// Unique ID for autograd graph tracking (NOT shared across clones)
    pub(crate) id: u64,
    /// The underlying data storage (CPU or CUDA)
    pub data: TensorData,
    /// Shape of the tensor
    pub(crate) shape: Shape,
    /// Data type
    pub(crate) dtype: DType,
    /// Device where tensor resides
    pub(crate) device: crate::Device,
    /// Offset into the storage (for views)
    pub(crate) offset: usize,
    /// Strides for each dimension
    pub(crate) strides: Vec<usize>,
    /// Gradient for autograd (shared across clones, thread-safe)
    pub(crate) grad: Arc<RwLock<Option<Tensor>>>,
    /// Gradient function for autograd (shared across clones for graph cleanup, thread-safe)
    pub(crate) grad_fn: Arc<RwLock<Option<Arc<Box<dyn crate::autograd::GradFn + Send + Sync>>>>>,
    /// Whether this tensor requires gradient
    pub(crate) requires_grad: bool,
    /// Version counter for tracking in-place mutations (shared across clones)
    /// Incremented on every in-place operation to detect invalid backward passes
    pub(crate) version: Arc<AtomicU64>,
}

impl Clone for Tensor {
    fn clone(&self) -> Self {
        Tensor {
            id: self.id, // Clones share the same ID (like Candle) for efficient graph traversal
            data: self.data.clone(),
            shape: self.shape.clone(),
            dtype: self.dtype,
            device: self.device,
            offset: self.offset,
            strides: self.strides.clone(),
            grad: self.grad.clone(),
            grad_fn: self.grad_fn.clone(),
            requires_grad: self.requires_grad,
            version: self.version.clone(), // Share version counter across clones
        }
    }
}

impl Tensor {
    /// Create a tensor with random values from a normal distribution
    ///
    /// # Arguments
    /// * `mean` - Mean of the normal distribution
    /// * `std` - Standard deviation of the normal distribution
    /// * `shape` - Shape of the tensor (can be tuple, vec, or Shape)
    /// * `dtype` - Data type of the tensor
    /// * `device` - Device to create the tensor on
    /// * `rng` - Random number generator to use
    pub fn randn<S: IntoShape, R: rand::Rng>(
        mean: f32,
        std: f32,
        shape: S,
        dtype: DType,
        device: crate::Device,
        rng: &mut R,
    ) -> crate::Result<Self> {
        let shape = shape.into_shape();
        use rand_distr::{Distribution, Normal};

        let numel = shape.numel();
        let normal = Normal::new(mean, std)
            .map_err(|e| crate::Error::InvalidShape(format!("Invalid normal distribution parameters: {}", e)))?;

        match device {
            crate::Device::Cpu => {
                let mut storage = Storage::new(dtype, numel);

                // Generate random values
                for i in 0..numel {
                    let value: f32 = normal.sample(rng);
                    storage.set_f32(i, value);
                }

                let strides = Self::compute_strides(&shape);

                Ok(Tensor {
                    id: TENSOR_ID_COUNTER.fetch_add(1, Ordering::Relaxed),
                    data: TensorData::Cpu(Arc::new(RwLock::new(storage))),
                    shape,
                    dtype,
                    device,
                    offset: 0,
                    strides,
                    grad: Arc::new(RwLock::new(None)),
                    grad_fn: Arc::new(RwLock::new(None)),
                    requires_grad: false,
                    version: Arc::new(AtomicU64::new(0)),
                })
            }
            #[cfg(feature = "cuda")]
            crate::Device::Cuda(gpu_id) => {
                // For CUDA, we generate on CPU first then transfer
                // (Later we can use cuRAND for direct GPU generation)
                let mut cpu_data = Vec::with_capacity(numel);
                for _ in 0..numel {
                    cpu_data.push(normal.sample(rng));
                }

                let storage = crate::storage::CudaStorage::from_host_slice(&cpu_data, dtype, gpu_id)?;

                Ok(Tensor {
                    id: TENSOR_ID_COUNTER.fetch_add(1, Ordering::Relaxed),
                    data: TensorData::Cuda(Arc::new(RwLock::new(storage))),
                    shape: shape.clone(),
                    dtype,
                    device,
                    offset: 0,
                    strides: Self::compute_strides(&shape),
                    grad: Arc::new(RwLock::new(None)),
                    grad_fn: Arc::new(RwLock::new(None)),
                    requires_grad: false,
                    version: Arc::new(AtomicU64::new(0)),
                })
            }
        }
    }

    /// Create a tensor with random values from a uniform distribution
    pub fn rand<S: IntoShape, R: rand::Rng>(
        min: f32,
        max: f32,
        shape: S,
        dtype: DType,
        device: crate::Device,
        rng: &mut R,
    ) -> crate::Result<Self> {
        let shape = shape.into_shape();
        use rand::distributions::{Distribution, Uniform};

        let numel = shape.numel();
        let uniform = Uniform::new(min, max);

        match device {
            crate::Device::Cpu => {
                let mut storage = Storage::new(dtype, numel);

                // Generate random values
                for i in 0..numel {
                    let value: f32 = uniform.sample(rng);
                    storage.set_f32(i, value);
                }

                let strides = Self::compute_strides(&shape);

                Ok(Tensor {
                    id: TENSOR_ID_COUNTER.fetch_add(1, Ordering::Relaxed),
                    data: TensorData::Cpu(Arc::new(RwLock::new(storage))),
                    shape,
                    dtype,
                    device,
                    offset: 0,
                    strides,
                    grad: Arc::new(RwLock::new(None)),
                    grad_fn: Arc::new(RwLock::new(None)),
                    requires_grad: false,
                    version: Arc::new(AtomicU64::new(0)),
                })
            }
            #[cfg(feature = "cuda")]
            crate::Device::Cuda(gpu_id) => {
                // For CUDA, we generate on CPU first then transfer
                let mut cpu_data = Vec::with_capacity(numel);
                for _ in 0..numel {
                    cpu_data.push(uniform.sample(rng));
                }

                let storage = crate::storage::CudaStorage::from_host_slice(&cpu_data, dtype, gpu_id)?;

                Ok(Tensor {
                    id: TENSOR_ID_COUNTER.fetch_add(1, Ordering::Relaxed),
                    data: TensorData::Cuda(Arc::new(RwLock::new(storage))),
                    shape: shape.clone(),
                    dtype,
                    device,
                    offset: 0,
                    strides: Self::compute_strides(&shape),
                    grad: Arc::new(RwLock::new(None)),
                    grad_fn: Arc::new(RwLock::new(None)),
                    requires_grad: false,
                    version: Arc::new(AtomicU64::new(0)),
                })
            }
        }
    }

    /// Compute strides from shape (row-major/C-contiguous)
    pub(crate) fn compute_strides(shape: &Shape) -> Vec<usize> {
        if shape.rank() == 0 {
            return vec![];
        }
        let mut strides = vec![1; shape.rank()];
        if shape.rank() > 1 {
            for i in (0..shape.rank() - 1).rev() {
                strides[i] = strides[i + 1] * shape.dims()[i + 1];
            }
        }
        strides
    }

    /// Check if tensor is contiguous (no offset, row-major strides)
    pub fn is_contiguous(&self) -> bool {
        if self.offset != 0 {
            return false;
        }
        let expected_strides = Self::compute_strides(&self.shape);
        self.strides == expected_strides
    }

    /// Creates a new tensor with zeros
    pub fn zeros<S: IntoShape>(shape: S, dtype: DType, device: crate::Device) -> crate::Result<Self> {
        let shape = shape.into_shape();
        let numel = shape.numel();

        match device {
            crate::Device::Cpu => {
                let mut storage = Storage::new(dtype, numel);

                // Storage is already zero-initialized, but for floating point types
                // we may want to explicitly set zeros (for special float values)
                if dtype.is_float() {
                    for i in 0..numel {
                        storage.set_f32(i, 0.0);
                    }
                }

                let strides = Self::compute_strides(&shape);

                Ok(Tensor {
                    id: TENSOR_ID_COUNTER.fetch_add(1, Ordering::Relaxed),
                    data: TensorData::Cpu(Arc::new(RwLock::new(storage))),
                    shape,
                    dtype,
                    device,
                    offset: 0,
                    strides,
                    grad: Arc::new(RwLock::new(None)),
                    grad_fn: Arc::new(RwLock::new(None)),
                    requires_grad: false,
                    version: Arc::new(AtomicU64::new(0)),
                })
            }
            #[cfg(feature = "cuda")]
            crate::Device::Cuda(device_id) => {
                crate::backend::cuda::CudaBackend::zeros(shape, dtype, device_id)
            }
        }
    }

    /// Creates a new tensor with ones
    pub fn ones<S: IntoShape>(shape: S, dtype: DType, device: crate::Device) -> crate::Result<Self> {
        let shape = shape.into_shape();
        let numel = shape.numel();

        match device {
            crate::Device::Cpu => {
                let mut storage = Storage::new(dtype, numel);

                // Set all elements to 1
                if dtype.is_float() {
                    for i in 0..numel {
                        storage.set_f32(i, 1.0);
                    }
                } else if dtype.is_integer() {
                    for i in 0..numel {
                        storage.set_i64(i, 1);
                    }
                }

                let strides = Self::compute_strides(&shape);

                Ok(Tensor {
                    id: TENSOR_ID_COUNTER.fetch_add(1, Ordering::Relaxed),
                    data: TensorData::Cpu(Arc::new(RwLock::new(storage))),
                    shape,
                    dtype,
                    device,
                    offset: 0,
                    strides,
                    grad: Arc::new(RwLock::new(None)),
                    grad_fn: Arc::new(RwLock::new(None)),
                    requires_grad: false,
                    version: Arc::new(AtomicU64::new(0)),
                })
            }
            #[cfg(feature = "cuda")]
            crate::Device::Cuda(device_id) => {
                crate::backend::cuda::CudaBackend::ones(shape, dtype, device_id)
            }
        }
    }

    /// Creates a tensor filled with a constant value
    pub fn full<S: IntoShape>(value: f32, shape: S, dtype: DType, device: crate::Device) -> crate::Result<Self> {
        let shape = shape.into_shape();
        let numel = shape.numel();

        match device {
            crate::Device::Cpu => {
                let mut storage = Storage::new(dtype, numel);

                // Set all elements to value
                if dtype.is_float() {
                    for i in 0..numel {
                        storage.set_f32(i, value);
                    }
                } else if dtype.is_integer() {
                    for i in 0..numel {
                        storage.set_i64(i, value as i64);
                    }
                }

                let strides = Self::compute_strides(&shape);

                Ok(Tensor {
                    id: TENSOR_ID_COUNTER.fetch_add(1, Ordering::Relaxed),
                    data: TensorData::Cpu(Arc::new(RwLock::new(storage))),
                    shape,
                    dtype,
                    device,
                    offset: 0,
                    strides,
                    grad: Arc::new(RwLock::new(None)),
                    grad_fn: Arc::new(RwLock::new(None)),
                    requires_grad: false,
                    version: Arc::new(AtomicU64::new(0)),
                })
            }
            #[cfg(feature = "cuda")]
            crate::Device::Cuda(device_id) => {
                // For CUDA, create on CPU first then transfer
                let mut cpu_data = vec![value; numel];
                let cpu_tensor = Self::from_vec(cpu_data, shape.clone(), crate::Device::Cpu)?;
                cpu_tensor.cuda(device_id)
            }
        }
    }

    /// Creates a tensor from a vector
    pub fn from_vec<S: IntoShape>(data: Vec<f32>, shape: S, device: crate::Device) -> crate::Result<Self> {
        let shape = shape.into_shape();
        if data.len() != shape.numel() {
            return Err(crate::Error::InvalidShape(
                format!("Data length {} doesn't match shape {:?}", data.len(), shape)
            ));
        }

        match device {
            crate::Device::Cpu => {
                let mut storage = Storage::new(DType::FP32, data.len());
                for (i, &val) in data.iter().enumerate() {
                    storage.set_f32(i, val);
                }

                let strides = Self::compute_strides(&shape);

                Ok(Tensor {
                    id: TENSOR_ID_COUNTER.fetch_add(1, Ordering::Relaxed),
                    data: TensorData::Cpu(Arc::new(RwLock::new(storage))),
                    shape,
                    dtype: DType::FP32,
                    device,
                    offset: 0,
                    strides,
                    grad: Arc::new(RwLock::new(None)),
                    grad_fn: Arc::new(RwLock::new(None)),
                    requires_grad: false,
                    version: Arc::new(AtomicU64::new(0)),
                })
            }
            #[cfg(feature = "cuda")]
            crate::Device::Cuda(device_id) => {
                crate::backend::cuda::CudaBackend::from_vec(data, shape, DType::FP32, device_id)
            }
        }
    }

    /// Get the shape of the tensor
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Get the number of elements in the tensor
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    /// Get the data type of the tensor
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Get the device where the tensor resides
    pub fn device(&self) -> &crate::Device {
        &self.device
    }

    /// Get f32 value at linear index (for CPU tensors or after CPU transfer)
    pub fn get_f32(&self, index: usize) -> crate::Result<f32> {
        // Convert linear index to multi-dimensional coordinates
        let dims = self.shape.dims();
        let rank = self.shape.rank();

        let mut coords = vec![0; rank];
        let mut remaining = index;

        // Compute strides for the logical shape (not storage strides)
        let mut logical_strides = vec![1; rank];
        for i in (0..rank.saturating_sub(1)).rev() {
            logical_strides[i] = logical_strides[i + 1] * dims[i + 1];
        }

        // Convert linear index to coordinates
        for i in 0..rank {
            coords[i] = remaining / logical_strides[i];
            remaining %= logical_strides[i];
        }

        // Apply tensor's strides and offset to get storage index
        let storage_index = self.offset + coords.iter().enumerate()
            .map(|(i, &c)| c * self.strides[i])
            .sum::<usize>();

        match &self.data {
            TensorData::Cpu(storage) => {
                let storage = storage.read().unwrap();
                Ok(storage.get_f32(storage_index))
            }
            #[cfg(feature = "cuda")]
            TensorData::Cuda(_) => {
                // Transfer to CPU first
                let cpu_tensor = self.cpu()?;
                cpu_tensor.get_f32(index)
            }
        }
    }

    /// Extract all elements as a Vec (transfers from GPU if needed)
    ///
    /// # Type Parameters
    /// * `T` - The output type (f32 or i64)
    ///
    /// # Returns
    /// A vector containing all tensor elements in row-major order
    pub fn to_vec<T>(&self) -> crate::Result<Vec<T>>
    where
        T: Copy + 'static,
    {
        // Transfer to CPU if on GPU
        let cpu_tensor = match self.device {
            crate::Device::Cpu => self.clone(),
            #[cfg(feature = "cuda")]
            crate::Device::Cuda(_) => self.cpu()?,
        };

        let numel = cpu_tensor.numel();
        let mut result = Vec::with_capacity(numel);

        // Check type and extract data
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
            for i in 0..numel {
                let val = cpu_tensor.get_f32(i)?;
                // Safety: We've verified T is f32
                let val_t = unsafe { std::mem::transmute_copy::<f32, T>(&val) };
                result.push(val_t);
            }
        } else if std::any::TypeId::of::<T>() == std::any::TypeId::of::<i64>() {
            match &cpu_tensor.data {
                TensorData::Cpu(storage) => {
                    let storage = storage.read().unwrap();
                    for i in 0..numel {
                        let val = storage.get_i64(i);
                        // Safety: We've verified T is i64
                        let val_t = unsafe { std::mem::transmute_copy::<i64, T>(&val) };
                        result.push(val_t);
                    }
                }
                #[cfg(feature = "cuda")]
                _ => unreachable!("Already transferred to CPU"),
            }
        } else {
            return Err(crate::Error::InvalidOperation(
                "to_vec only supports f32 and i64 types".into()
            ));
        }

        Ok(result)
    }

    /// Set f32 value at linear index (for CPU tensors)
    pub fn set_f32(&mut self, index: usize, value: f32) -> crate::Result<()> {
        match &mut self.data {
            TensorData::Cpu(storage) => {
                let mut storage = storage.write().unwrap();
                storage.set_f32(index, value);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            TensorData::Cuda(_) => {
                Err(crate::Error::InvalidOperation(
                    "Cannot set values directly on CUDA tensors".into(),
                ))
            }
        }
    }

    /// Get raw device pointer for CUDA tensors (for CUTLASS FFI)
    #[cfg(feature = "cuda")]
    pub fn device_ptr(&self) -> Option<*const std::ffi::c_void> {
        match &self.data {
            TensorData::Cuda(cuda_storage) => {
                let storage = cuda_storage.read().unwrap();
                let ptr = storage.device_ptr() as *const std::ffi::c_void;
                Some(ptr)
            },
            _ => None,
        }
    }

    /// Get mutable raw device pointer for CUDA tensors (for CUTLASS FFI)
    #[cfg(feature = "cuda")]
    pub fn device_ptr_mut(&mut self) -> Option<*mut std::ffi::c_void> {
        match &mut self.data {
            TensorData::Cuda(cuda_storage) => {
                let mut storage = cuda_storage.write().unwrap();
                let ptr = storage.device_ptr_mut() as *mut std::ffi::c_void;
                Some(ptr)
            },
            _ => None,
        }
    }

    /// Enable gradient computation for this tensor
    pub fn requires_grad_(mut self, requires: bool) -> Self {
        self.requires_grad = requires;
        self
    }

    /// Check if gradient is required
    pub fn requires_grad(&self) -> bool {
        self.requires_grad
    }

    /// Get the current version counter value
    ///
    /// The version is incremented on every in-place mutation via `.make_unique()`.
    /// This is used by autograd to detect invalid backward passes through
    /// tensors that have been modified in-place.
    pub fn version(&self) -> u64 {
        self.version.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Convert tensor to a different device
    pub fn to_device(&self, device: crate::Device) -> crate::Result<Self> {
        if self.device == device {
            // Already on the target device, return a clone
            return Ok(self.clone());
        }

        match (&self.device, &device) {
            (crate::Device::Cpu, crate::Device::Cpu) => {
                // Same device, shouldn't reach here
                Ok(self.clone())
            }
            #[cfg(feature = "cuda")]
            (crate::Device::Cpu, crate::Device::Cuda(gpu_id)) => {
                // CPU to CUDA transfer
                match &self.data {
                    TensorData::Cpu(storage) => {
                        use cudarc::driver::CudaContext;
                        let storage_ref = storage.read().unwrap();

                        // Check if tensor is contiguous and has no offset
                        let is_simple = self.offset == 0 && self.is_contiguous();

                        let (bytes_vec, bytes_slice): (Option<Vec<u8>>, &[u8]) = if is_simple {
                            // Simple case: copy entire buffer
                            (None, storage_ref.as_bytes())
                        } else {
                            // Complex case: extract visible data considering offset/strides
                            // Create a contiguous buffer with only visible data
                            let mut visible_data = Storage::new(self.dtype, self.shape.numel());

                            // Ensure we have strides
                            let strides = if self.strides.is_empty() {
                                Self::compute_strides(&self.shape)
                            } else {
                                self.strides.clone()
                            };

                            for i in 0..self.shape.numel() {
                                // Calculate source index considering offset and strides
                                let mut src_idx = self.offset;
                                let mut tmp_i = i;
                                for d in (0..self.shape.rank()).rev() {
                                    let coord = tmp_i % self.shape.dims()[d];
                                    tmp_i /= self.shape.dims()[d];
                                    src_idx += coord * strides[d];
                                }

                                let val = storage_ref.get_f32(src_idx);
                                visible_data.set_f32(i, val);
                            }

                            let bytes_owned = visible_data.as_bytes().to_vec();
                            (Some(bytes_owned), &[])
                        };

                        let bytes_to_copy = if let Some(ref vec) = bytes_vec {
                            vec.as_slice()
                        } else {
                            bytes_slice
                        };

                        let ctx = CudaContext::new(*gpu_id)
                            .map_err(|e| crate::Error::DeviceError(format!("Failed to create CUDA context: {}", e)))?;
                        let stream = ctx.default_stream();
                        let buffer = stream.memcpy_stod(bytes_to_copy)
                            .map_err(|e| crate::Error::DeviceError(format!("Failed to copy to CUDA: {}", e)))?;

                        let cuda_storage = crate::storage::CudaStorage {
                            buffer,
                            dtype: self.dtype,
                            num_elements: self.shape.numel(),
                            device_id: *gpu_id,
                        };

                        Ok(Tensor {
                    id: TENSOR_ID_COUNTER.fetch_add(1, Ordering::Relaxed),
                            data: TensorData::Cuda(Arc::new(RwLock::new(cuda_storage))),
                            shape: self.shape.clone(),
                            dtype: self.dtype,
                            device,
                            offset: 0,
                            strides: Self::compute_strides(&self.shape),
                            grad: self.grad.clone(),
                            grad_fn: Arc::new(RwLock::new(None)),
                            requires_grad: self.requires_grad,
                            version: Arc::new(AtomicU64::new(0)),
                        })
                    }
                    #[cfg(feature = "cuda")]
                    _ => unreachable!("CPU device should have CPU data"),
                }
            }
            #[cfg(feature = "cuda")]
            (crate::Device::Cuda(_gpu_id), crate::Device::Cpu) => {
                // CUDA to CPU transfer
                match &self.data {
                    #[cfg(feature = "cuda")]
                    TensorData::Cuda(cuda_storage) => {
                        use cudarc::driver::CudaContext;

                        let storage = cuda_storage.read().unwrap();

                        let ctx = CudaContext::new(storage.device_id)
                            .map_err(|e| crate::Error::DeviceError(format!("Failed to create CUDA context: {}", e)))?;
                        let stream = ctx.default_stream();

                        // Check if tensor is contiguous and has no offset
                        let is_simple = self.offset == 0 && self.is_contiguous();

                        let cpu_storage = if is_simple {
                            // Simple case: copy entire buffer
                            let mut host_bytes = vec![0u8; storage.buffer.len()];
                            stream.memcpy_dtoh(&storage.buffer, &mut host_bytes[..])
                                .map_err(|e| crate::Error::DeviceError(format!("Failed to copy from CUDA: {}", e)))?;

                            let mut cpu_storage = Storage::new(self.dtype, self.shape.numel());
                            cpu_storage.as_bytes_mut().copy_from_slice(&host_bytes);
                            cpu_storage
                        } else {
                            // Complex case: first copy entire buffer, then extract visible data
                            let mut host_bytes = vec![0u8; storage.buffer.len()];
                            stream.memcpy_dtoh(&storage.buffer, &mut host_bytes[..])
                                .map_err(|e| crate::Error::DeviceError(format!("Failed to copy from CUDA: {}", e)))?;

                            // Create temp storage with full data
                            let mut temp_storage = Storage::new(self.dtype, storage.num_elements);
                            temp_storage.as_bytes_mut().copy_from_slice(&host_bytes);

                            // Extract visible data considering offset/strides
                            let mut visible_data = Storage::new(self.dtype, self.shape.numel());

                            // Ensure we have strides
                            let strides = if self.strides.is_empty() {
                                Self::compute_strides(&self.shape)
                            } else {
                                self.strides.clone()
                            };

                            for i in 0..self.shape.numel() {
                                // Calculate source index considering offset and strides
                                let mut src_idx = self.offset;
                                let mut tmp_i = i;
                                for d in (0..self.shape.rank()).rev() {
                                    let coord = tmp_i % self.shape.dims()[d];
                                    tmp_i /= self.shape.dims()[d];
                                    src_idx += coord * strides[d];
                                }

                                let val = temp_storage.get_f32(src_idx);
                                visible_data.set_f32(i, val);
                            }

                            visible_data
                        };

                        Ok(Tensor {
                    id: TENSOR_ID_COUNTER.fetch_add(1, Ordering::Relaxed),
                            data: TensorData::Cpu(Arc::new(RwLock::new(cpu_storage))),
                            shape: self.shape.clone(),
                            dtype: self.dtype,
                            device,
                            offset: 0,
                            strides: Self::compute_strides(&self.shape),
                            grad: self.grad.clone(),
                            grad_fn: Arc::new(RwLock::new(None)),
                            requires_grad: self.requires_grad,
                            version: Arc::new(AtomicU64::new(0)),
                        })
                    }
                    _ => unreachable!("CUDA device should have CUDA data"),
                }
            }
            #[cfg(feature = "cuda")]
            (crate::Device::Cuda(src_id), crate::Device::Cuda(dst_id)) => {
                if src_id == dst_id {
                    // Same GPU - just clone the tensor (shares same memory)
                    Ok(self.clone())
                } else {
                    // Different GPUs - try P2P if available, otherwise use optimized path
                    match &self.data {
                        #[cfg(feature = "cuda")]
                        TensorData::Cuda(src_storage) => {
                            // TODO: Check if P2P is available between devices
                            // For now, use optimized CPU staging (could use pinned memory)

                            // This is still going through CPU but could be optimized with:
                            // 1. Peer-to-peer transfer if GPUs support it
                            // 2. Pinned/page-locked host memory for faster transfers
                            // 3. Async transfers with CUDA streams

                            // Current implementation - staged through host memory
                            let cpu_data = src_storage.read().unwrap().to_host_vec()?;
                            let dst_storage = crate::storage::CudaStorage::from_host_slice(
                                &cpu_data, self.dtype, *dst_id
                            )?;

                            Ok(Tensor {
                    id: TENSOR_ID_COUNTER.fetch_add(1, Ordering::Relaxed),
                                data: TensorData::Cuda(Arc::new(RwLock::new(dst_storage))),
                                shape: self.shape.clone(),
                                dtype: self.dtype,
                                device: crate::Device::Cuda(*dst_id),
                                offset: 0,
                                strides: Self::compute_strides(&self.shape),
                                grad: self.grad.clone(),
                                grad_fn: Arc::new(RwLock::new(None)),
                                requires_grad: self.requires_grad,
                                version: Arc::new(AtomicU64::new(0)),
                            })
                        }
                        _ => unreachable!("CUDA device should have CUDA data"),
                    }
                }
            }
        }
    }

    /// Convert tensor to a different dtype
    pub fn to_dtype(&self, dtype: DType) -> crate::Result<Self> {
        if self.dtype == dtype {
            // Already the target dtype, return a clone
            return Ok(self.clone());
        }

        // Only support CPU for now
        if self.device != crate::Device::Cpu {
            return Err(crate::Error::UnsupportedOperation(
                "Dtype conversion only supported on CPU device".into()
            ));
        }

        let num_elements = self.shape.numel();
        let mut new_storage = Storage::new(dtype, num_elements);

        let old_storage = match &self.data {
            TensorData::Cpu(storage) => storage.read().unwrap(),
            #[cfg(feature = "cuda")]
            TensorData::Cuda(_) => {
                return Err(crate::Error::UnsupportedOperation(
                    "DType conversion for CUDA tensors not yet implemented".into()
                ));
            }
        };

        // Convert each element
        if self.dtype.is_float() && dtype.is_float() {
            // Float to float conversion
            for i in 0..num_elements {
                let value = old_storage.get_f32(i);
                new_storage.set_f32(i, value);
            }
        } else if self.dtype.is_integer() && dtype.is_integer() {
            // Integer to integer conversion
            for i in 0..num_elements {
                let value = old_storage.get_i64(i);
                new_storage.set_i64(i, value);
            }
        } else if self.dtype.is_float() && dtype.is_integer() {
            // Float to integer conversion
            for i in 0..num_elements {
                let value = old_storage.get_f32(i);
                new_storage.set_i64(i, value as i64);
            }
        } else if self.dtype.is_integer() && dtype.is_float() {
            // Integer to float conversion
            for i in 0..num_elements {
                let value = old_storage.get_i64(i);
                new_storage.set_f32(i, value as f32);
            }
        } else {
            return Err(crate::Error::UnsupportedOperation(
                format!("Conversion from {:?} to {:?} not supported", self.dtype, dtype)
            ));
        }

        Ok(Tensor {
                    id: TENSOR_ID_COUNTER.fetch_add(1, Ordering::Relaxed),
            data: TensorData::Cpu(Arc::new(RwLock::new(new_storage))),
            shape: self.shape.clone(),
            dtype,
            device: self.device,
            offset: 0,
            strides: Self::compute_strides(&self.shape),
            grad: Arc::new(RwLock::new(None)),
            grad_fn: Arc::new(RwLock::new(None)),
            requires_grad: false,
            version: Arc::new(AtomicU64::new(0)),
        })
    }

    /// Convenience method for moving to CPU
    pub fn cpu(&self) -> crate::Result<Self> {
        self.to_device(crate::Device::Cpu)
    }

    /// Convenience method for moving to CUDA
    #[cfg(feature = "cuda")]
    pub fn cuda(&self, gpu_id: usize) -> crate::Result<Self> {
        self.to_device(crate::Device::Cuda(gpu_id))
    }

    /// Convenience method for converting to FP32
    pub fn float(&self) -> crate::Result<Self> {
        self.to_dtype(DType::FP32)
    }

    /// Convenience method for converting to FP16
    pub fn half(&self) -> crate::Result<Self> {
        self.to_dtype(DType::FP16)
    }

    /// Convenience method for converting to BF16
    pub fn bfloat16(&self) -> crate::Result<Self> {
        self.to_dtype(DType::BF16)
    }

    /// Create a deep copy of this tensor with new storage
    ///
    /// Unlike `.clone()` which is shallow (shares storage via Arc),
    /// this method creates a completely independent copy with:
    /// - New storage allocation
    /// - New version counter (starts at 0)
    /// - New tensor ID
    /// - Empty gradients
    ///
    /// Use this when you need a completely independent tensor.
    pub fn deep_clone(&self) -> crate::Result<Self> {
        match &self.data {
            TensorData::Cpu(storage_arc) => {
                // Deep copy CPU storage
                let storage = storage_arc.read().unwrap();
                let new_storage = storage.clone(); // Storage::clone() does deep copy
                drop(storage); // Release lock

                Ok(Tensor {
                    id: TENSOR_ID_COUNTER.fetch_add(1, Ordering::Relaxed),
                    data: TensorData::Cpu(Arc::new(RwLock::new(new_storage))),
                    shape: self.shape.clone(),
                    dtype: self.dtype,
                    device: self.device,
                    offset: self.offset,
                    strides: self.strides.clone(),
                    grad: Arc::new(RwLock::new(None)), // Fresh gradient
                    grad_fn: Arc::new(RwLock::new(None)), // No computation graph
                    requires_grad: self.requires_grad,
                    version: Arc::new(AtomicU64::new(0)), // Fresh version counter
                })
            }
            #[cfg(feature = "cuda")]
            TensorData::Cuda(storage_arc) => {
                // Deep copy CUDA storage
                let storage = storage_arc.read().unwrap();
                let new_storage = (*storage).clone(); // CudaStorage::clone() does deep copy
                drop(storage); // Release lock

                Ok(Tensor {
                    id: TENSOR_ID_COUNTER.fetch_add(1, Ordering::Relaxed),
                    data: TensorData::Cuda(Arc::new(RwLock::new(new_storage))),
                    shape: self.shape.clone(),
                    dtype: self.dtype,
                    device: self.device,
                    offset: self.offset,
                    strides: self.strides.clone(),
                    grad: Arc::new(RwLock::new(None)),
                    grad_fn: Arc::new(RwLock::new(None)),
                    requires_grad: self.requires_grad,
                    version: Arc::new(AtomicU64::new(0)),
                })
            }
        }
    }

    /// Make this tensor unique by performing copy-on-write if needed
    ///
    /// This implements the COW (Copy-On-Write) pattern:
    /// - If this tensor's storage is shared (Arc strong_count > 1), creates a deep copy
    /// - Otherwise, just increments the version counter
    /// - Always increments version counter to track mutations
    ///
    /// This is called automatically by in-place operations (`.add_()`, `.mul_()`, etc.)
    /// to ensure safe mutations without affecting other references.
    ///
    /// # Safety
    /// After calling this, the tensor has unique ownership of its storage and
    /// can be safely mutated in-place.
    pub fn make_unique(&mut self) -> crate::Result<()> {
        // Check if storage is shared
        let is_shared = match &self.data {
            TensorData::Cpu(arc) => Arc::strong_count(arc) > 1,
            #[cfg(feature = "cuda")]
            TensorData::Cuda(arc) => Arc::strong_count(arc) > 1,
        };

        // If shared, perform deep copy
        if is_shared {
            *self = self.deep_clone()?;
        }

        // Increment version counter to track this mutation
        self.version.fetch_add(1, Ordering::SeqCst);

        Ok(())
    }

    /// Get a value at a specific index (for debugging/testing)
    pub fn get_value(&self, index: usize) -> crate::Result<f32> {
        if index >= self.shape.numel() {
            return Err(crate::Error::InvalidShape(
                format!("Index {} out of bounds for tensor with {} elements", index, self.shape.numel())
            ));
        }

        if self.device != crate::Device::Cpu {
            return Err(crate::Error::BackendError(
                "Can only get values from CPU tensors".into()
            ));
        }

        let storage = match &self.data {
            TensorData::Cpu(storage) => storage.read().unwrap(),
            #[cfg(feature = "cuda")]
            TensorData::Cuda(_) => {
                return Err(crate::Error::UnsupportedOperation(
                    "Cannot get values from CUDA tensors directly".into()
                ));
            }
        };

        if self.dtype.is_float() {
            Ok(storage.get_f32(index))
        } else if self.dtype.is_integer() {
            Ok(storage.get_i64(index) as f32)
        } else {
            Err(crate::Error::UnsupportedOperation(
                format!("Cannot get value for dtype {:?}", self.dtype)
            ))
        }
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tensor(shape={:?}, dtype={:?}, device={:?})",
               self.shape, self.dtype, self.device)
    }
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // For CUDA tensors, we need to transfer to CPU first
        let cpu_tensor = if self.device != crate::Device::Cpu {
            match self.cpu() {
                Ok(t) => t,
                Err(e) => {
                    return write!(f, "Tensor(shape={:?}, dtype={:?}, device={:?}, error={})",
                                  self.shape, self.dtype, self.device, e);
                }
            }
        } else {
            self.clone()
        };

        // Get the data
        let storage = match &cpu_tensor.data {
            TensorData::Cpu(storage) => storage.read().unwrap(),
            #[cfg(feature = "cuda")]
            TensorData::Cuda(_) => {
                return write!(f, "Tensor(shape={:?}, dtype={:?}, device=CUDA, display error)",
                              self.shape, self.dtype);
            }
        };

        let dims = self.shape.dims();
        let numel = self.shape.numel();

        // Handle different tensor ranks
        match dims.len() {
            0 => {
                // Scalar
                write!(f, "{}", storage.get_f32(0))
            }
            1 => {
                // 1D tensor
                write!(f, "[")?;
                for i in 0..dims[0] {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{:.4}", storage.get_f32(i))?;
                }
                write!(f, "]")
            }
            2 => {
                // 2D tensor
                writeln!(f, "[")?;
                for i in 0..dims[0] {
                    write!(f, "  [")?;
                    for j in 0..dims[1] {
                        if j > 0 {
                            write!(f, ", ")?;
                        }
                        write!(f, "{:7.4}", storage.get_f32(i * dims[1] + j))?;
                    }
                    write!(f, "]")?;
                    if i < dims[0] - 1 {
                        writeln!(f, ",")?;
                    } else {
                        writeln!(f)?;
                    }
                }
                write!(f, "]")
            }
            _ => {
                // Higher dimensional tensors - just show shape and some elements
                write!(f, "Tensor(")?;
                write!(f, "shape={:?}, ", self.shape)?;
                write!(f, "dtype={:?}, ", self.dtype)?;

                // Show first few and last few elements
                let show_count = 6.min(numel);
                write!(f, "data=[")?;
                for i in 0..show_count {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{:.4}", storage.get_f32(i))?;
                }
                if numel > show_count {
                    write!(f, ", ... ({} total)", numel)?;
                }
                write!(f, "])")?;
                Ok(())
            }
        }
    }
}