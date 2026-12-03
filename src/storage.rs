//! Unified storage module for tensor data
//!
//! Following the design of PyTorch/Tinygrad, we store all data as raw bytes
//! with dtype determining interpretation at operation time.

use crate::dtype::{DType, FloatPacker};
use std::alloc::{alloc, dealloc, Layout};
use std::ptr;
use std::slice;

/// Raw storage for tensor data - untyped byte buffer
pub struct Storage {
    /// Raw byte pointer
    ptr: *mut u8,
    /// Size in bytes
    size_bytes: usize,
    /// Number of elements
    num_elements: usize,
    /// Data type - determines how to interpret bytes
    dtype: DType,
    /// Layout for deallocation
    layout: Layout,
}

// Storage is Send + Sync since we're managing raw memory
unsafe impl Send for Storage {}
unsafe impl Sync for Storage {}

impl Storage {
    /// Create new storage with specified capacity (zero-initialized)
    pub fn new(dtype: DType, num_elements: usize) -> Self {
        let mut storage = Self::new_uninit(dtype, num_elements);

        // Zero initialize for safety (e.g., for zeros(), ones() constructors)
        if !storage.ptr.is_null() && storage.size_bytes > 0 {
            unsafe {
                ptr::write_bytes(storage.ptr, 0, storage.size_bytes);
            }
        }

        storage
    }

    /// Create new uninitialized storage (faster, but unsafe if not written to)
    /// Use this when you're going to immediately write to all elements (e.g., in operations)
    pub fn new_uninit(dtype: DType, num_elements: usize) -> Self {
        let bytes_needed = if dtype.needs_packing() {
            // For sub-byte types, calculate packed size
            let bits_total = num_elements * dtype.bits();
            (bits_total + 7) / 8
        } else {
            num_elements * dtype.size_in_bytes()
        };

        // Align to 64 bytes for SIMD operations
        let layout = Layout::from_size_align(bytes_needed, 64)
            .unwrap_or_else(|_| Layout::from_size_align(bytes_needed, 8).unwrap());

        let ptr = if bytes_needed > 0 {
            unsafe { alloc(layout) }
        } else {
            ptr::null_mut()
        };

        Storage {
            ptr,
            size_bytes: bytes_needed,
            num_elements,
            dtype,
            layout,
        }
    }

    /// Get a slice of the raw bytes
    pub fn as_bytes(&self) -> &[u8] {
        if self.ptr.is_null() {
            &[]
        } else {
            unsafe { slice::from_raw_parts(self.ptr, self.size_bytes) }
        }
    }

    /// Get a mutable slice of the raw bytes
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        if self.ptr.is_null() {
            &mut []
        } else {
            unsafe { slice::from_raw_parts_mut(self.ptr, self.size_bytes) }
        }
    }

    /// Get value at index as f32 (for floating point types)
    pub fn get_f32(&self, index: usize) -> f32 {
        assert!(index < self.num_elements, "Index out of bounds");

        match self.dtype {
            DType::FP32 => {
                let offset = index * 4;
                let bytes = &self.as_bytes()[offset..offset + 4];
                f32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
            }
            DType::FP16 | DType::BF16 => {
                let format = self.dtype.float_format().unwrap();
                let offset = index * 2;
                let bytes = &self.as_bytes()[offset..offset + 2];
                let bits = u16::from_ne_bytes([bytes[0], bytes[1]]) as u64;
                FloatPacker::unpack_to_f32(bits, &format)
            }
            DType::FP8E5M2 | DType::FP8E4M3 => {
                let format = self.dtype.float_format().unwrap();
                let offset = index;
                let bits = self.as_bytes()[offset] as u64;
                FloatPacker::unpack_to_f32(bits, &format)
            }
            DType::FP6E3M2 | DType::FP6E4M1 => {
                let format = self.dtype.float_format().unwrap();
                // 6-bit values packed into bytes
                let byte_idx = (index * 6) / 8;
                let bit_offset = (index * 6) % 8;

                let mut bits = self.as_bytes()[byte_idx] as u64;
                if bit_offset > 2 && byte_idx + 1 < self.size_bytes {
                    // Value spans two bytes
                    bits |= (self.as_bytes()[byte_idx + 1] as u64) << 8;
                }
                bits = (bits >> bit_offset) & 0x3F;

                FloatPacker::unpack_to_f32(bits, &format)
            }
            DType::FP4E2M1 => {
                let format = self.dtype.float_format().unwrap();
                let byte_idx = index / 2;
                let nibble = index % 2;
                let bits = if nibble == 0 {
                    (self.as_bytes()[byte_idx] & 0x0F) as u64
                } else {
                    ((self.as_bytes()[byte_idx] >> 4) & 0x0F) as u64
                };
                FloatPacker::unpack_to_f32(bits, &format)
            }
            _ => panic!("get_f32 not supported for {:?}", self.dtype),
        }
    }

    /// Set value at index from f32 (for floating point types)
    pub fn set_f32(&mut self, index: usize, value: f32) {
        assert!(index < self.num_elements, "Index out of bounds");

        match self.dtype {
            DType::FP32 => {
                let offset = index * 4;
                let bytes = value.to_ne_bytes();
                self.as_bytes_mut()[offset..offset + 4].copy_from_slice(&bytes);
            }
            DType::FP16 | DType::BF16 => {
                let format = self.dtype.float_format().unwrap();
                let bits = FloatPacker::pack_f32(value, &format) as u16;
                let offset = index * 2;
                let bytes = bits.to_ne_bytes();
                self.as_bytes_mut()[offset..offset + 2].copy_from_slice(&bytes);
            }
            DType::FP8E5M2 | DType::FP8E4M3 => {
                let format = self.dtype.float_format().unwrap();
                let bits = FloatPacker::pack_f32(value, &format) as u8;
                self.as_bytes_mut()[index] = bits;
            }
            DType::FP6E3M2 | DType::FP6E4M1 => {
                let format = self.dtype.float_format().unwrap();
                let bits = FloatPacker::pack_f32(value, &format) as u8;

                // 6-bit values packed into bytes
                let byte_idx = (index * 6) / 8;
                let bit_offset = (index * 6) % 8;

                // Clear the 6 bits
                self.as_bytes_mut()[byte_idx] &= !(0x3F << bit_offset);
                // Set the new value
                self.as_bytes_mut()[byte_idx] |= (bits & 0x3F) << bit_offset;

                if bit_offset > 2 && byte_idx + 1 < self.size_bytes {
                    // Value spans two bytes
                    let overflow_bits = (bits & 0x3F) >> (8 - bit_offset);
                    self.as_bytes_mut()[byte_idx + 1] &= !((1 << (bit_offset - 2)) - 1);
                    self.as_bytes_mut()[byte_idx + 1] |= overflow_bits;
                }
            }
            DType::FP4E2M1 => {
                let format = self.dtype.float_format().unwrap();
                let bits = FloatPacker::pack_f32(value, &format) as u8;
                let byte_idx = index / 2;
                let nibble = index % 2;

                if nibble == 0 {
                    let old = self.as_bytes()[byte_idx];
                    self.as_bytes_mut()[byte_idx] = (old & 0xF0) | (bits & 0x0F);
                } else {
                    let old = self.as_bytes()[byte_idx];
                    self.as_bytes_mut()[byte_idx] = (old & 0x0F) | ((bits & 0x0F) << 4);
                }
            }
            _ => panic!("set_f32 not supported for {:?}", self.dtype),
        }
    }

    /// Get value at index for integer types
    pub fn get_i64(&self, index: usize) -> i64 {
        assert!(index < self.num_elements, "Index out of bounds");

        match self.dtype {
            DType::I64 => {
                let offset = index * 8;
                let bytes = &self.as_bytes()[offset..offset + 8];
                i64::from_ne_bytes(bytes.try_into().unwrap())
            }
            DType::I32 => {
                let offset = index * 4;
                let bytes = &self.as_bytes()[offset..offset + 4];
                i32::from_ne_bytes(bytes.try_into().unwrap()) as i64
            }
            DType::I16 => {
                let offset = index * 2;
                let bytes = &self.as_bytes()[offset..offset + 2];
                i16::from_ne_bytes(bytes.try_into().unwrap()) as i64
            }
            DType::I8 => {
                self.as_bytes()[index] as i8 as i64
            }
            DType::U64 => {
                let offset = index * 8;
                let bytes = &self.as_bytes()[offset..offset + 8];
                u64::from_ne_bytes(bytes.try_into().unwrap()) as i64
            }
            DType::U32 => {
                let offset = index * 4;
                let bytes = &self.as_bytes()[offset..offset + 4];
                u32::from_ne_bytes(bytes.try_into().unwrap()) as i64
            }
            DType::U16 => {
                let offset = index * 2;
                let bytes = &self.as_bytes()[offset..offset + 2];
                u16::from_ne_bytes(bytes.try_into().unwrap()) as i64
            }
            DType::U8 => {
                self.as_bytes()[index] as i64
            }
            _ => panic!("get_i64 not supported for {:?}", self.dtype),
        }
    }

    /// Set value at index for integer types
    pub fn set_i64(&mut self, index: usize, value: i64) {
        assert!(index < self.num_elements, "Index out of bounds");

        match self.dtype {
            DType::I64 => {
                let offset = index * 8;
                let bytes = value.to_ne_bytes();
                self.as_bytes_mut()[offset..offset + 8].copy_from_slice(&bytes);
            }
            DType::I32 => {
                let offset = index * 4;
                let bytes = (value as i32).to_ne_bytes();
                self.as_bytes_mut()[offset..offset + 4].copy_from_slice(&bytes);
            }
            DType::I16 => {
                let offset = index * 2;
                let bytes = (value as i16).to_ne_bytes();
                self.as_bytes_mut()[offset..offset + 2].copy_from_slice(&bytes);
            }
            DType::I8 => {
                self.as_bytes_mut()[index] = value as i8 as u8;
            }
            DType::U64 => {
                let offset = index * 8;
                let bytes = (value as u64).to_ne_bytes();
                self.as_bytes_mut()[offset..offset + 8].copy_from_slice(&bytes);
            }
            DType::U32 => {
                let offset = index * 4;
                let bytes = (value as u32).to_ne_bytes();
                self.as_bytes_mut()[offset..offset + 4].copy_from_slice(&bytes);
            }
            DType::U16 => {
                let offset = index * 2;
                let bytes = (value as u16).to_ne_bytes();
                self.as_bytes_mut()[offset..offset + 2].copy_from_slice(&bytes);
            }
            DType::U8 => {
                self.as_bytes_mut()[index] = value as u8;
            }
            _ => panic!("set_i64 not supported for {:?}", self.dtype),
        }
    }

    /// Clone the storage
    pub fn clone(&self) -> Self {
        let mut new_storage = Storage::new(self.dtype, self.num_elements);
        if self.size_bytes > 0 {
            new_storage.as_bytes_mut().copy_from_slice(self.as_bytes());
        }
        new_storage
    }

    /// Get dtype
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Get number of elements
    pub fn num_elements(&self) -> usize {
        self.num_elements
    }

    /// Get size in bytes
    pub fn size_bytes(&self) -> usize {
        self.size_bytes
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.size_bytes > 0 {
            unsafe {
                dealloc(self.ptr, self.layout);
            }
        }
    }
}

/// CUDA storage - GPU memory management
#[cfg(feature = "cuda")]
pub struct CudaStorage {
    /// GPU memory buffer
    pub buffer: cudarc::driver::CudaSlice<u8>,
    /// Data type - determines interpretation
    pub dtype: DType,
    /// Number of elements (not bytes)
    pub num_elements: usize,
    /// Device ID
    pub device_id: usize,
}

#[cfg(feature = "cuda")]
impl Clone for CudaStorage {
    fn clone(&self) -> Self {
        use cudarc::driver::CudaContext;

        // Create CUDA context for the device
        let ctx = CudaContext::new(self.device_id)
            .expect("Failed to create CUDA context for cloning");
        let stream = ctx.default_stream();

        // Allocate new buffer on GPU
        let mut new_buffer = stream.alloc_zeros::<u8>(self.buffer.len())
            .expect("Failed to allocate CUDA memory for clone");

        // Copy data from old buffer to new buffer (GPU memcpy)
        stream.memcpy_dtod(&self.buffer, &mut new_buffer)
            .expect("Failed to copy CUDA data");

        CudaStorage {
            buffer: new_buffer,
            dtype: self.dtype,
            num_elements: self.num_elements,
            device_id: self.device_id,
        }
    }
}

#[cfg(feature = "cuda")]
impl CudaStorage {
    /// Create new CUDA storage on specified device
    pub fn new(dtype: DType, num_elements: usize, device_id: usize) -> crate::Result<Self> {
        use cudarc::driver::CudaContext;

        // Calculate bytes needed
        let bytes_needed = if dtype.needs_packing() {
            let bits_total = num_elements * dtype.bits();
            (bits_total + 7) / 8
        } else {
            num_elements * dtype.size_in_bytes()
        };

        // Create CUDA context for device
        let ctx = CudaContext::new(device_id)
            .map_err(|e| crate::Error::DeviceError(format!("Failed to create CUDA context: {}", e)))?;

        let stream = ctx.default_stream();

        // Allocate zeros on device
        let buffer = stream.alloc_zeros::<u8>(bytes_needed)
            .map_err(|e| crate::Error::DeviceError(format!("Failed to allocate CUDA memory: {}", e)))?;

        Ok(CudaStorage {
            buffer,
            dtype,
            num_elements,
            device_id,
        })
    }

    /// Create from host data
    pub fn from_host_slice(data: &[f32], dtype: DType, device_id: usize) -> crate::Result<Self> {
        use cudarc::driver::CudaContext;

        let num_elements = data.len();

        // Create CPU storage first to handle dtype conversion
        let mut cpu_storage = Storage::new(dtype, num_elements);
        for (i, &val) in data.iter().enumerate() {
            cpu_storage.set_f32(i, val);
        }

        // Get bytes from CPU storage
        let bytes = cpu_storage.as_bytes();

        // Create CUDA context
        let ctx = CudaContext::new(device_id)
            .map_err(|e| crate::Error::DeviceError(format!("Failed to create CUDA context: {}", e)))?;

        let stream = ctx.default_stream();

        // Copy to device
        let buffer = stream.memcpy_stod(bytes)
            .map_err(|e| crate::Error::DeviceError(format!("Failed to copy to CUDA: {}", e)))?;

        Ok(CudaStorage {
            buffer,
            dtype,
            num_elements,
            device_id,
        })
    }

    /// Copy to host as f32 vector
    pub fn to_host_vec(&self) -> crate::Result<Vec<f32>> {
        use cudarc::driver::CudaContext;

        // Create context for device
        let ctx = CudaContext::new(self.device_id)
            .map_err(|e| crate::Error::DeviceError(format!("Failed to create CUDA context: {}", e)))?;

        let stream = ctx.default_stream();

        // Create host buffer for copying from device
        let mut host_bytes = vec![0u8; self.buffer.len()];

        // Copy bytes from device to host
        stream.memcpy_dtoh(&self.buffer, &mut host_bytes[..])
            .map_err(|e| crate::Error::DeviceError(format!("Failed to copy from CUDA: {}", e)))?;

        // Create CPU storage to handle dtype conversion
        let mut cpu_storage = Storage::new(self.dtype, self.num_elements);
        cpu_storage.as_bytes_mut().copy_from_slice(&host_bytes);

        // Convert to f32
        let mut result = Vec::with_capacity(self.num_elements);
        for i in 0..self.num_elements {
            result.push(cpu_storage.get_f32(i));
        }

        Ok(result)
    }

    /// Get size in bytes
    pub fn size_bytes(&self) -> usize {
        self.buffer.len()
    }

    /// Copy data within same device (device-to-device copy)
    pub fn device_copy(&self) -> crate::Result<Self> {
        use cudarc::driver::CudaContext;

        let ctx = CudaContext::new(self.device_id)
            .map_err(|e| crate::Error::DeviceError(format!("Failed to create CUDA context: {}", e)))?;

        let stream = ctx.default_stream();

        // Allocate new buffer on same device
        let mut new_buffer = stream.alloc_zeros::<u8>(self.buffer.len())
            .map_err(|e| crate::Error::DeviceError(format!("Failed to allocate CUDA memory: {}", e)))?;

        // Copy data device-to-device (much faster than going through host)
        stream.memcpy_dtod(&self.buffer, &mut new_buffer)
            .map_err(|e| crate::Error::DeviceError(format!("Failed to copy on device: {}", e)))?;

        Ok(CudaStorage {
            buffer: new_buffer,
            dtype: self.dtype,
            num_elements: self.num_elements,
            device_id: self.device_id,
        })
    }

    /// Check if peer-to-peer access is available between two devices
    pub fn can_access_peer(_src_device: usize, _dst_device: usize) -> bool {
        // This would check if P2P is enabled between devices
        // For now, return false (not implemented)
        // In real implementation, would use cuDeviceCanAccessPeer
        false
    }

    /// Create zeros tensor on GPU
    pub fn zeros(num_elements: usize, dtype: DType, device_id: usize) -> crate::Result<Self> {
        // new() already allocates zeros
        Self::new(dtype, num_elements, device_id)
    }

    /// Create ones tensor on GPU
    pub fn ones(num_elements: usize, dtype: DType, device_id: usize) -> crate::Result<Self> {
        use cudarc::driver::CudaContext;

        // Create zeros first
        let mut storage = Self::new(dtype, num_elements, device_id)?;

        // Fill with ones on CPU, then copy
        let mut cpu_storage = Storage::new(dtype, num_elements);
        for i in 0..num_elements {
            cpu_storage.set_f32(i, 1.0);
        }

        // Copy ones to GPU
        let ctx = CudaContext::new(device_id)
            .map_err(|e| crate::Error::DeviceError(format!("Failed to create CUDA context: {}", e)))?;
        let stream = ctx.default_stream();

        stream.memcpy_htod(cpu_storage.as_bytes(), &mut storage.buffer)
            .map_err(|e| crate::Error::DeviceError(format!("Failed to copy ones to GPU: {}", e)))?;

        Ok(storage)
    }

    /// Get device pointer for FFI/kernel calls
    pub fn device_ptr(&self) -> *const u8 {
        use cudarc::driver::{CudaContext, DevicePtr};
        let ctx = CudaContext::new(self.device_id).unwrap();
        let stream = ctx.default_stream();
        let (ptr, _) = self.buffer.device_ptr(&stream);
        ptr as *const u8
    }

    /// Get mutable device pointer for FFI/kernel calls
    pub fn device_ptr_mut(&mut self) -> *mut u8 {
        use cudarc::driver::{CudaContext, DevicePtr, DevicePtrMut};
        let ctx = CudaContext::new(self.device_id).unwrap();
        let stream = ctx.default_stream();
        let (ptr, _) = self.buffer.device_ptr_mut(&stream);
        ptr as *mut u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fp32_storage() {
        let mut storage = Storage::new(DType::FP32, 3);
        storage.set_f32(0, 1.0);
        storage.set_f32(1, 2.0);
        storage.set_f32(2, 3.0);

        assert_eq!(storage.get_f32(0), 1.0);
        assert_eq!(storage.get_f32(1), 2.0);
        assert_eq!(storage.get_f32(2), 3.0);
    }

    #[test]
    fn test_fp16_storage() {
        let mut storage = Storage::new(DType::FP16, 2);
        storage.set_f32(0, 1.5);
        storage.set_f32(1, -2.25);

        let v0 = storage.get_f32(0);
        let v1 = storage.get_f32(1);

        assert!((v0 - 1.5).abs() < 0.01);
        assert!((v1 + 2.25).abs() < 0.01);
    }

    #[test]
    fn test_fp4_storage() {
        let mut storage = Storage::new(DType::FP4E2M1, 4);
        storage.set_f32(0, 1.0);
        storage.set_f32(1, -1.0);
        storage.set_f32(2, 0.5);
        storage.set_f32(3, 2.0);

        // FP4 has very limited precision
        assert!(storage.get_f32(0) > 0.0);
        assert!(storage.get_f32(1) < 0.0);
    }

    #[test]
    fn test_integer_storage() {
        let mut storage = Storage::new(DType::I32, 3);
        storage.set_i64(0, 42);
        storage.set_i64(1, -100);
        storage.set_i64(2, 0);

        assert_eq!(storage.get_i64(0), 42);
        assert_eq!(storage.get_i64(1), -100);
        assert_eq!(storage.get_i64(2), 0);
    }
}