//! Aligned memory allocation for SIMD and tensor core operations
//!
//! This module provides aligned memory allocation utilities optimized for
//! different hardware requirements (SIMD, tensor cores, cache lines).
//!
//! Part of the "building blocks" philosophy - providing low-level primitives
//! that can be composed for maximum performance.

use std::alloc::{alloc, dealloc, Layout};
use std::ptr;
use crate::{Result, Error};

/// Common alignment requirements
#[derive(Debug, Clone, Copy)]
pub enum Alignment {
    /// Standard alignment (8 bytes)
    Standard,
    /// SSE alignment (16 bytes)
    SSE,
    /// AVX alignment (32 bytes)
    AVX,
    /// AVX-512 alignment (64 bytes)
    AVX512,
    /// Cache line alignment (64 bytes)
    CacheLine,
    /// NVIDIA Tensor Core alignment (128 bytes)
    TensorCore,
    /// Custom alignment (must be power of 2)
    Custom(usize),
}

impl Alignment {
    /// Get the alignment value in bytes
    pub fn bytes(&self) -> usize {
        match self {
            Alignment::Standard => 8,
            Alignment::SSE => 16,
            Alignment::AVX => 32,
            Alignment::AVX512 => 64,
            Alignment::CacheLine => 64,
            Alignment::TensorCore => 128,
            Alignment::Custom(n) => *n,
        }
    }

    /// Check if a value is a power of 2
    fn is_power_of_two(n: usize) -> bool {
        n > 0 && (n & (n - 1)) == 0
    }

    /// Validate alignment value
    pub fn validate(&self) -> Result<()> {
        let bytes = self.bytes();
        if !Self::is_power_of_two(bytes) {
            return Err(Error::InvalidShape(format!(
                "Alignment must be power of 2, got {}",
                bytes
            )));
        }
        Ok(())
    }
}

/// Aligned memory buffer
pub struct AlignedBuffer {
    ptr: *mut u8,
    size: usize,
    alignment: usize,
    layout: Layout,
}

impl AlignedBuffer {
    /// Allocate an aligned buffer
    pub fn new(size: usize, alignment: Alignment) -> Result<Self> {
        alignment.validate()?;

        if size == 0 {
            return Err(Error::InvalidShape("Cannot allocate 0 bytes".to_string()));
        }

        let align = alignment.bytes();

        // Create layout with specified alignment
        let layout = Layout::from_size_align(size, align)
            .map_err(|_| Error::InvalidShape(format!(
                "Invalid layout: size={}, align={}",
                size, align
            )))?;

        // Allocate memory
        let ptr = unsafe { alloc(layout) };

        if ptr.is_null() {
            return Err(Error::DeviceError(format!(
                "Failed to allocate {} bytes with alignment {}",
                size, align
            )));
        }

        // Verify alignment
        if (ptr as usize) % align != 0 {
            unsafe { dealloc(ptr, layout); }
            return Err(Error::DeviceError(format!(
                "Allocated memory not properly aligned: ptr={:p}, align={}",
                ptr, align
            )));
        }

        // Zero-initialize the buffer
        unsafe {
            ptr::write_bytes(ptr, 0, size);
        }

        Ok(AlignedBuffer {
            ptr,
            size,
            alignment: align,
            layout,
        })
    }

    /// Create an aligned buffer from existing data
    pub fn from_slice<T: Copy>(data: &[T], alignment: Alignment) -> Result<Self> {
        let size = data.len() * std::mem::size_of::<T>();
        let buffer = Self::new(size, alignment)?;

        unsafe {
            ptr::copy_nonoverlapping(
                data.as_ptr() as *const u8,
                buffer.ptr,
                size,
            );
        }

        Ok(buffer)
    }

    /// Get a slice view of the buffer
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.size) }
    }

    /// Get a mutable slice view of the buffer
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size) }
    }

    /// Get a typed slice view (unsafe - caller must ensure correct type)
    pub unsafe fn as_slice_typed<T>(&self) -> &[T] {
        let count = self.size / std::mem::size_of::<T>();
        unsafe {
            std::slice::from_raw_parts(self.ptr as *const T, count)
        }
    }

    /// Get a mutable typed slice view (unsafe - caller must ensure correct type)
    pub unsafe fn as_mut_slice_typed<T>(&mut self) -> &mut [T] {
        let count = self.size / std::mem::size_of::<T>();
        unsafe {
            std::slice::from_raw_parts_mut(self.ptr as *mut T, count)
        }
    }

    /// Get the raw pointer
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    /// Get the mutable raw pointer
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    /// Get the size of the buffer
    pub fn size(&self) -> usize {
        self.size
    }

    /// Get the alignment of the buffer
    pub fn alignment(&self) -> usize {
        self.alignment
    }

    /// Check if a pointer is properly aligned
    pub fn is_aligned(&self) -> bool {
        (self.ptr as usize) % self.alignment == 0
    }

    /// Resize the buffer (allocates new memory, copies data)
    pub fn resize(&mut self, new_size: usize) -> Result<()> {
        if new_size == 0 {
            return Err(Error::InvalidShape("Cannot resize to 0 bytes".to_string()));
        }

        let new_layout = Layout::from_size_align(new_size, self.alignment)
            .map_err(|_| Error::InvalidShape(format!(
                "Invalid layout: size={}, align={}",
                new_size, self.alignment
            )))?;

        let new_ptr = unsafe { alloc(new_layout) };

        if new_ptr.is_null() {
            return Err(Error::DeviceError(format!(
                "Failed to allocate {} bytes for resize",
                new_size
            )));
        }

        // Copy existing data
        let copy_size = self.size.min(new_size);
        unsafe {
            ptr::copy_nonoverlapping(self.ptr, new_ptr, copy_size);

            // Zero-initialize new memory if expanding
            if new_size > self.size {
                ptr::write_bytes(
                    new_ptr.add(self.size),
                    0,
                    new_size - self.size,
                );
            }

            // Free old memory
            dealloc(self.ptr, self.layout);
        }

        self.ptr = new_ptr;
        self.size = new_size;
        self.layout = new_layout;

        Ok(())
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.size > 0 {
            unsafe {
                dealloc(self.ptr, self.layout);
            }
        }
    }
}

// Safety: AlignedBuffer can be sent between threads
unsafe impl Send for AlignedBuffer {}

// Safety: AlignedBuffer can be shared between threads (but access should be synchronized)
unsafe impl Sync for AlignedBuffer {}

/// SIMD-optimized operations using aligned memory
pub mod simd_ops {
    use super::*;

    /// Check CPU feature support
    pub fn check_simd_support() -> SimdSupport {
        SimdSupport {
            sse: is_x86_feature_detected!("sse"),
            sse2: is_x86_feature_detected!("sse2"),
            avx: is_x86_feature_detected!("avx"),
            avx2: is_x86_feature_detected!("avx2"),
            avx512f: is_x86_feature_detected!("avx512f"),
        }
    }

    #[derive(Debug, Clone)]
    pub struct SimdSupport {
        pub sse: bool,
        pub sse2: bool,
        pub avx: bool,
        pub avx2: bool,
        pub avx512f: bool,
    }

    impl SimdSupport {
        /// Get the best available alignment for this CPU
        pub fn best_alignment(&self) -> Alignment {
            if self.avx512f {
                Alignment::AVX512
            } else if self.avx {
                Alignment::AVX
            } else if self.sse {
                Alignment::SSE
            } else {
                Alignment::Standard
            }
        }
    }

    /// Example: SIMD-optimized vector addition for f32
    /// This is a building block that can be used by tensor operations
    #[target_feature(enable = "avx2")]
    #[cfg(target_arch = "x86_64")]
    pub unsafe fn add_f32_avx2(a: &AlignedBuffer, b: &AlignedBuffer, out: &mut AlignedBuffer) -> Result<()> {
        // Ensure proper alignment for AVX2
        if a.alignment() < 32 || b.alignment() < 32 || out.alignment() < 32 {
            return Err(Error::InvalidOperation("Buffers must be 32-byte aligned for AVX2".to_string()));
        }

        // Ensure same size
        if a.size() != b.size() || a.size() != out.size() {
            return Err(Error::ShapeMismatch {
                expected: format!("size {}", a.size()),
                actual: format!("sizes {}, {}", b.size(), out.size()),
            });
        }

        let count = a.size() / 4; // f32 is 4 bytes
        let a_slice = a.as_slice_typed::<f32>();
        let b_slice = b.as_slice_typed::<f32>();
        let out_slice = out.as_mut_slice_typed::<f32>();

        // Process 8 f32 values at a time with AVX2
        let chunks = count / 8;
        for i in 0..chunks {
            let idx = i * 8;
            // In production, would use actual AVX2 intrinsics here
            // This is a simplified example
            for j in 0..8 {
                out_slice[idx + j] = a_slice[idx + j] + b_slice[idx + j];
            }
        }

        // Handle remaining elements
        for i in (chunks * 8)..count {
            out_slice[i] = a_slice[i] + b_slice[i];
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_alignment_values() {
        assert_eq!(Alignment::Standard.bytes(), 8);
        assert_eq!(Alignment::SSE.bytes(), 16);
        assert_eq!(Alignment::AVX.bytes(), 32);
        assert_eq!(Alignment::AVX512.bytes(), 64);
        assert_eq!(Alignment::CacheLine.bytes(), 64);
        assert_eq!(Alignment::TensorCore.bytes(), 128);
        assert_eq!(Alignment::Custom(256).bytes(), 256);
    }

    #[test]
    fn test_aligned_buffer_creation() {
        let buffer = AlignedBuffer::new(1024, Alignment::AVX).unwrap();
        assert_eq!(buffer.size(), 1024);
        assert_eq!(buffer.alignment(), 32);
        assert!(buffer.is_aligned());
    }

    #[test]
    fn test_aligned_buffer_from_slice() {
        let data = vec![1.0f32, 2.0, 3.0, 4.0];
        let buffer = AlignedBuffer::from_slice(&data, Alignment::SSE).unwrap();

        unsafe {
            let slice = buffer.as_slice_typed::<f32>();
            assert_eq!(slice.len(), 4);
            assert_eq!(slice[0], 1.0);
            assert_eq!(slice[3], 4.0);
        }
    }

    #[test]
    fn test_buffer_resize() {
        let mut buffer = AlignedBuffer::new(1024, Alignment::CacheLine).unwrap();
        buffer.resize(2048).unwrap();
        assert_eq!(buffer.size(), 2048);
        assert!(buffer.is_aligned());
    }

    #[test]
    fn test_simd_support_detection() {
        let support = simd_ops::check_simd_support();
        println!("SIMD Support: {:?}", support);

        let best_align = support.best_alignment();
        println!("Best alignment: {} bytes", best_align.bytes());
    }

    #[test]
    fn test_invalid_alignment() {
        let result = Alignment::Custom(7).validate();
        assert!(result.is_err());

        let result = Alignment::Custom(64).validate();
        assert!(result.is_ok());
    }
}