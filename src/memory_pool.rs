//! Memory pool for efficient GPU memory management
//!
//! This module provides memory pooling for CUDA allocations to reduce allocation
//! overhead and improve performance. Part of the "building blocks" philosophy.
//!
//! Key features:
//! - Bucketed allocation for different size classes
//! - Thread-safe pool management
//! - Automatic memory reuse
//! - Statistics tracking for optimization

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

#[cfg(feature = "cuda")]
use cudarc::driver::{CudaSlice, CudaContext};

use crate::{Result, Error};

/// Size classes for bucketed allocation (in bytes)
/// These are powers of 2 for efficient binning
const SIZE_CLASSES: &[usize] = &[
    256,           // 256B
    1024,          // 1KB
    4096,          // 4KB
    16384,         // 16KB
    65536,         // 64KB
    262144,        // 256KB
    1048576,       // 1MB
    4194304,       // 4MB
    16777216,      // 16MB
    67108864,      // 64MB
    268435456,     // 256MB
    1073741824,    // 1GB
];

/// A pooled memory block
#[cfg(feature = "cuda")]
struct PooledBlock {
    ptr: CudaSlice<u8>,
    size: usize,
    in_use: bool,
}

/// Statistics for memory pool usage
#[derive(Debug, Clone, Default)]
pub struct PoolStats {
    pub allocations: usize,
    pub deallocations: usize,
    pub hits: usize,  // Allocations served from pool
    pub misses: usize,  // Allocations that required new allocation
    pub current_reserved: usize,  // Total memory reserved
    pub current_allocated: usize,  // Memory currently in use
    pub peak_allocated: usize,  // Peak memory usage
}

/// CUDA memory pool for a specific device
#[cfg(feature = "cuda")]
pub struct CudaMemoryPool {
    device: Arc<CudaContext>,
    /// Buckets of free blocks organized by size class
    free_blocks: Arc<Mutex<HashMap<usize, Vec<CudaSlice<u8>>>>>,
    /// Statistics
    stats: Arc<Mutex<PoolStats>>,
    /// Maximum pool size (bytes)
    max_pool_size: usize,
}

#[cfg(feature = "cuda")]
impl CudaMemoryPool {
    /// Create a new memory pool for the given device
    pub fn new(device: Arc<CudaContext>, max_pool_size: usize) -> Self {
        CudaMemoryPool {
            device,
            free_blocks: Arc::new(Mutex::new(HashMap::new())),
            stats: Arc::new(Mutex::new(PoolStats::default())),
            max_pool_size,
        }
    }

    /// Get the appropriate size class for a given allocation size
    fn get_size_class(size: usize) -> usize {
        for &class_size in SIZE_CLASSES {
            if size <= class_size {
                return class_size;
            }
        }
        // For very large allocations, round up to nearest MB
        let mb = 1024 * 1024;
        ((size + mb - 1) / mb) * mb
    }

    /// Allocate memory from the pool
    pub fn alloc(&self, size: usize) -> Result<CudaSlice<u8>> {
        if size == 0 {
            return Err(Error::InvalidShape("Cannot allocate 0 bytes".to_string()));
        }

        let size_class = Self::get_size_class(size);

        // Try to get a block from the pool
        let mut free_blocks = self.free_blocks.lock().unwrap();
        let mut stats = self.stats.lock().unwrap();

        stats.allocations += 1;

        // Check if we have a free block of the right size
        if let Some(blocks) = free_blocks.get_mut(&size_class) {
            if let Some(block) = blocks.pop() {
                // Reuse existing block
                stats.hits += 1;
                stats.current_allocated += size_class;
                if stats.current_allocated > stats.peak_allocated {
                    stats.peak_allocated = stats.current_allocated;
                }
                return Ok(block);
            }
        }

        // No suitable block found, allocate new one
        stats.misses += 1;
        stats.current_reserved += size_class;
        stats.current_allocated += size_class;
        if stats.current_allocated > stats.peak_allocated {
            stats.peak_allocated = stats.current_allocated;
        }

        // Check if we're within pool size limits
        if stats.current_reserved > self.max_pool_size {
            return Err(Error::DeviceError(format!(
                "Memory pool exhausted: {} bytes requested, {} bytes limit",
                stats.current_reserved, self.max_pool_size
            )));
        }

        // Allocate new block from CUDA
        drop(free_blocks);
        drop(stats);

        let stream = self.device.default_stream();
        unsafe {
            stream.alloc::<u8>(size_class)
                .map_err(|e| Error::CudaError(format!("Failed to allocate {} bytes: {}", size_class, e)))
        }
    }

    /// Return memory to the pool
    pub fn dealloc(&self, block: CudaSlice<u8>) {
        let size = block.len();
        let size_class = Self::get_size_class(size);

        let mut free_blocks = self.free_blocks.lock().unwrap();
        let mut stats = self.stats.lock().unwrap();

        stats.deallocations += 1;
        stats.current_allocated = stats.current_allocated.saturating_sub(size_class);

        // Add block to the appropriate bucket
        free_blocks.entry(size_class)
            .or_insert_with(Vec::new)
            .push(block);
    }

    /// Get pool statistics
    pub fn stats(&self) -> PoolStats {
        self.stats.lock().unwrap().clone()
    }

    /// Clear the pool, freeing all cached memory
    pub fn clear(&self) {
        let mut free_blocks = self.free_blocks.lock().unwrap();
        let mut stats = self.stats.lock().unwrap();

        // Clear all buckets (CUDA memory will be freed when slices drop)
        free_blocks.clear();

        // Reset reserved memory counter
        stats.current_reserved = stats.current_allocated;
    }

    /// Trim the pool to reclaim unused memory
    pub fn trim(&self, target_size: Option<usize>) {
        let target = target_size.unwrap_or(self.max_pool_size / 2);

        let mut free_blocks = self.free_blocks.lock().unwrap();
        let mut stats = self.stats.lock().unwrap();

        // Remove blocks until we're under target size
        let mut current_free = stats.current_reserved - stats.current_allocated;

        for (size_class, blocks) in free_blocks.iter_mut() {
            while current_free > target && !blocks.is_empty() {
                blocks.pop();
                current_free = current_free.saturating_sub(*size_class);
                stats.current_reserved = stats.current_reserved.saturating_sub(*size_class);
            }

            if current_free <= target {
                break;
            }
        }
    }
}

/// Pinned memory for fast CPU-GPU transfers
pub struct PinnedMemory {
    ptr: *mut u8,
    size: usize,
    #[cfg(feature = "cuda")]
    device: Option<Arc<CudaContext>>,
}

impl PinnedMemory {
    /// Allocate pinned (page-locked) host memory
    #[cfg(feature = "cuda")]
    pub fn new(size: usize, device: Arc<CudaContext>) -> Result<Self> {
        if size == 0 {
            return Err(Error::InvalidShape("Cannot allocate 0 bytes".to_string()));
        }

        // Use cudarc to allocate pinned memory
        let host_buf = unsafe {
            device.alloc_pinned::<u8>(size)
                .map_err(|e| Error::CudaError(format!("Failed to allocate pinned memory: {}", e)))?
        };

        // Extract raw pointer (we'll manage lifetime ourselves)
        let ptr = host_buf.as_ptr()
            .map_err(|e| Error::CudaError(format!("Failed to get pinned memory pointer: {}", e)))? as *mut u8;
        std::mem::forget(host_buf); // Prevent automatic deallocation

        Ok(PinnedMemory {
            ptr,
            size,
            device: Some(device),
        })
    }

    /// Allocate pinned memory (CPU-only fallback)
    #[cfg(not(feature = "cuda"))]
    pub fn new(size: usize) -> Result<Self> {
        if size == 0 {
            return Err(Error::InvalidShape("Cannot allocate 0 bytes".to_string()));
        }

        // Fallback to regular aligned allocation
        use std::alloc::{alloc, Layout};

        let layout = Layout::from_size_align(size, 64)
            .map_err(|_| Error::InvalidShape("Invalid allocation size".to_string()))?;

        let ptr = unsafe { alloc(layout) };

        if ptr.is_null() {
            return Err(Error::DeviceError("Failed to allocate pinned memory".to_string()));
        }

        Ok(PinnedMemory {
            ptr,
            size,
        })
    }

    /// Get a slice to the pinned memory
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.size) }
    }

    /// Get a mutable slice to the pinned memory
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size) }
    }

    /// Get the size of the allocation
    pub fn size(&self) -> usize {
        self.size
    }

    /// Get raw pointer
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    /// Get mutable raw pointer
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }
}

impl Drop for PinnedMemory {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        {
            // TODO: Properly free pinned CUDA memory
            // For now, cudarc manages its own memory
            // This is a placeholder for proper cleanup
        }

        #[cfg(not(feature = "cuda"))]
        {
            // CPU fallback: use standard deallocation
            use std::alloc::{dealloc, Layout};

            if !self.ptr.is_null() && self.size > 0 {
                unsafe {
                    let layout = Layout::from_size_align_unchecked(self.size, 64);
                    dealloc(self.ptr, layout);
                }
            }
        }
    }
}

// Safety: PinnedMemory can be sent between threads
unsafe impl Send for PinnedMemory {}
// Safety: PinnedMemory can be shared between threads (but access should be synchronized)
unsafe impl Sync for PinnedMemory {}

/// Global memory pool manager (singleton per device)
#[cfg(feature = "cuda")]
pub struct MemoryPoolManager {
    pools: Mutex<HashMap<usize, Arc<CudaMemoryPool>>>,
}

#[cfg(feature = "cuda")]
impl MemoryPoolManager {
    /// Get the global memory pool manager
    #[allow(static_mut_refs)]
    pub fn instance() -> &'static Self {
        use std::sync::Once;
        static mut INSTANCE: Option<MemoryPoolManager> = None;
        static ONCE: Once = Once::new();

        unsafe {
            ONCE.call_once(|| {
                INSTANCE = Some(MemoryPoolManager {
                    pools: Mutex::new(HashMap::new()),
                });
            });
            INSTANCE.as_ref().unwrap()
        }
    }

    /// Get or create a memory pool for a device
    pub fn get_pool(&self, device: Arc<CudaContext>, device_id: usize) -> Arc<CudaMemoryPool> {
        let mut pools = self.pools.lock().unwrap();

        pools.entry(device_id)
            .or_insert_with(|| {
                // Default to 4GB max pool size
                let max_size = 4 * 1024 * 1024 * 1024;
                Arc::new(CudaMemoryPool::new(device, max_size))
            })
            .clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_size_class_calculation() {
        #[cfg(feature = "cuda")]
        {
            assert_eq!(CudaMemoryPool::get_size_class(100), 256);
            assert_eq!(CudaMemoryPool::get_size_class(1000), 1024);
            assert_eq!(CudaMemoryPool::get_size_class(5000), 16384);
            assert_eq!(CudaMemoryPool::get_size_class(1024 * 1024), 1048576);
            assert_eq!(CudaMemoryPool::get_size_class(1024 * 1024 + 1), 4194304); // Rounds up to 4MB (next size class)
        }
    }

    #[test]
    fn test_pool_stats() {
        let stats = PoolStats::default();
        assert_eq!(stats.allocations, 0);
        assert_eq!(stats.hits, 0);
        assert_eq!(stats.misses, 0);
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn test_pinned_memory_cpu() {
        let mut pinned = PinnedMemory::new(1024).unwrap();
        assert_eq!(pinned.size(), 1024);

        // Write and read data
        let slice = pinned.as_mut_slice();
        slice[0] = 42;
        assert_eq!(pinned.as_slice()[0], 42);
    }
}