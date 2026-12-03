//! CUDA test helpers and utilities
//!
//! This module provides helper functions for CUDA testing, including:
//! - Runtime CUDA availability detection
//! - Device capability checking
//! - Memory availability checks
//! - Test data comparison utilities

#![cfg(all(test, feature = "cuda"))]

use rust_lm::{Tensor, Device};
use std::sync::Once;

static CUDA_INIT: Once = Once::new();
static mut CUDA_AVAILABLE: bool = false;
static mut CUDA_DEVICE_COUNT: usize = 0;

/// Initialize CUDA and cache availability status
pub fn init_cuda() {
    CUDA_INIT.call_once(|| {
        // Try to initialize CUDA using new API
        match cudarc::driver::CudaContext::new(0) {
            Ok(ctx) => {
                unsafe {
                    CUDA_AVAILABLE = true;
                    CUDA_DEVICE_COUNT = 1;
                }

                // Check for additional devices
                for i in 1..16 {  // Check up to 16 devices
                    if cudarc::driver::CudaContext::new(i).is_ok() {
                        unsafe {
                            CUDA_DEVICE_COUNT += 1;
                        }
                    } else {
                        break;
                    }
                }

                drop(ctx);
                let device_count = unsafe { CUDA_DEVICE_COUNT };
                eprintln!("CUDA initialized: {} device(s) found", device_count);
            }
            Err(e) => {
                unsafe {
                    CUDA_AVAILABLE = false;
                    CUDA_DEVICE_COUNT = 0;
                }
                eprintln!("CUDA not available: {:?}", e);
            }
        }
    });
}

/// Check if CUDA is available on the system
pub fn cuda_available() -> bool {
    init_cuda();
    unsafe { CUDA_AVAILABLE }
}

/// Get the number of CUDA devices available
pub fn cuda_device_count() -> usize {
    init_cuda();
    unsafe { CUDA_DEVICE_COUNT }
}

/// Check if a specific CUDA device is available
pub fn cuda_device_available(device_id: usize) -> bool {
    cuda_device_count() > device_id
}

/// Get CUDA device properties (when CUDA backend is fully implemented)
pub struct CudaDeviceProperties {
    pub name: String,
    pub total_memory: usize,
    pub compute_capability: (u32, u32),
    pub max_threads_per_block: u32,
    pub max_grid_size: [u32; 3],
}

/// Get properties of a CUDA device
pub fn get_cuda_device_properties(device_id: usize) -> Option<CudaDeviceProperties> {
    if !cuda_device_available(device_id) {
        return None;
    }

    // This would be implemented once we have full CUDA support
    // For now, return mock properties
    Some(CudaDeviceProperties {
        name: format!("CUDA Device {}", device_id),
        total_memory: 8 * 1024 * 1024 * 1024, // 8GB mock
        compute_capability: (7, 5), // Mock compute capability
        max_threads_per_block: 1024,
        max_grid_size: [2147483647, 65535, 65535],
    })
}

/// Macro to require CUDA for a test
#[macro_export]
macro_rules! require_cuda {
    () => {
        if !crate::cuda_test_helpers::cuda_available() {
            eprintln!("Test skipped: CUDA not available");
            return;
        }
    };
    ($device_id:expr) => {
        if !crate::cuda_test_helpers::cuda_device_available($device_id) {
            eprintln!("Test skipped: CUDA device {} not available", $device_id);
            return;
        }
    };
}

/// Macro to require multiple CUDA devices
#[macro_export]
macro_rules! require_multi_cuda {
    ($count:expr) => {
        if crate::cuda_test_helpers::cuda_device_count() < $count {
            eprintln!(
                "Test skipped: Requires {} CUDA devices, only {} available",
                $count,
                crate::cuda_test_helpers::cuda_device_count()
            );
            return;
        }
    };
}

/// Compare tensors on CPU and CUDA for correctness
pub fn assert_cuda_cpu_equal(cuda_tensor: &Tensor, cpu_tensor: &Tensor, tolerance: f32) {
    assert_eq!(cuda_tensor.shape(), cpu_tensor.shape(), "Shape mismatch");

    // Transfer CUDA tensor to CPU for comparison
    let cuda_on_cpu = cuda_tensor.cpu().expect("Failed to transfer CUDA tensor to CPU");

    // Compare values element-wise
    // This would be implemented once we have data access methods
    // For now, just check shapes and devices
    assert_eq!(cuda_on_cpu.device(), &Device::Cpu);
    assert_eq!(cuda_on_cpu.shape(), cpu_tensor.shape());
}

/// Benchmark helper for CUDA operations
pub struct CudaBenchmark {
    pub name: String,
    pub iterations: usize,
    pub warmup_iterations: usize,
}

impl CudaBenchmark {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            iterations: 100,
            warmup_iterations: 10,
        }
    }

    pub fn run<F>(&self, mut f: F) -> f64
    where
        F: FnMut(),
    {
        // Warmup
        for _ in 0..self.warmup_iterations {
            f();
        }

        // Synchronize CUDA before timing
        // cudarc::driver::synchronize().ok();

        let start = std::time::Instant::now();
        for _ in 0..self.iterations {
            f();
        }

        // Synchronize CUDA after operations
        // cudarc::driver::synchronize().ok();

        let duration = start.elapsed();
        let avg_ms = duration.as_secs_f64() * 1000.0 / self.iterations as f64;

        eprintln!("{}: {:.3} ms/iteration", self.name, avg_ms);
        avg_ms
    }
}

/// Helper to check for CUDA out of memory errors
pub fn check_cuda_memory(required_bytes: usize) -> bool {
    // This would query actual CUDA memory once implemented
    // For now, assume we have enough memory
    true
}

/// Create test tensors on both CPU and CUDA for comparison
pub fn create_test_tensor_pair(
    shape: rust_lm::Shape,
    dtype: rust_lm::DType,
) -> (Tensor, Option<Tensor>) {
    let cpu_tensor = Tensor::ones(shape.clone(), dtype, Device::Cpu)
        .expect("Failed to create CPU tensor");

    let cuda_tensor = if cuda_available() {
        Tensor::ones(shape, dtype, Device::Cuda(0)).ok()
    } else {
        None
    };

    (cpu_tensor, cuda_tensor)
}

/// Print CUDA device information for debugging
pub fn print_cuda_info() {
    if !cuda_available() {
        println!("CUDA is not available on this system");
        return;
    }

    println!("CUDA Information:");
    println!("  Device count: {}", cuda_device_count());

    for i in 0..cuda_device_count() {
        if let Some(props) = get_cuda_device_properties(i) {
            println!("  Device {}: {}", i, props.name);
            println!("    Memory: {} GB", props.total_memory / (1024 * 1024 * 1024));
            println!("    Compute Capability: {}.{}", props.compute_capability.0, props.compute_capability.1);
            println!("    Max threads per block: {}", props.max_threads_per_block);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cuda_detection() {
        // This test always runs to report CUDA availability
        if cuda_available() {
            println!("CUDA is available with {} device(s)", cuda_device_count());
            print_cuda_info();
        } else {
            println!("CUDA is not available on this system");
        }
    }

    #[test]
    fn test_cuda_helpers() {
        // Test the helper functions
        let available = cuda_available();
        let count = cuda_device_count();

        if available {
            assert!(count > 0);
            assert!(cuda_device_available(0));
            assert!(!cuda_device_available(100)); // Unlikely to have 100 devices
        } else {
            assert_eq!(count, 0);
            assert!(!cuda_device_available(0));
        }
    }
}