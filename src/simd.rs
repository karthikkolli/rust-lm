//! SIMD-accelerated tensor operations
//!
//! Provides vectorized implementations of element-wise operations using
//! AVX2 with runtime feature detection for maximum performance.

use crate::{Result, Error};
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

// Threshold for multi-threading: Sweet spot for performance
// 1000x1000 = 1M elements - use single-thread for consistency
// Parallelize for 2M+ elements (8MB+)
const PARALLEL_THRESHOLD: usize = 2_000_000; // 2M elements = 8MB

/// SIMD-accelerated element-wise addition for f32
#[cfg(target_arch = "x86_64")]
pub fn add_f32_simd(a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
    if a.len() != b.len() || a.len() != out.len() {
        return Err(Error::InvalidShape("Mismatched lengths for SIMD operation".to_string()));
    }

    let len = a.len();

    // Use multi-threading for large tensors (>256KB)
    if len >= PARALLEL_THRESHOLD {
        let chunk_size = (len / rayon::current_num_threads()).max(32768); // At least 128KB per thread

        if is_x86_feature_detected!("avx2") {
            a.par_chunks(chunk_size)
                .zip(b.par_chunks(chunk_size))
                .zip(out.par_chunks_mut(chunk_size))
                .for_each(|((a_chunk, b_chunk), out_chunk)| {
                    unsafe { add_f32_avx2(a_chunk, b_chunk, out_chunk, a_chunk.len()) };
                });
        } else {
            a.par_chunks(chunk_size)
                .zip(b.par_chunks(chunk_size))
                .zip(out.par_chunks_mut(chunk_size))
                .for_each(|((a_chunk, b_chunk), out_chunk)| {
                    for i in 0..a_chunk.len() {
                        out_chunk[i] = a_chunk[i] + b_chunk[i];
                    }
                });
        }
    } else {
        // Single-threaded for small tensors
        if is_x86_feature_detected!("avx2") {
            unsafe { add_f32_avx2(a, b, out, len) };
        } else {
            for i in 0..len {
                out[i] = a[i] + b[i];
            }
        }
    }

    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_f32_avx2(a: &[f32], b: &[f32], out: &mut [f32], len: usize) {
    let mut i = 0;

    // Process 4x8=32 elements per iteration for better instruction-level parallelism
    while i + 32 <= len {
        let va0 = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb0 = _mm256_loadu_ps(b.as_ptr().add(i));
        let va1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
        let vb1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
        let va2 = _mm256_loadu_ps(a.as_ptr().add(i + 16));
        let vb2 = _mm256_loadu_ps(b.as_ptr().add(i + 16));
        let va3 = _mm256_loadu_ps(a.as_ptr().add(i + 24));
        let vb3 = _mm256_loadu_ps(b.as_ptr().add(i + 24));

        let vc0 = _mm256_add_ps(va0, vb0);
        let vc1 = _mm256_add_ps(va1, vb1);
        let vc2 = _mm256_add_ps(va2, vb2);
        let vc3 = _mm256_add_ps(va3, vb3);

        _mm256_storeu_ps(out.as_mut_ptr().add(i), vc0);
        _mm256_storeu_ps(out.as_mut_ptr().add(i + 8), vc1);
        _mm256_storeu_ps(out.as_mut_ptr().add(i + 16), vc2);
        _mm256_storeu_ps(out.as_mut_ptr().add(i + 24), vc3);
        i += 32;
    }

    // Handle remaining 8-element chunks
    while i + 8 <= len {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        let vc = _mm256_add_ps(va, vb);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), vc);
        i += 8;
    }

    // Handle remainder
    for j in i..len {
        out[j] = a[j] + b[j];
    }
}

/// SIMD-accelerated element-wise subtraction for f32
#[cfg(target_arch = "x86_64")]
pub fn sub_f32_simd(a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
    if a.len() != b.len() || a.len() != out.len() {
        return Err(Error::InvalidShape("Mismatched lengths for SIMD operation".to_string()));
    }

    let len = a.len();

    // Use multi-threading for large tensors (>256KB)
    if len >= PARALLEL_THRESHOLD {
        let chunk_size = (len / rayon::current_num_threads()).max(32768);

        if is_x86_feature_detected!("avx2") {
            a.par_chunks(chunk_size)
                .zip(b.par_chunks(chunk_size))
                .zip(out.par_chunks_mut(chunk_size))
                .for_each(|((a_chunk, b_chunk), out_chunk)| {
                    unsafe { sub_f32_avx2(a_chunk, b_chunk, out_chunk, a_chunk.len()) };
                });
        } else {
            a.par_chunks(chunk_size)
                .zip(b.par_chunks(chunk_size))
                .zip(out.par_chunks_mut(chunk_size))
                .for_each(|((a_chunk, b_chunk), out_chunk)| {
                    for i in 0..a_chunk.len() {
                        out_chunk[i] = a_chunk[i] - b_chunk[i];
                    }
                });
        }
    } else {
        // Single-threaded for small tensors
        if is_x86_feature_detected!("avx2") {
            unsafe { sub_f32_avx2(a, b, out, len) };
        } else {
            for i in 0..len {
                out[i] = a[i] - b[i];
            }
        }
    }

    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sub_f32_avx2(a: &[f32], b: &[f32], out: &mut [f32], len: usize) {
    let mut i = 0;
    while i + 8 <= len {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        let vc = _mm256_sub_ps(va, vb);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), vc);
        i += 8;
    }
    for j in i..len {
        out[j] = a[j] - b[j];
    }
}

/// SIMD-accelerated element-wise multiplication for f32
#[cfg(target_arch = "x86_64")]
pub fn mul_f32_simd(a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
    if a.len() != b.len() || a.len() != out.len() {
        return Err(Error::InvalidShape("Mismatched lengths for SIMD operation".to_string()));
    }

    let len = a.len();

    // Use multi-threading for large tensors (>256KB)
    if len >= PARALLEL_THRESHOLD {
        let chunk_size = (len / rayon::current_num_threads()).max(32768);

        if is_x86_feature_detected!("avx2") {
            a.par_chunks(chunk_size)
                .zip(b.par_chunks(chunk_size))
                .zip(out.par_chunks_mut(chunk_size))
                .for_each(|((a_chunk, b_chunk), out_chunk)| {
                    unsafe { mul_f32_avx2(a_chunk, b_chunk, out_chunk, a_chunk.len()) };
                });
        } else {
            a.par_chunks(chunk_size)
                .zip(b.par_chunks(chunk_size))
                .zip(out.par_chunks_mut(chunk_size))
                .for_each(|((a_chunk, b_chunk), out_chunk)| {
                    for i in 0..a_chunk.len() {
                        out_chunk[i] = a_chunk[i] * b_chunk[i];
                    }
                });
        }
    } else {
        // Single-threaded for small tensors
        if is_x86_feature_detected!("avx2") {
            unsafe { mul_f32_avx2(a, b, out, len) };
        } else {
            for i in 0..len {
                out[i] = a[i] * b[i];
            }
        }
    }

    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mul_f32_avx2(a: &[f32], b: &[f32], out: &mut [f32], len: usize) {
    let mut i = 0;

    // 4x unrolling for instruction-level parallelism
    while i + 32 <= len {
        let va0 = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb0 = _mm256_loadu_ps(b.as_ptr().add(i));
        let va1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
        let vb1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
        let va2 = _mm256_loadu_ps(a.as_ptr().add(i + 16));
        let vb2 = _mm256_loadu_ps(b.as_ptr().add(i + 16));
        let va3 = _mm256_loadu_ps(a.as_ptr().add(i + 24));
        let vb3 = _mm256_loadu_ps(b.as_ptr().add(i + 24));

        let vc0 = _mm256_mul_ps(va0, vb0);
        let vc1 = _mm256_mul_ps(va1, vb1);
        let vc2 = _mm256_mul_ps(va2, vb2);
        let vc3 = _mm256_mul_ps(va3, vb3);

        _mm256_storeu_ps(out.as_mut_ptr().add(i), vc0);
        _mm256_storeu_ps(out.as_mut_ptr().add(i + 8), vc1);
        _mm256_storeu_ps(out.as_mut_ptr().add(i + 16), vc2);
        _mm256_storeu_ps(out.as_mut_ptr().add(i + 24), vc3);
        i += 32;
    }

    while i + 8 <= len {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        let vc = _mm256_mul_ps(va, vb);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), vc);
        i += 8;
    }

    for j in i..len {
        out[j] = a[j] * b[j];
    }
}

/// SIMD-accelerated element-wise division for f32
#[cfg(target_arch = "x86_64")]
pub fn div_f32_simd(a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
    if a.len() != b.len() || a.len() != out.len() {
        return Err(Error::InvalidShape("Mismatched lengths for SIMD operation".to_string()));
    }

    let len = a.len();

    // Use multi-threading for large tensors (>256KB)
    if len >= PARALLEL_THRESHOLD {
        let chunk_size = (len / rayon::current_num_threads()).max(32768);

        if is_x86_feature_detected!("avx2") {
            a.par_chunks(chunk_size)
                .zip(b.par_chunks(chunk_size))
                .zip(out.par_chunks_mut(chunk_size))
                .for_each(|((a_chunk, b_chunk), out_chunk)| {
                    unsafe { div_f32_avx2(a_chunk, b_chunk, out_chunk, a_chunk.len()) };
                });
        } else {
            a.par_chunks(chunk_size)
                .zip(b.par_chunks(chunk_size))
                .zip(out.par_chunks_mut(chunk_size))
                .for_each(|((a_chunk, b_chunk), out_chunk)| {
                    for i in 0..a_chunk.len() {
                        out_chunk[i] = a_chunk[i] / b_chunk[i];
                    }
                });
        }
    } else {
        // Single-threaded for small tensors
        if is_x86_feature_detected!("avx2") {
            unsafe { div_f32_avx2(a, b, out, len) };
        } else {
            for i in 0..len {
                out[i] = a[i] / b[i];
            }
        }
    }

    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn div_f32_avx2(a: &[f32], b: &[f32], out: &mut [f32], len: usize) {
    let mut i = 0;
    while i + 8 <= len {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        let vc = _mm256_div_ps(va, vb);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), vc);
        i += 8;
    }
    for j in i..len {
        out[j] = a[j] / b[j];
    }
}

/// SIMD-accelerated ReLU activation for f32
#[cfg(target_arch = "x86_64")]
pub fn relu_f32_simd(input: &[f32], out: &mut [f32]) -> Result<()> {
    if input.len() != out.len() {
        return Err(Error::InvalidShape("Mismatched lengths for SIMD operation".to_string()));
    }

    let len = input.len();

    // Use multi-threading for large tensors (>256KB)
    if len >= PARALLEL_THRESHOLD {
        let chunk_size = (len / rayon::current_num_threads()).max(32768);

        if is_x86_feature_detected!("avx2") {
            input.par_chunks(chunk_size)
                .zip(out.par_chunks_mut(chunk_size))
                .for_each(|(in_chunk, out_chunk)| {
                    unsafe { relu_f32_avx2(in_chunk, out_chunk, in_chunk.len()) };
                });
        } else {
            input.par_chunks(chunk_size)
                .zip(out.par_chunks_mut(chunk_size))
                .for_each(|(in_chunk, out_chunk)| {
                    for i in 0..in_chunk.len() {
                        out_chunk[i] = in_chunk[i].max(0.0);
                    }
                });
        }
    } else {
        // Single-threaded for small tensors
        if is_x86_feature_detected!("avx2") {
            unsafe { relu_f32_avx2(input, out, len) };
        } else {
            for i in 0..len {
                out[i] = input[i].max(0.0);
            }
        }
    }

    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn relu_f32_avx2(input: &[f32], out: &mut [f32], len: usize) {
    let zero = _mm256_setzero_ps();
    let mut i = 0;

    // 4x unrolling for instruction-level parallelism
    while i + 32 <= len {
        let v0 = _mm256_loadu_ps(input.as_ptr().add(i));
        let v1 = _mm256_loadu_ps(input.as_ptr().add(i + 8));
        let v2 = _mm256_loadu_ps(input.as_ptr().add(i + 16));
        let v3 = _mm256_loadu_ps(input.as_ptr().add(i + 24));

        let relu0 = _mm256_max_ps(v0, zero);
        let relu1 = _mm256_max_ps(v1, zero);
        let relu2 = _mm256_max_ps(v2, zero);
        let relu3 = _mm256_max_ps(v3, zero);

        _mm256_storeu_ps(out.as_mut_ptr().add(i), relu0);
        _mm256_storeu_ps(out.as_mut_ptr().add(i + 8), relu1);
        _mm256_storeu_ps(out.as_mut_ptr().add(i + 16), relu2);
        _mm256_storeu_ps(out.as_mut_ptr().add(i + 24), relu3);
        i += 32;
    }

    while i + 8 <= len {
        let v = _mm256_loadu_ps(input.as_ptr().add(i));
        let relu = _mm256_max_ps(v, zero);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), relu);
        i += 8;
    }

    for j in i..len {
        out[j] = input[j].max(0.0);
    }
}

// Non-x86 fallback implementations
#[cfg(not(target_arch = "x86_64"))]
pub fn add_f32_simd(a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
    for i in 0..a.len() {
        out[i] = a[i] + b[i];
    }
    Ok(())
}

#[cfg(not(target_arch = "x86_64"))]
pub fn sub_f32_simd(a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
    for i in 0..a.len() {
        out[i] = a[i] - b[i];
    }
    Ok(())
}

#[cfg(not(target_arch = "x86_64"))]
pub fn mul_f32_simd(a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
    for i in 0..a.len() {
        out[i] = a[i] * b[i];
    }
    Ok(())
}

#[cfg(not(target_arch = "x86_64"))]
pub fn div_f32_simd(a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
    for i in 0..a.len() {
        out[i] = a[i] / b[i];
    }
    Ok(())
}

#[cfg(not(target_arch = "x86_64"))]
pub fn relu_f32_simd(input: &[f32], out: &mut [f32]) -> Result<()> {
    for i in 0..input.len() {
        out[i] = input[i].max(0.0);
    }
    Ok(())
}

/// GELU activation function (Gaussian Error Linear Unit)
/// GELU(x) = 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
/// This is the tanh approximation used in BERT, GPT-2, etc.
pub fn gelu_f32_simd(input: &[f32], out: &mut [f32]) -> Result<()> {
    if input.len() != out.len() {
        return Err(Error::InvalidShape("Mismatched lengths for SIMD operation".to_string()));
    }

    const SQRT_2_OVER_PI: f32 = 0.7978845608;
    const COEF: f32 = 0.044715;

    for i in 0..input.len() {
        let x = input[i];
        let x_cubed = x * x * x;
        let inner = SQRT_2_OVER_PI * (x + COEF * x_cubed);
        out[i] = 0.5 * x * (1.0 + inner.tanh());
    }

    Ok(())
}

/// SiLU/Swish activation function
/// SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
pub fn silu_f32_simd(input: &[f32], out: &mut [f32]) -> Result<()> {
    if input.len() != out.len() {
        return Err(Error::InvalidShape("Mismatched lengths for SIMD operation".to_string()));
    }

    for i in 0..input.len() {
        let x = input[i];
        // sigmoid(x) = 1 / (1 + exp(-x))
        let sigmoid = 1.0 / (1.0 + (-x).exp());
        out[i] = x * sigmoid;
    }

    Ok(())
}
