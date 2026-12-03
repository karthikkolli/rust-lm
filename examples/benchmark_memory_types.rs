/// Comprehensive Memory Type Benchmark
/// Tests: Regular Host, Pinned, Managed, and Device-only memory
/// Measures: Transfer time + Kernel time + Total latency
/// Runs each test 10 times for statistical analysis

#[cfg(feature = "cuda")]
fn main() {
    use cudarc::driver::{CudaContext, sys};
    use std::sync::Arc;

    println!("=================================================================");
    println!("🧪 Memory Type Performance Comparison (10 runs each)");
    println!("=================================================================\n");

    let _ctx = Arc::new(CudaContext::new(0).expect("Failed to create CUDA context"));

    let m = 2048;
    let n = 5120;
    let k = 5120;

    println!("Matrix size: {}x{} @ {}x{} = {}x{}", m, k, k, n, m, n);
    println!("FP8 GEMM (E4M3 inputs, E5M2 output)");
    println!("Running each test 10 times with 100 iterations per run");
    println!();

    let size_a = m * k;
    let size_b = k * n;
    let size_d = m * n;

    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    let num_iterations = 100;
    let num_runs = 10;

    // Initialize FP8 cache
    rust_lm_kernels::gemm_fp8_init().expect("Failed to init FP8");

    // Prepare data
    let host_a_regular: Vec<u8> = (0..size_a).map(|i| ((i % 127) as u8)).collect();
    let host_b_regular: Vec<u8> = (0..size_b).map(|i| (((i * 2) % 127) as u8)).collect();
    let host_d_regular: Vec<u8> = vec![0; size_d];

    // ========== Test 1: Regular Host Memory (Pageable) ==========
    println!("========================================");
    println!("1️⃣  Regular Host Memory (Pageable)");
    println!("========================================");

    let mut regular_times = Vec::new();

    for run in 0..num_runs {
        let mut d_a: u64 = 0;
        let mut d_b: u64 = 0;
        let mut d_d: u64 = 0;

        unsafe {
            sys::cuMemAlloc_v2(&mut d_a, size_a);
            sys::cuMemAlloc_v2(&mut d_b, size_b);
            sys::cuMemAlloc_v2(&mut d_d, size_d);
        }

        // Warmup
        for _ in 0..10 {
            unsafe {
                sys::cuMemcpyHtoD_v2(d_a, host_a_regular.as_ptr() as *const _, size_a);
                sys::cuMemcpyHtoD_v2(d_b, host_b_regular.as_ptr() as *const _, size_b);
            }
            rust_lm_kernels::gemm_fp8_cached(
                d_a as *const std::ffi::c_void,
                d_b as *const std::ffi::c_void,
                d_d as *mut std::ffi::c_void,
                m, n, k, 1.0, 0.0, None,
            ).ok();
            unsafe {
                sys::cuMemcpyDtoH_v2(host_d_regular.as_ptr() as *mut _, d_d, size_d);
            }
        }
        unsafe { sys::cuCtxSynchronize(); }

        let start = std::time::Instant::now();
        for _ in 0..num_iterations {
            unsafe {
                sys::cuMemcpyHtoD_v2(d_a, host_a_regular.as_ptr() as *const _, size_a);
                sys::cuMemcpyHtoD_v2(d_b, host_b_regular.as_ptr() as *const _, size_b);
            }
            rust_lm_kernels::gemm_fp8_cached(
                d_a as *const std::ffi::c_void,
                d_b as *const std::ffi::c_void,
                d_d as *mut std::ffi::c_void,
                m, n, k, 1.0, 0.0, None,
            ).ok();
            unsafe {
                sys::cuMemcpyDtoH_v2(host_d_regular.as_ptr() as *mut _, d_d, size_d);
            }
        }
        unsafe { sys::cuCtxSynchronize(); }
        let elapsed = start.elapsed();

        let time_ms = elapsed.as_secs_f64() * 1000.0 / num_iterations as f64;
        regular_times.push(time_ms);

        unsafe {
            sys::cuMemFree_v2(d_a);
            sys::cuMemFree_v2(d_b);
            sys::cuMemFree_v2(d_d);
        }

        print!("Run {}/{}: {:.3} ms  ", run + 1, num_runs, time_ms);
        if (run + 1) % 5 == 0 {
            println!();
        }
    }
    println!();

    let regular_stats = compute_stats(&regular_times, flops);
    print_stats("Regular Memory", &regular_stats);
    println!();

    // ========== Test 2: Pinned Host Memory ==========
    println!("========================================");
    println!("2️⃣  Pinned Host Memory");
    println!("========================================");

    let mut pinned_times = Vec::new();

    for run in 0..num_runs {
        let mut h_a_pinned: *mut std::ffi::c_void = std::ptr::null_mut();
        let mut h_b_pinned: *mut std::ffi::c_void = std::ptr::null_mut();
        let mut h_d_pinned: *mut std::ffi::c_void = std::ptr::null_mut();
        let mut d_a: u64 = 0;
        let mut d_b: u64 = 0;
        let mut d_d: u64 = 0;

        unsafe {
            sys::cuMemAllocHost_v2(&mut h_a_pinned, size_a);
            sys::cuMemAllocHost_v2(&mut h_b_pinned, size_b);
            sys::cuMemAllocHost_v2(&mut h_d_pinned, size_d);

            std::ptr::copy_nonoverlapping(host_a_regular.as_ptr(), h_a_pinned as *mut u8, size_a);
            std::ptr::copy_nonoverlapping(host_b_regular.as_ptr(), h_b_pinned as *mut u8, size_b);

            sys::cuMemAlloc_v2(&mut d_a, size_a);
            sys::cuMemAlloc_v2(&mut d_b, size_b);
            sys::cuMemAlloc_v2(&mut d_d, size_d);
        }

        // Warmup
        for _ in 0..10 {
            unsafe {
                sys::cuMemcpyHtoD_v2(d_a, h_a_pinned as *const _, size_a);
                sys::cuMemcpyHtoD_v2(d_b, h_b_pinned as *const _, size_b);
            }
            rust_lm_kernels::gemm_fp8_cached(
                d_a as *const std::ffi::c_void,
                d_b as *const std::ffi::c_void,
                d_d as *mut std::ffi::c_void,
                m, n, k, 1.0, 0.0, None,
            ).ok();
            unsafe {
                sys::cuMemcpyDtoH_v2(h_d_pinned, d_d, size_d);
            }
        }
        unsafe { sys::cuCtxSynchronize(); }

        let start = std::time::Instant::now();
        for _ in 0..num_iterations {
            unsafe {
                sys::cuMemcpyHtoD_v2(d_a, h_a_pinned as *const _, size_a);
                sys::cuMemcpyHtoD_v2(d_b, h_b_pinned as *const _, size_b);
            }
            rust_lm_kernels::gemm_fp8_cached(
                d_a as *const std::ffi::c_void,
                d_b as *const std::ffi::c_void,
                d_d as *mut std::ffi::c_void,
                m, n, k, 1.0, 0.0, None,
            ).ok();
            unsafe {
                sys::cuMemcpyDtoH_v2(h_d_pinned, d_d, size_d);
            }
        }
        unsafe { sys::cuCtxSynchronize(); }
        let elapsed = start.elapsed();

        let time_ms = elapsed.as_secs_f64() * 1000.0 / num_iterations as f64;
        pinned_times.push(time_ms);

        unsafe {
            sys::cuMemFree_v2(d_a);
            sys::cuMemFree_v2(d_b);
            sys::cuMemFree_v2(d_d);
            sys::cuMemFreeHost(h_a_pinned);
            sys::cuMemFreeHost(h_b_pinned);
            sys::cuMemFreeHost(h_d_pinned);
        }

        print!("Run {}/{}: {:.3} ms  ", run + 1, num_runs, time_ms);
        if (run + 1) % 5 == 0 {
            println!();
        }
    }
    println!();

    let pinned_stats = compute_stats(&pinned_times, flops);
    print_stats("Pinned Memory", &pinned_stats);
    println!();

    // ========== Test 3: Managed Memory ==========
    println!("========================================");
    println!("3️⃣  Managed Memory (Unified)");
    println!("========================================");

    let mut managed_times = Vec::new();

    for run in 0..num_runs {
        let mut m_a: u64 = 0;
        let mut m_b: u64 = 0;
        let mut m_d: u64 = 0;

        unsafe {
            sys::cuMemAllocManaged(&mut m_a, size_a, sys::CUmemAttach_flags::CU_MEM_ATTACH_GLOBAL as u32);
            sys::cuMemAllocManaged(&mut m_b, size_b, sys::CUmemAttach_flags::CU_MEM_ATTACH_GLOBAL as u32);
            sys::cuMemAllocManaged(&mut m_d, size_d, sys::CUmemAttach_flags::CU_MEM_ATTACH_GLOBAL as u32);

            std::ptr::copy_nonoverlapping(host_a_regular.as_ptr(), m_a as *mut u8, size_a);
            std::ptr::copy_nonoverlapping(host_b_regular.as_ptr(), m_b as *mut u8, size_b);
        }

        // Warmup
        for _ in 0..10 {
            rust_lm_kernels::gemm_fp8_cached(
                m_a as *const std::ffi::c_void,
                m_b as *const std::ffi::c_void,
                m_d as *mut std::ffi::c_void,
                m, n, k, 1.0, 0.0, None,
            ).ok();
        }
        unsafe { sys::cuCtxSynchronize(); }

        let start = std::time::Instant::now();
        for _ in 0..num_iterations {
            rust_lm_kernels::gemm_fp8_cached(
                m_a as *const std::ffi::c_void,
                m_b as *const std::ffi::c_void,
                m_d as *mut std::ffi::c_void,
                m, n, k, 1.0, 0.0, None,
            ).ok();
            unsafe {
                let first_byte = *(m_d as *const u8);
                std::hint::black_box(first_byte);
            }
        }
        unsafe { sys::cuCtxSynchronize(); }
        let elapsed = start.elapsed();

        let time_ms = elapsed.as_secs_f64() * 1000.0 / num_iterations as f64;
        managed_times.push(time_ms);

        unsafe {
            sys::cuMemFree_v2(m_a);
            sys::cuMemFree_v2(m_b);
            sys::cuMemFree_v2(m_d);
        }

        print!("Run {}/{}: {:.3} ms  ", run + 1, num_runs, time_ms);
        if (run + 1) % 5 == 0 {
            println!();
        }
    }
    println!();

    let managed_stats = compute_stats(&managed_times, flops);
    print_stats("Managed Memory", &managed_stats);
    println!();

    // ========== Test 4: Device-Only (No Transfers) ==========
    println!("========================================");
    println!("4️⃣  Device-Only (Kernel Only, No Transfers)");
    println!("========================================");

    let mut device_times = Vec::new();

    for run in 0..num_runs {
        let mut d_a: u64 = 0;
        let mut d_b: u64 = 0;
        let mut d_d: u64 = 0;

        unsafe {
            sys::cuMemAlloc_v2(&mut d_a, size_a);
            sys::cuMemAlloc_v2(&mut d_b, size_b);
            sys::cuMemAlloc_v2(&mut d_d, size_d);

            sys::cuMemcpyHtoD_v2(d_a, host_a_regular.as_ptr() as *const _, size_a);
            sys::cuMemcpyHtoD_v2(d_b, host_b_regular.as_ptr() as *const _, size_b);
        }

        // Warmup
        for _ in 0..10 {
            rust_lm_kernels::gemm_fp8_cached(
                d_a as *const std::ffi::c_void,
                d_b as *const std::ffi::c_void,
                d_d as *mut std::ffi::c_void,
                m, n, k, 1.0, 0.0, None,
            ).ok();
        }
        unsafe { sys::cuCtxSynchronize(); }

        let start = std::time::Instant::now();
        for _ in 0..num_iterations {
            rust_lm_kernels::gemm_fp8_cached(
                d_a as *const std::ffi::c_void,
                d_b as *const std::ffi::c_void,
                d_d as *mut std::ffi::c_void,
                m, n, k, 1.0, 0.0, None,
            ).ok();
        }
        unsafe { sys::cuCtxSynchronize(); }
        let elapsed = start.elapsed();

        let time_ms = elapsed.as_secs_f64() * 1000.0 / num_iterations as f64;
        device_times.push(time_ms);

        unsafe {
            sys::cuMemFree_v2(d_a);
            sys::cuMemFree_v2(d_b);
            sys::cuMemFree_v2(d_d);
        }

        print!("Run {}/{}: {:.3} ms  ", run + 1, num_runs, time_ms);
        if (run + 1) % 5 == 0 {
            println!();
        }
    }
    println!();

    let device_stats = compute_stats(&device_times, flops);
    print_stats("Device-Only", &device_stats);
    println!();

    // ========== Comparison ==========
    println!("\n=================================================================");
    println!("📊 Performance Comparison (Mean ± Std Dev)");
    println!("=================================================================");
    println!("Memory Type            | Time (ms)      | TFLOPS      | Speedup vs Regular");
    println!("----------------------+----------------+-------------+-------------------");
    println!("Regular (Pageable)     | {:6.3} ± {:.3} | {:6.2} ± {:.2} | 1.00×",
             regular_stats.mean, regular_stats.std_dev,
             regular_stats.mean_tflops, regular_stats.tflops_std_dev);
    println!("Pinned                 | {:6.3} ± {:.3} | {:6.2} ± {:.2} | {:.2}×",
             pinned_stats.mean, pinned_stats.std_dev,
             pinned_stats.mean_tflops, pinned_stats.tflops_std_dev,
             regular_stats.mean / pinned_stats.mean);
    println!("Managed (Unified)      | {:6.3} ± {:.3} | {:6.2} ± {:.2} | {:.2}×",
             managed_stats.mean, managed_stats.std_dev,
             managed_stats.mean_tflops, managed_stats.tflops_std_dev,
             regular_stats.mean / managed_stats.mean);
    println!("Device-Only (No Xfer)  | {:6.3} ± {:.3} | {:6.2} ± {:.2} | {:.2}×",
             device_stats.mean, device_stats.std_dev,
             device_stats.mean_tflops, device_stats.tflops_std_dev,
             regular_stats.mean / device_stats.mean);
    println!();

    let transfer_overhead_regular = regular_stats.mean - device_stats.mean;
    let transfer_overhead_pinned = pinned_stats.mean - device_stats.mean;
    let transfer_overhead_managed = managed_stats.mean - device_stats.mean;

    println!("🔑 Transfer Overhead Analysis:");
    println!("  Regular:  {:.3} ms overhead ({:.1}% of total)",
             transfer_overhead_regular, (transfer_overhead_regular / regular_stats.mean) * 100.0);
    println!("  Pinned:   {:.3} ms overhead ({:.1}% of total)",
             transfer_overhead_pinned, (transfer_overhead_pinned / pinned_stats.mean) * 100.0);
    println!("  Managed:  {:.3} ms overhead ({:.1}% of total)",
             transfer_overhead_managed, (transfer_overhead_managed / managed_stats.mean) * 100.0);
    println!();

    println!("💡 Recommendations:");
    if pinned_stats.mean < regular_stats.mean * 0.9 {
        println!("  ✅ Pinned memory: {:.1}% faster - USE for production!",
                 ((regular_stats.mean - pinned_stats.mean) / regular_stats.mean) * 100.0);
    }
    if managed_stats.mean < regular_stats.mean * 0.9 {
        println!("  ✅ Managed memory: {:.1}% faster - Good for prototyping",
                 ((regular_stats.mean - managed_stats.mean) / regular_stats.mean) * 100.0);
    }
    println!("  ✅ Device-only: Best for batched inference (amortize transfers)");

    let total_transfer_mb = (size_a + size_b + size_d) as f64 / (1024.0 * 1024.0);
    println!();
    println!("📦 Data Transfer Size:");
    println!("  Input (A+B): {:.2} MB", (size_a + size_b) as f64 / (1024.0 * 1024.0));
    println!("  Output (D):  {:.2} MB", size_d as f64 / (1024.0 * 1024.0));
    println!("  Total:       {:.2} MB per iteration", total_transfer_mb);

    rust_lm_kernels::gemm_fp8_cleanup();

    println!("\n=================================================================");
    println!("Benchmark complete!");
    println!("=================================================================");
}

struct Stats {
    mean: f64,
    min: f64,
    max: f64,
    std_dev: f64,
    mean_tflops: f64,
    tflops_std_dev: f64,
}

fn compute_stats(times_ms: &[f64], flops: f64) -> Stats {
    let n = times_ms.len() as f64;
    let mean = times_ms.iter().sum::<f64>() / n;
    let min = times_ms.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = times_ms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    let variance = times_ms.iter()
        .map(|&t| (t - mean).powi(2))
        .sum::<f64>() / n;
    let std_dev = variance.sqrt();

    let tflops: Vec<f64> = times_ms.iter()
        .map(|&t| (flops / (t / 1000.0)) / 1e12)
        .collect();

    let mean_tflops = tflops.iter().sum::<f64>() / n;
    let tflops_variance = tflops.iter()
        .map(|&t| (t - mean_tflops).powi(2))
        .sum::<f64>() / n;
    let tflops_std_dev = tflops_variance.sqrt();

    Stats {
        mean,
        min,
        max,
        std_dev,
        mean_tflops,
        tflops_std_dev,
    }
}

fn print_stats(name: &str, stats: &Stats) {
    println!("✅ {}:", name);
    println!("   Mean:    {:.3} ms ({:.2} TFLOPS)", stats.mean, stats.mean_tflops);
    println!("   Min:     {:.3} ms", stats.min);
    println!("   Max:     {:.3} ms", stats.max);
    println!("   Std Dev: {:.3} ms ({:.2}% variance)", stats.std_dev, (stats.std_dev / stats.mean) * 100.0);
}

#[cfg(not(feature = "cuda"))]
fn main() {
    println!("This example requires the 'cuda' and 'cutlass' features");
    println!("Run with: cargo run --release --features cuda,cutlass --example benchmark_memory_types");
}
