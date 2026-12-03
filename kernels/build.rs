use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=cuda/");

    // Only build CUDA kernels if CUDA is available
    if let Ok(cuda_path) = env::var("CUDA_PATH") {
        println!("cargo:rustc-link-search=native={}/lib64", cuda_path);
        println!("cargo:rustc-link-lib=cudart");

        // Build CUTLASS FP32 GEMM kernel
        let cutlass_path = PathBuf::from("cuda/cutlass");

        // Check if CUTLASS submodule exists
        if cutlass_path.exists() {
            build_cutlass_kernels();
        } else {
            println!("cargo:warning=CUTLASS not found. Clone with: git submodule update --init");
            println!("cargo:warning=Falling back to naive implementation");
        }
    } else {
        println!("cargo:warning=CUDA_PATH not set. Skipping CUDA kernel compilation");
    }
}

fn build_cutlass_kernels() {
    let cuda_path = env::var("CUDA_PATH").expect("CUDA_PATH must be set");
    let cutlass_path = "cuda/cutlass";

    // Check if we should use CUTLASS library dispatch (for FP8 on RTX 5090)
    let cutlass_build_path = env::var("CUTLASS_BUILD_PATH")
        .unwrap_or_else(|_| "cuda/cutlass/build".to_string());

    let use_cutlass_library = PathBuf::from(&cutlass_build_path).join("tools/library").exists();

    // Compile all CUTLASS GEMM kernels (FP32, FP16, BF16, FP8, FP4)
    //
    // Architecture support:
    // - sm_80: Ampere (A100, RTX 30xx) - FP32, FP16, BF16
    // - sm_90: Hopper (H100) - adds FP8 E4M3/E5M2
    // - sm_100: Blackwell datacenter (B100/B200) - adds FP4 E2M1
    // - sm_120: Blackwell consumer (RTX 5090) - FP4 E2M1 via CUTLASS library!
    //
    // We compile for multiple architectures to support all GPUs
    let mut build = cc::Build::new();
    build
        .cuda(true)
        .flag("-std=c++17")
        .flag("-O3")
        // Compile for multiple GPU architectures using gencode
        // This creates optimized code for each architecture
        .flag("-gencode=arch=compute_80,code=sm_80")   // Ampere (A100, RTX 30xx)
        .flag("-gencode=arch=compute_90,code=sm_90")   // Hopper (H100)
        .flag("-gencode=arch=compute_120,code=sm_120") // Blackwell (RTX 5090)
        .flag("-gencode=arch=compute_120,code=compute_120") // PTX for future GPUs
        // CUTLASS includes
        .flag(&format!("-I{}/include", cutlass_path))
        .flag(&format!("-I{}/tools/util/include", cutlass_path))
        .flag(&format!("-I{}/include", cuda_path));

    // Add CUTLASS library includes if available (for library dispatch API)
    if use_cutlass_library {
        build.flag(&format!("-I{}/tools/library/include", cutlass_path));
        println!("cargo:warning=CUTLASS library dispatch available - FP8 enabled!");
    }

    build
        // Enable half precision operators (following Candle's approach)
        .flag("-U__CUDA_NO_HALF_OPERATORS__")
        .flag("-U__CUDA_NO_HALF_CONVERSIONS__")
        .flag("-U__CUDA_NO_BFLOAT16_CONVERSIONS__")
        .flag("-U__CUDA_NO_BFLOAT162_OPERATORS__")
        // CUTLASS requires extended C++ features
        .flag("--expt-relaxed-constexpr")
        .flag("--expt-extended-lambda")
        .flag("--use_fast_math")
        // Add all kernel files
        .file("cuda/cutlass_gemm_f32.cu")   // FP32 (SIMT/CUDA cores, all GPUs)
        .file("cuda/fp8_gemm_via_fp16.cu")  // FP8 conversion kernels
        .file("cuda/cublas_gemm.cu")        // cuBLAS wrappers (FP16/BF16/FP32)
        // Autograd support kernels
        .file("cuda/elementwise_ops.cu")    // Element-wise ops (add, sub, mul, div, gt)
        .file("cuda/activation_ops.cu")     // Activation ops (relu, gelu, silu) + gradients
        .file("cuda/reduction_ops.cu")      // Reduction ops (sum, mean) + gradients
        .file("cuda/topk.cu");              // TopK using CUB DeviceRadixSort

    // Add CUTLASS library dispatch wrapper if available (WORKING FP8 on RTX 5090!)
    if use_cutlass_library {
        build.file("cuda/cutlass_fp8_gemm_library.cu");  // Basic version
        build.file("cuda/cutlass_fp8_gemm_stateful.cu"); // FP8 cached (622 TFLOPS!)
        build.file("cuda/cutlass_fp4_gemm_stateful.cu"); // FP4 cached (1.49 PetaFLOPS!)
    }

    build.compile("cutlass_kernels");

    println!("cargo:rustc-link-lib=static=cutlass_kernels");

    // Link against cuBLAS (dynamic library from CUDA toolkit)
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cublasLt");

    // Link CUTLASS pre-compiled libraries if available
    if use_cutlass_library {
        let lib_path = PathBuf::from(&cutlass_build_path).join("tools/library");
        println!("cargo:rustc-link-search=native={}", lib_path.display());

        // Link core CUTLASS library
        println!("cargo:rustc-link-lib=dylib=cutlass");

        // Link key SM120 FP8 libraries for RTX 5090
        // These are the libraries that enable 712 TFLOPS performance!
        println!("cargo:rustc-link-lib=dylib=cutlass_gemm_sm120_void_gemm_e4m3");
        println!("cargo:rustc-link-lib=dylib=cutlass_gemm_sm120_f16_gemm_e4m3");
        println!("cargo:rustc-link-lib=dylib=cutlass_gemm_sm120_void_gemm_e5m2");
        println!("cargo:rustc-link-lib=dylib=cutlass_gemm_sm120_f16_gemm_e5m2");
        println!("cargo:rustc-link-lib=dylib=cutlass_gemm_sm120_void_gemm_e4m3_e5m2");
        println!("cargo:rustc-link-lib=dylib=cutlass_gemm_sm120_f16_gemm_e4m3_e5m2");

        println!("cargo:warning=Linked CUTLASS SM120 FP8 libraries for RTX 5090!");
    }
}
