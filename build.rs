use std::env;

fn main() {
    // Link CUDA runtime if CUDA feature is enabled
    if env::var("CARGO_FEATURE_CUDA").is_ok() {
        // Try to find CUDA library path
        if let Ok(cuda_path) = env::var("CUDA_PATH") {
            println!("cargo:rustc-link-search=native={}/lib64", cuda_path);
        } else if let Ok(cuda_path) = env::var("CUDA_HOME") {
            println!("cargo:rustc-link-search=native={}/lib64", cuda_path);
        } else {
            // Try standard locations
            println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
            println!("cargo:rustc-link-search=native=/opt/cuda/lib64");
        }

        // Link CUDA runtime library
        println!("cargo:rustc-link-lib=cudart");
    }
}
