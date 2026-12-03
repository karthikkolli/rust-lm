/// CUTLASS FP8 GEMM with Stateful Caching (Zero-Overhead Reuse)
/// This version caches operation lookups and reuses GPU allocations for maximum performance

#include <cutlass/library/singleton.h>
#include <cutlass/library/handle.h>
#include <cutlass/library/library.h>
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdint>
#include <unordered_map>
#include <mutex>

using namespace cutlass::library;

// Cache structure for reusable resources
struct CutlassFP8Cache {
    // Cached operation pointer
    Operation const* operation = nullptr;

    // Cached workspace
    std::vector<uint8_t> host_workspace;
    void* device_workspace = nullptr;
    uint64_t device_workspace_size = 0;

    // Cached scale factor allocations (keyed by M, N, K)
    struct ScaleFactors {
        void* d_SFA = nullptr;
        void* d_SFB = nullptr;
        void* d_SFD = nullptr;
        void* d_norm_constant = nullptr;
        void* d_C = nullptr;
        int M, N, K;
    };

    std::unordered_map<uint64_t, ScaleFactors> scale_cache;

    ~CutlassFP8Cache() {
        // Cleanup device workspace
        if (device_workspace) cudaFree(device_workspace);

        // Cleanup all cached scale factors
        for (auto& entry : scale_cache) {
            cudaFree(entry.second.d_SFA);
            cudaFree(entry.second.d_SFB);
            cudaFree(entry.second.d_SFD);
            cudaFree(entry.second.d_norm_constant);
            cudaFree(entry.second.d_C);
        }
    }
};

// Global cache (thread-safe)
static CutlassFP8Cache g_cache;
static std::mutex g_cache_mutex;

// Helper to compute cache key from M, N, K
static inline uint64_t compute_cache_key(int M, int N, int K) {
    return ((uint64_t)M << 32) | ((uint64_t)N << 16) | (uint64_t)K;
}

extern "C" {

/// Initialize CUTLASS FP8 operation (call once at startup)
/// Returns 0 on success, error code on failure
int cutlass_fp8_gemm_init() {
    std::lock_guard<std::mutex> lock(g_cache_mutex);

    if (g_cache.operation) {
        // Already initialized
        return 0;
    }

    // Get CUTLASS singleton
    Singleton const& singleton = Singleton::get();

    // Search for FP8 E4M3 block-scaled operation
    for (auto& kv : singleton.operation_table.block_scaled_gemm_operations) {
        BlockScaledGemmFunctionalKey const& key = kv.first;

        if (key.provider == Provider::kCUTLASS &&
            key.element_A == NumericTypeID::kFE4M3 &&
            key.element_B == NumericTypeID::kFE4M3 &&
            key.element_D == NumericTypeID::kFE5M2) {

            auto& op_map = kv.second;
            if (!op_map.empty()) {
                auto& first_entry = *op_map.begin();
                if (!first_entry.second.empty()) {
                    g_cache.operation = first_entry.second.front();
                    return 0;
                }
            }
        }
    }

    return -1;  // No operation found
}

/// Get or create scale factors for given matrix size
static CutlassFP8Cache::ScaleFactors* get_or_create_scale_factors(int M, int N, int K) {
    uint64_t key = compute_cache_key(M, N, K);

    auto it = g_cache.scale_cache.find(key);
    if (it != g_cache.scale_cache.end()) {
        // Cache hit!
        return &it->second;
    }

    // Cache miss - allocate new scale factors
    CutlassFP8Cache::ScaleFactors sf;
    sf.M = M;
    sf.N = N;
    sf.K = K;

    // Calculate scale factor dimensions
    int sfa_m = ((M + 127) / 128) * 128;
    int sfb_n = ((N + 127) / 128) * 128;
    int sfa_sfb_k = ((((K + 32 - 1) / 32) + 3) / 4) * 4;
    int sfd_m = ((M + 127) / 128) * 128;
    int sfd_n = ((N + 127) / 128) * 128;

    // Allocate scale factors
    cudaMalloc(&sf.d_SFA, sfa_m * sfa_sfb_k * sizeof(__nv_fp8_e5m2));
    cudaMalloc(&sf.d_SFB, sfb_n * sfa_sfb_k * sizeof(__nv_fp8_e5m2));
    cudaMalloc(&sf.d_SFD, sfd_m * sfd_n * sizeof(__nv_fp8_e5m2));
    cudaMalloc(&sf.d_norm_constant, sizeof(float));
    cudaMalloc(&sf.d_C, static_cast<size_t>(M) * N * sizeof(uint16_t));

    // Initialize to identity scales (0x38 = 1.0 in FP8 E5M2)
    uint8_t scale_one = 0x38;
    cudaMemset(sf.d_SFA, scale_one, sfa_m * sfa_sfb_k);
    cudaMemset(sf.d_SFB, scale_one, sfb_n * sfa_sfb_k);
    cudaMemset(sf.d_SFD, scale_one, sfd_m * sfd_n);

    float norm_val = 1.0f;
    cudaMemcpy(sf.d_norm_constant, &norm_val, sizeof(float), cudaMemcpyHostToDevice);

    // Insert into cache
    g_cache.scale_cache[key] = sf;
    return &g_cache.scale_cache[key];
}

/// Fast CUTLASS FP8 GEMM using cached resources (ZERO malloc overhead!)
/// Call cutlass_fp8_gemm_init() once before using this function
int cutlass_fp8_gemm_cached(
    const void* A,
    const void* B,
    void* D,
    int M,
    int N,
    int K,
    float alpha,
    float beta,
    cudaStream_t stream
) {
    std::lock_guard<std::mutex> lock(g_cache_mutex);

    // Check if initialized
    if (!g_cache.operation) {
        return -1;  // Not initialized
    }

    // Get or create scale factors for this size
    auto* sf = get_or_create_scale_factors(M, N, K);
    if (!sf) {
        return -2;  // Allocation failed
    }

    // Setup configuration
    GemmUniversalConfiguration config;
    config.mode = GemmUniversalMode::kGemm;
    config.problem_size = {M, N, K};
    config.batch_count = 1;
    config.lda = K;
    config.ldb = N;
    config.ldc = N;
    config.ldd = N;

    // Setup arguments
    BlockScaledGemmArguments args;
    args.problem_size = {M, N, K};
    args.batch_count = 1;
    args.lda = K;
    args.ldb = N;
    args.ldc = N;
    args.ldd = N;
    args.A = const_cast<void*>(A);
    args.B = const_cast<void*>(B);
    args.C = sf->d_C;
    args.D = D;
    args.SFA = sf->d_SFA;
    args.SFB = sf->d_SFB;
    args.SFD = sf->d_SFD;
    args.norm_constant = sf->d_norm_constant;
    args.alpha = &alpha;
    args.beta = &beta;
    args.pointer_mode = ScalarPointerMode::kHost;

    // Allocate workspace if needed (cached)
    uint64_t host_workspace_size = g_cache.operation->get_host_workspace_size(&config);
    uint64_t device_workspace_size = g_cache.operation->get_device_workspace_size(&config, &args);

    if (g_cache.host_workspace.size() < host_workspace_size) {
        g_cache.host_workspace.resize(host_workspace_size);
    }

    if (device_workspace_size > g_cache.device_workspace_size) {
        if (g_cache.device_workspace) cudaFree(g_cache.device_workspace);
        cudaMalloc(&g_cache.device_workspace, device_workspace_size);
        g_cache.device_workspace_size = device_workspace_size;
    }

    // Initialize operation (cached operation pointer)
    cutlass::Status status = g_cache.operation->initialize(
        &config, g_cache.host_workspace.data(), g_cache.device_workspace);

    if (status != cutlass::Status::kSuccess) {
        return -3;
    }

    // Run operation (this is the ONLY hot path!)
    status = g_cache.operation->run(&args, g_cache.host_workspace.data(), g_cache.device_workspace, stream);

    if (status != cutlass::Status::kSuccess) {
        return -4;
    }

    return 0;
}

/// Cleanup all cached resources (call at shutdown)
void cutlass_fp8_gemm_cleanup() {
    std::lock_guard<std::mutex> lock(g_cache_mutex);

    // Clear operation
    g_cache.operation = nullptr;

    // Clear workspace
    g_cache.host_workspace.clear();
    if (g_cache.device_workspace) {
        cudaFree(g_cache.device_workspace);
        g_cache.device_workspace = nullptr;
    }
    g_cache.device_workspace_size = 0;

    // Clear scale cache (destructor will free GPU memory)
    g_cache.scale_cache.clear();
}

} // extern "C"
