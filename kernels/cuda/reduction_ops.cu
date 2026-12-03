#include <cuda_runtime.h>
#include <cuda_fp16.h>

// Error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            return -1; \
        } \
    } while(0)

// ========== Sum Reduction (full tensor) ==========
template<typename T>
__global__ void sum_reduction_kernel(const T* input, T* output, int64_t n) {
    extern __shared__ char shared_mem[];
    T* sdata = reinterpret_cast<T*>(shared_mem);

    int tid = threadIdx.x;
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    T sum = (idx < n) ? input[idx] : static_cast<T>(0);

    // Grid-stride loop to handle large inputs
    for (int64_t i = idx + gridDim.x * blockDim.x; i < n; i += gridDim.x * blockDim.x) {
        sum += input[i];
    }

    sdata[tid] = sum;
    __syncthreads();

    // Reduce within block
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write block result
    if (tid == 0) {
        atomicAdd(output, sdata[0]);
    }
}

// Scale kernel
__global__ void scale_kernel_f32(float* data, float scale) {
    *data = (*data) * scale;
}

// Broadcast scalar kernel
__global__ void broadcast_scalar_kernel_f32(
    const float* scalar,
    float* output,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = *scalar;
    }
}

// Broadcast scaled scalar kernel
__global__ void broadcast_scaled_scalar_kernel_f32(
    const float* scalar,
    float scale,
    float* output,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = (*scalar) * scale;
    }
}

extern "C" {

int cuda_sum_f32(
    const float* input,
    float* output,
    int64_t n,
    void* stream
) {
    // Initialize output to zero
    cudaMemsetAsync(output, 0, sizeof(float), (cudaStream_t)stream);

    dim3 block(256);
    dim3 grid(min((n + block.x - 1) / block.x, (int64_t)1024));  // Limit grid size

    size_t shared_mem_size = block.x * sizeof(float);

    sum_reduction_kernel<<<grid, block, shared_mem_size, (cudaStream_t)stream>>>(
        input, output, n
    );
    CUDA_CHECK(cudaGetLastError());

    return 0;
}

int cuda_mean_f32(
    const float* input,
    float* output,
    int64_t n,
    void* stream
) {
    // First compute sum
    int result = cuda_sum_f32(input, output, n, stream);
    if (result != 0) return result;

    // Then scale by 1/n
    float scale = 1.0f / (float)n;
    scale_kernel_f32<<<1, 1, 0, (cudaStream_t)stream>>>(output, scale);
    CUDA_CHECK(cudaGetLastError());

    return 0;
}

int cuda_broadcast_scalar_f32(
    const float* scalar,
    float* output,
    int64_t n,
    void* stream
) {
    dim3 block(256);
    dim3 grid((n + block.x - 1) / block.x);

    broadcast_scalar_kernel_f32<<<grid, block, 0, (cudaStream_t)stream>>>(
        scalar, output, n
    );
    CUDA_CHECK(cudaGetLastError());

    return 0;
}

int cuda_broadcast_scaled_scalar_f32(
    const float* scalar,
    float scale,
    float* output,
    int64_t n,
    void* stream
) {
    dim3 block(256);
    dim3 grid((n + block.x - 1) / block.x);

    broadcast_scaled_scalar_kernel_f32<<<grid, block, 0, (cudaStream_t)stream>>>(
        scalar, scale, output, n
    );
    CUDA_CHECK(cudaGetLastError());

    return 0;
}

} // extern "C"
