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

// ========== Element-wise Addition ==========
template<typename T>
__global__ void elementwise_add_kernel(const T* a, const T* b, T* out, int64_t n) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

// ========== Element-wise Subtraction ==========
template<typename T>
__global__ void elementwise_sub_kernel(const T* a, const T* b, T* out, int64_t n) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] - b[idx];
    }
}

// ========== Element-wise Multiplication ==========
template<typename T>
__global__ void elementwise_mul_kernel(const T* a, const T* b, T* out, int64_t n) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] * b[idx];
    }
}

// ========== Element-wise Division ==========
template<typename T>
__global__ void elementwise_div_kernel(const T* a, const T* b, T* out, int64_t n) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] / b[idx];
    }
}

// ========== Greater-than Comparison ==========
template<typename T>
__global__ void elementwise_gt_kernel(const T* a, const T* b, float* out, int64_t n) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = (a[idx] > b[idx]) ? 1.0f : 0.0f;
    }
}

// ========== Scalar Fill ==========
template<typename T>
__global__ void scalar_fill_kernel(T* out, T value, int64_t n) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = value;
    }
}

extern "C" {

int cuda_elementwise_add_f32(
    const float* a,
    const float* b,
    float* out,
    int64_t n,
    void* stream
) {
    dim3 block(256);
    dim3 grid((n + block.x - 1) / block.x);

    elementwise_add_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(a, b, out, n);
    CUDA_CHECK(cudaGetLastError());

    return 0;
}

int cuda_elementwise_add_f16(
    const void* a,
    const void* b,
    void* out,
    int64_t n,
    void* stream
) {
    dim3 block(256);
    dim3 grid((n + block.x - 1) / block.x);

    elementwise_add_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __half*)a, (const __half*)b, (__half*)out, n
    );
    CUDA_CHECK(cudaGetLastError());

    return 0;
}

int cuda_elementwise_sub_f32(
    const float* a,
    const float* b,
    float* out,
    int64_t n,
    void* stream
) {
    dim3 block(256);
    dim3 grid((n + block.x - 1) / block.x);

    elementwise_sub_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(a, b, out, n);
    CUDA_CHECK(cudaGetLastError());

    return 0;
}

int cuda_elementwise_sub_f16(
    const void* a,
    const void* b,
    void* out,
    int64_t n,
    void* stream
) {
    dim3 block(256);
    dim3 grid((n + block.x - 1) / block.x);

    elementwise_sub_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __half*)a, (const __half*)b, (__half*)out, n
    );
    CUDA_CHECK(cudaGetLastError());

    return 0;
}

int cuda_elementwise_mul_f32(
    const float* a,
    const float* b,
    float* out,
    int64_t n,
    void* stream
) {
    dim3 block(256);
    dim3 grid((n + block.x - 1) / block.x);

    elementwise_mul_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(a, b, out, n);
    CUDA_CHECK(cudaGetLastError());

    return 0;
}

int cuda_elementwise_mul_f16(
    const void* a,
    const void* b,
    void* out,
    int64_t n,
    void* stream
) {
    dim3 block(256);
    dim3 grid((n + block.x - 1) / block.x);

    elementwise_mul_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __half*)a, (const __half*)b, (__half*)out, n
    );
    CUDA_CHECK(cudaGetLastError());

    return 0;
}

int cuda_elementwise_div_f32(
    const float* a,
    const float* b,
    float* out,
    int64_t n,
    void* stream
) {
    dim3 block(256);
    dim3 grid((n + block.x - 1) / block.x);

    elementwise_div_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(a, b, out, n);
    CUDA_CHECK(cudaGetLastError());

    return 0;
}

int cuda_elementwise_div_f16(
    const void* a,
    const void* b,
    void* out,
    int64_t n,
    void* stream
) {
    dim3 block(256);
    dim3 grid((n + block.x - 1) / block.x);

    elementwise_div_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __half*)a, (const __half*)b, (__half*)out, n
    );
    CUDA_CHECK(cudaGetLastError());

    return 0;
}

int cuda_elementwise_gt_f32(
    const float* a,
    const float* b,
    float* out,
    int64_t n,
    void* stream
) {
    dim3 block(256);
    dim3 grid((n + block.x - 1) / block.x);

    elementwise_gt_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(a, b, out, n);
    CUDA_CHECK(cudaGetLastError());

    return 0;
}

int cuda_scalar_fill_f32(
    float* out,
    float value,
    int64_t n,
    void* stream
) {
    dim3 block(256);
    dim3 grid((n + block.x - 1) / block.x);

    scalar_fill_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(out, value, n);
    CUDA_CHECK(cudaGetLastError());

    return 0;
}

} // extern "C"
