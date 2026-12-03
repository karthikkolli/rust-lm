#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>

// Error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            return -1; \
        } \
    } while(0)

// ========== ReLU Forward ==========
__global__ void relu_forward_kernel_f32(const float* input, float* output, int64_t n) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = fmaxf(0.0f, input[idx]);
    }
}

extern "C" {

int cuda_relu_forward_f32(
    const float* input,
    float* output,
    int64_t n,
    void* stream
) {
    dim3 block(256);
    dim3 grid((n + block.x - 1) / block.x);

    relu_forward_kernel_f32<<<grid, block, 0, (cudaStream_t)stream>>>(input, output, n);
    CUDA_CHECK(cudaGetLastError());

    return 0;
}

// ========== ReLU Backward ==========
__global__ void relu_backward_kernel_f32(
    const float* grad_output,
    const float* input,
    float* grad_input,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        grad_input[idx] = (input[idx] > 0.0f) ? grad_output[idx] : 0.0f;
    }
}

int cuda_relu_backward_f32(
    const float* grad_output,
    const float* input,
    float* grad_input,
    int64_t n,
    void* stream
) {
    dim3 block(256);
    dim3 grid((n + block.x - 1) / block.x);

    relu_backward_kernel_f32<<<grid, block, 0, (cudaStream_t)stream>>>(
        grad_output, input, grad_input, n
    );
    CUDA_CHECK(cudaGetLastError());

    return 0;
}

// ========== GELU Forward ==========
__global__ void gelu_forward_kernel_f32(const float* input, float* output, int64_t n) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = input[idx];
        const float SQRT_2_OVER_PI = 0.7978845608f;
        const float COEF = 0.044715f;

        float x_cubed = x * x * x;
        float z = SQRT_2_OVER_PI * (x + COEF * x_cubed);
        float tanh_z = tanhf(z);

        output[idx] = 0.5f * x * (1.0f + tanh_z);
    }
}

int cuda_gelu_forward_f32(
    const float* input,
    float* output,
    int64_t n,
    void* stream
) {
    dim3 block(256);
    dim3 grid((n + block.x - 1) / block.x);

    gelu_forward_kernel_f32<<<grid, block, 0, (cudaStream_t)stream>>>(input, output, n);
    CUDA_CHECK(cudaGetLastError());

    return 0;
}

// ========== GELU Backward ==========
__global__ void gelu_backward_kernel_f32(
    const float* grad_output,
    const float* input,
    float* grad_input,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = input[idx];
        const float SQRT_2_OVER_PI = 0.7978845608f;
        const float COEF = 0.044715f;

        float x_squared = x * x;
        float x_cubed = x * x_squared;

        float z = SQRT_2_OVER_PI * (x + COEF * x_cubed);
        float tanh_z = tanhf(z);
        float sech2_z = 1.0f - tanh_z * tanh_z;
        float dz_dx = SQRT_2_OVER_PI * (1.0f + 3.0f * COEF * x_squared);

        float derivative = 0.5f * (1.0f + tanh_z) + 0.5f * x * sech2_z * dz_dx;
        grad_input[idx] = grad_output[idx] * derivative;
    }
}

int cuda_gelu_backward_f32(
    const float* grad_output,
    const float* input,
    float* grad_input,
    int64_t n,
    void* stream
) {
    dim3 block(256);
    dim3 grid((n + block.x - 1) / block.x);

    gelu_backward_kernel_f32<<<grid, block, 0, (cudaStream_t)stream>>>(
        grad_output, input, grad_input, n
    );
    CUDA_CHECK(cudaGetLastError());

    return 0;
}

// ========== SiLU/Swish Forward ==========
__global__ void silu_forward_kernel_f32(const float* input, float* output, int64_t n) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = input[idx];
        float sigmoid = 1.0f / (1.0f + expf(-x));
        output[idx] = x * sigmoid;
    }
}

int cuda_silu_forward_f32(
    const float* input,
    float* output,
    int64_t n,
    void* stream
) {
    dim3 block(256);
    dim3 grid((n + block.x - 1) / block.x);

    silu_forward_kernel_f32<<<grid, block, 0, (cudaStream_t)stream>>>(input, output, n);
    CUDA_CHECK(cudaGetLastError());

    return 0;
}

// ========== SiLU/Swish Backward ==========
__global__ void silu_backward_kernel_f32(
    const float* grad_output,
    const float* input,
    float* grad_input,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = input[idx];
        float sigmoid = 1.0f / (1.0f + expf(-x));
        float derivative = sigmoid * (1.0f + x * (1.0f - sigmoid));
        grad_input[idx] = grad_output[idx] * derivative;
    }
}

int cuda_silu_backward_f32(
    const float* grad_output,
    const float* input,
    float* grad_input,
    int64_t n,
    void* stream
) {
    dim3 block(256);
    dim3 grid((n + block.x - 1) / block.x);

    silu_backward_kernel_f32<<<grid, block, 0, (cudaStream_t)stream>>>(
        grad_output, input, grad_input, n
    );
    CUDA_CHECK(cudaGetLastError());

    return 0;
}

} // extern "C"
