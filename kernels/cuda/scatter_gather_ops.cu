#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

extern "C" {

// ============================================================================
// Masked Fill Kernel
// ============================================================================

__global__ void masked_fill_f32_kernel(
    const float* input,
    const float* mask,
    float* output,
    float fill_value,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Fill if mask is non-zero
        output[idx] = (fabsf(mask[idx]) > 1e-7f) ? fill_value : input[idx];
    }
}

int cuda_masked_fill_f32(
    const float* input,
    const float* mask,
    float* output,
    float fill_value,
    int64_t n,
    void* stream
) {
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;

    masked_fill_f32_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        input, mask, output, fill_value, n
    );

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ============================================================================
// Where Equal Kernel
// ============================================================================

__global__ void where_eq_f32_count_kernel(
    const float* input,
    float value,
    int* count,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        if (fabsf(input[idx] - value) < 1e-7f) {
            atomicAdd(count, 1);
        }
    }
}

__global__ void where_eq_f32_gather_kernel(
    const float* input,
    float value,
    float* indices,
    int* write_pos,
    int64_t n
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        if (fabsf(input[idx] - value) < 1e-7f) {
            int pos = atomicAdd(write_pos, 1);
            indices[pos] = static_cast<float>(idx);
        }
    }
}

// Two-pass where_eq: count then gather
int cuda_where_eq_f32(
    const float* input,
    float value,
    float* output,
    int* output_count,
    int64_t n,
    void* stream
) {
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    cudaStream_t cuda_stream = (cudaStream_t)stream;

    // First pass: count matches
    int* d_count;
    cudaMallocAsync(&d_count, sizeof(int), cuda_stream);
    cudaMemsetAsync(d_count, 0, sizeof(int), cuda_stream);

    where_eq_f32_count_kernel<<<blocks, threads, 0, cuda_stream>>>(
        input, value, d_count, n
    );

    // Copy count to host
    cudaMemcpyAsync(output_count, d_count, sizeof(int),
                    cudaMemcpyDeviceToHost, cuda_stream);
    cudaStreamSynchronize(cuda_stream);

    // Second pass: gather indices
    int* d_write_pos;
    cudaMallocAsync(&d_write_pos, sizeof(int), cuda_stream);
    cudaMemsetAsync(d_write_pos, 0, sizeof(int), cuda_stream);

    where_eq_f32_gather_kernel<<<blocks, threads, 0, cuda_stream>>>(
        input, value, output, d_write_pos, n
    );

    cudaFreeAsync(d_count, cuda_stream);
    cudaFreeAsync(d_write_pos, cuda_stream);

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ============================================================================
// Gather Kernel
// ============================================================================

__global__ void gather_f32_kernel(
    const float* input,
    const float* indices,
    float* output,
    int64_t* input_shape,
    int64_t* input_strides,
    int64_t* output_shape,
    int64_t* output_strides,
    int gather_dim,
    int rank,
    int64_t output_numel
) {
    int64_t output_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (output_idx < output_numel) {
        // Convert linear index to coordinates in output tensor
        int64_t coords[8];  // Max 8 dims
        int64_t remaining = output_idx;
        for (int i = 0; i < rank; i++) {
            coords[i] = remaining / output_strides[i];
            remaining %= output_strides[i];
        }

        // Get index value at gather_dim
        int64_t idx_linear = 0;
        for (int i = 0; i < rank; i++) {
            idx_linear += coords[i] * output_strides[i];
        }
        int64_t gather_idx = static_cast<int64_t>(indices[idx_linear]);

        // Replace coordinate at gather_dim
        coords[gather_dim] = gather_idx;

        // Convert to linear index in input
        int64_t input_linear = 0;
        for (int i = 0; i < rank; i++) {
            input_linear += coords[i] * input_strides[i];
        }

        output[output_idx] = input[input_linear];
    }
}

int cuda_gather_f32(
    const float* input,
    const float* indices,
    float* output,
    const int64_t* input_shape,
    const int64_t* input_strides,
    const int64_t* output_shape,
    const int64_t* output_strides,
    int gather_dim,
    int rank,
    int64_t output_numel,
    void* stream
) {
    const int threads = 256;
    const int blocks = (output_numel + threads - 1) / threads;

    // Allocate device memory for shapes/strides
    int64_t *d_input_shape, *d_input_strides, *d_output_shape, *d_output_strides;
    cudaStream_t cuda_stream = (cudaStream_t)stream;

    cudaMallocAsync(&d_input_shape, rank * sizeof(int64_t), cuda_stream);
    cudaMallocAsync(&d_input_strides, rank * sizeof(int64_t), cuda_stream);
    cudaMallocAsync(&d_output_shape, rank * sizeof(int64_t), cuda_stream);
    cudaMallocAsync(&d_output_strides, rank * sizeof(int64_t), cuda_stream);

    cudaMemcpyAsync(d_input_shape, input_shape, rank * sizeof(int64_t),
                    cudaMemcpyHostToDevice, cuda_stream);
    cudaMemcpyAsync(d_input_strides, input_strides, rank * sizeof(int64_t),
                    cudaMemcpyHostToDevice, cuda_stream);
    cudaMemcpyAsync(d_output_shape, output_shape, rank * sizeof(int64_t),
                    cudaMemcpyHostToDevice, cuda_stream);
    cudaMemcpyAsync(d_output_strides, output_strides, rank * sizeof(int64_t),
                    cudaMemcpyHostToDevice, cuda_stream);

    gather_f32_kernel<<<blocks, threads, 0, cuda_stream>>>(
        input, indices, output,
        d_input_shape, d_input_strides,
        d_output_shape, d_output_strides,
        gather_dim, rank, output_numel
    );

    cudaFreeAsync(d_input_shape, cuda_stream);
    cudaFreeAsync(d_input_strides, cuda_stream);
    cudaFreeAsync(d_output_shape, cuda_stream);
    cudaFreeAsync(d_output_strides, cuda_stream);

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ============================================================================
// Index Select Kernel
// ============================================================================

__global__ void index_select_f32_kernel(
    const float* input,
    const float* indices,
    float* output,
    int64_t* input_shape,
    int64_t* input_strides,
    int64_t* output_shape,
    int64_t* output_strides,
    int select_dim,
    int rank,
    int64_t output_numel
) {
    int64_t output_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (output_idx < output_numel) {
        // Convert linear index to coordinates in output tensor
        int64_t coords[8];  // Max 8 dims
        int64_t remaining = output_idx;
        for (int i = 0; i < rank; i++) {
            coords[i] = remaining / output_strides[i];
            remaining %= output_strides[i];
        }

        // Get index from indices array
        int64_t idx_at_dim = coords[select_dim];
        int64_t select_idx = static_cast<int64_t>(indices[idx_at_dim]);

        // Replace coordinate at select_dim
        coords[select_dim] = select_idx;

        // Convert to linear index in input
        int64_t input_linear = 0;
        for (int i = 0; i < rank; i++) {
            input_linear += coords[i] * input_strides[i];
        }

        output[output_idx] = input[input_linear];
    }
}

int cuda_index_select_f32(
    const float* input,
    const float* indices,
    float* output,
    const int64_t* input_shape,
    const int64_t* input_strides,
    const int64_t* output_shape,
    const int64_t* output_strides,
    int select_dim,
    int rank,
    int64_t output_numel,
    void* stream
) {
    const int threads = 256;
    const int blocks = (output_numel + threads - 1) / threads;

    // Allocate device memory for shapes/strides
    int64_t *d_input_shape, *d_input_strides, *d_output_shape, *d_output_strides;
    cudaStream_t cuda_stream = (cudaStream_t)stream;

    cudaMallocAsync(&d_input_shape, rank * sizeof(int64_t), cuda_stream);
    cudaMallocAsync(&d_input_strides, rank * sizeof(int64_t), cuda_stream);
    cudaMallocAsync(&d_output_shape, rank * sizeof(int64_t), cuda_stream);
    cudaMallocAsync(&d_output_strides, rank * sizeof(int64_t), cuda_stream);

    cudaMemcpyAsync(d_input_shape, input_shape, rank * sizeof(int64_t),
                    cudaMemcpyHostToDevice, cuda_stream);
    cudaMemcpyAsync(d_input_strides, input_strides, rank * sizeof(int64_t),
                    cudaMemcpyHostToDevice, cuda_stream);
    cudaMemcpyAsync(d_output_shape, output_shape, rank * sizeof(int64_t),
                    cudaMemcpyHostToDevice, cuda_stream);
    cudaMemcpyAsync(d_output_strides, output_strides, rank * sizeof(int64_t),
                    cudaMemcpyHostToDevice, cuda_stream);

    index_select_f32_kernel<<<blocks, threads, 0, cuda_stream>>>(
        input, indices, output,
        d_input_shape, d_input_strides,
        d_output_shape, d_output_strides,
        select_dim, rank, output_numel
    );

    cudaFreeAsync(d_input_shape, cuda_stream);
    cudaFreeAsync(d_input_strides, cuda_stream);
    cudaFreeAsync(d_output_shape, cuda_stream);
    cudaFreeAsync(d_output_strides, cuda_stream);

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // extern "C"
