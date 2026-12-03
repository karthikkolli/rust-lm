#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/device_ptr.h>
#include <thrust/transform.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/execution_policy.h>
#include <stdint.h>

extern "C" {

// ============================================================================
// TopK using CUB DeviceRadixSort
// ============================================================================

// TopK for 1D tensors (simplest case)
// This sorts the entire array and returns the top k elements
// For larger tensors, we'll need to handle slicing along dimensions
int cuda_topk_f32_1d(
    const float* input,      // Input values
    float* values_output,    // Output top-k values
    int64_t* indices_output, // Output top-k indices
    int64_t n,               // Total number of elements
    int64_t k,               // Number of top elements to select
    bool largest,            // If true, select largest; if false, select smallest
    bool sorted,             // If true, output is sorted
    void* stream
) {
    cudaStream_t cuda_stream = (cudaStream_t)stream;

    // Create key-value pairs (value, index)
    float* d_keys_in;
    float* d_keys_out;
    int64_t* d_values_in;
    int64_t* d_values_out;

    // Allocate temporary storage
    cudaMallocAsync(&d_keys_in, n * sizeof(float), cuda_stream);
    cudaMallocAsync(&d_keys_out, n * sizeof(float), cuda_stream);
    cudaMallocAsync(&d_values_in, n * sizeof(int64_t), cuda_stream);
    cudaMallocAsync(&d_values_out, n * sizeof(int64_t), cuda_stream);

    // Copy input keys and create indices
    cudaMemcpyAsync(d_keys_in, input, n * sizeof(float), cudaMemcpyDeviceToDevice, cuda_stream);

    // Initialize indices [0, 1, 2, ..., n-1]
    auto counting = [] __device__ (int64_t i) { return i; };
    thrust::transform(
        thrust::cuda::par.on(cuda_stream),
        thrust::counting_iterator<int64_t>(0),
        thrust::counting_iterator<int64_t>(n),
        d_values_in,
        counting
    );

    // Determine temporary storage requirements
    void* d_temp_storage = nullptr;
    size_t temp_storage_bytes = 0;

    if (largest) {
        // Sort descending (largest first)
        cub::DeviceRadixSort::SortPairsDescending(
            d_temp_storage, temp_storage_bytes,
            d_keys_in, d_keys_out,
            d_values_in, d_values_out,
            n, 0, sizeof(float) * 8, cuda_stream
        );
    } else {
        // Sort ascending (smallest first)
        cub::DeviceRadixSort::SortPairs(
            d_temp_storage, temp_storage_bytes,
            d_keys_in, d_keys_out,
            d_values_in, d_values_out,
            n, 0, sizeof(float) * 8, cuda_stream
        );
    }

    // Allocate temporary storage
    cudaMallocAsync(&d_temp_storage, temp_storage_bytes, cuda_stream);

    // Perform actual sort
    if (largest) {
        cub::DeviceRadixSort::SortPairsDescending(
            d_temp_storage, temp_storage_bytes,
            d_keys_in, d_keys_out,
            d_values_in, d_values_out,
            n, 0, sizeof(float) * 8, cuda_stream
        );
    } else {
        cub::DeviceRadixSort::SortPairs(
            d_temp_storage, temp_storage_bytes,
            d_keys_in, d_keys_out,
            d_values_in, d_values_out,
            n, 0, sizeof(float) * 8, cuda_stream
        );
    }

    // Copy the top k elements to output
    cudaMemcpyAsync(values_output, d_keys_out, k * sizeof(float), cudaMemcpyDeviceToDevice, cuda_stream);
    cudaMemcpyAsync(indices_output, d_values_out, k * sizeof(int64_t), cudaMemcpyDeviceToDevice, cuda_stream);

    // Free temporary storage
    cudaFreeAsync(d_keys_in, cuda_stream);
    cudaFreeAsync(d_keys_out, cuda_stream);
    cudaFreeAsync(d_values_in, cuda_stream);
    cudaFreeAsync(d_values_out, cuda_stream);
    cudaFreeAsync(d_temp_storage, cuda_stream);

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // extern "C"
