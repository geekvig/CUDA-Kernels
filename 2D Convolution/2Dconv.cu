#include <cuda_runtime.h>
__constant__ float c_kernel[1024];

__global__ void convolution_2d_kernel(const float* input, float* output, int input_rows,
                      int input_cols, int kernel_rows, int kernel_cols, int output_rows, int output_cols) {
    
    // 1. Setup Dynamic Shared Memory
    // The size is determined at runtime in the host call
    extern __shared__ float s_input[];

    // Calculate the dimensions of the shared memory tile
    // It must cover the block dimensions PLUS the kernel "halo"
    int smem_width  = blockDim.x + kernel_cols - 1;
    int smem_height = blockDim.y + kernel_rows - 1;
    
    // Calculate global top-left index of the input region for this block
    int input_start_row = blockIdx.y * blockDim.y;
    int input_start_col = blockIdx.x * blockDim.x;

    // 2. Collaborative Loading
    // Flatten the 2D thread ID to a 1D ID to stride over the shared memory buffer
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int num_threads = blockDim.x * blockDim.y;
    int total_smem_elements = smem_width * smem_height;

    // Loop until all shared memory is filled
    // This allows the block to load a tile larger than the number of threads
    for (int i = tid; i < total_smem_elements; i += num_threads) {
        int smem_r = i / smem_width;
        int smem_c = i % smem_width;

        int global_r = input_start_row + smem_r;
        int global_c = input_start_col + smem_c;

        if (global_r < input_rows && global_c < input_cols) {
            s_input[i] = input[global_r * input_cols + global_c];
        } else {
            s_input[i] = 0.0f; // Zero padding for out-of-bounds
        }
    }

    // Wait for all threads to finish loading shared memory
    __syncthreads();

    // 3. Compute Convolution
    int output_row_idx = input_start_row + threadIdx.y;
    int output_col_idx = input_start_col + threadIdx.x;

    if (output_row_idx < output_rows && output_col_idx < output_cols) {
        float sum = 0.0f;
        
        for (int kr = 0; kr < kernel_rows; ++kr) {
            for (int kc = 0; kc < kernel_cols; ++kc) {
                // Read from Shared Memory instead of Global
                // Offset calculation: 
                // We offset by our thread index, plus the current kernel position
                int smem_idx = (threadIdx.y + kr) * smem_width + (threadIdx.x + kc);
                
                sum += s_input[smem_idx] * c_kernel[kr * kernel_cols + kc];
            }
        }
        output[output_row_idx * output_cols + output_col_idx] = sum;
    }
}

// input, kernel, output are device pointers
extern "C" void solve(const float* input, const float* kernel, float* output, int input_rows,
                      int input_cols, int kernel_rows, int kernel_cols) {

    cudaMemcpyToSymbol(c_kernel, kernel, kernel_rows * kernel_cols * sizeof(float));

    int output_rows = input_rows - kernel_rows + 1;
    int output_cols = input_cols - kernel_cols + 1;
    dim3 threads(32, 32);
    dim3 blocks((output_cols + threads.x - 1) / threads.x,
                (output_rows + threads.y - 1) / threads.y);

    // Calculate required shared memory size in bytes
    // (Tile Width + Kernel - 1) * (Tile Height + Kernel - 1) * sizeof(float)
    int smem_width = threads.x + kernel_cols - 1;
    int smem_height = threads.y + kernel_rows - 1;
    size_t shared_mem_size = smem_width * smem_height * sizeof(float);

    // Pass shared_mem_size as the 3rd argument to the triple chevrons
    convolution_2d_kernel<<<blocks, threads, shared_mem_size>>>(
        input, output,
        input_rows, input_cols,
        kernel_rows, kernel_cols,
        output_rows, output_cols
    );

    cudaDeviceSynchronize();
    }