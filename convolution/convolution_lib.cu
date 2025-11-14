#include <cuda_runtime.h>
#include <stdio.h>

// CPU convolution function
void convolutionCPU(const float* image, const float* filter, float* output, int M, int N) {
    int output_dim = M - N + 1;
    for (int y = 0; y < output_dim; y++) {
        for (int x = 0; x < output_dim; x++) {
            float sum = 0.0f;
            for (int j = 0; j < N; j++) {
                for (int i = 0; i < N; i++) {
                    sum += image[(y + j) * M + (x + i)] * filter[j * N + i];
                }
            }
            output[y * output_dim + x] = sum;
        }
    }
}

// CUDA kernel for convolution
__global__ void convolutionGPU(const float* image, const float* filter, float* output, int M, int N) {
    int output_dim = M - N + 1;
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < output_dim && y < output_dim) {
        float sum = 0.0f;
        for (int j = 0; j < N; j++) {
            for (int i = 0; i < N; i++) {
                sum += image[(y + j) * M + (x + i)] * filter[j * N + i];
            }
        }
        output[y * output_dim + x] = sum;
    }
}

// Exposed C function for CPU convolution
extern "C" void cpu_convolution(float* h_image, float* h_filter, float* h_output, int M, int N) {
    convolutionCPU(h_image, h_filter, h_output, M, N);
}

// Exposed C function for GPU convolution
extern "C" void gpu_convolution(float* h_image, float* h_filter, float* h_output, int M, int N) {
    int output_dim = M - N + 1;
    size_t image_size = M * M * sizeof(float);
    size_t filter_size = N * N * sizeof(float);
    size_t output_size = output_dim * output_dim * sizeof(float);

    float *d_image, *d_filter, *d_output;
    cudaMalloc((void**)&d_image, image_size);
    cudaMalloc((void**)&d_filter, filter_size);
    cudaMalloc((void**)&d_output, output_size);

    cudaMemcpy(d_image, h_image, image_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_filter, h_filter, filter_size, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks((output_dim + threadsPerBlock.x - 1) / threadsPerBlock.x, (output_dim + threadsPerBlock.y - 1) / threadsPerBlock.y);

    convolutionGPU<<<numBlocks, threadsPerBlock>>>(d_image, d_filter, d_output, M, N);
    cudaDeviceSynchronize();

    cudaMemcpy(h_output, d_output, output_size, cudaMemcpyDeviceToHost);

    cudaFree(d_image);
    cudaFree(d_filter);
    cudaFree(d_output);
}

// Parallel Sum Reduction

// Naive CPU sum reduction for baseline
float sum_reduction_cpu_kernel(const float* data, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += data[i];
    }
    return sum;
}

// CUDA kernel for sum reduction using shared memory
__global__ void sum_reduction_gpu_kernel(const float* g_idata, float* g_odata, unsigned int n) {
    extern __shared__ float sdata[];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + tid;

    if (i < n) {
        sdata[tid] = g_idata[i];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        g_odata[blockIdx.x] = sdata[0];
    }
}

// Exposed C function for CPU sum reduction
extern "C" float cpu_sum_reduction(float* h_data, int size) {
    return sum_reduction_cpu_kernel(h_data, size);
}

// Exposed C function for GPU sum reduction
extern "C" float gpu_sum_reduction(float* h_data, int size) {
    const int threads_per_block = 256;
    int num_blocks = (size + threads_per_block - 1) / threads_per_block;

    float *d_data, *d_partial_sums;
    cudaMalloc((void**)&d_data, size * sizeof(float));
    cudaMalloc((void**)&d_partial_sums, num_blocks * sizeof(float));

    cudaMemcpy(d_data, h_data, size * sizeof(float), cudaMemcpyHostToDevice);

    sum_reduction_gpu_kernel<<<num_blocks, threads_per_block, threads_per_block * sizeof(float)>>>(d_data, d_partial_sums, size);
    
    // If more than one block, we need to sum the partial sums from each block
    if (num_blocks > 1) {
        // Create a temporary host array to hold partial sums
        float* h_partial_sums = (float*)malloc(num_blocks * sizeof(float));
        cudaMemcpy(h_partial_sums, d_partial_sums, num_blocks * sizeof(float), cudaMemcpyDeviceToHost);
        
        float total_sum = 0.0f;
        for(int i = 0; i < num_blocks; i++) {
            total_sum += h_partial_sums[i];
        }
        free(h_partial_sums);
        cudaFree(d_data);
        cudaFree(d_partial_sums);
        return total_sum;
    }

    float final_sum;
    cudaMemcpy(&final_sum, d_partial_sums, sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_data);
    cudaFree(d_partial_sums);

    return final_sum;
}
