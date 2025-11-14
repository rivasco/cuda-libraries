#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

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

int main(int argc, char **argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 1024 * 1024;
    size_t size = N * sizeof(float);
    float *h_data = (float *)malloc(size);
    for (int i = 0; i < N; i++) {
        h_data[i] = (rand() % 100) / 100.0f;
    }

    const int threads_per_block = 256;
    int num_blocks = (N + threads_per_block - 1) / threads_per_block;

    float *d_data, *d_partial_sums;
    cudaMalloc((void**)&d_data, size);
    cudaMalloc((void**)&d_partial_sums, num_blocks * sizeof(float));
    cudaMemcpy(d_data, h_data, size, cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    sum_reduction_gpu_kernel<<<num_blocks, threads_per_block, threads_per_block * sizeof(float)>>>(d_data, d_partial_sums, N);
    if (num_blocks > 1) {
        int final_num_blocks = (num_blocks + threads_per_block - 1) / threads_per_block;
        float* d_final_sum;
        cudaMalloc((void**)&d_final_sum, final_num_blocks * sizeof(float));
        sum_reduction_gpu_kernel<<<final_num_blocks, threads_per_block, threads_per_block * sizeof(float)>>>(d_partial_sums, d_final_sum, num_blocks);
        cudaMemcpy(d_partial_sums, d_final_sum, sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_final_sum);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("Standalone CUDA execution time (N=%d): %f seconds\n", N, milliseconds / 1000.0f);

    float final_sum;
    cudaMemcpy(&final_sum, d_partial_sums, sizeof(float), cudaMemcpyDeviceToHost);
    
    volatile float dummy = final_sum; // Prevent optimization
    (void)dummy;

    free(h_data);
    cudaFree(d_data);
    cudaFree(d_partial_sums);
    return 0;
}
