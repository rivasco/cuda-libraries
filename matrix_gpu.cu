#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// CUDA Kernel for Matrix Multiplication
__global__ void matrixMultiplyGPU(float *A, float *B, float *C, int N) {
    // Calculate the row and column index of the element to be computed by this thread
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Boundary check to ensure the thread is within the matrix dimensions
    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; k++) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

int main(int argc, char **argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 1024;
    size_t size = N * N * sizeof(float);
    
    // Allocate host memory
    float *h_A = (float *)malloc(size);
    float *h_B = (float *)malloc(size);
    float *h_C = (float *)malloc(size);

    // Initialize host matrices
    for (int i = 0; i < N * N; i++) {
        h_A[i] = rand() % 100 / 100.0f;
        h_B[i] = rand() % 100 / 100.0f;
    }

    // Allocate device memory
    float *d_A, *d_B, *d_C;
    cudaMalloc((void **)&d_A, size);
    cudaMalloc((void **)&d_B, size);
    cudaMalloc((void **)&d_C, size);

    // Copy data from host memory to device memory
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    // Define the dimensions of the grid of thread blocks and threads per block.
    dim3 threadsPerBlock(16, 16);
    // Calculate the number of blocks needed in each dimension.
    dim3 numBlocks((N + threadsPerBlock.x - 1) / threadsPerBlock.x, (N + threadsPerBlock.y - 1) / threadsPerBlock.y);

    // Create CUDA events for accurate timing of GPU execution
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Record a start event
    cudaEventRecord(start);
    // Launch the kernel on the GPU
    matrixMultiplyGPU<<<numBlocks, threadsPerBlock>>>(d_A, d_B, d_C, N);
    // Record a stop event
    cudaEventRecord(stop);
    // Wait for the stop event to complete
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    // Calculate the elapsed time between start and stop events
    cudaEventElapsedTime(&milliseconds, start, stop);

    printf("GPU execution time (N=%d): %f seconds\n", N, milliseconds / 1000.0f);

    // Copy the result matrix from device memory back to host memory
    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);

    // Use the result to prevent compiler optimization without printing
    volatile float dummy = 0.0f;
    if (N > 0) {
        dummy = h_C[0];
    }
    (void)dummy; // Suppress unused variable warning

    // Free all allocated memory on both host and device.
    free(h_A);
    free(h_B);
    free(h_C);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}
