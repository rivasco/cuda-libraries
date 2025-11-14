#!/bin/bash

# Compile the cuBLAS program, linking the cuBLAS library
nvcc matrix_gpu_cublas.cu -o matrix_gpu_cublas -lcublas

# Check if compilation was successful
if [ $? -ne 0 ]; then
    echo "CUDA compilation failed."
    exit 1
fi

# Run for different matrix sizes
echo "Running cuBLAS matrix multiplication for N = 512, 1024, 2048"
./matrix_gpu_cublas 512
./matrix_gpu_cublas 1024
./matrix_gpu_cublas 2048
