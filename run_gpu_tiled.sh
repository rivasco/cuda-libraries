#!/bin/bash

# Compile the tiled CUDA program
nvcc matrix_gpu_tiled.cu -o matrix_gpu_tiled

# Check if compilation was successful
if [ $? -ne 0 ]; then
    echo "CUDA compilation failed."
    exit 1
fi

# Run for different matrix sizes
echo "Running GPU Tiled matrix multiplication for N = 512, 1024, 2048"
./matrix_gpu_tiled 512
./matrix_gpu_tiled 1024
./matrix_gpu_tiled 2048
