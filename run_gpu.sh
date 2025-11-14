#!/bin/bash

# Compile the CUDA program
nvcc matrix_gpu.cu -o matrix_gpu

# Check if compilation was successful
if [ $? -ne 0 ]; then
    echo "CUDA compilation failed."
    exit 1
fi

# Run for different matrix sizes
echo "Running GPU matrix multiplication for N = 512, 1024, 2048"
./matrix_gpu 512
./matrix_gpu 1024
./matrix_gpu 2048

# Set executable permission
chmod +x run_gpu.sh
