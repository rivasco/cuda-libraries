#!/bin/bash

# Compile the C program with optimizations
gcc matrix_cpu.c -o matrix_cpu -O2

# Check if compilation was successful
if [ $? -ne 0 ]; then
    echo "Compilation failed."
    exit 1
fi

# Run for different matrix sizes
echo "Running CPU matrix multiplication for N = 512, 1024, 2048"
./matrix_cpu 512
./matrix_cpu 1024
./matrix_cpu 2048
