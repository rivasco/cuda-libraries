#!/bin/bash

# Compile the CUDA code into a shared library
nvcc -Xcompiler -fPIC -shared matrix_lib.cu -o libmatrix.so

# Check if compilation was successful
if [ $? -ne 0 ]; then
    echo "Shared library compilation failed."
    exit 1
else
    echo "Successfully created libmatrix.so"
fi
