#!/bin/bash

# Compile the CUDA code into a shared library
nvcc -Xcompiler -fPIC -shared convolution_lib.cu -o libconvolution.so

# Check if compilation was successful
if [ $? -ne 0 ]; then
    echo "Shared library compilation failed."
    exit 1
else
    echo "Successfully created libconvolution.so"
fi
