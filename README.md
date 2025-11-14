# cuda-libraries

A collection of CUDA programs and examples demonstrating various GPU programming techniques with the NVIDIA CUDA Toolkit.

## Contents

This repository contains examples for different CUDA applications.

### Matrix Multiplication

This example demonstrates a simple matrix multiplication program implemented in CUDA.

- `matrix_gpu.cu`: The CUDA source code for matrix multiplication.
- `run_gpu.sh`: A script to compile and run the example.

#### Prerequisites

- A CUDA-enabled NVIDIA GPU.
- NVIDIA CUDA Toolkit (which includes `nvcc`, the CUDA compiler).

#### Usage

To run the matrix multiplication example:

1.  **Make the script executable:**

    ```bash
    chmod +x run_gpu.sh
    ```

2.  **Run the script:**
    ```bash
    ./run_gpu.sh
    ```

The script compiles `matrix_gpu.cu` and runs the resulting executable with matrix sizes of 512, 1024, and 2048, reporting the execution time for each.

### Convolution

This example demonstrates a 2D convolution operation implemented in CUDA.

-   `convolution.cu`: The CUDA source code for convolution.
-   `run_convolution.sh`: A script to compile and run the example.

#### Prerequisites

-   A CUDA-enabled NVIDIA GPU.
-   NVIDIA CUDA Toolkit (which includes `nvcc`, the CUDA compiler).

#### Usage

To run the convolution example:

1.  **Make the script executable:**
    ```bash
    chmod +x run_convolution.sh
    ```

2.  **Run the script:**
    ```bash
    ./run_convolution.sh
    ```
