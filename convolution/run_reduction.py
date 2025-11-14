import ctypes
import numpy as np
import time
import os

# --- Main Execution ---
if __name__ == "__main__":
    # --- Compile all necessary files ---
    print("Compiling libraries and executables...")
    os.system("chmod +x compile_conv_lib.sh && ./compile_conv_lib.sh")
    os.system("gcc -O2 reduction_cpu_standalone.c -o reduction_cpu_standalone")
    os.system("nvcc reduction_gpu_standalone.cu -o reduction_gpu_standalone")
    print("Compilation complete.")
    print("-" * 30)

    # --- Load Shared Library ---
    lib = ctypes.cdll.LoadLibrary("./libconvolution.so")

    # --- Define Argument Types ---
    lib.cpu_sum_reduction.argtypes = [np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"), ctypes.c_int]
    lib.cpu_sum_reduction.restype = ctypes.c_float
    lib.gpu_sum_reduction.argtypes = [np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"), ctypes.c_int]
    lib.gpu_sum_reduction.restype = ctypes.c_float

    # --- WARM-UP CALL ---
    print("Performing GPU warm-up for reduction...")
    dummy_data = np.zeros(128, dtype=np.float32)
    lib.gpu_sum_reduction(dummy_data, 128)
    print("Warm-up complete.")
    print("-" * 30)

    # --- Test Parameters ---
    N = 1024 * 1024 * 16 # 16 million elements

    # --- Prepare Data ---
    print(f"Preparing data for N = {N}...")
    data = np.random.rand(N).astype(np.float32)
    print("Data prepared.")
    print("-" * 30)

    # --- Run Python-to-C (CPU) Test ---
    start_time = time.time()
    cpu_sum = lib.cpu_sum_reduction(data, N)
    end_time = time.time()
    print(f"Python -> C (CPU) execution time: {end_time - start_time:.6f} seconds")
    print(f"Result: {cpu_sum}")
    print("-" * 30)

    # --- Run Python-to-CUDA Test ---
    start_time = time.time()
    gpu_sum = lib.gpu_sum_reduction(data, N)
    end_time = time.time()
    print(f"Python -> CUDA execution time: {end_time - start_time:.6f} seconds")
    print(f"Result: {gpu_sum}")
    print("-" * 30)

    # --- Run Standalone Executables for Comparison ---
    print("Running standalone executables for comparison...")
    os.system(f"./reduction_cpu_standalone {N}")
    os.system(f"./reduction_gpu_standalone {N}")
