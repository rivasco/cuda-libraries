from PIL import Image
import numpy as np
import ctypes
import time

def run_convolution_test(image_path, image_size, filter_name, filter_kernel, lib):
    # Load and prepare image
    image = Image.open(image_path).convert('L').resize((image_size, image_size)) # Resize image
    M = image.size[0]
    h_image = np.array(image).astype(np.float32)

    # Prepare filter
    N = filter_kernel.shape[0]
    h_filter = np.array(filter_kernel).astype(np.float32)

    # Output dimensions
    output_dim = M - N + 1
    h_output_cpu = np.zeros((output_dim, output_dim), dtype=np.float32)
    h_output_gpu = np.zeros((output_dim, output_dim), dtype=np.float32)

    # run CPU Convolution
    start_cpu = time.time()
    lib.cpu_convolution(h_image.ravel(), h_filter.ravel(), h_output_cpu.ravel(), M, N)
    end_cpu = time.time()
    cpu_time = end_cpu - start_cpu
    print(f"CPU: Image({M}x{M}), Filter({N}x{N}, {filter_name}) -> Time: {cpu_time:.6f}s")
    
    # Save CPU result
    output_image_cpu = Image.fromarray(np.clip(h_output_cpu, 0, 255).astype(np.uint8))
    output_image_cpu.save(f"result_{image_size}x{image_size}_{filter_name}_cpu.png")

    # run GPU Convolution
    start_gpu = time.time()
    lib.gpu_convolution(h_image.ravel(), h_filter.ravel(), h_output_gpu.ravel(), M, N)
    end_gpu = time.time()
    gpu_time = end_gpu - start_gpu
    print(f"GPU: Image({M}x{M}), Filter({N}x{N}, {filter_name}) -> Time: {gpu_time:.6f}s")

    # Save GPU result
    output_image_gpu = Image.fromarray(np.clip(h_output_gpu, 0, 255).astype(np.uint8))
    output_image_gpu.save(f"result_{image_size}x{image_size}_{filter_name}_gpu.png")
    print("-" * 30)


if __name__ == "__main__":
    # Load shared library
    lib = ctypes.cdll.LoadLibrary("./libconvolution.so")

    # Define argument types for C functions
    arg_types = [
        np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        ctypes.c_int
    ]
    lib.cpu_convolution.argtypes = arg_types
    lib.gpu_convolution.argtypes = arg_types

    print("Performing GPU warm-up...")
    dummy_img = np.zeros((16, 16), dtype=np.float32)
    dummy_filter = np.zeros((3, 3), dtype=np.float32)
    dummy_output = np.zeros((14, 14), dtype=np.float32)
    lib.gpu_convolution(dummy_img.ravel(), dummy_filter.ravel(), dummy_output.ravel(), 16, 3)
    print("Warm-up complete.")
    print("-" * 30)

    image_sizes = [256, 512, 1024] # M values
    
    filters = {
        "edge": np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float32),
        "sharpen": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    }

    image_paths = ["lena.jpeg", "mandrill.png", "peppers.jpeg"]

    for img_path in image_paths:
        try:
            Image.open(img_path)
        except FileNotFoundError:
            print(f"Error: Image not found at '{img_path}'. Skipping.")
            continue

        for img_size in image_sizes:
            for filter_name, filter_kernel in filters.items():
                print(f"--- Testing Image: {img_path} ({img_size}x{img_size}), Filter: {filter_name} ---")
                run_convolution_test(img_path, img_size, filter_name, filter_kernel, lib)