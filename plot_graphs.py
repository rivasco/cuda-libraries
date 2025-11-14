import matplotlib.pyplot as plt
import numpy as np


# Note: execution times are hardcoded based on previous measurements
N = [512, 1024, 2048]

# Execution times in seconds
cpu_times = [0.2, 2.1, 17.0]
gpu_naive_times = [0.00027, 0.00128, 0.00938]
gpu_tiled_times = [0.00023, 0.00101, 0.00720]
cublas_times = [0.0058, 0.0039, 0.0015]

# Plot 1: All Implementations (Logarithmic Scale)
plt.figure(figsize=(10, 6))
plt.plot(N, cpu_times, marker='o', label='CPU (Single-Core)')
plt.plot(N, gpu_naive_times, marker='o', label='GPU Naive')
plt.plot(N, gpu_tiled_times, marker='o', label='GPU Tiled')
plt.plot(N, cublas_times, marker='o', label='cuBLAS')

plt.title('Matrix Multiplication Performance (Log Scale)')
plt.xlabel('Matrix Size (N)')
plt.ylabel('Execution Time (seconds)')
plt.xticks(N)
plt.yscale('log') # Use logarithmic scale to see all lines
plt.grid(True, which="both", ls="--")
plt.legend()
plt.savefig('performance_comparison_all_log.png')
print("Saved plot to 'performance_comparison_all_log.png'")

# Plot 2: GPU Implementations Only (Linear, zoomed)
plt.figure(figsize=(10, 6))
plt.plot(N, gpu_naive_times, marker='o', label='GPU Naive')
plt.plot(N, gpu_tiled_times, marker='o', label='GPU Tiled')
plt.plot(N, cublas_times, marker='o', label='cuBLAS')

plt.title('GPU Matrix Multiplication Performance (Linear)')
plt.xlabel('Matrix Size (N)')
plt.ylabel('Execution Time (seconds)')
plt.xticks(N)

# Zoom y-axis to GPU range with padding
y_vals = gpu_naive_times + gpu_tiled_times + cublas_times
ymin, ymax = min(y_vals), max(y_vals)
pad = (ymax - ymin) * 0.25 if ymax > ymin else max(ymax * 0.25, 1e-9)
plt.ylim(max(0.0, ymin - pad), ymax + pad)

plt.grid(True)
plt.legend()
plt.savefig('performance_comparison_gpu_linear.png')
print("Saved plot to 'performance_comparison_gpu_linear.png'")

plt.show()
