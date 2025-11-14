#include <stdio.h>
#include <stdlib.h>
#include <time.h>

float sum_reduction_cpu_kernel(const float* data, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += data[i];
    }
    return sum;
}

int main(int argc, char **argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 1024 * 1024;
    float *data = (float *)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) {
        data[i] = (rand() % 100) / 100.0f;
    }

    clock_t start = clock();
    float sum = sum_reduction_cpu_kernel(data, N);
    clock_t end = clock();
    double elapsed = (double)(end - start) / CLOCKS_PER_SEC;

    printf("Standalone C CPU execution time (N=%d): %f seconds\n", N, elapsed);
    
    volatile float dummy = sum; // Prevent optimization
    (void)dummy;

    free(data);
    return 0;
}
