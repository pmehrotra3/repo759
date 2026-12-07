#include <cstdio>         // printf
#include <cstdlib>        // std::atoi
#include <random>         // std::mt19937, uniform_real_distribution
#include <cuda_runtime.h>
#include "matmul.cuh"

int main(int argc, char **argv){

    unsigned int n = std::atoi(argv[1]);
    unsigned int block_dim = std::atoi(argv[2]);
    size_t bytes_i = (size_t)n * n * sizeof(int);
    size_t bytes_f = (size_t)n * n * sizeof(float);
    size_t bytes_d = (size_t)n * n * sizeof(double);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<int>  dist_i(-10,10);  // whole numbers -10..10
    std::uniform_real_distribution<float> dist_f(-1.0f, 1.0f);
    std::uniform_real_distribution<double> dist_d(-1.0, 1.0);

    // events, reused for all three types
    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float ms;

    // ---- int (matmul_1) ----
    // host arrays, filled on the CPU
    int *hA1 = new int[(size_t)n * n];
    int *hB1 = new int[(size_t)n * n];
    int *hC1 = new int[(size_t)n * n];

    for (unsigned int i = 0; i < n*n; i++){
        hA1[i] = dist_i(gen);
        hB1[i] = dist_i(gen);
    }

    // device arrays, copy A and B over
    int *dA1, *dB1, *dC1;
    cudaMalloc((void **) &dA1, bytes_i);
    cudaMalloc((void **) &dB1, bytes_i);
    cudaMalloc((void **) &dC1, bytes_i);
    cudaMemcpy(dA1, hA1, bytes_i, cudaMemcpyHostToDevice);
    cudaMemcpy(dB1, hB1, bytes_i, cudaMemcpyHostToDevice);

    // warm-up, untimed
    matmul_1(dA1, dB1, dC1, n, block_dim);

    // timing matmul_1
    cudaEventRecord(start);
    matmul_1(dA1, dB1, dC1, n, block_dim);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);

    // copy result back to print it
    cudaMemcpy(hC1, dC1, bytes_i, cudaMemcpyDeviceToHost);

    std::printf("%d\n", hC1[0]);
    std::printf("%d\n", hC1[n*n-1]);
    std::printf("%f\n", ms);

    cudaFree(dA1);
    cudaFree(dB1);
    cudaFree(dC1);
    delete[] hA1;
    delete[] hB1;
    delete[] hC1;

    // ---- float (matmul_2) ----
    float *hA2 = new float[(size_t)n * n];
    float *hB2 = new float[(size_t)n * n];
    float *hC2 = new float[(size_t)n * n];

    for (unsigned int i = 0; i < n*n; i++){
        hA2[i] = dist_f(gen);
        hB2[i] = dist_f(gen);
    }

    float *dA2, *dB2, *dC2;
    cudaMalloc((void **) &dA2, bytes_f);
    cudaMalloc((void **) &dB2, bytes_f);
    cudaMalloc((void **) &dC2, bytes_f);
    cudaMemcpy(dA2, hA2, bytes_f, cudaMemcpyHostToDevice);
    cudaMemcpy(dB2, hB2, bytes_f, cudaMemcpyHostToDevice);

    // warm-up, untimed
    matmul_2(dA2, dB2, dC2, n, block_dim);

    // timing matmul_2
    cudaEventRecord(start);
    matmul_2(dA2, dB2, dC2, n, block_dim);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(hC2, dC2, bytes_f, cudaMemcpyDeviceToHost);

    std::printf("%f\n", hC2[0]);
    std::printf("%f\n", hC2[n*n-1]);
    std::printf("%f\n", ms);

    cudaFree(dA2);
    cudaFree(dB2);
    cudaFree(dC2);
    delete[] hA2;
    delete[] hB2;
    delete[] hC2;

    // ---- double (matmul_3) ----
    double *hA3 = new double[(size_t)n * n];
    double *hB3 = new double[(size_t)n * n];
    double *hC3 = new double[(size_t)n * n];

    for (unsigned int i = 0; i < n*n; i++){
        hA3[i] = dist_d(gen);
        hB3[i] = dist_d(gen);
    }

    double *dA3, *dB3, *dC3;
    cudaMalloc((void **) &dA3, bytes_d);
    cudaMalloc((void **) &dB3, bytes_d);
    cudaMalloc((void **) &dC3, bytes_d);
    cudaMemcpy(dA3, hA3, bytes_d, cudaMemcpyHostToDevice);
    cudaMemcpy(dB3, hB3, bytes_d, cudaMemcpyHostToDevice);

    // warm-up, untimed
    matmul_3(dA3, dB3, dC3, n, block_dim);

    // timing matmul_3
    cudaEventRecord(start);
    matmul_3(dA3, dB3, dC3, n, block_dim);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(hC3, dC3, bytes_d, cudaMemcpyDeviceToHost);

    std::printf("%f\n", hC3[0]);
    std::printf("%f\n", hC3[n*n-1]);
    std::printf("%f\n", ms);

    cudaFree(dA3);
    cudaFree(dB3);
    cudaFree(dC3);
    delete[] hA3;
    delete[] hB3;
    delete[] hC3;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}
