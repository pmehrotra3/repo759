#include <cstdio>         // printf
#include <cstdlib>        // std::atoi  
#include <random>         // std::mt19937, uniform_real_distribution   
#include <cuda_runtime.h>
#include "matmul.cuh"

int main(int argc, char **argv){

    unsigned int n = std::atoi(argv[1]);
    unsigned int block_dim = std::atoi(argv[2]);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<int>  dist_i(-10,10);  // whole numbers -10..10
    std::uniform_real_distribution<float> dist_f(-1.0f, 1.0f);
    std::uniform_real_distribution<double> dist_d(-1.0, 1.0);

    // ---- int (matmul_1) ----
    int *A1, *B1, *C1;
    cudaMallocManaged(&A1, (size_t)n * n * sizeof(int));
    cudaMallocManaged(&B1, (size_t)n * n * sizeof(int));
    cudaMallocManaged(&C1, (size_t)n * n * sizeof(int));

    for (unsigned int i = 0; i < n*n; i++){
        A1[i] = dist_i(gen);
        B1[i] = dist_i(gen);
    }

    // events, reused for all three types
    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float ms;

    // warm-up, untimed
    matmul_1(A1, B1, C1, n, block_dim);

    // timing matmul_1
    cudaEventRecord(start);
    matmul_1(A1, B1, C1, n, block_dim);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);

    std::printf("%d\n", C1[0]);
    std::printf("%d\n", C1[n*n-1]);
    std::printf("%f\n", ms);

    cudaFree(A1);
    cudaFree(B1);
    cudaFree(C1);

    // ---- float (matmul_2) ----
    float *A2, *B2, *C2;
    cudaMallocManaged(&A2, (size_t) n * n * sizeof(float));
    cudaMallocManaged(&B2, (size_t) n * n * sizeof(float));
    cudaMallocManaged(&C2, (size_t) n * n * sizeof(float));

    for (unsigned int i = 0; i < n*n; i++){
        A2[i] = dist_f(gen);
        B2[i] = dist_f(gen);
    }

    // warm-up, untimed
    matmul_2(A2, B2, C2, n, block_dim);

    // timing matmul_2
    cudaEventRecord(start);
    matmul_2(A2, B2, C2, n, block_dim);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);

    std::printf("%f\n", C2[0]);
    std::printf("%f\n", C2[n*n-1]);
    std::printf("%f\n", ms);

    cudaFree(A2);
    cudaFree(B2);
    cudaFree(C2);

    // ---- double (matmul_3) ----
    double *A3, *B3, *C3;
    cudaMallocManaged(&A3, (size_t) n * n * sizeof(double));
    cudaMallocManaged(&B3, (size_t) n * n * sizeof(double));
    cudaMallocManaged(&C3, (size_t) n * n * sizeof(double));

    for (unsigned int i = 0; i < n*n; i++){
        A3[i] = dist_d(gen);
        B3[i] = dist_d(gen);
    }

    // warm-up, untimed
    matmul_3(A3, B3, C3, n, block_dim);

    // timing matmul_3
    cudaEventRecord(start);
    matmul_3(A3, B3, C3, n, block_dim);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);

    std::printf("%f\n", C3[0]);
    std::printf("%f\n", C3[n*n-1]);
    std::printf("%f\n", ms);

    cudaFree(A3);
    cudaFree(B3);
    cudaFree(C3);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}