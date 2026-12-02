#include <cstdio>         // printf
#include <cstdlib>        // std::atoi
#include <random>         // std::mt19937, uniform_real_distribution
#include <cuda_runtime.h>
#include "reduce.cuh"

int main(int argc, char **argv){

    unsigned int N = std::atoi(argv[1]);
    unsigned int threads_per_block = std::atoi(argv[2]);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // host array, random values in [-1, 1]
    float *h = new float[N];

    for (unsigned int i = 0; i < N; i++){
        h[i] = dist(gen);
    }

    // blocks for the first pass: each block covers 2*threads_per_block elements
    unsigned int blocks = (N + 2 * threads_per_block - 1) / (2 * threads_per_block);

    float *d_in;
    float *d_out;
    cudaMalloc((void **) &d_in, N * sizeof(float));
    cudaMalloc((void **) &d_out, blocks * sizeof(float));

    cudaMemcpy(d_in, h, N * sizeof(float), cudaMemcpyHostToDevice);

    // warm-up on a small throwaway array, untimed (first kernel launch is slow).
    // reduce overwrites its input, so we cannot warm up on d_in itself.
    float *w_in;
    float *w_out;
    cudaMalloc((void **) &w_in, 2 * threads_per_block * sizeof(float));
    cudaMalloc((void **) &w_out, sizeof(float));
    cudaMemset(w_in, 0, 2 * threads_per_block * sizeof(float));
    reduce(&w_in, &w_out, 2 * threads_per_block, threads_per_block);
    cudaFree(w_in);
    cudaFree(w_out);

    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    reduce(&d_in, &d_out, N, threads_per_block);   // &: reduce swaps the two pointers
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    // after reduce the total sits in d_in[0]
    float sum;
    cudaMemcpy(&sum, d_in, sizeof(float), cudaMemcpyDeviceToHost);

    std::printf("%f\n", sum);
    std::printf("%f\n", ms);

    cudaFree(d_in);
    cudaFree(d_out);
    delete[] h;
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}
