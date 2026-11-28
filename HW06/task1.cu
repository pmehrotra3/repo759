#include <cstdio> 
#include <cstdlib>        // std::atoi  
#include <random>         // std::mt19937, uniform_real_distribution   
#include <cuda_runtime.h>
#include "matmul.cuh"


int main(int argc, char **argv){

    size_t n = std::atoi(argv[1]); 
    unsigned int threads_per_block = std::atoi(argv[2]); 

    float *hA = new float[n*n]; 
    float *hB = new float[n*n]; 
    float *hC = new float[n*n]; 

    float *dA; 
    float *dB; 
    float *dC; 

    cudaMalloc((void **) &dA, n * n * sizeof(float)); 
    cudaMalloc((void **) &dB, n * n * sizeof(float)); 
    cudaMalloc((void **) &dC, n * n * sizeof(float)); 

    std::random_device rd; 
    std::mt19937 gen(rd()); 
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f); 

    for (size_t i = 0; i < n*n ; i ++){
        hA[i] = dist(gen); 
        hB[i] = dist(gen); 
    }

    cudaMemcpy(dA, hA, n * n * sizeof(float), cudaMemcpyHostToDevice); 
    cudaMemcpy(dB, hB, n * n * sizeof(float), cudaMemcpyHostToDevice); 

    // warm-up, untimed 
    matmul(dA, dB, dC, 1, threads_per_block); 

    cudaEvent_t start;
    cudaEvent_t stop; 
    cudaEventCreate(&start); 
    cudaEventCreate(&stop); 

    cudaEventRecord(start); 
    matmul(dA, dB, dC, n, threads_per_block); 
    cudaEventRecord(stop); 
    cudaEventSynchronize(stop); 

    float ms; 
    cudaEventElapsedTime(&ms, start, stop); 

    cudaMemcpy(hC, dC, n * n * sizeof(float), cudaMemcpyDeviceToHost); 

    std::printf("%f\n", hC[n*n-1]); 
    std::printf("%f\n", ms);

    cudaFree(dA); 
    cudaFree(dB); 
    cudaFree(dC); 
    delete[] hA; 
    delete[] hB; 
    delete[] hC; 
    cudaEventDestroy(start); 
    cudaEventDestroy(stop); 
    

    return 0; 


}