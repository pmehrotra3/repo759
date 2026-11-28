#include <cstdio> 
#include <cstdlib>        // std::atoi  
#include <random>         // std::mt19937, uniform_real_distribution   
#include <cuda_runtime.h>
#include "stencil.cuh"


int main(int argc, char **argv){

    unsigned int n = std::atoi(argv[1]); 
    unsigned int R = std::atoi(argv[2]); 
    unsigned int threads_per_block = std::atoi(argv[3]); 

    float *hImage = new float[n]; 
    float *hMask = new float[2 * R + 1]; 
    float *hOutput = new float[n]; 

    float *dImage; 
    float *dMask; 
    float *dOutput; 

    cudaMalloc((void **) &dImage, n * sizeof(float)); 
    cudaMalloc((void **) &dMask, (2 * R + 1) * sizeof(float)); 
    cudaMalloc((void **) &dOutput, n * sizeof(float)); 

    std::random_device rd; 
    std::mt19937 gen(rd()); 
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f); 

    for (unsigned int i = 0; i < n; i++){
        hImage[i] = dist(gen);
    }

    for (unsigned int i = 0; i < 2 * R + 1; i++){
        hMask[i] = dist(gen);
    }

    cudaMemcpy(dImage, hImage, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dMask, hMask, (2 * R + 1) * sizeof(float), cudaMemcpyHostToDevice);

    // warm-up, untimed 
    stencil(dImage, dMask, dOutput, 1, R, threads_per_block);

    cudaEvent_t start;
    cudaEvent_t stop; 
    cudaEventCreate(&start); 
    cudaEventCreate(&stop); 

    cudaEventRecord(start); 
    stencil(dImage, dMask, dOutput, n, R, threads_per_block);
    cudaEventRecord(stop); 
    cudaEventSynchronize(stop); 

    float ms; 
    cudaEventElapsedTime(&ms, start, stop); 

    cudaMemcpy(hOutput, dOutput, n * sizeof(float), cudaMemcpyDeviceToHost);

    std::printf("%f\n", hOutput[n - 1]);
    std::printf("%f\n", ms);

    cudaFree(dImage);
    cudaFree(dMask);
    cudaFree(dOutput);
    delete[] hImage;
    delete[] hMask;
    delete[] hOutput;
    cudaEventDestroy(start); 
    cudaEventDestroy(stop); 
    

    return 0; 


}