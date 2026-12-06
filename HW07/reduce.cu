#include <cuda_runtime.h>
#include "reduce.cuh"

// implements the 'first add during global load' version (Kernel 4) for the
// parallel reduction g_idata is the array to be reduced, and is available on
// the device. g_odata is the array that the reduced results will be written to,
// and is available on the device. expects a 1D configuration. uses only
// dynamically allocated shared memory.
__global__ void reduce_kernel(float *g_idata, float *g_odata, unsigned int n){

    extern __shared__ float shared_mem[];
    unsigned int tid = threadIdx.x;

    // first add during load: each block covers 2*blockDim.x elements,
    // each thread adds its element and the one blockDim.x further on
    unsigned int i = blockIdx.x * (blockDim.x * 2) + threadIdx.x;
    float v = 0.0f;
    if (i < n)              v += g_idata[i];
    if (i + blockDim.x < n) v += g_idata[i + blockDim.x];   // 0 past the end
    shared_mem[tid] = v;
    __syncthreads();

    // tree: fold the top half onto the bottom half until one value remains.
    // s = how many values are still live; half is rounded up so that an odd
    // leftover survives to the next round (works for any blockDim, not only 2^k)
    for (unsigned int s = blockDim.x; s > 1; ) {
        unsigned int half = (s + 1) / 2;
        if (tid < s / 2) {
            shared_mem[tid] += shared_mem[tid + half];
        }
        __syncthreads();
        s = half;
    }

    // one result per block
    if (tid == 0) {
        g_odata[blockIdx.x] = shared_mem[0];
    }
}

// the sum of all elements in the *input array should be written to the first
// element of the *input array. calls reduce_kernel repeatedly if needed. _No
// part_ of the sum should be computed on host. *input is an array of length N
// in device memory. *output is an array of length = (number of blocks needed
// for the first call of the reduce_kernel) in device memory. configures the
// kernel calls using threads_per_block threads per block. the function should
// end in a call to cudaDeviceSynchronize for timing purposes
__host__ void reduce(float **input, float **output, unsigned int N,
                     unsigned int threads_per_block){

    while (N > 1) {
        // blocks for this pass: each block covers 2*threads_per_block elements, round up
        unsigned int blocks = (N + 2 * threads_per_block - 1) / (2 * threads_per_block);

        reduce_kernel<<<blocks, threads_per_block, threads_per_block * sizeof(float)>>>(*input, *output, N);

        // this pass's output is next pass's input
        float *tmp = *input;
        *input = *output;
        *output = tmp;

        N = blocks;    // that many partial sums remain
    }

    cudaDeviceSynchronize();
}
